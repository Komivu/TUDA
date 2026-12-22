// Based on jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2023 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.splash_attention (make_splash_mha_single_device)
// on q, k and v
// f32 (2, 512, 128): two heads that share one causal mask
// (MultiHeadMask([CausalMask((512, 512))] * 2)), block sizes 128, no segment
// ids, no soft cap and no residuals.
//
// The mask is turned into block metadata in Python before the kernel and
// reaches it as two int8 scalar-prefetch operands of shape (1, 4, 4), one entry
// per (q block, kv block): block_mask (0 = skip, 1 = partial, 2 = full) and
// data_next (the kv block to fetch). The k and v index maps read data_next,
// so a skipped block fetches the next kv block that will run. The causal mask
// itself is applied in the kernel from q_sequence, an s32 (512, 128) operand
// holding each q row's position, against the kv column positions.
//
// Four kernels, as the op lowers them:
//  - splash_mha_fwd_no_residuals: the forward pass (jax.jit of the op);
//  - splash_mha_fwd_residuals: the forward pass of jax.vjp, which also writes
//    the logsumexp log(l) + m for the backward pass;
//  - splash_mha_dq_no_residuals and splash_mha_dkv_no_residuals: the backward
//    pass, dq over (head, q block, kv block) and dk / dv over
//    (kv block, head, q block). The backward kernels get their own block
//    metadata (data_next indexes q blocks for dkv) and the residuals
//    logsumexp and di = sum(o * do) as rows of 128 lanes.
// The forward grid is (head, q block, kv block), kv innermost; three f32
// (128, 128) VMEM scratch buffers keep the online-softmax state m, l and o.
#include <tuda/tuda.h>

using namespace tuda;

namespace splash {
constexpr int BQ = 128, BKV = 128, D = 128, NUM_KV = 4;
// Pallas DEFAULT_MASK_VALUE (-0.7 * float32 max, rounded to float).
constexpr float kMaskValue = static_cast<float>(-0.7 * 3.4028234663852886e38);

using DataNext = SmemRef<int8_t, 1, 4, 4>;
using BlockMask = SmemRef<int8_t, 1, 4, 4>;

// k / v index map: (h, data_next[0, i, j], 0). One mask is shared by both
// heads, so the metadata's head index is 0.
TUDA_INDEX_MAP BlockIndex<3> kv_map(int h, int i, int j, DataNext data_next,
                                    BlockMask) {
  return BlockIndex<3>{h, data_next.load(0, i, j), 0};
}

using QBlock = Window<VmemRef<float, 1, BQ, D>, i, j, 0>;
using Block = Tile<float, BQ, BKV>;
using KVBlock = Window<VmemRef<float, 1, BKV, D>, &kv_map>;
using QSequence = Window<VmemRef<int32_t, BQ, 128>, j, 0>;
using Scratch = VmemRef<float, BQ, 128>;

// The forward pass; Residuals adds the logsumexp output.
template <bool Residuals, class... Lse>
inline void forward(DataNext data_next, BlockMask block_mask, QBlock q,
                    KVBlock k, KVBlock v, QSequence q_sequence, QBlock o,
                    Scratch m_scratch, Scratch l_scratch, Scratch o_scratch,
                    Lse... lse) {
  int i = program_id<1>();
  int j = program_id<2>();
  if (j == 0) {
    o_scratch.store(full<float, BQ, D>(0.0f));
    m_scratch.store(full<float, BQ, 128>(kMaskValue));
    l_scratch.store(full<float, BQ, 128>(0.0f));
  }

  // _next_nonzero: run the block when its mask entry is non-zero.
  bool should_run = int(block_mask.load(0, i, j)) > 0;
  int next_j = data_next.load(0, i, j);
  if (should_run) {
    auto m_prev = m_scratch.load();
    auto l_prev = l_scratch.load();
    auto qt = q.load<BQ, D>(0, 0, 0);
    auto kt = k.load<BKV, D>(0, 0, 0);
    auto qk = matmul_nt<BQ, D, BKV>(qt, kt);

    // Causal mask_function(q_sequence, k_sequence): q_pos >= kv_pos.
    int k_offset = next_j * BKV;
    auto k_lanes = iota<BQ, BKV, 1>();
    auto k_sequence = k_offset + k_lanes;
    auto mask = q_sequence.load() >= k_sequence;
    qk = mask ? qk : full<float, BQ, BKV>(kMaskValue);

    auto m_next = maximum(m_prev, row_max<BQ, BKV>(qk));
    auto s_curr = tuda::exp(qk - m_next);
    auto l_curr = row_sum<BQ, BKV>(s_curr);
    auto alpha = tuda::exp(m_prev - m_next);
    auto l_next = l_curr + alpha * l_prev;
    m_scratch.store(m_next);
    l_scratch.store(l_next);

    auto vt = v.load<BKV, D>(0, 0, 0);
    auto o_curr = matmul<BQ, BKV, D>(s_curr, vt);
    auto o_prev = o_scratch.load();
    o_scratch.store(alpha * o_prev + o_curr);
  }

  if (j == NUM_KV - 1) {
    auto l = l_scratch.load();
    auto l_inv = 1.0f / l;
    o.store(o_scratch.load() * l_inv);
    if constexpr (Residuals)
      (lse.store(tuda::log(l) + m_scratch.load()), ...);
  }
}

// Backward pass. lse and di are the residuals logsumexp and
// di = sum(o * do, axis=-1), one value per q row, stored as rows of 128 lanes.
// dq: grid (head, q block, kv block); the k / v index maps read data_next.
using LseRow = Window<VmemRef<float, 1, 1, BQ>, i, 0, j>;
using DqSequence = Window<VmemRef<int32_t, BQ, 128>, j, 0>;
using Accum = VmemRef<float, BQ, D>;

// dkv: grid (kv block, head, q block); data_next[0, q, kv] is the q block to
// fetch, and the q-indexed operands (q, do, logsumexp, di, q_sequence) read it.
TUDA_INDEX_MAP BlockIndex<3> dkv_q_map(int kv, int h, int qi, DataNext dn,
                                       BlockMask) {
  return BlockIndex<3>{h, dn.load(0, qi, kv), 0};
}
TUDA_INDEX_MAP BlockIndex<3> dkv_row_map(int kv, int h, int qi, DataNext dn,
                                         BlockMask) {
  return BlockIndex<3>{h, 0, dn.load(0, qi, kv)};
}
TUDA_INDEX_MAP BlockIndex<2> dkv_seq_map(int kv, int, int qi, DataNext dn,
                                         BlockMask) {
  return BlockIndex<2>{0, dn.load(0, qi, kv)};
}
using DkvQBlock = Window<VmemRef<float, 1, BQ, D>, &dkv_q_map>;
using DkvKVBlock = Window<VmemRef<float, 1, BKV, D>, j, i, 0>;
using DkvRow = Window<VmemRef<float, 1, 8, BQ>, &dkv_row_map>;
using DkvSequence = Window<VmemRef<int32_t, 8, BQ>, &dkv_seq_map>;
} // namespace splash

TUDA_GLOBAL(grid<2, 4, 4>, semantics<parallel, arbitrary, arbitrary>,
            prefetch<2>, scratch<3>)
void splash_mha_fwd_no_residuals(splash::DataNext data_next,
                                 splash::BlockMask block_mask, splash::QBlock q,
                                 splash::KVBlock k, splash::KVBlock v,
                                 splash::QSequence q_sequence,
                                 splash::QBlock o, splash::Scratch m_scratch,
                                 splash::Scratch l_scratch,
                                 splash::Scratch o_scratch) {
  splash::forward<false>(data_next, block_mask, q, k, v, q_sequence, o,
                         m_scratch, l_scratch, o_scratch);
}

TUDA_GLOBAL(grid<2, 4, 4>, semantics<parallel, arbitrary, arbitrary>,
            prefetch<2>, scratch<3>)
void splash_mha_fwd_residuals(splash::DataNext data_next,
                              splash::BlockMask block_mask, splash::QBlock q,
                              splash::KVBlock k, splash::KVBlock v,
                              splash::QSequence q_sequence, splash::QBlock o,
                              splash::QBlock logsumexp,
                              splash::Scratch m_scratch,
                              splash::Scratch l_scratch,
                              splash::Scratch o_scratch) {
  splash::forward<true>(data_next, block_mask, q, k, v, q_sequence, o,
                        m_scratch, l_scratch, o_scratch, logsumexp);
}

TUDA_GLOBAL(grid<2, 4, 4>, semantics<arbitrary, arbitrary, arbitrary>,
            prefetch<2>, scratch<1>)
void splash_mha_dq_no_residuals(splash::DataNext data_next,
                                splash::BlockMask block_mask, splash::QBlock q,
                                splash::KVBlock k, splash::KVBlock v,
                                splash::LseRow logsumexp, splash::QBlock d_o,
                                splash::LseRow di,
                                splash::DqSequence q_sequence,
                                splash::QBlock dq, splash::Accum dq_scratch) {
  using namespace splash;
  int i = program_id<1>();
  int j = program_id<2>();
  if (j == 0)
    dq_scratch.store(full<float, BQ, D>(0.0f));
  bool should_run = int(block_mask.load(0, i, j)) > 0;
  int next_j = data_next.load(0, i, j);
  if (should_run) {
    auto qt = q.load<BQ, D>(0, 0, 0);
    auto kt = k.load<BKV, D>(0, 0, 0);
    auto vt = v.load<BKV, D>(0, 0, 0);
    auto lse = reshape<BQ, 1>(logsumexp.load());
    auto dot = d_o.load<BQ, D>(0, 0, 0);
    auto di_col = reshape<BQ, 1>(di.load());
    auto qk = matmul_nt<BQ, D, BKV>(qt, kt);
    int k_offset = next_j * BKV;
    auto k_lanes = iota<BQ, BKV, 1>();
    auto k_sequence = k_offset + k_lanes;
    auto mask = q_sequence.load() >= k_sequence;
    qk = mask ? qk : full<float, BQ, BKV>(kMaskValue);
    auto p = tuda::exp(qk - broadcast_cols<BKV>(lse));
    auto dp = matmul_nt<BQ, D, BKV>(dot, vt);
    auto ds = (dp - broadcast_cols<BKV>(di_col)) * p;
    auto acc = dq_scratch.load();
    dq_scratch.store(acc + matmul<BQ, BKV, D>(ds, kt));
  }
  if (j == NUM_KV - 1)
    dq.store(dq_scratch.load());
}

TUDA_GLOBAL(grid<4, 2, 4>, semantics<arbitrary, arbitrary, arbitrary>,
            prefetch<2>, scratch<2>)
void splash_mha_dkv_no_residuals(
    splash::DataNext /*data_next*/, splash::BlockMask block_mask,
    splash::DkvQBlock q, splash::DkvKVBlock k, splash::DkvKVBlock v,
    splash::DkvRow logsumexp, splash::DkvQBlock d_o, splash::DkvRow di,
    splash::DkvSequence q_sequence, splash::DkvKVBlock dk,
    splash::DkvKVBlock dv, splash::Accum dk_scratch,
    splash::Accum dv_scratch) {
  using namespace splash;
  int j = program_id<0>();
  int i = program_id<2>();
  if (i == 0) {
    dk_scratch.store(full<float, BKV, D>(0.0f));
    dv_scratch.store(full<float, BKV, D>(0.0f));
  }
  bool should_run = int(block_mask.load(0, i, j)) > 0;
  if (should_run) {
    auto qt = q.load<BQ, D>(0, 0, 0);
    auto kt = k.load<BKV, D>(0, 0, 0);
    auto vt = v.load<BKV, D>(0, 0, 0);
    auto lse = logsumexp.load<1, BQ>(0, 0, 0);
    auto dot = d_o.load<BQ, D>(0, 0, 0);
    auto di_row = di.load<1, BQ>(0, 0, 0);
    // kv rows, q columns: qk^T = k @ q^T.
    auto qk = matmul_nt<BKV, D, BQ>(kt, qt);
    int k_offset = j * BKV;
    auto k_rows = iota<BKV, BQ, 0>();
    auto k_sequence = k_offset + k_rows;
    auto q_seq = broadcast_rows<BKV>(q_sequence.load<1, BQ>(0, 0));
    auto mask = q_seq >= k_sequence;
    qk = mask ? qk : full<float, BKV, BQ>(kMaskValue);
    auto p = tuda::exp(qk - broadcast_rows<BKV>(lse));
    auto dv_curr = matmul<BKV, BQ, D>(p, dot);
    dv_scratch.store(dv_curr + dv_scratch.load());
    auto dp = matmul_nt<BKV, D, BQ>(vt, dot);
    auto ds = (dp - broadcast_rows<BKV>(di_row)) * p;
    auto dk_curr = matmul<BKV, BQ, D>(ds, qt);
    dk_scratch.store(dk_curr + dk_scratch.load());
  }
  if (i == NUM_KV - 1) {
    dk.store(dk_scratch.load());
    dv.store(dv_scratch.load());
  }
}
