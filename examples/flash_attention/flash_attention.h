// Based on jax/experimental/pallas/ops/tpu/flash_attention.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2023 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// Flash attention forward pass shared by flash_attention_kernel.cpp (f32) and
// flash_attention_bf16_kernel.cpp (bf16 q, k, v and output). It is the kernel
// of the Pallas TPU op jax.experimental.pallas.ops.tpu.flash_attention
// (_flash_attention_kernel_single_batch: sm_scale 1.0, no bias or segment ids,
// block_b 1 and block_q = block_k_major = block_k = 128), written with TUDA
// intrinsics in the same order of operations. Causal = true is the op's
// causal=True: kv blocks above the diagonal are skipped (and the kv index map
// fetches block 0 for them instead), the diagonal blocks are masked.
//
// Grid (batch, head, q block, kv block), the kv block innermost and
// "arbitrary". Each step reads one 128-row q block and one 128-row k / v block
// and updates the online-softmax state kept in three f32 VMEM scratch buffers
// that live across grid steps: the running row max m, the running row sum l
// (both stored 128 lanes wide, as Pallas does) and the unnormalised output
// acc. The last kv step writes acc to the output block.
#ifndef TUDA_EXAMPLES_FLASH_ATTENTION_H
#define TUDA_EXAMPLES_FLASH_ATTENTION_H

#include <tuda/tuda.h>

namespace fa {

using namespace tuda;

constexpr int BQ = 128;    // block_q
constexpr int BK = 128;    // block_k_major == block_k
constexpr int D = 128;     // head_dim
constexpr int LANES = 128; // MIN_BLOCK_SIZE: width of the m / l state

// q and o: block (batch, head, q block, 0); k and v: (batch, head, kv block, 0).
template <class T> using QBlock = Window<VmemRef<T, 1, 1, BQ, D>, i, j, k, 0>;
template <class T> using KVBlock = Window<VmemRef<T, 1, 1, BK, D>, i, j, l, 0>;
using Stat = VmemRef<float, 1, 1, BQ, LANES>;

// Pallas below_or_on_diag(r, block_q, c, block_k_major): the block's bottom
// left corner is on or below the diagonal.
inline bool below_or_on_diag(int r, int c) {
  return (r + 1) * BQ - 1 > c * BK;
}

// Causal kv index map (Pallas kv_index_map with causal=True): a skipped
// block prefetches kv block 0, the next one the following q block uses.
TUDA_INDEX_MAP BlockIndex<4> causal_kv_map(int b, int h, int q, int kv) {
  return BlockIndex<4>{b, h, below_or_on_diag(q, kv) ? kv : 0, 0};
}
template <class T>
using CausalKVBlock = Window<VmemRef<T, 1, 1, BK, D>, &causal_kv_map>;
template <class T, bool Causal>
using KVBlockFor =
    std::conditional_t<Causal, CausalKVBlock<T>, KVBlock<T>>;

// Pallas DEFAULT_MASK_VALUE (-0.7 * float32 max, rounded to float).
constexpr float kMaskValue = static_cast<float>(-0.7 * 3.4028234663852886e38);
using Acc = VmemRef<float, 1, 1, BQ, D>;
// The residuals l and m as outputs (and backward inputs): (batch, head, q
// block, 0), 128 lanes wide like the scratch.
using StatOut = Window<Stat, i, j, k, 0>;

// Optional inputs of the op (Pallas ab and segment_ids), passed as the last
// arguments of flash_attention() and added to the scores s = q @ k^T by the
// matching scores_extras() overload.
// ab: an f32 bias, block (batch, head, q block, kv block).
using BiasBlock = Window<VmemRef<float, 1, 1, BQ, BK>, i, j, k, l>;
// segment_ids: the op broadcasts q's to (batch, q_len, 128) and kv's to
// (batch, 8, kv_len); a q row attends to a kv column only when their ids are
// equal.
using QSegBlock = Window<VmemRef<std::int32_t, 1, BQ, LANES>, i, k, 0>;
using KVSegBlock = Window<VmemRef<std::int32_t, 1, 8, BK>, i, 0, l>;

template <class S> inline S scores_extras(S s, int) { return s; }
template <class S> inline S scores_extras(S s, int start_k, BiasBlock ab) {
  return s + ab.load<BQ, BK>(0, 0, 0, start_k);
}
template <class S>
inline S scores_extras(S s, int start_k, QSegBlock q_seg, KVSegBlock kv_seg) {
  // block_k == 128 lanes: jnp.tile(q_ids, (1, 1)) is q_ids itself.
  auto q_ids = q_seg.load<BQ, LANES>(0, 0, 0);
  auto kv_ids = broadcast_rows<BQ>(kv_seg.load<1, BK>(0, 0, start_k));
  return s + (q_ids == kv_ids ? full<float, BQ, BK>(0.0f)
                              : full<float, BQ, BK>(kMaskValue));
}

// The kv-block step of the forward pass: the scratch reset on the first kv
// block and the online-softmax update. flash_attention() and
// flash_attention_residuals() add the store of the last kv block.
template <class T, bool Causal, class... Extras>
inline void flash_attention_step(QBlock<T> q, KVBlockFor<T, Causal> k,
                                 KVBlockFor<T, Causal> v, Stat m_scratch,
                                 Stat l_scratch, Acc acc, Extras... extras) {
  static_assert(!(Causal && sizeof...(Extras) == 2),
                "causal + segment_ids (a logical_and of the masks) is not "
                "written here");
  int kv = program_id<3>();
  if (kv == 0) {
    m_scratch.store(full<float, BQ, LANES>(-__builtin_inff()));
    l_scratch.store(full<float, BQ, LANES>(0.0f));
    acc.store(full<float, BQ, D>(0.0f));
  }

  int q_idx = program_id<2>();
  // Pallas pl.when(should_run).
  if (!Causal || below_or_on_diag(q_idx, kv)) {
    // One step of Pallas' `pl.loop(0, block_k_major, step=block_k)`.
    int start_k = 0;
    auto m_prev = m_scratch.load();
    auto l_prev = l_scratch.load();
    auto qt = q.load();
    auto kt = k.template load<BK, D>(0, 0, start_k, 0);
    auto s = matmul_nt<BQ, D, BK>(qt, kt);
    s = scores_extras(s, start_k, extras...);
    if constexpr (Causal) {
      auto row_ids = iota<BQ, BK, 0>() + q_idx * BQ;
      auto col_ids = iota<BQ, BK, 1>() + (kv * BK + start_k);
      s = s + (col_ids <= row_ids ? full<float, BQ, BK>(0.0f)
                                  : full<float, BQ, BK>(kMaskValue));
    }

    auto m_next = maximum(m_prev, row_max<BQ, BK>(s));
    auto p = tuda::exp(s - m_next);
    auto alpha = tuda::exp(m_prev - m_next);
    auto l_corr = alpha * l_prev;
    auto l_next = row_sum<BQ, BK>(p) + l_corr;
    l_scratch.store(l_next);
    m_scratch.store(m_next);

    auto one = full<float, BQ, LANES>(1.0f);
    auto l_next_inv_safe = l_next == 0.0f ? one : one / l_next;
    acc.store(acc.load() * (l_corr * l_next_inv_safe));
    auto vt = v.template load<BK, D>(0, 0, start_k, 0);
    auto o_curr = matmul<BQ, BK, D>(astype<T>(p), vt);
    acc.store(acc.load() + o_curr * l_next_inv_safe);
  }
}

// kv_blocks = kv_seq_len / block_k_major.
template <class T, int KVBlocks, bool Causal = false, class... Extras>
inline void flash_attention(QBlock<T> q, KVBlockFor<T, Causal> k,
                            KVBlockFor<T, Causal> v, QBlock<T> o,
                            Stat m_scratch, Stat l_scratch, Acc acc,
                            Extras... extras) {
  flash_attention_step<T, Causal>(q, k, v, m_scratch, l_scratch, acc,
                                  extras...);
  if (program_id<3>() == KVBlocks - 1)
    o.store(astype<T>(acc.load()));
}

// The forward pass that jax.vjp runs (save_residuals=True): the last kv
// block also writes the row sum l and row max m, which the backward kernels
// read.
template <class T, int KVBlocks, bool Causal = false>
inline void flash_attention_residuals(QBlock<T> q, KVBlockFor<T, Causal> k,
                                      KVBlockFor<T, Causal> v, QBlock<T> o,
                                      StatOut l, StatOut m,
                                      Stat m_scratch, Stat l_scratch,
                                      Acc acc) {
  flash_attention_step<T, Causal>(q, k, v, m_scratch, l_scratch, acc);
  if (program_id<3>() == KVBlocks - 1) {
    o.store(astype<T>(acc.load()));
    l.store(l_scratch.load());
    m.store(m_scratch.load());
  }
}

} // namespace fa

#endif // TUDA_EXAMPLES_FLASH_ATTENTION_H
