// Based on jax/experimental/pallas/ops/tpu/flash_attention.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2023 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// Backward pass of causal flash attention, f32: q (2, 2, 256, 128), k and v
// (2, 2, 512, 128), the three Pallas kernels that jax.vjp of
// jax.experimental.pallas.ops.tpu.flash_attention.flash_attention(causal=True)
// runs (sm_scale 1.0, no bias or segment ids, block_b 1, every block 128):
//
//   _flash_attention_kernel     the forward pass, also writing the row sum l
//                               and row max m (save_residuals=True)
//   _flash_attention_dkv_kernel dk and dv: grid (batch, head, kv block,
//                               q block), the q block innermost
//   _flash_attention_dq_kernel  dq: grid (batch, head, q block, kv block)
//
// Between them XLA computes di = sum(o * do, -1), broadcast to 128 lanes. In
// both backward kernels a block above the causal diagonal is skipped, and the
// operand that walks the inner grid axis fetches block 0 for it instead (as
// fa::causal_kv_map does in the forward pass).
#include "flash_attention.h"

using namespace fa;

namespace fa_bwd {

using namespace tuda;

using Block = VmemRef<float, 1, 1, BQ, D>;
using Grad = VmemRef<float, BQ, D>; // dq / dk / dv accumulator scratch

// dkv grid (b, h, kv, q): k, v, dk, dv follow the kv block, l and m the q
// block; q, do and di follow the q block, or block 0 above the diagonal.
TUDA_INDEX_MAP BlockIndex<4> dkv_q_map(int b, int h, int kv, int q) {
  return BlockIndex<4>{b, h, below_or_on_diag(q, kv) ? q : 0, 0};
}
using DkvKV = Window<Block, i, j, k, 0>;
using DkvRow = Window<Block, i, j, l, 0>;
using DkvQ = Window<Block, &dkv_q_map>;

// The scores of one (q block, kv block) pair, causally masked, and
// p = exp(s - m) / l (Pallas: capped_logits and p).
inline Tile<float, BQ, BQ> probabilities(Tile<float, BQ, D> qt,
                                         Tile<float, BQ, D> kt,
                                         Tile<float, BQ, LANES> l,
                                         Tile<float, BQ, LANES> m, int q_idx,
                                         int kv) {
  auto s = matmul_nt<BQ, D, BK>(qt, kt);
  auto row_ids = iota<BQ, BK, 0>() + q_idx * BQ;
  auto col_ids = iota<BQ, BK, 1>() + kv * BK;
  s = s + (col_ids <= row_ids ? full<float, BQ, BK>(0.0f)
                              : full<float, BQ, BK>(kMaskValue));
  auto p = tuda::exp(s - m);
  return p * (1.0f / l);
}

} // namespace fa_bwd

using namespace fa_bwd;

TUDA_GLOBAL(grid<2, 2, 2, 4>,
            semantics<parallel, parallel, parallel, arbitrary>, scratch<3>)
void _flash_attention_kernel(QBlock<float> q, CausalKVBlock<float> k,
                             CausalKVBlock<float> v, QBlock<float> o,
                             StatOut l, StatOut m, Stat m_scratch,
                             Stat l_scratch, Acc acc) {
  fa::flash_attention_residuals<float, 4, true>(q, k, v, o, l, m, m_scratch,
                                                l_scratch, acc);
}

TUDA_GLOBAL(grid<2, 2, 4, 2>,
            semantics<parallel, parallel, parallel, arbitrary>, scratch<2>)
void _flash_attention_dkv_kernel(DkvQ q, DkvKV k, DkvKV v, DkvRow l,
                                 DkvRow m, DkvQ d_o, DkvQ di, DkvKV dk,
                                 DkvKV dv, Grad dk_scratch, Grad dv_scratch) {
  int kv = program_id<2>();
  int q_idx = program_id<3>();
  if (q_idx == 0) {
    dk_scratch.store(full<float, BQ, D>(0.0f));
    dv_scratch.store(full<float, BQ, D>(0.0f));
  }

  if (below_or_on_diag(q_idx, kv)) {
    auto kt = k.load<BK, D>(0, 0, 0, 0);
    auto vt = v.load<BK, D>(0, 0, 0, 0);
    auto qt = q.load<BQ, D>(0, 0, 0, 0);
    auto lt = l.load<BQ, LANES>(0, 0, 0, 0);
    auto mt = m.load<BQ, LANES>(0, 0, 0, 0);
    auto dot = d_o.load<BQ, D>(0, 0, 0, 0);
    auto dit = di.load<BQ, LANES>(0, 0, 0, 0);
    auto p = probabilities(qt, kt, lt, mt, q_idx, kv);

    auto dv_blk = matmul<BK, BQ, D>(transpose<BQ, BK>(p), dot);
    dv_scratch.store(dv_scratch.load() + dv_blk);

    auto dp = matmul_nt<BQ, D, BK>(dot, vt);
    auto ds = (dp - dit) * p;
    auto dk_blk = matmul<BK, BQ, D>(transpose<BQ, BK>(ds), qt);
    dk_scratch.store(dk_scratch.load() + dk_blk);
  }

  if (q_idx == 1) {
    dv.store(dv_scratch.load());
    dk.store(dk_scratch.load());
  }
}

TUDA_GLOBAL(grid<2, 2, 2, 4>,
            semantics<parallel, parallel, parallel, arbitrary>, scratch<1>)
void _flash_attention_dq_kernel(QBlock<float> q, CausalKVBlock<float> k,
                                CausalKVBlock<float> v, StatOut l, StatOut m,
                                QBlock<float> d_o, QBlock<float> di,
                                QBlock<float> dq, Grad dq_scratch) {
  int q_idx = program_id<2>();
  int kv = program_id<3>();
  if (kv == 0)
    dq_scratch.store(full<float, BQ, D>(0.0f));

  if (below_or_on_diag(q_idx, kv)) {
    auto qt = q.load<BQ, D>(0, 0, 0, 0);
    auto kt = k.load<BK, D>(0, 0, 0, 0);
    auto vt = v.load<BK, D>(0, 0, 0, 0);
    auto lt = l.load<BQ, LANES>(0, 0, 0, 0);
    auto mt = m.load<BQ, LANES>(0, 0, 0, 0);
    auto dot = d_o.load<BQ, D>(0, 0, 0, 0);
    auto dit = di.load<BQ, LANES>(0, 0, 0, 0);
    auto p = probabilities(qt, kt, lt, mt, q_idx, kv);

    auto dp = matmul_nt<BQ, D, BK>(dot, vt);
    auto ds = (dp - dit) * p;
    auto acc = dq_scratch.load();
    dq_scratch.store(acc + matmul<BQ, BK, D>(ds, kt));
  }

  if (kv == 3) {
    dq.store(dq_scratch.load());
    dq_scratch.store(full<float, BQ, D>(0.0f));
  }
}
