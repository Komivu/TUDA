// Flash attention forward for a diffusion transformer (DiT) block: full
// (non-causal) self-attention over image + text tokens, bf16 q, k, v and
// output, f32 softmax state, head_dim 128. Unlike jax's Pallas
// flash_attention (examples/flash_attention), which rescales the output on
// every kv step and uses 128-row blocks, this kernel
//   * folds the softmax scale into q once per q block (a bf16 scratch),
//   * keeps the output unnormalised and divides by the row sum only on the
//     last kv step (as splash attention does),
//   * uses large blocks (BQ x BK, 512 x 1024 by default), so the MXU sees
//     long matmuls and the per-step overhead is amortised.
//
// Shapes are compile-time: -DFA_B=1 -DFA_H=24 -DFA_S=4096 (q and kv length), the
// block sizes -DFA_BQ / -DFA_BK and the block counts -DFA_NQ=S/BQ, -DFA_NK=S/BK (the grid
// string is built by the preprocessor, which cannot divide; tuda-tune sets
// them). Grid (batch, head, q block, kv block), the kv block
// innermost and "arbitrary".
#include <tuda/tuda.h>

#ifndef FA_B
#define FA_B 1
#endif
#ifndef FA_H
#define FA_H 24
#endif
#ifndef FA_S
#define FA_S 4096
#endif
#ifndef FA_BQ
#define FA_BQ 512
#endif
#ifndef FA_BK
#define FA_BK 1024
#endif
#ifndef FA_NQ
#define FA_NQ 8
#endif
#ifndef FA_NK
#define FA_NK 4
#endif
// -DFA_EXP2=1: fold log2(e) into the q scale and take exp2 in place of exp,
// as maxdiffusion's splash kernel does; 5% faster on a v6e at the tuned blocks
// (engine/README.md). Tunable, off by default.
#ifndef FA_EXP2
#define FA_EXP2 0
#endif
// Three more tunables, for wider MXUs and smaller live tiles (all off by
// default):
// -DFA_T=1: the transposed layout of maxdiffusion's splash kernel: s^T = k q^T
//   is (BKC, FA_BQ), the softmax reduces along sublanes, the state is one row
//   per q column and the output accumulates as (DO, FA_BQ), transposed once at
//   the end.
// -DFA_ONES=1: the row sum of p comes out of the p @ v matmul, with v widened
//   by 128 columns of ones (free on a 256-wide MXU, as in maxdiffusion's
//   cross-attention kernel), in place of a reduction over p.
// -DFA_NKC=n: each kv block is processed in n chunks of FA_BK / n rows, each
//   with its own online-softmax step, so the f32 scores live in smaller tiles.
#ifndef FA_T
#define FA_T 0
#endif
#ifndef FA_ONES
#define FA_ONES 0
#endif
#ifndef FA_NKC
#define FA_NKC 1
#endif
#define D 128
#define LANES 128 // also D: the state multiplies acc lane for lane
#define SUB 8     // sublanes: rows of the transposed state

// Block sizes for tuda-tune (compiler/tuda-tune): multiples of 128 that divide
// the sequence length; the counts follow from them.
TUDA_TUNABLE(FA_BQ, 256, 512, 768, 1024, 1152, 1536, 2048, 2304);
TUDA_TUNABLE(FA_BK, 256, 512, 768, 1024, 1152, 1536, 2048, 2304);
TUDA_TUNABLE(FA_EXP2, 0, 1);
TUDA_TUNABLE(FA_T, 0, 1);
TUDA_TUNABLE(FA_ONES, 0, 1);
TUDA_TUNABLE(FA_NKC, 1, 2, 3, 4, 8);
TUDA_TUNE_REQUIRE(FA_S % FA_BQ == 0 && FA_S % FA_BK == 0);
TUDA_TUNE_REQUIRE(FA_BK % (FA_NKC * 128) == 0);
TUDA_TUNE_SET(FA_NQ, FA_S / FA_BQ);
TUDA_TUNE_SET(FA_NK, FA_S / FA_BK);

using namespace tuda;

constexpr int BKC = FA_BK / FA_NKC;     // kv rows per online-softmax step
constexpr int DO = FA_ONES ? 2 * D : D; // acc columns: o, then the row sums

using QBlock = Window<VmemRef<bf16, 1, 1, FA_BQ, D>, i, j, k, 0>;
using KVBlock = Window<VmemRef<bf16, 1, 1, FA_BK, D>, i, j, l, 0>;
#if FA_T
using Stat = VmemRef<float, SUB, FA_BQ>; // rows equal
using Acc = VmemRef<float, DO, FA_BQ>;
#else
using Stat = VmemRef<float, FA_BQ, LANES>; // lanes equal
using Acc = VmemRef<float, FA_BQ, DO>;
#endif
using QScaled = VmemRef<bf16, FA_BQ, D>;

TUDA_GLOBAL(grid<FA_B, FA_H, FA_NQ, FA_NK>,
            semantics<parallel, parallel, parallel, arbitrary>, scratch<4>)
void flash_attention_dit(QBlock q, KVBlock k, KVBlock v, QBlock o, Stat m_s,
                         Stat l_s, Acc acc, QScaled qs) {
#if FA_EXP2
  const float scale = 0.12751743082459868f; // log2(e) / sqrt(128)
#define FA_EXP_ tuda::exp2
#else
  const float scale = 0.08838834764831845f; // 1 / sqrt(128)
#define FA_EXP_ tuda::exp
#endif
  int kv = program_id<3>();
  if (kv == 0) {
#if FA_T
    m_s.store(full<float, SUB, FA_BQ>(-__builtin_inff()));
    l_s.store(full<float, SUB, FA_BQ>(0.0f));
    acc.store(full<float, DO, FA_BQ>(0.0f));
#else
    m_s.store(full<float, FA_BQ, LANES>(-__builtin_inff()));
    l_s.store(full<float, FA_BQ, LANES>(0.0f));
    acc.store(full<float, FA_BQ, DO>(0.0f));
#endif
    auto q32 = astype<float>(q.load<FA_BQ, D>(0, 0, 0, 0));
    qs.store(astype<bf16>(q32 * scale));
  }

  for (int c = 0; c < FA_NKC; ++c) {
    auto kt = k.load<BKC, D>(0, 0, c * BKC, 0);
    auto vt = v.load<BKC, D>(0, 0, c * BKC, 0);
#if FA_ONES
    auto vo = concatenate<1, BKC, DO>(vt, full<bf16, BKC, D>(1.0f));
#endif
#if FA_T
    // s^T (BKC, FA_BQ): max and sum run down the columns.
    auto s = matmul_nt<BKC, D, FA_BQ>(kt, qs.load());
    auto m_prev = m_s.load();
    auto m_next =
        maximum(m_prev, broadcast_rows<SUB>(reduce_max<0, BKC, FA_BQ>(s)));
    auto alpha = reduce_max<0, SUB, FA_BQ>(FA_EXP_(m_prev - m_next)); // (1, BQ)
    auto p = FA_EXP_(
        s - broadcast_rows<BKC>(reduce_max<0, SUB, FA_BQ>(m_next)));
    m_s.store(m_next);
    auto pb = astype<bf16>(p);
#if FA_ONES
    acc.store(acc.load() * broadcast_rows<DO>(alpha) +
              matmul_tn<DO, BKC, FA_BQ>(vo, pb));
#else
    l_s.store(l_s.load() * broadcast_rows<SUB>(alpha) +
              broadcast_rows<SUB>(reduce_sum<0, BKC, FA_BQ>(p)));
    acc.store(acc.load() * broadcast_rows<DO>(alpha) +
              matmul_tn<DO, BKC, FA_BQ>(vt, pb));
#endif
#else
    auto s = matmul_nt<FA_BQ, D, BKC>(qs.load(), kt);
    auto m_prev = m_s.load();                      // (FA_BQ, 128), lanes equal
    auto m_cur = broadcast_cols<LANES>(row_max_col<FA_BQ, BKC>(s));
    auto m_next = maximum(m_prev, m_cur);
    auto alpha = FA_EXP_(m_prev - m_next);
    auto m_col = row_max_col<FA_BQ, LANES>(m_next);    // (FA_BQ, 1)
    auto p = FA_EXP_(s - broadcast_cols<BKC>(m_col));
    m_s.store(m_next);
    auto pb = astype<bf16>(p);
#if FA_ONES
    // D == LANES, so the lane-replicated alpha covers both halves of acc.
    acc.store(acc.load() * concatenate<1, FA_BQ, DO>(alpha, alpha) +
              matmul<FA_BQ, BKC, DO>(pb, vo));
#else
    l_s.store(alpha * l_s.load() +
              broadcast_cols<LANES>(row_sum_col<FA_BQ, BKC>(p)));
    // D == LANES, so the lane-replicated state multiplies acc directly.
    acc.store(acc.load() * alpha + matmul<FA_BQ, BKC, D>(pb, vt));
#endif
#endif
  }

  if (kv == FA_NK - 1) {
#if FA_T
#if FA_ONES
    auto ot = acc.load<D, FA_BQ>(0, 0) * reciprocal(acc.load<D, FA_BQ>(D, 0));
#else
    auto ot = acc.load() *
              broadcast_rows<D>(
                  reciprocal(reduce_max<0, SUB, FA_BQ>(l_s.load())));
#endif
    o.store(astype<bf16>(transpose<D, FA_BQ>(ot)));
#else
#if FA_ONES
    auto ov = acc.load<FA_BQ, D>(0, 0) * reciprocal(acc.load<FA_BQ, D>(0, D));
#else
    auto ov = acc.load() * reciprocal(l_s.load());
#endif
    o.store(astype<bf16>(ov));
#endif
  }
}
