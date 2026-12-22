// The kernels of a whole DiT transformer block (Wan layout: self-attention,
// text cross-attention, GELU MLP, adaLN modulation) that are not GEMMs; the
// linear layers are ../w8a8_convrot_gemm_kernel.cpp with its bias / GELU /
// gated-residual epilogues. dit_block_graph.cpp strings all of them into one
// tuda::runtime::Graph.
//
// Every activation stays in the token-major [S, H*D] layout the linear layers
// read and write, so the block needs no head transposition anywhere: the
// attention reads one head as a [rows, 128] column block of the [S, H*D]
// matrix (a strided DMA) and writes its output the same way, straight into
// the input of the output projection. q, k and v come out of one fused QKV
// GEMM as a [S, 3*H*D] matrix; the attention and the norm kernel pick their
// part with a column block offset in the index map.
//
//   ln_mod:          m = bf16(LayerNorm(x) * a + b)          (a, b f32 [1, C])
//                    adaLN: a = 1 + scale, b = shift; norm2: a = w, b = bias
//   qk_norm_rope:    q, k = RoPE(RMSNorm(q|k over all C) * scale), from the
//                    fused qkv matrix (q columns 0..C, k columns C..2C)
//   rms_norm:        y = bf16(x * (rsqrt(mean(x^2) + eps) * scale))
//   flash_attention_flat: non-causal attention, one head per grid row,
//                    q [S, *], k / v [SKV, *], output [S, H*D]
//
// Shapes are compile-time: -DDB_S (tokens), -DDB_H (heads, D = 128),
// -DDB_BS row block and -DDB_NS = DB_S / DB_BS for the element-wise kernels
// (the counts are given because the preprocessor builds the grid string);
// the attention takes -DFA_SKV (kv length), -DFA_BQ, -DFA_BK, -DFA_NQ,
// -DFA_NK and the column block offsets -DFA_QOFF, -DFA_KOFF, -DFA_VOFF (in
// heads) of q, k and v in their matrices; -DFA_NAME renames it (default
// flash_attention_flat) for a graph that holds two of them.
#include <tuda/tuda.h>

#include <cstdint>

#ifndef DB_S
#define DB_S 4096
#endif
#ifndef DB_H
#define DB_H 24
#endif
#ifndef DB_BS
#define DB_BS 256
#endif
#ifndef DB_NS
#define DB_NS 16
#endif
#define D 128
#define C (DB_H * D)

#ifndef DB_DYN
#define DB_DYN 0
#endif
#if DB_DYN
#define DB_GRID dyn
#else
#define DB_GRID DB_NS
#endif
static_assert(DB_NS * DB_BS == DB_S, "DB_NS = DB_S / DB_BS");

using namespace tuda;

using Rows = Window<VmemRef<bf16, DB_BS, C>, i, 0>;
using Vec = Window<VmemRef<float, 1, C>, 0, 0>;
using Table = Window<VmemRef<bf16, DB_BS, D>, i, 0>;

// Row-wise mean of a [BS, C] f32 tile as a [BS, 1] column.
inline auto row_mean(Tile<float, DB_BS, C> t) {
  return row_sum_col<DB_BS, C>(t) * (1.0f / C);
}

TUDA_GLOBAL(grid<DB_GRID>, semantics<parallel>)
void ln_mod(Rows x, Vec a, Vec b, Rows m) {
  const float eps = 1e-6f;
  auto xf = astype<float>(x.load());
  auto d = xf - broadcast_cols<C>(row_mean(xf));
  auto inv = broadcast_cols<C>(tuda::rsqrt(row_mean(d * d) + eps));
  auto av = broadcast_rows<DB_BS>(a.load());
  auto bv = broadcast_rows<DB_BS>(b.load());
  m.store(astype<bf16>(d * inv * av + bv));
}

// One RMSNorm (+ RoPE) of a row block x[:, 0:C] of src into out. The norm is
// over all C features (Wan's rms_norm_across_heads); as in Flax,
// y = x * (rsqrt(mean(x^2) + eps) * scale), rounded to bf16 before the
// rotation. RoPE rotates adjacent lane pairs: with cos / sin_signed tables
// that hold each angle on two lanes and sin_signed = (-sin, +sin, ...),
// out = n * cos + swap_pairs(n) * sin_signed. Because D = 128 is even, the
// adjacent-lane pair swap over all C = DB_H * D columns never crosses a head
// boundary, avoiding any runtime per-head loop or dynamic VMEM slice.
template <class Src>
inline void norm_rope_rows(Src src, Vec scale, Tile<float, DB_BS, C> c,
                           Tile<float, DB_BS, C> s, Rows out) {
  const float eps = 1e-6f;
  auto xf = astype<float>(src.load());
  auto inv = broadcast_cols<C>(tuda::rsqrt(row_mean(xf * xf) + eps));
  auto sc = broadcast_rows<DB_BS>(scale.load());
  auto n = astype<float>(astype<bf16>(xf * (inv * sc)));
  auto even = (iota<DB_BS, C, 1>() & 1) == 0;
  auto swapped = even ? tuda::roll<1>(n, C - 1) : tuda::roll<1>(n, 1);
  out.store(astype<bf16>(n * c + swapped * s));
}

// q is column block 0 and k column block 1 of the fused [S, 3C] qkv matrix
// (v, block 2, is read by the attention directly).
using QkvQ = Window<VmemRef<bf16, DB_BS, C>, i, 0>;
using QkvK = Window<VmemRef<bf16, DB_BS, C>, i, 1>;

TUDA_GLOBAL(grid<DB_GRID>, semantics<parallel>)
void qk_norm_rope(QkvQ q_in, QkvK k_in, Vec q_scale, Vec k_scale, Table cos_t,
                  Table sin_t, Rows q_out, Rows k_out) {
  auto c = tile<1, DB_H, DB_BS, D>(astype<float>(cos_t.load()));
  auto s = tile<1, DB_H, DB_BS, D>(astype<float>(sin_t.load()));
  norm_rope_rows(q_in, q_scale, c, s, q_out);
  norm_rope_rows(k_in, k_scale, c, s, k_out);
}

TUDA_GLOBAL(grid<DB_GRID>, semantics<parallel>)
void rms_norm(Rows x, Vec scale, Rows y) {
  const float eps = 1e-6f;
  auto xf = astype<float>(x.load());
  auto inv = broadcast_cols<C>(tuda::rsqrt(row_mean(xf * xf) + eps));
  auto sc = broadcast_rows<DB_BS>(scale.load());
  y.store(astype<bf16>(xf * (inv * sc)));
}

// ---------------------------------------------------------------------------
// Flash attention over the [S, H*D] layout. Grid (head, q block, kv block),
// the kv block innermost and "arbitrary"; the same algorithm as
// ../flash_attention_dit_kernel.cpp (scale folded into q once, output
// normalised on the last kv step).
#ifndef FA_SKV
#define FA_SKV DB_S
#endif
#ifndef FA_BQ
#define FA_BQ 1024
#endif
#ifndef FA_BK
#define FA_BK 1024
#endif
#ifndef FA_NQ
#define FA_NQ 4
#endif
#ifndef FA_NK
#define FA_NK 4
#endif
#ifndef FA_NAME
#define FA_NAME flash_attention_flat
#endif
#ifndef FA_QOFF
#define FA_QOFF 0
#endif
#ifndef FA_KOFF
#define FA_KOFF 0
#endif
#ifndef FA_VOFF
#define FA_VOFF 0
#endif
// -DFA_EXP2=1: log2(e) folded into the q scale, exp2 in place of exp (as in
// ../flash_attention_dit_kernel.cpp; faster on a v6e).
#ifndef FA_EXP2
#define FA_EXP2 0
#endif
#ifndef FA_T
#define FA_T 0
#endif
#ifndef FA_ONES
#define FA_ONES 0
#endif
#ifndef FA_NKC
#define FA_NKC 1
#endif
#if FA_EXP2
#define FA_EXP_ tuda::exp2
#define FA_QSCALE 0.12751743082459868f // log2(e) / sqrt(128)
#else
#define FA_EXP_ tuda::exp
#define FA_QSCALE 0.08838834764831845f // 1 / sqrt(128)
#endif
#define LANES 128
#define SUB 8
constexpr int FA_BKC = FA_BK / FA_NKC;
constexpr int FA_DO = FA_ONES ? 2 * D : D;
// With DB_DYN the q blocks are a run-time extent; -DFA_KV_DYN=1 (the
// self-attention: kv length = n) makes the kv blocks one too and adds the
// scalar-prefetch operand kv_len (s32[1], = n) for the key mask.
#ifndef FA_KV_DYN
#define FA_KV_DYN 0
#endif
#if DB_DYN
#define FA_GRID_Q dyn
#else
#define FA_GRID_Q FA_NQ
#endif
#if FA_KV_DYN
#define FA_GRID_KV dyn
#define FA_PF , SmemRef<int32_t, 1>
#define FA_PF_PARAM SmemRef<int32_t, 1> kv_len,
#else
#define FA_GRID_KV FA_NK
#define FA_PF
#define FA_PF_PARAM
#endif
static_assert(FA_NQ * FA_BQ == DB_S && FA_NK * FA_BK == FA_SKV,
              "FA_NQ = DB_S / FA_BQ, FA_NK = FA_SKV / FA_BK");
static_assert(FA_BK % (FA_NKC * 128) == 0, "FA_BK must divide FA_NKC * 128");
static_assert(!FA_KV_DYN || DB_DYN, "FA_KV_DYN needs DB_DYN");

TUDA_TUNABLE(FA_BQ, 256, 384, 512, 768, 1024, 1152, 1536, 2048, 2304);
TUDA_TUNABLE(FA_BK, 256, 384, 512, 768, 1024, 1152, 1536, 2048, 2304);
TUDA_TUNABLE(FA_EXP2, 0, 1);
TUDA_TUNE_REQUIRE(DB_S % FA_BQ == 0 && FA_SKV % FA_BK == 0);
TUDA_TUNE_SET(FA_NQ, DB_S / FA_BQ);
TUDA_TUNE_SET(FA_NK, FA_SKV / FA_BK);

TUDA_INDEX_MAP BlockIndex<2> fa_q_map(int h, int q, int FA_PF) {
  return BlockIndex<2>{q, h + FA_QOFF};
}
TUDA_INDEX_MAP BlockIndex<2> fa_k_map(int h, int, int kv FA_PF) {
  return BlockIndex<2>{kv, h + FA_KOFF};
}
TUDA_INDEX_MAP BlockIndex<2> fa_v_map(int h, int, int kv FA_PF) {
  return BlockIndex<2>{kv, h + FA_VOFF};
}
TUDA_INDEX_MAP BlockIndex<2> fa_o_map(int h, int q, int FA_PF) {
  return BlockIndex<2>{q, h};
}

using FQ = Window<VmemRef<bf16, FA_BQ, D>, &fa_q_map>;
using FK = Window<VmemRef<bf16, FA_BK, D>, &fa_k_map>;
using FV = Window<VmemRef<bf16, FA_BK, D>, &fa_v_map>;
using FO = Window<VmemRef<bf16, FA_BQ, D>, &fa_o_map>;
#if FA_T
using Stat = VmemRef<float, SUB, FA_BQ>;
using Acc = VmemRef<float, FA_DO, FA_BQ>;
#else
using Stat = VmemRef<float, FA_BQ, LANES>;
using Acc = VmemRef<float, FA_BQ, FA_DO>;
#endif
using QScaled = VmemRef<bf16, FA_BQ, D>;

// One online-softmax step over a kv block (split into FA_NKC chunks of FA_BKC
// rows). With kMask, keys at or past `valid` (the block's own count of real
// keys) are left out: their scores become -inf and their v (and ones) rows 0,
// so the step does not depend on what those rows hold (even NaN).
template <bool kMask>
inline void fa_step(QScaled qs, FK k, FV v, Stat m_s, Stat l_s, Acc acc, int valid) {
  (void)l_s;
  for (int c = 0; c < FA_NKC; ++c) {
    int vc = valid - c * FA_BKC;
    auto kt = k.load<FA_BKC, D>(c * FA_BKC, 0);
    auto vt = v.load<FA_BKC, D>(c * FA_BKC, 0);
    if constexpr (kMask)
      vt = astype<bf16>(iota<FA_BKC, D, 0>() < vc
                            ? astype<float>(vt)
                            : full<float, FA_BKC, D>(0.0f));
#if FA_ONES
    auto ones_c = kMask
                      ? astype<bf16>(iota<FA_BKC, D, 0>() < vc
                                         ? full<float, FA_BKC, D>(1.0f)
                                         : full<float, FA_BKC, D>(0.0f))
                      : full<bf16, FA_BKC, D>(1.0f);
    auto vo = concatenate<1, FA_BKC, FA_DO>(vt, ones_c);
#endif
#if FA_T
    auto s = matmul_nt<FA_BKC, D, FA_BQ>(kt, qs.load());
    if constexpr (kMask)
      s = iota<FA_BKC, FA_BQ, 0>() < vc
              ? s
              : full<float, FA_BKC, FA_BQ>(-__builtin_inff());
    auto m_prev = m_s.load();
    auto m_next =
        maximum(m_prev, broadcast_rows<SUB>(reduce_max<0, FA_BKC, FA_BQ>(s)));
    auto alpha = reduce_max<0, SUB, FA_BQ>(FA_EXP_(m_prev - m_next));
    auto p = FA_EXP_(
        s - broadcast_rows<FA_BKC>(reduce_max<0, SUB, FA_BQ>(m_next)));
    m_s.store(m_next);
    auto pb = astype<bf16>(p);
#if FA_ONES
    acc.store(acc.load() * broadcast_rows<FA_DO>(alpha) +
              matmul_tn<FA_DO, FA_BKC, FA_BQ>(vo, pb));
#else
    l_s.store(l_s.load() * broadcast_rows<SUB>(alpha) +
              broadcast_rows<SUB>(reduce_sum<0, FA_BKC, FA_BQ>(p)));
    acc.store(acc.load() * broadcast_rows<FA_DO>(alpha) +
              matmul_tn<FA_DO, FA_BKC, FA_BQ>(vt, pb));
#endif
#else
    auto s = matmul_nt<FA_BQ, D, FA_BKC>(qs.load(), kt);
    if constexpr (kMask)
      s = iota<FA_BQ, FA_BKC, 1>() < vc
              ? s
              : full<float, FA_BQ, FA_BKC>(-__builtin_inff());
    auto m_prev = m_s.load();
    auto m_next =
        maximum(m_prev, broadcast_cols<LANES>(row_max_col<FA_BQ, FA_BKC>(s)));
    auto alpha = FA_EXP_(m_prev - m_next);
    auto p =
        FA_EXP_(s - broadcast_cols<FA_BKC>(row_max_col<FA_BQ, LANES>(m_next)));
    m_s.store(m_next);
    auto pb = astype<bf16>(p);
#if FA_ONES
    acc.store(acc.load() * concatenate<1, FA_BQ, FA_DO>(alpha, alpha) +
              matmul<FA_BQ, FA_BKC, FA_DO>(pb, vo));
#else
    l_s.store(alpha * l_s.load() +
              broadcast_cols<LANES>(row_sum_col<FA_BQ, FA_BKC>(p)));
    acc.store(acc.load() * alpha + matmul<FA_BQ, FA_BKC, D>(pb, vt));
#endif
#endif
  }
}

#if FA_KV_DYN
TUDA_GLOBAL(grid<DB_H, FA_GRID_Q, FA_GRID_KV>,
            semantics<parallel, parallel, arbitrary>, prefetch<1>, scratch<4>)
#else
TUDA_GLOBAL(grid<DB_H, FA_GRID_Q, FA_GRID_KV>,
            semantics<parallel, parallel, arbitrary>, scratch<4>)
#endif
void FA_NAME(FA_PF_PARAM FQ q, FK k, FV v, FO o, Stat m_s, Stat l_s, Acc acc,
             QScaled qs) {
  const float scale = FA_QSCALE;
  int kv = program_id<2>();
  if (kv == 0) {
#if FA_T
    m_s.store(full<float, SUB, FA_BQ>(-__builtin_inff()));
    l_s.store(full<float, SUB, FA_BQ>(0.0f));
    acc.store(full<float, FA_DO, FA_BQ>(0.0f));
#else
    m_s.store(full<float, FA_BQ, LANES>(-__builtin_inff()));
    l_s.store(full<float, FA_BQ, LANES>(0.0f));
    acc.store(full<float, FA_BQ, FA_DO>(0.0f));
#endif
    auto q32 = astype<float>(q.load());
    qs.store(astype<bf16>(q32 * scale));
  }
#if FA_KV_DYN
  // Only the last kv block can hold keys past n.
  int last = num_programs<2>() - 1;
  int valid = kv_len[0] - kv * FA_BK;
  if (kv == last && valid < FA_BK)
    fa_step<true>(qs, k, v, m_s, l_s, acc, valid);
  else
    fa_step<false>(qs, k, v, m_s, l_s, acc, FA_BK);
#else
  int last = FA_NK - 1;
  fa_step<false>(qs, k, v, m_s, l_s, acc, FA_BK);
#endif
  if (kv == last) {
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
