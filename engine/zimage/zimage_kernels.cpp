// The kernels of a Z-Image transformer block (Z-Image-Turbo, S3-DiT: one
// stream of image and caption tokens, sandwich RMSNorms, per-head q / k
// RMSNorm, 3-axis RoPE, SwiGLU) that are not GEMMs and not the attention;
// the linear layers are ../w8a8_convrot_gemm_kernel.cpp (SwiGLU epilogue for
// the w1 / w3 pair) and the attention and the final LayerNorm come from
// ../block/dit_block_kernels.cpp. zimage_graph.cpp strings them into one
// denoising step.
//
// A block of Z-Image, with x the bf16 residual stream [S, C]:
//   m   = RMSNorm(x) * w_n1 * (1 + scale_msa)
//   x  += tanh(gate_msa) * RMSNorm(attn(m)) * w_n2
//   m   = RMSNorm(x) * w_f1 * (1 + scale_mlp)
//   x  += tanh(gate_mlp) * RMSNorm(ffn(m)) * w_f2
// The norms after the attention and the MLP need whole rows, so they are not
// GEMM epilogues: res_norm_mod adds one branch to the stream and normalises
// the new stream for the next branch in the same pass. The per-step vectors
// are folded on the host: a = w_n1 * (1 + scale), gw = tanh(gate) * w_n2.
//
//   rms_mod:          m = bf16(bf16(x * r(x)) * a),  r(x) = rsqrt(mean(x^2) + eps)
//   res_norm_mod:     x' = bf16(x + bf16(y * r(y)) * gw);  m = rms_mod(x', a)
//   res_norm:         x' only (the last block before the final layer)
//   qk_headnorm_rope: q, k = RoPE(bf16(bf16(h * r(h)) * w)) per head h of 128,
//                     from the fused qkv matrix (q columns 0..C, k C..2C);
//                     cos / sin_signed are f32 [S, 128] tables
//   merge_rows:       rows < n_img from x, the rest from cap (scalar prefetch
//                     n_img): the refined image tokens, then the caption
//
// Shapes: -DZI_S (rows, the bucket), -DZI_H (heads of 128), -DZI_BS (row
// block), -DZI_NS = ZI_S / ZI_BS. -DZI_DYN=1 (default) makes the row grid a
// run-time extent ("?", a leading s32[] operand, ceil(n / ZI_BS)), as
// ../block's DB_DYN: rows >= n are neither read for a used row nor written.
#include <tuda/tuda.h>

#include <cstdint>

#ifndef ZI_S
#define ZI_S 4608
#endif
#ifndef ZI_H
#define ZI_H 30
#endif
#ifndef ZI_BS
#define ZI_BS 256
#endif
#ifndef ZI_NS
#define ZI_NS 18
#endif
#ifndef ZI_DYN
#define ZI_DYN 1
#endif
#define D 128
#define C (ZI_H * D)
#define BS ZI_BS
#if ZI_DYN
#define ZI_GRID dyn
#else
#define ZI_GRID ZI_NS
#endif
static_assert(ZI_NS * ZI_BS == ZI_S, "ZI_NS = ZI_S / ZI_BS");

TUDA_TUNABLE(ZI_BS, 128, 256, 512);
TUDA_TUNE_REQUIRE(ZI_S % ZI_BS == 0);
TUDA_TUNE_SET(ZI_NS, ZI_S / ZI_BS);

using namespace tuda;

constexpr float kEps = 1e-5f;  // every RMSNorm of the Z-Image transformer

using Rows = Window<VmemRef<bf16, BS, C>, i, 0>;
using Vec = Window<VmemRef<float, 1, C>, 0, 0>;
using HeadVec = Window<VmemRef<float, 1, D>, 0, 0>;
using Table = Window<VmemRef<float, BS, D>, i, 0>;

// bf16(x * rsqrt(mean(x^2) + eps)) over all C, as f32: diffusers' RMSNorm
// before its weight (an f32 product rounded to the bf16 weight's dtype).
inline auto rms_c(Tile<float, BS, C> xf) {
  auto inv = tuda::rsqrt(row_sum_col<BS, C>(xf * xf) * (1.0f / C) + kEps);
  return astype<float>(astype<bf16>(xf * broadcast_cols<C>(inv)));
}

inline auto times_vec(Tile<float, BS, C> t, Vec v) {
  return astype<bf16>(t * broadcast_rows<BS>(v.load()));
}

TUDA_GLOBAL(grid<ZI_GRID>, semantics<parallel>)
void rms_mod(Rows x, Vec a, Rows m) {
  m.store(times_vec(rms_c(astype<float>(x.load())), a));
}

inline auto res_add(Rows x, Rows y, Vec gw) {
  auto yn = rms_c(astype<float>(y.load()));
  auto br = astype<float>(times_vec(yn, gw));
  return astype<bf16>(astype<float>(x.load()) + br);
}

TUDA_GLOBAL(grid<ZI_GRID>, semantics<parallel>)
void res_norm_mod(Rows x, Rows y, Vec gw, Vec a, Rows x_out, Rows m) {
  auto xn = res_add(x, y, gw);
  x_out.store(xn);
  m.store(times_vec(rms_c(astype<float>(xn)), a));
}

TUDA_GLOBAL(grid<ZI_GRID>, semantics<parallel>)
void res_norm(Rows x, Rows y, Vec gw, Rows x_out) {
  x_out.store(res_add(x, y, gw));
}

// Per-head RMSNorm (+ RoPE) of the q or k column block of qkv. RoPE rotates
// adjacent lane pairs (torch.view_as_complex): with cos / sin_signed tables
// that hold each angle on two lanes and sin_signed = (-sin, +sin, ...),
// out = n * cos + swap_pairs(n) * sin_signed, in f32 like diffusers' complex
// product, rounded once to bf16.
template <class Src>
inline void headnorm_rope(Src src, HeadVec w, Table cos_t, Table sin_t, Rows out) {
  auto c = cos_t.load();
  auto s = sin_t.load();
  auto wv = broadcast_rows<BS>(w.load());
  auto even = (iota<BS, D, 1>() & 1) == 0;
  for (int h = 0; h < ZI_H; ++h) {
    auto xh = astype<float>(src.template load<BS, D>(0, h * D));
    auto inv = tuda::rsqrt(row_sum_col<BS, D>(xh * xh) * (1.0f / D) + kEps);
    auto r = astype<float>(astype<bf16>(xh * broadcast_cols<D>(inv)));
    auto n = astype<float>(astype<bf16>(r * wv));
    // (n0, n1, n2, n3, ...) -> (n1, n0, n3, n2, ...): two lane rotations.
    auto swapped = even ? tuda::roll<1>(n, D - 1) : tuda::roll<1>(n, 1);
    out.store<BS, D>(astype<bf16>(n * c + swapped * s), 0, h * D);
  }
}

using QkvQ = Window<VmemRef<bf16, BS, C>, i, 0>;
using QkvK = Window<VmemRef<bf16, BS, C>, i, 1>;

TUDA_GLOBAL(grid<ZI_GRID>, semantics<parallel>)
void qk_headnorm_rope(QkvQ q_in, QkvK k_in, HeadVec q_w, HeadVec k_w, Table cos_t,
                      Table sin_t, Rows q_out, Rows k_out) {
  headnorm_rope(q_in, q_w, cos_t, sin_t, q_out);
  headnorm_rope(k_in, k_w, cos_t, sin_t, k_out);
}

// The unified sequence: the image tokens (rows < n_img of x, after the noise
// refiner) followed by the refined caption (the same rows of cap).
TUDA_INDEX_MAP BlockIndex<2> merge_map(int i, SmemRef<int32_t, 1>) {
  return BlockIndex<2>{i, 0};
}
using MRows = Window<VmemRef<bf16, BS, C>, &merge_map>;

TUDA_GLOBAL(grid<ZI_GRID>, semantics<parallel>, prefetch<1>)
void merge_rows(SmemRef<int32_t, 1> n_img, MRows x, MRows cap, MRows out) {
  int lim = n_img[0] - program_id<0>() * BS;
  auto xf = astype<float>(x.load());
  auto cf = astype<float>(cap.load());
  out.store(astype<bf16>(iota<BS, C, 0>() < lim ? xf : cf));
}
