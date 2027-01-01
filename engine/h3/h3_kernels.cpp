// Kernels of a MiniMax H3 DiT block (asymmetric residual width C=5376 vs
// attention width A=56*128=7168, per-token multi-modality AdaLN modulation
// over R = mod_rows rows, RMSNorm eps=1e-5, partial 3-axis split-half RoPE
// with rotary_dim=96 out of 128).
//
// The linear layers use ../w8a8_convrot_gemm_kernel.cpp (SwiGLU epilogue
// GM_EPI=3 for mlp.fc1, GM_ROT=0 regular Hadamard for ComfyUI ConvRot
// checkpoints) and self-attention uses ../varlen_flash_attention_kernel.cpp,
// ../block/dit_block_kernels.cpp, or ../routed_flash_attention_kernel.cpp.
//
//   h3_rms_mod:       m = bf16(bf16(rms(x) * norm_w) * (1 + scale[idx]) + shift[idx])
//   h3_gated_res_mod: x' = bf16(x + gate[idx] * y);  m = h3_rms_mod(x', idx, norm_w, scale, shift)
//   h3_gated_res:     x' = bf16(x + gate[idx] * y)
//   h3_qk_norm_rope:  per-head RMSNorm + partial split-half RoPE on q, k from [S, 3*A] qkv
#include <tuda/tuda.h>

#include <cstdint>

#ifndef H3_S
#define H3_S 4096
#endif
#ifndef H3_C
#define H3_C 5376
#endif
#ifndef H3_H
#define H3_H 56
#endif
#ifndef H3_BS
#define H3_BS 256
#endif
#ifndef H3_NS
#define H3_NS 16
#endif
#ifndef H3_MOD_ROWS
#define H3_MOD_ROWS 12
#endif
#ifndef H3_ROT_DIM
#define H3_ROT_DIM 96
#endif
#ifndef H3_DYN
#define H3_DYN 1
#endif

static_assert(H3_NS * H3_BS == H3_S, "H3_NS = H3_S / H3_BS");
static_assert(H3_C % 128 == 0, "H3_C must be a multiple of 128");
static_assert(H3_BS % 16 == 0, "H3_BS must be a multiple of 16");
static_assert(H3_MOD_ROWS >= 1, "H3_MOD_ROWS must be >= 1");
static_assert(H3_ROT_DIM == 0 ||
                  (H3_ROT_DIM > 0 && H3_ROT_DIM <= 128 && H3_ROT_DIM % 2 == 0),
              "H3_ROT_DIM must be 0 or an even integer in 2..128");

TUDA_TUNABLE(H3_BS, 128, 256, 512);
TUDA_TUNE_REQUIRE(H3_S % H3_BS == 0);
TUDA_TUNE_SET(H3_NS, H3_S / H3_BS);
TUDA_TUNE_INDEX(h3_rms_mod, H3_DYN + 1, H3_MOD_ROWS);

#if H3_DYN
#define H3_GRID dyn
#else
#define H3_GRID H3_NS
#endif

namespace {
constexpr int kH3D = 128;
constexpr int kH3A = H3_H * kH3D;
#if H3_ROT_DIM > 0
constexpr int kH3RotHalf = H3_ROT_DIM / 2;
#endif
constexpr float kH3Eps = 1e-5f;
}  // namespace

using namespace tuda;

using H3Rows = Window<VmemRef<bf16, H3_BS, H3_C>, i, 0>;
using H3Idx = Window<VmemRef<std::int32_t, H3_BS, 128>, i, 0>;
using H3Vec = Window<VmemRef<float, 1, H3_C>, 0, 0>;
// Rank-3 with middle dim 1 satisfies check_vmem_ref's few_rows_ rule for any
// H3_MOD_ROWS >= 1 (including 12, which is not a multiple of 8).
using H3ModTab = Window<VmemRef<float, H3_MOD_ROWS, 1, H3_C>, 0, 0, 0>;
using H3HeadVec = Window<VmemRef<float, 1, kH3D>, 0, 0>;
using H3RopeTab = Window<VmemRef<float, H3_BS, kH3D>, i, 0>;
using H3AttnRows = Window<VmemRef<bf16, H3_BS, kH3A>, i, 0>;
using H3QkvQ = Window<VmemRef<bf16, H3_BS, kH3A>, i, 0>;
using H3QkvK = Window<VmemRef<bf16, H3_BS, kH3A>, i, 1>;

inline Tile<float, H3_BS, H3_C> h3_select_mod(
    Tile<std::int32_t, H3_BS, H3_C> idx_b, H3ModTab tab) {
  auto acc = full<float, H3_BS, H3_C>(0.0f);
  for (int k = 0; k < H3_MOD_ROWS; ++k) {
    auto row = broadcast_rows<H3_BS>(tab.load<1, H3_C>(k, 0, 0));
    acc = (idx_b == k) ? row : acc;
  }
  return acc;
}

inline Tile<bf16, H3_BS, H3_C> h3_apply_rms_mod(
    Tile<bf16, H3_BS, H3_C> x, H3Vec norm_w,
    Tile<float, H3_BS, H3_C> scale, Tile<float, H3_BS, H3_C> shift) {
  auto xf = astype<float>(x);
  auto inv = broadcast_cols<H3_C>(
      tuda::rsqrt(row_sum_col<H3_BS, H3_C>(xf * xf) * (1.0f / float(H3_C)) + kH3Eps));
  auto nx = astype<float>(astype<bf16>(xf * (inv * broadcast_rows<H3_BS>(norm_w.load()))));
  return astype<bf16>(nx * (1.0f + scale) + shift);
}

TUDA_GLOBAL(grid<H3_GRID>, semantics<parallel>)
void h3_rms_mod(H3Rows x, H3Idx mod_idx, H3Vec norm_w, H3ModTab scale_tab,
                H3ModTab shift_tab, H3Rows m) {
  auto idx_b = broadcast_cols<H3_C>(extract<0, 0, H3_BS, 1, H3_BS, 128>(mod_idx.load()));
  auto sel_sc = h3_select_mod(idx_b, scale_tab);
  auto sel_sh = h3_select_mod(idx_b, shift_tab);
  m.store(h3_apply_rms_mod(x.load(), norm_w, sel_sc, sel_sh));
}

TUDA_GLOBAL(grid<H3_GRID>, semantics<parallel>)
void h3_gated_res_mod(H3Rows x, H3Rows y, H3Idx mod_idx, H3ModTab gate_tab,
                      H3Vec norm_w, H3ModTab scale_tab, H3ModTab shift_tab,
                      H3Rows x_out, H3Rows m_out) {
  auto idx_b = broadcast_cols<H3_C>(extract<0, 0, H3_BS, 1, H3_BS, 128>(mod_idx.load()));
  auto sel_g = full<float, H3_BS, H3_C>(0.0f);
  auto sel_sc = full<float, H3_BS, H3_C>(0.0f);
  auto sel_sh = full<float, H3_BS, H3_C>(0.0f);
  for (int k = 0; k < H3_MOD_ROWS; ++k) {
    auto mask = (idx_b == k);
    sel_g = mask ? broadcast_rows<H3_BS>(gate_tab.load<1, H3_C>(k, 0, 0)) : sel_g;
    sel_sc = mask ? broadcast_rows<H3_BS>(scale_tab.load<1, H3_C>(k, 0, 0)) : sel_sc;
    sel_sh = mask ? broadcast_rows<H3_BS>(shift_tab.load<1, H3_C>(k, 0, 0)) : sel_sh;
  }
  auto xn = astype<bf16>(astype<float>(x.load()) + sel_g * astype<float>(y.load()));
  x_out.store(xn);
  m_out.store(h3_apply_rms_mod(xn, norm_w, sel_sc, sel_sh));
}

TUDA_GLOBAL(grid<H3_GRID>, semantics<parallel>)
void h3_gated_res(H3Rows x, H3Rows y, H3Idx mod_idx, H3ModTab gate_tab,
                  H3Rows x_out) {
  auto idx_b = broadcast_cols<H3_C>(extract<0, 0, H3_BS, 1, H3_BS, 128>(mod_idx.load()));
  auto sel_g = h3_select_mod(idx_b, gate_tab);
  x_out.store(astype<bf16>(astype<float>(x.load()) + sel_g * astype<float>(y.load())));
}

// Per-head RMSNorm + partial split-half RoPE:
// cos_t holds [cos(0..half-1), cos(0..half-1), 1..] and
// sin_t holds [-sin(0..half-1), +sin(0..half-1), 0..].
template <class Src>
inline void h3_headnorm_rope(Src src, H3HeadVec w, H3RopeTab cos_t,
                             H3RopeTab sin_t, H3AttnRows out) {
  auto wv = broadcast_rows<H3_BS>(w.load());
#if H3_ROT_DIM > 0
  auto c = cos_t.load();
  auto s = sin_t.load();
  auto col = iota<H3_BS, kH3D, 1>();
  auto first_half = (col < kH3RotHalf);
  auto in_rot = (col < H3_ROT_DIM);
#else
  (void)cos_t;
  (void)sin_t;
#endif
  for (int h = 0; h < H3_H; ++h) {
    auto xh = astype<float>(src.template load<H3_BS, kH3D>(0, h * kH3D));
    auto inv = broadcast_cols<kH3D>(
        tuda::rsqrt(row_sum_col<H3_BS, kH3D>(xh * xh) * (1.0f / float(kH3D)) + kH3Eps));
    auto nb = astype<bf16>(xh * (inv * wv));
#if H3_ROT_DIM > 0
    auto nf = astype<float>(nb);
    // Split-half partner inside [0:H3_ROT_DIM]:
    //   c in [0, half)        -> c + half  (roll right by 128 - half)
    //   c in [half, rot_dim)  -> c - half  (roll right by half)
    auto sw = first_half ? tuda::roll<1>(nf, kH3D - kH3RotHalf)
                         : tuda::roll<1>(nf, kH3RotHalf);
    auto rot = nf * c + sw * s;
    out.store<H3_BS, kH3D>(astype<bf16>(in_rot ? rot : nf), 0, h * kH3D);
#else
    out.store<H3_BS, kH3D>(nb, 0, h * kH3D);
#endif
  }
}

TUDA_GLOBAL(grid<H3_GRID>, semantics<parallel>)
void h3_qk_norm_rope(H3QkvQ q_in, H3QkvK k_in, H3HeadVec q_w, H3HeadVec k_w,
                     H3RopeTab cos_t, H3RopeTab sin_t, H3AttnRows q_out,
                     H3AttnRows k_out) {
  h3_headnorm_rope(q_in, q_w, cos_t, sin_t, q_out);
  h3_headnorm_rope(k_in, k_w, cos_t, sin_t, k_out);
}
