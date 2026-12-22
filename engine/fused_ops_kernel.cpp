// Fused element-wise kernels of a diffusion transformer (DiT) block. Both are
// memory bound, so each reads its inputs from HBM once and writes once.
//
// qk_rmsnorm_rope: RMSNorm over the whole feature axis (q or k projection,
//   H heads x 128), RoPE on adjacent lane pairs and the [S, H*D] -> [H, S, D]
//   head transposition, in one pass (maxdiffusion's fused_rmsnorm_rope_pallas
//   does the same for Wan; norm_mode="fused", rope_accum="f32"):
//     n   = bf16(x * (rsqrt(mean(x^2) + eps) * scale))
//     out = bf16(n * cos + swap_pairs(n) * sin_signed)
//   cos / sin_signed are [S, 128] tables with each angle on two lanes and
//   sin_signed = (-sin, +sin, -sin, ...).
//
// residual_adaln: the gated residual add after attention / MLP followed by
//   the next adaLN modulation:
//     h = bf16(x + gate * y)                  (the new residual stream)
//     m = bf16(LayerNorm(h) * (1 + scale) + shift)
//   gate / shift / scale are the per-sample [1, C] adaLN vectors (f32).
//
// Shapes: -DFO_S (tokens), -DFO_H (heads, D = 128), -DFO_BS (row block),
// -DFO_NS = FO_S / FO_BS.
#include <tuda/tuda.h>

#ifndef FO_S
#define FO_S 4096
#endif
#ifndef FO_H
#define FO_H 24
#endif
#ifndef FO_BS
#define FO_BS 256
#endif
#ifndef FO_NS
#define FO_NS 16
#endif
#define D 128
#define C (FO_H * D)

static_assert(FO_NS * FO_BS == FO_S, "FO_NS = FO_S / FO_BS");

using namespace tuda;

using Rows = Window<VmemRef<bf16, FO_BS, C>, i, 0>;
using Vec = Window<VmemRef<float, 1, C>, 0, 0>;
using Table = Window<VmemRef<bf16, FO_BS, D>, i, 0>;
using Heads = Window<VmemRef<bf16, FO_H, FO_BS, D>, 0, i, 0>;

TUDA_GLOBAL(grid<FO_NS>, semantics<parallel>)
void qk_rmsnorm_rope(Rows x, Vec scale, Table cos_t, Table sin_t, Heads o) {
  const float eps = 1e-6f;
  auto xf = astype<float>(x.load());
  auto var = row_sum_col<FO_BS, C>(xf * xf) * (1.0f / C);
  auto inv = broadcast_cols<D>(tuda::rsqrt(var + eps));
  auto c = astype<float>(cos_t.load());
  auto s = astype<float>(sin_t.load());
  auto even = (iota<FO_BS, D, 1>() & 1) == 0;
  for (int h = 0; h < FO_H; ++h) {
    auto xh = astype<float>(x.load<FO_BS, D>(0, h * D));
    auto sc = broadcast_rows<FO_BS>(scale.load<1, D>(0, h * D));
    // Round the normalised value to bf16 first, as the unfused graph does.
    auto n = astype<float>(astype<bf16>(xh * (inv * sc)));
    // (n0, n1, n2, n3, ...) -> (n1, n0, n3, n2, ...): two lane rotations.
    auto swapped = even ? tuda::roll<1>(n, D - 1) : tuda::roll<1>(n, 1);
    o.store<FO_BS, D>(astype<bf16>(n * c + swapped * s), h, 0, 0);
  }
}

TUDA_GLOBAL(grid<FO_NS>, semantics<parallel>)
void residual_adaln(Rows x, Rows y, Vec gate, Vec shift, Vec scale, Rows h_out,
                    Rows m_out) {
  const float eps = 1e-6f;
  auto g = broadcast_rows<FO_BS>(gate.load());
  auto h = astype<bf16>(astype<float>(x.load()) + g * astype<float>(y.load()));
  h_out.store(h);
  auto hf = astype<float>(h);
  auto mean = broadcast_cols<C>(row_sum_col<FO_BS, C>(hf) * (1.0f / C));
  auto d = hf - mean;
  auto var = row_sum_col<FO_BS, C>(d * d) * (1.0f / C);
  auto inv = broadcast_cols<C>(tuda::rsqrt(var + eps));
  auto sc = broadcast_rows<FO_BS>(scale.load());
  auto sh = broadcast_rows<FO_BS>(shift.load());
  m_out.store(astype<bf16>(d * inv * (1.0f + sc) + sh));
}
