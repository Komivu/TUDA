// TUDA standard operator library: Rotary Position Embedding (RoPE) helpers.
#ifndef TUDA_OPS_ROPE_H
#define TUDA_OPS_ROPE_H

#include "tuda/intrin.h"
#include "tuda/types.h"

namespace tuda {
namespace ops {

// Half-split RoPE on per-head [evens | odds] channel layout:
//   cos_full = [cos | cos], sin_full = [-sin | sin]  (both float[M, D]).
// Swaps the two halves via a single lane rotation (tpu.dynamic_rotate).
template <int M, int D>
inline Tile<bf16, M, D> rope_half_apply(Tile<bf16, M, D> x,
                                        Tile<float, M, D> cos_full,
                                        Tile<float, M, D> sin_full) {
  static_assert(D % hw::kLanes == 0, "head dim D must be a multiple of 128");
  auto xf = ::tuda::astype<float, M, D>(x);
  auto swapped = ::tuda::roll<1>(xf, D / 2);
  return ::tuda::astype<bf16, M, D>(xf * cos_full + swapped * sin_full);
}

// Interleaved adjacent-pair RoPE over C = H * D columns:
//   cos_pair holds each angle twice; sin_signed holds (-sin, +sin, ...).
template <int M, int C>
inline Tile<bf16, M, C> rope_interleaved_apply(Tile<float, M, C> x,
                                               Tile<float, M, C> cos_pair,
                                               Tile<float, M, C> sin_signed) {
  static_assert(C % hw::kLanes == 0, "width C must be a multiple of 128");
  auto even = (::tuda::iota<M, C, 1>() & 1) == 0;
  auto swapped = even ? ::tuda::roll<1>(x, C - 1) : ::tuda::roll<1>(x, 1);
  return ::tuda::astype<bf16, M, C>(x * cos_pair + swapped * sin_signed);
}

}  // namespace ops
}  // namespace tuda

#endif  // TUDA_OPS_ROPE_H