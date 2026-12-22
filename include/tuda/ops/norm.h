// TUDA standard operator library: row-wise normalization helpers.
#ifndef TUDA_OPS_NORM_H
#define TUDA_OPS_NORM_H

#include "tuda/intrin.h"
#include "tuda/types.h"

namespace tuda {
namespace ops {

// RMSNorm(x) = x * rsqrt(mean(x^2) + eps) along the last dimension D.
template <int M, int D>
inline Tile<float, M, D> rms_norm(Tile<float, M, D> x, float eps = 1e-6f) {
  auto var = ::tuda::row_sum_col<M, D>(x * x) * (1.0f / static_cast<float>(D));
  auto inv = ::tuda::broadcast_cols<D>(::tuda::rsqrt(var + eps));
  return x * inv;
}

// Weighted RMSNorm(x, weight_bcast) = rms_norm(x, eps) * weight_bcast.
template <int M, int D>
inline Tile<float, M, D> rms_norm(Tile<float, M, D> x,
                                  Tile<float, M, D> weight_bcast,
                                  float eps = 1e-6f) {
  return rms_norm<M, D>(x, eps) * weight_bcast;
}

// LayerNorm(x) = (x - mean(x)) * rsqrt(var(x) + eps) along the last dim D.
template <int M, int D>
inline Tile<float, M, D> layer_norm(Tile<float, M, D> x, float eps = 1e-6f) {
  const float inv_d = 1.0f / static_cast<float>(D);
  auto mean = ::tuda::broadcast_cols<D>(::tuda::row_sum_col<M, D>(x) * inv_d);
  auto centered = x - mean;
  auto var = ::tuda::row_sum_col<M, D>(centered * centered) * inv_d;
  auto inv = ::tuda::broadcast_cols<D>(::tuda::rsqrt(var + eps));
  return centered * inv;
}

}  // namespace ops
}  // namespace tuda

#endif  // TUDA_OPS_NORM_H
