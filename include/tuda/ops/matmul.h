// TUDA standard operator library: MXU matrix multiply and dequant helpers.
#ifndef TUDA_OPS_MATMUL_H
#define TUDA_OPS_MATMUL_H

#include "tuda/intrin.h"
#include "tuda/types.h"

namespace tuda {
namespace ops {

// Matrix multiply returning an FP32 accumulator tile (M x N).
template <int M, int K, int N, class A, class B>
inline Tile<float, M, N> matmul_f32(A lhs, B rhs) {
  return ::tuda::matmul<M, K, N>(lhs, rhs);
}

// Accumulating matrix multiply: acc + lhs @ rhs in FP32.
template <int M, int K, int N, class A, class B>
inline Tile<float, M, N> matmul_acc_f32(A lhs, B rhs, Tile<float, M, N> acc) {
  return ::tuda::matmul<M, K, N>(lhs, rhs, acc);
}

// Dequantize an INT8 tile using a broadcast FP32 row/column scale tile.
template <class Vq, class Vs>
inline Vs dequant_rowwise(Vq q, Vs scale_bcast) {
  return ::tuda::astype<float>(q) * scale_bcast;
}

}  // namespace ops
}  // namespace tuda

#endif  // TUDA_OPS_MATMUL_H
