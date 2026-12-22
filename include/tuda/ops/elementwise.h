// TUDA standard operator library: fused elementwise activations and modulations.
#ifndef TUDA_OPS_ELEMENTWISE_H
#define TUDA_OPS_ELEMENTWISE_H

#include "tuda/intrin.h"
#include "tuda/types.h"

namespace tuda {
namespace ops {

// SiLU(x) = x * sigmoid(x).
template <class V>
inline V silu(V x) {
  return x * ::tuda::sigmoid(x);
}

// Approximate GELU (tanh formulation):
//   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
template <class V>
inline V gelu_tanh(V x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kCoeff = 0.044715f;
  V inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
  return 0.5f * x * (1.0f + ::tuda::tanh(inner));
}

// SwiGLU(gate, up) = SiLU(gate) * up.
template <class V>
inline V swiglu(V gate, V up) {
  return silu(gate) * up;
}

// AdaLN affine modulation: x * (1 + scale) + shift.
template <class V>
inline V adaln_modulate(V x, V scale, V shift) {
  return x * (1.0f + scale) + shift;
}

}  // namespace ops
}  // namespace tuda

#endif  // TUDA_OPS_ELEMENTWISE_H
