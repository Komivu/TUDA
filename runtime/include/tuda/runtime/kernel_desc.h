// Host-side description of a compiled TUDA kernel, as written by
// `tuda-cc --header` (one `inline constexpr tuda::runtime::KernelDesc` per
// kernel). Plain C++17, no dependencies: the generated header can be included
// anywhere; tuda/runtime/pjrt.h adds the PJRT helpers (BufferType, Dims).
//
//   #include "vector_add.tuda.h"
//   const auto& k = tuda_kernels::vector_add;
//   auto exe = client.Compile(k.stablehlo);
//   auto x = client.FromHost(xs.data(), tuda::pjrt::BufferType(k.operands[0]),
//                            tuda::pjrt::Dims(k.operands[0]));
#pragma once

#include <cstdint>
#include <cstring>

namespace tuda::runtime {

// A full-array operand or result of the custom call (not a VMEM block).
struct TensorDesc {
  const char* dtype;  // XLA name: f32, bf16, s32, ...
  int rank;
  int64_t dims[8];

  constexpr int64_t num_elements() const {
    int64_t n = 1;
    for (int i = 0; i < rank; ++i) n *= dims[i];
    return n;
  }
  // Size of one element in bytes (0 for an unknown dtype).
  int element_bytes() const {
    struct E { const char* n; int b; };
    static constexpr E kTable[] = {{"pred", 1}, {"s8", 1},  {"u8", 1},  {"s16", 2},
                                   {"u16", 2},  {"f16", 2}, {"bf16", 2}, {"s32", 4},
                                   {"u32", 4},  {"f32", 4}, {"s64", 8}, {"u64", 8},
                                   {"f64", 8}, {"f8e4m3fn", 1}, {"f8e5m2", 1}};
    for (const E& e : kTable)
      if (std::strcmp(e.n, dtype) == 0) return e.b;
    return 0;
  }
};

// Grid extent known only at run time (tuda::kernel grid "?"; MLIR's
// ShapedType::kDynamic, which Mosaic iteration_bounds use).
inline constexpr int64_t kDynamicExtent = INT64_MIN;

struct KernelDesc {
  const char* name;              // kernel_name of the tpu_custom_call
  const char* stablehlo;         // module for PJRT_Client_Compile
  const TensorDesc* operands;    // in call order
  int num_operands;
  const TensorDesc* results;
  int num_results;
  const int64_t* grid;           // iteration bounds (Pallas grid); a run-time
                                 // extent is kDynamicExtent (its value is a
                                 // leading s32[] operand)
  int grid_rank;
  const char* const* dimension_semantics;  // "parallel" / "arbitrary", per grid dim
  int num_scalar_prefetch;
  int num_scratch;
  // TUDA_KERNEL alias=I:O pairs, flattened {I0, O0, I1, O1, ...}: operand I
  // and result O share one buffer (output_operand_aliases).
  const int* aliases = nullptr;
  int num_aliases = 0;  // pairs
};

}  // namespace tuda::runtime
