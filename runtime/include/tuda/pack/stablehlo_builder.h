// Builds the StableHLO MLIR text module that wraps one Mosaic kernel in a
// `stablehlo.custom_call @tpu_custom_call`, with the same attributes as jax
// `_tpu_custom_call_lowering` + `mlir.custom_call` (api_version = 1,
// minor-to-major operand/result layouts, kernel_name, has_side_effect,
// output_operand_aliases).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tuda/pack/backend_config.h"

namespace tuda::pack {

enum class DType { kPred, kS8, kS16, kS32, kS64, kU8, kU16, kU32, kU64, kF16, kBF16, kF32, kF64,
                   kF8E4M3FN, kF8E5M2, kS4, kF4E2M1FN };

// MLIR element type spelling: f32, bf16, i32, ui8, i1, ...
std::string_view DTypeToMlir(DType t);
// XLA short name: f32, bf16, s32, u8, pred, ...
std::string_view DTypeToXla(DType t);
std::optional<DType> DTypeFromXla(std::string_view name);
size_t DTypeByteSize(DType t);

struct TensorType {
  DType dtype = DType::kF32;
  std::vector<int64_t> shape;

  std::string ToMlir() const;  // tensor<32x128xf32>, tensor<f32>
  // Parses XLA-style "f32[32,128]" (also "f32[]"). Returns nullopt on error.
  static std::optional<TensorType> Parse(std::string_view spec);
};

// MLIR string-literal escaping: '"' and '\\' are backslash-escaped, bytes
// outside printable ASCII become `\XX` (two hex digits), like MLIR's printer.
std::string EscapeMlirString(std::string_view s);

class StableHloCustomCallBuilder {
 public:
  explicit StableHloCustomCallBuilder(std::string kernel_name)
      : kernel_name_(std::move(kernel_name)) {}

  StableHloCustomCallBuilder& AddOperand(TensorType t) { operands_.push_back(std::move(t)); return *this; }
  StableHloCustomCallBuilder& AddResult(TensorType t) { results_.push_back(std::move(t)); return *this; }
  StableHloCustomCallBuilder& SetBackendConfig(BackendConfig c) { config_ = std::move(c); return *this; }
  StableHloCustomCallBuilder& SetHasSideEffect(bool v) { has_side_effect_ = v; return *this; }
  // (operand index, result index) pairs, like jax `input_output_aliases`.
  StableHloCustomCallBuilder& AddInputOutputAlias(int64_t operand, int64_t result) {
    aliases_.emplace_back(operand, result);
    return *this;
  }
  // Optional `mhlo.frontend_attributes = {kernel_metadata = "<json>"}` (Pallas
  // always emits it; "{}" when empty).
  StableHloCustomCallBuilder& SetKernelMetadata(std::string json) { kernel_metadata_ = std::move(json); return *this; }
  StableHloCustomCallBuilder& SetModuleName(std::string name) { module_name_ = std::move(name); return *this; }

  // Returns the module text; throws std::invalid_argument on bad input
  // (no results, alias index out of range, ...).
  std::string Build() const;

 private:
  std::string kernel_name_;
  std::optional<std::string> module_name_;  // default: tuda_<kernel_name>
  std::vector<TensorType> operands_, results_;
  BackendConfig config_;
  bool has_side_effect_ = false;
  std::vector<std::pair<int64_t, int64_t>> aliases_;
  std::optional<std::string> kernel_metadata_;
};

}  // namespace tuda::pack
