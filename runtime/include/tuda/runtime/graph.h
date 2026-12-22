// Several TUDA kernels in one StableHLO program, compiled once.
//
//   tuda::runtime::Graph g("mlp");
//   auto x = g.Input(k_matmul.operands[0]);
//   auto w = g.Input(k_matmul.operands[1]);
//   auto b = g.Input(k_add.operands[1]);
//   auto y = g.Call(k_matmul, {x, w})[0];
//   auto z = g.Call(k_add, {y, b})[0];
//   g.Output(z);
//   auto exe = client.Compile(g.ToStableHlo());   // one PJRT executable
//
// Each Call copies the kernel's `stablehlo.custom_call @tpu_custom_call` (its
// attributes verbatim: backend_config with the Mosaic body, kernel_name,
// layouts, aliases) into the graph's main function. Intermediate values stay
// on the device; XLA allocates HBM for the whole program. Inside a custom
// call XLA does nothing: the HBM<->VMEM pipelining over the grid is Mosaic's.
// Plain C++17; the kernel module can come from a tuda-cc header (KernelDesc)
// or any single-kernel module that tuda-pack wrote.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tuda/runtime/kernel_desc.h"

namespace tuda::runtime {

// A value of the graph: a function argument or a custom-call result.
struct Value {
  std::string ssa;   // %arg0, %v1, %v2#0
  std::string type;  // MLIR tensor type, e.g. tensor<32x128xf32>
  const void* graph = nullptr;
};

// The tpu_custom_call of a single-kernel StableHLO module.
struct CustomCallOp {
  std::string attributes;  // the attribute dictionary, braces included
  std::vector<std::string> operand_types, result_types;
};
// Throws std::invalid_argument unless `module` has exactly one
// `stablehlo.custom_call @tpu_custom_call`.
CustomCallOp ParseCustomCall(std::string_view module);

// MLIR tensor type parsed from a custom-call signature.
struct MlirTensorType {
  std::vector<int64_t> dims;
  std::string elem;  // MLIR element type, e.g. "f32", "bf16", "i8", "i32"
};
MlirTensorType ParseMlirTensorType(std::string_view mlir_type);

// MLIR tensor type for an XLA dtype name and shape: ("f32", {32, 128}) ->
// tensor<32x128xf32>. Throws std::invalid_argument for an unknown dtype.
std::string TensorTypeFor(std::string_view xla_dtype, const std::vector<int64_t>& dims);
std::string TensorTypeFor(const TensorDesc& t);

class Graph {
 public:
  explicit Graph(std::string name = "tuda_graph") : name_(std::move(name)) {}
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  // A new argument of the program (in call order of Executable::Execute).
  Value Input(const TensorDesc& t);
  Value Input(std::string_view xla_dtype, const std::vector<int64_t>& dims);
  // Adds a new argument directly from an MLIR tensor type string such as
  // "tensor<4608x3840xbf16>" or "tensor<i32>" (as returned by ParseCustomCall).
  Value InputMlirType(std::string_view mlir_type);
  const std::vector<Value>& inputs() const { return inputs_; }

  // Appends one call of the kernel; returns its results. Each argument must be
  // a value of this graph with exactly the kernel's operand type.
  std::vector<Value> Call(const KernelDesc& k, const std::vector<Value>& args);
  std::vector<Value> Call(std::string_view kernel_module, const std::vector<Value>& args);

  // s32 scalar arithmetic between the calls, for kernels with a run-time
  // grid extent ("?", a leading s32[] operand) or a length in scalar
  // prefetch. One program then serves every length up to its static array
  // size (docs/dynamic_shapes.md):
  //   auto n  = g.Input("s32", {});      // rows actually used, 1..S
  //   auto nq = g.CeilDiv(n, 2048);      // extent of a grid of 2048-row blocks
  //   auto n1 = g.Reshape(n, {1});       // s32[1], for an SmemRef<int32_t, 1>
  // CeilDiv takes an s32 scalar (tensor<i32>) and d >= 1; the same (n, d)
  // twice gives the same value. Reshape keeps the dtype and element count.
  Value Constant(int32_t v);
  Value BoolConstant(bool v);
  Value FloatConstant(float v);
  Value FloatConstant1D(const std::vector<float>& vals);
  Value Iota(const std::vector<int64_t>& dims, int64_t iota_dim,
             std::string_view xla_dtype = "s32");
  Value CeilDiv(const Value& n, int64_t d);
  Value Reshape(const Value& v, const std::vector<int64_t>& dims);
  Value Transpose(const Value& v, const std::vector<int64_t>& perm);

  // Typed StableHLO tensor ops for keeping per-step conditioning (e.g.
  // timestep embedding / adaLN folding), device-side routed attention
  // proxy/top-k construction, and Euler updates inside the same compiled
  // executable instead of bouncing through a host runtime.
  Value Convert(const Value& v, std::string_view out_xla_dtype);
  Value BroadcastInDim(const Value& v, const std::vector<int64_t>& out_dims,
                       const std::vector<int64_t>& broadcast_dims);
  Value Slice(const Value& v, const std::vector<int64_t>& starts,
              const std::vector<int64_t>& limits);
  Value Concatenate(const std::vector<Value>& vals, int64_t dim);
  Value Pad(const Value& v, const Value& pad_val,
            const std::vector<int64_t>& low,
            const std::vector<int64_t>& high,
            const std::vector<int64_t>& interior = {});
  Value DotGeneral(const Value& lhs, const Value& rhs,
                   const std::vector<int64_t>& lhs_batch,
                   const std::vector<int64_t>& rhs_batch,
                   const std::vector<int64_t>& lhs_contract,
                   const std::vector<int64_t>& rhs_contract,
                   std::string_view out_xla_dtype);
  Value Negate(const Value& v);
  Value Abs(const Value& v);
  Value Cosine(const Value& v);
  Value Sine(const Value& v);
  Value Exp(const Value& v);
  Value Log(const Value& v);
  Value Tanh(const Value& v);
  Value Logistic(const Value& v);
  Value Not(const Value& v);
  Value Add(const Value& a, const Value& b);
  Value Subtract(const Value& a, const Value& b);
  Value Multiply(const Value& a, const Value& b);
  Value Divide(const Value& a, const Value& b);
  Value Maximum(const Value& a, const Value& b);
  Value Minimum(const Value& a, const Value& b);
  Value And(const Value& a, const Value& b);
  Value Or(const Value& a, const Value& b);
  // direction: "EQ", "NE", "LT", "LE", "GT", "GE"
  Value Compare(const Value& a, const Value& b, std::string_view direction);
  Value Select(const Value& pred, const Value& on_true, const Value& on_false);
  Value ReduceSum(const Value& v, const std::vector<int64_t>& dims);
  Value ReduceMax(const Value& v, const std::vector<int64_t>& dims);
  Value ReduceOr(const Value& v, const std::vector<int64_t>& dims);
  // StableHLO sort on a single axis, returning {sorted_keys, sorted_values}.
  // If descending=true, uses GT comparator; otherwise LT.
  std::pair<Value, Value> SortKeyValue(const Value& keys, const Value& values,
                                       int64_t dim, bool descending = false,
                                       bool is_stable = true);
  // Inclusive cumulative sum along `dim` via `stablehlo.reduce_window`.
  Value CumSum(const Value& v, int64_t dim);
  // One-hot scatter-update along the last axis of `dst` (same prefix dims as
  // `indices` and `updates`): sets `dst[..., indices[..., i]] = updates[..., i]`
  // (using stablehlo.scatter).
  Value ScatterLastDim(const Value& dst, const Value& indices, const Value& updates);
  // Floor/Ceil float element-wise.
  Value Ceil(const Value& v);
  // Element-wise bitcast / integer remainder / shift not needed, but keep
  // ScatterLastDim plus standard compare/select/sort/reduce.

  // Marks a value as a program result (in order). At least one is needed.
  void Output(const Value& v);
  // Same, written into the HBM buffer of graph input `reuse` (same type; one
  // output per input): the input is donated, so after Execute its Buffer is
  // deleted (IsDeleted()) and the result has its memory. main's argument
  // gets {tf.aliasing_output = N : i32}, as for a jax donated argument.
  void Output(const Value& v, const Value& reuse);

  size_t num_inputs() const { return inputs_.size(); }
  size_t num_outputs() const { return outputs_.size(); }
  size_t num_calls() const { return num_calls_; }
  size_t num_scalar_ops() const { return num_ops_; }

  // The module text for PJRT_Client_Compile.
  std::string ToStableHlo() const;

 private:
  void CheckOwned(const Value& v, const char* what) const;
  Value Op(const std::string& rhs, const std::string& type);
  Value EmitReduce(const Value& v, const Value& init, const std::vector<int64_t>& dims,
                   std::string_view op_name, const char* what);

  std::string name_;
  std::vector<Value> inputs_, outputs_;
  std::vector<int> aliasing_output_;  // per input: output index, or -1
  std::vector<std::string> body_;  // one op per line
  size_t num_calls_ = 0;
  size_t num_ops_ = 0;  // scalar ops (%s0, %s1, ...)
  std::vector<std::pair<std::string, Value>> memo_;  // op text -> value
};

}  // namespace tuda::runtime
