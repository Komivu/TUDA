#include "tuda/pack/stablehlo_builder.h"

#include <cctype>
#include <charconv>
#include <stdexcept>

namespace tuda::pack {
namespace {

struct DTypeInfo { DType t; const char* mlir; const char* xla; size_t bytes; };
constexpr DTypeInfo kDTypes[] = {
    {DType::kPred, "i1", "pred", 1}, {DType::kS8, "i8", "s8", 1},     {DType::kS16, "i16", "s16", 2},
    {DType::kS32, "i32", "s32", 4},  {DType::kS64, "i64", "s64", 8},  {DType::kU8, "ui8", "u8", 1},
    {DType::kU16, "ui16", "u16", 2}, {DType::kU32, "ui32", "u32", 4}, {DType::kU64, "ui64", "u64", 8},
    {DType::kF16, "f16", "f16", 2},  {DType::kBF16, "bf16", "bf16", 2}, {DType::kF32, "f32", "f32", 4},
    {DType::kF64, "f64", "f64", 8},
    // fp8 and int4 (jnp.float8_e4m3fn, float8_e5m2, int4); int4 counts one
    // byte per element here (bytes is only an upper bound for sizing).
    {DType::kF8E4M3FN, "f8E4M3FN", "f8e4m3fn", 1}, {DType::kF8E5M2, "f8E5M2", "f8e5m2", 1},
    {DType::kS4, "i4", "s4", 1}, {DType::kF4E2M1FN, "f4E2M1FN", "f4e2m1fn", 1},
};

const DTypeInfo& Info(DType t) {
  for (const auto& d : kDTypes)
    if (d.t == t) return d;
  throw std::invalid_argument("unknown dtype");
}

// jax `_avals_to_layouts`: minor-to-major [ndim-1, ..., 0], printed like MLIR
// does: `dense<[1, 0]> : tensor<2xindex>`, `dense<0> : tensor<1xindex>` (splat),
// `dense<> : tensor<0xindex>` (scalar).
std::string Layout(const TensorType& t) {
  size_t n = t.shape.size();
  std::string s = "dense<";
  if (n == 0) {
    s += "> : tensor<0xindex>";
    return s;
  }
  if (n > 1) s += '[';
  for (size_t i = 0; i < n; ++i) s += (i ? ", " : "") + std::to_string(n - 1 - i);
  if (n > 1) s += ']';
  return s + "> : tensor<" + std::to_string(n) + "xindex>";
}

std::string Join(const std::vector<std::string>& v) {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + v[i];
  return s;
}

}  // namespace

std::string_view DTypeToMlir(DType t) { return Info(t).mlir; }
std::string_view DTypeToXla(DType t) { return Info(t).xla; }
size_t DTypeByteSize(DType t) { return Info(t).bytes; }

std::optional<DType> DTypeFromXla(std::string_view name) {
  for (const auto& d : kDTypes)
    if (name == d.xla) return d.t;
  return std::nullopt;
}

std::string TensorType::ToMlir() const {
  std::string s = "tensor<";
  for (int64_t d : shape) s += std::to_string(d) + "x";
  return s + std::string(DTypeToMlir(dtype)) + ">";
}

std::optional<TensorType> TensorType::Parse(std::string_view spec) {
  size_t lb = spec.find('[');
  if (lb == std::string_view::npos || spec.empty() || spec.back() != ']') return std::nullopt;
  auto dt = DTypeFromXla(spec.substr(0, lb));
  if (!dt) return std::nullopt;
  TensorType t;
  t.dtype = *dt;
  std::string_view dims = spec.substr(lb + 1, spec.size() - lb - 2);
  while (!dims.empty()) {
    size_t comma = dims.find(',');
    auto tok = dims.substr(0, comma);
    if (tok.empty() || tok.front() == '-') return std::nullopt;
    int64_t dim;
    auto end = tok.data() + tok.size();
    auto parsed = std::from_chars(tok.data(), end, dim);
    if (parsed.ec != std::errc() || parsed.ptr != end) return std::nullopt;
    t.shape.push_back(dim);
    if (comma == std::string_view::npos) break;
    dims.remove_prefix(comma + 1);
    if (dims.empty()) return std::nullopt;  // trailing comma
  }
  return t;
}

std::string EscapeMlirString(std::string_view s) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += char(c);
    } else if (std::isprint(c)) {
      out += char(c);
    } else {
      out += '\\';
      out += kHex[c >> 4];
      out += kHex[c & 15];
    }
  }
  return out;
}

std::string StableHloCustomCallBuilder::Build() const {
  if (kernel_name_.empty()) throw std::invalid_argument("kernel_name is empty");
  if (results_.empty()) throw std::invalid_argument("custom call needs at least one result");
  std::vector<bool> used_inputs(operands_.size()), used_outputs(results_.size());
  for (auto [in, out] : aliases_) {
    if (in < 0 || size_t(in) >= operands_.size() || out < 0 || size_t(out) >= results_.size())
      throw std::invalid_argument("input_output_alias index out of range");
    if (used_inputs[in] || used_outputs[out])
      throw std::invalid_argument("input_output_alias must be one-to-one");
    if (operands_[in].dtype != results_[out].dtype || operands_[in].shape != results_[out].shape)
      throw std::invalid_argument("input_output_alias " + std::to_string(in) + ":" +
                                  std::to_string(out) + " requires identical types, got " +
                                  operands_[in].ToMlir() + " and " + results_[out].ToMlir());
    used_inputs[in] = used_outputs[out] = true;
  }

  std::vector<std::string> args, arg_names, in_types, out_types, in_layouts, out_layouts;
  for (size_t i = 0; i < operands_.size(); ++i) {
    arg_names.push_back("%arg" + std::to_string(i));
    in_types.push_back(operands_[i].ToMlir());
    args.push_back(arg_names.back() + ": " + in_types.back());
    in_layouts.push_back(Layout(operands_[i]));
  }
  for (const auto& r : results_) {
    out_types.push_back(r.ToMlir());
    out_layouts.push_back(Layout(r));
  }
  std::string ret_types = results_.size() == 1 ? out_types[0] : "(" + Join(out_types) + ")";

  // Attributes, in the order jax's mlir.custom_call adds them (call_target_name
  // and called_computations are implied by the pretty syntax / empty).
  std::vector<std::string> attrs;
  attrs.push_back("api_version = 1 : i32");
  attrs.push_back("backend_config = \"" + EscapeMlirString(config_.ToJson()) + "\"");
  if (has_side_effect_) attrs.push_back("has_side_effect = true");
  attrs.push_back("kernel_name = \"" + EscapeMlirString(kernel_name_) + "\"");
  if (kernel_metadata_)
    attrs.push_back("mhlo.frontend_attributes = {kernel_metadata = \"" +
                    EscapeMlirString(*kernel_metadata_) + "\"}");
  attrs.push_back("operand_layouts = [" + Join(in_layouts) + "]");
  if (!aliases_.empty()) {
    std::vector<std::string> a;
    for (auto [in, out] : aliases_) {
      // With a single result the alias refers to it implicitly (jax).
      std::string out_idx = results_.size() > 1 ? std::to_string(out) : "";
      a.push_back("#stablehlo.output_operand_alias<output_tuple_indices = [" + out_idx +
                  "], operand_index = " + std::to_string(in) + ", operand_tuple_indices = []>");
    }
    attrs.push_back("output_operand_aliases = [" + Join(a) + "]");
  }
  attrs.push_back("result_layouts = [" + Join(out_layouts) + "]");

  std::string mod = module_name_ ? *module_name_ : "tuda_" + kernel_name_;
  bool bare_id = !mod.empty() && (std::isalpha((unsigned char)mod[0]) || mod[0] == '_');
  for (char c : mod) bare_id = bare_id && (std::isalnum((unsigned char)c) || c == '_' || c == '$' || c == '.');
  if (!bare_id) mod = "\"" + EscapeMlirString(mod) + "\"";
  std::string s;
  s += "module @" + mod + " attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n";
  s += "  func.func public @main(" + Join(args) + ") -> " + ret_types + " {\n";
  s += "    %0" + std::string(results_.size() > 1 ? ":" + std::to_string(results_.size()) : "") +
       " = stablehlo.custom_call @tpu_custom_call(" + Join(arg_names) + ") {";
  for (size_t i = 0; i < attrs.size(); ++i) s += (i ? ", " : "") + attrs[i];
  s += "} : (" + Join(in_types) + ") -> " + ret_types + "\n";
  std::vector<std::string> rets;
  if (results_.size() == 1) rets.push_back("%0");
  else for (size_t i = 0; i < results_.size(); ++i) rets.push_back("%0#" + std::to_string(i));
  s += "    return " + Join(rets) + " : " + Join(out_types) + "\n";
  s += "  }\n}\n";
  return s;
}

}  // namespace tuda::pack
