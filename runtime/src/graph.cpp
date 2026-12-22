#include "tuda/runtime/graph.h"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "tuda/pack/stablehlo_builder.h"

namespace tuda::runtime {
namespace {

constexpr std::string_view kCallPrefix = "stablehlo.custom_call @tpu_custom_call(";

[[noreturn]] void Fail(const std::string& msg) { throw std::invalid_argument("tuda graph: " + msg); }

std::string FormatFloat(float v) {
  if (std::isinf(v)) return v > 0 ? "0x7F800000" : "0xFF800000";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9e", double(v));
  return buf;
}

std::string FormatInts(const std::vector<int64_t>& xs) {
  std::string s;
  for (size_t i = 0; i < xs.size(); ++i) s += (i ? ", " : "") + std::to_string(xs[i]);
  return s;
}

struct ParsedTensorType {
  std::vector<int64_t> dims;
  std::string elem;  // MLIR element type, e.g. "f32", "bf16", "i32"
};

ParsedTensorType ParseTensorType(const std::string& type) {
  std::string_view t(type);
  if (t.substr(0, 7) != "tensor<" || t.back() != '>') Fail("cannot read tensor type " + type);
  std::string_view inner = t.substr(7, t.size() - 8);
  ParsedTensorType out;
  size_t x;
  while ((x = inner.find('x')) != std::string_view::npos && std::isdigit((unsigned char)inner[0])) {
    out.dims.push_back(std::stoll(std::string(inner.substr(0, x))));
    inner.remove_prefix(x + 1);
  }
  out.elem = std::string(inner);
  return out;
}

std::string FormatTensorType(const std::vector<int64_t>& dims, std::string_view elem) {
  std::string to = "tensor<";
  for (int64_t d : dims) {
    if (d < 0) Fail("dimension " + std::to_string(d) + " is not static");
    to += std::to_string(d) + "x";
  }
  to += std::string(elem) + ">";
  return to;
}

std::string MlirElemFor(std::string_view xla_dtype) {
  auto dt = tuda::pack::DTypeFromXla(xla_dtype);
  if (!dt) Fail("unknown dtype '" + std::string(xla_dtype) + "'");
  std::string full = tuda::pack::TensorType{*dt, {}}.ToMlir();
  return ParseTensorType(full).elem;
}

std::string Join(const std::vector<std::string>& v, std::string_view sep = ", ") {
  std::string s;
  for (size_t i = 0; i < v.size(); ++i) s += (i ? std::string(sep) : "") + v[i];
  return s;
}

// Splits "tensor<4x8xf32>, tensor<i32>" at top-level commas.
std::vector<std::string> SplitTypes(std::string_view s) {
  std::vector<std::string> out;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    char c = i < s.size() ? s[i] : ',';
    if (c == '<') ++depth;
    else if (c == '>') --depth;
    else if (c == ',' && depth == 0) {
      std::string_view t = s.substr(start, i - start);
      while (!t.empty() && t.front() == ' ') t.remove_prefix(1);
      while (!t.empty() && t.back() == ' ') t.remove_suffix(1);
      if (!t.empty()) out.emplace_back(t);
      start = i + 1;
    }
  }
  return out;
}

bool IsKnownMlirElem(std::string_view elem) {
  static constexpr std::string_view kKnown[] = {
      "f32", "bf16", "f16", "i8", "ui8", "i16", "ui16",
      "i32", "ui32", "i1", "f8E4M3FN", "f8E5M2", "i4", "f4E2M1FN",
  };
  for (auto k : kKnown)
    if (elem == k) return true;
  return false;
}

}  // namespace

MlirTensorType ParseMlirTensorType(std::string_view mlir_type) {
  if (mlir_type.substr(0, 7) != "tensor<" || mlir_type.empty() || mlir_type.back() != '>')
    Fail("cannot read tensor type " + std::string(mlir_type));
  std::string_view inner = mlir_type.substr(7, mlir_type.size() - 8);
  MlirTensorType out;
  size_t x;
  while ((x = inner.find('x')) != std::string_view::npos && !inner.empty() &&
         (std::isdigit((unsigned char)inner[0]) || inner[0] == '?')) {
    std::string_view num = inner.substr(0, x);
    if (num == "?") Fail("dimension is not static in " + std::string(mlir_type));
    for (char c : num)
      if (!std::isdigit((unsigned char)c)) Fail("cannot read dimension in " + std::string(mlir_type));
    int64_t d = std::stoll(std::string(num));
    if (d < 0) Fail("dimension " + std::to_string(d) + " is not static");
    out.dims.push_back(d);
    inner.remove_prefix(x + 1);
  }
  out.elem = std::string(inner);
  if (!IsKnownMlirElem(out.elem))
    Fail("unknown MLIR element type '" + out.elem + "' in " + std::string(mlir_type));
  return out;
}

CustomCallOp ParseCustomCall(std::string_view m) {
  size_t at = m.find(kCallPrefix);
  if (at == std::string_view::npos) Fail("module has no stablehlo.custom_call @tpu_custom_call");
  if (m.find(kCallPrefix, at + 1) != std::string_view::npos)
    Fail("module has more than one tpu_custom_call");
  size_t i = m.find(')', at + kCallPrefix.size());
  if (i == std::string_view::npos) Fail("unterminated custom_call operand list");
  ++i;
  while (i < m.size() && m[i] == ' ') ++i;
  if (i >= m.size() || m[i] != '{') Fail("custom_call has no attribute dictionary");
  // The dictionary ends at the matching '}' outside string literals (the
  // backend_config JSON has braces inside its string).
  size_t begin = i;
  int depth = 0;
  bool in_str = false;
  for (; i < m.size(); ++i) {
    char c = m[i];
    if (in_str) {
      if (c == '\\') ++i;
      else if (c == '"') in_str = false;
    } else if (c == '"') {
      in_str = true;
    } else if (c == '{') {
      ++depth;
    } else if (c == '}' && --depth == 0) {
      break;
    }
  }
  if (i >= m.size()) Fail("unterminated custom_call attribute dictionary");
  CustomCallOp op;
  op.attributes = std::string(m.substr(begin, i + 1 - begin));
  std::string_view rest = m.substr(i + 1);
  size_t eol = rest.find('\n');
  rest = rest.substr(0, eol);
  constexpr std::string_view kSig = " : (";
  if (rest.substr(0, kSig.size()) != kSig) Fail("custom_call has no function type");
  rest.remove_prefix(kSig.size());
  size_t close = rest.find(") -> ");
  if (close == std::string_view::npos) Fail("custom_call function type has no results");
  op.operand_types = SplitTypes(rest.substr(0, close));
  std::string_view res = rest.substr(close + 5);
  while (!res.empty() && (res.back() == ' ' || res.back() == '\r')) res.remove_suffix(1);
  if (!res.empty() && res.front() == '(') {
    if (res.back() != ')') Fail("bad custom_call result types");
    res = res.substr(1, res.size() - 2);
  }
  op.result_types = SplitTypes(res);
  if (op.result_types.empty()) Fail("custom_call has no results");
  return op;
}

std::string TensorTypeFor(std::string_view xla_dtype, const std::vector<int64_t>& dims) {
  auto dt = tuda::pack::DTypeFromXla(xla_dtype);
  if (!dt) Fail("unknown dtype '" + std::string(xla_dtype) + "'");
  for (int64_t d : dims)
    if (d < 0) Fail("dimension " + std::to_string(d) + " is not static");
  return tuda::pack::TensorType{*dt, dims}.ToMlir();
}

std::string TensorTypeFor(const TensorDesc& t) {
  return TensorTypeFor(t.dtype, std::vector<int64_t>(t.dims, t.dims + t.rank));
}

Value Graph::Input(const TensorDesc& t) { return Input(t.dtype, std::vector<int64_t>(t.dims, t.dims + t.rank)); }

Value Graph::Input(std::string_view xla_dtype, const std::vector<int64_t>& dims) {
  if (num_calls_) Fail("inputs must be added before the first Call");
  Value v{"%arg" + std::to_string(inputs_.size()), TensorTypeFor(xla_dtype, dims), this};
  inputs_.push_back(v);
  aliasing_output_.push_back(-1);
  return v;
}

Value Graph::InputMlirType(std::string_view mlir_type) {
  if (num_calls_) Fail("inputs must be added before the first Call");
  MlirTensorType pt = ParseMlirTensorType(mlir_type);
  Value v{"%arg" + std::to_string(inputs_.size()), FormatTensorType(pt.dims, pt.elem), this};
  inputs_.push_back(v);
  aliasing_output_.push_back(-1);
  return v;
}

void Graph::CheckOwned(const Value& v, const char* what) const {
  if (v.graph != this || v.ssa.empty()) Fail(std::string(what) + ": value " + v.ssa + " is not from this graph");
}

std::vector<Value> Graph::Call(const KernelDesc& k, const std::vector<Value>& args) {
  if (!k.stablehlo) Fail(std::string("kernel ") + (k.name ? k.name : "?") + " has no module");
  return Call(std::string_view(k.stablehlo), args);
}

std::vector<Value> Graph::Call(std::string_view kernel_module, const std::vector<Value>& args) {
  CustomCallOp op = ParseCustomCall(kernel_module);
  if (args.size() != op.operand_types.size())
    Fail("kernel takes " + std::to_string(op.operand_types.size()) + " operands, got " +
         std::to_string(args.size()));
  std::vector<std::string> names;
  for (size_t i = 0; i < args.size(); ++i) {
    CheckOwned(args[i], "Call");
    if (args[i].type != op.operand_types[i])
      Fail("operand " + std::to_string(i) + " is " + args[i].type + ", the kernel wants " +
           op.operand_types[i]);
    names.push_back(args[i].ssa);
  }
  std::string id = "%v" + std::to_string(num_calls_++);
  size_t n = op.result_types.size();
  std::string ret = n == 1 ? op.result_types[0] : "(" + Join(op.result_types) + ")";
  body_.push_back(id + (n > 1 ? ":" + std::to_string(n) : "") + " = stablehlo.custom_call @tpu_custom_call(" +
                  Join(names) + ") " + op.attributes + " : (" + Join(op.operand_types) + ") -> " + ret);
  std::vector<Value> out;
  for (size_t r = 0; r < n; ++r)
    out.push_back(Value{n == 1 ? id : id + "#" + std::to_string(r), op.result_types[r], this});
  return out;
}

Value Graph::Op(const std::string& rhs, const std::string& type) {
  for (const auto& [text, v] : memo_)
    if (text == rhs) return v;
  Value v{"%s" + std::to_string(num_ops_++), type, this};
  body_.push_back(v.ssa + " = " + rhs);
  memo_.emplace_back(rhs, v);
  return v;
}

Value Graph::Constant(int32_t v) {
  return Op("stablehlo.constant dense<" + std::to_string(v) + "> : tensor<i32>", "tensor<i32>");
}

Value Graph::BoolConstant(bool v) {
  return Op(std::string("stablehlo.constant dense<") + (v ? "true" : "false") + "> : tensor<i1>",
            "tensor<i1>");
}

Value Graph::FloatConstant(float v) {
  return Op("stablehlo.constant dense<" + FormatFloat(v) + "> : tensor<f32>", "tensor<f32>");
}

Value Graph::Iota(const std::vector<int64_t>& dims, int64_t iota_dim,
                  std::string_view xla_dtype) {
  if (dims.empty() || iota_dim < 0 || size_t(iota_dim) >= dims.size())
    Fail("Iota: iota_dim out of range");
  std::string ty = FormatTensorType(dims, MlirElemFor(xla_dtype));
  return Op("stablehlo.iota dim = " + std::to_string(iota_dim) + " : " + ty, ty);
}

Value Graph::FloatConstant1D(const std::vector<float>& vals) {
  if (vals.empty()) Fail("FloatConstant1D: empty vector");
  std::string s = "stablehlo.constant dense<[";
  for (size_t i = 0; i < vals.size(); ++i) s += (i ? ", " : "") + FormatFloat(vals[i]);
  std::string ty = FormatTensorType({int64_t(vals.size())}, "f32");
  s += "]> : " + ty;
  return Op(s, ty);
}

Value Graph::Convert(const Value& v, std::string_view out_xla_dtype) {
  CheckOwned(v, "Convert");
  ParsedTensorType src = ParseTensorType(v.type);
  std::string elem = MlirElemFor(out_xla_dtype);
  if (src.elem == elem) return v;
  std::string to = FormatTensorType(src.dims, elem);
  return Op("stablehlo.convert " + v.ssa + " : (" + v.type + ") -> " + to, to);
}

Value Graph::BroadcastInDim(const Value& v, const std::vector<int64_t>& out_dims,
                            const std::vector<int64_t>& broadcast_dims) {
  CheckOwned(v, "BroadcastInDim");
  ParsedTensorType src = ParseTensorType(v.type);
  if (broadcast_dims.size() != src.dims.size())
    Fail("BroadcastInDim: dims length mismatch for " + v.type);
  for (size_t i = 0; i < broadcast_dims.size(); ++i) {
    int64_t bd = broadcast_dims[i];
    if (bd < 0 || size_t(bd) >= out_dims.size())
      Fail("BroadcastInDim: broadcast dim out of range");
    if (src.dims[i] != 1 && src.dims[i] != out_dims[size_t(bd)])
      Fail("BroadcastInDim: incompatible dim size");
  }
  std::string to = FormatTensorType(out_dims, src.elem);
  if (to == v.type && broadcast_dims.size() == out_dims.size()) {
    bool id = true;
    for (size_t i = 0; i < broadcast_dims.size(); ++i) id = id && broadcast_dims[i] == int64_t(i);
    if (id) return v;
  }
  return Op("stablehlo.broadcast_in_dim " + v.ssa + ", dims = [" + FormatInts(broadcast_dims) +
                "] : (" + v.type + ") -> " + to,
            to);
}

Value Graph::Slice(const Value& v, const std::vector<int64_t>& starts,
                   const std::vector<int64_t>& limits) {
  CheckOwned(v, "Slice");
  ParsedTensorType src = ParseTensorType(v.type);
  if (starts.size() != src.dims.size() || limits.size() != src.dims.size())
    Fail("Slice: rank mismatch for " + v.type);
  std::vector<int64_t> out_dims;
  std::string ranges;
  for (size_t i = 0; i < src.dims.size(); ++i) {
    if (starts[i] < 0 || limits[i] < starts[i] || limits[i] > src.dims[i])
      Fail("Slice: range out of bounds for " + v.type);
    out_dims.push_back(limits[i] - starts[i]);
    ranges += (i ? ", " : "") + std::to_string(starts[i]) + ":" + std::to_string(limits[i]);
  }
  std::string to = FormatTensorType(out_dims, src.elem);
  return Op("stablehlo.slice " + v.ssa + " [" + ranges + "] : (" + v.type + ") -> " + to, to);
}

Value Graph::Concatenate(const std::vector<Value>& vals, int64_t dim) {
  if (vals.empty()) Fail("Concatenate: empty operand list");
  CheckOwned(vals[0], "Concatenate");
  ParsedTensorType first = ParseTensorType(vals[0].type);
  if (dim < 0 || size_t(dim) >= first.dims.size())
    Fail("Concatenate: dim out of range for " + vals[0].type);
  std::vector<int64_t> out_dims = first.dims;
  std::vector<std::string> names = {vals[0].ssa};
  std::vector<std::string> types = {vals[0].type};
  for (size_t i = 1; i < vals.size(); ++i) {
    CheckOwned(vals[i], "Concatenate");
    ParsedTensorType cur = ParseTensorType(vals[i].type);
    if (cur.elem != first.elem || cur.dims.size() != first.dims.size())
      Fail("Concatenate: operand type mismatch");
    for (size_t d = 0; d < cur.dims.size(); ++d) {
      if (int64_t(d) == dim) out_dims[d] += cur.dims[d];
      else if (cur.dims[d] != first.dims[d]) Fail("Concatenate: non-concat dim mismatch");
    }
    names.push_back(vals[i].ssa);
    types.push_back(vals[i].type);
  }
  std::string to = FormatTensorType(out_dims, first.elem);
  return Op("stablehlo.concatenate " + Join(names) + ", dim = " + std::to_string(dim) + " : (" +
                Join(types) + ") -> " + to,
            to);
}

Value Graph::Pad(const Value& v, const Value& pad_val,
                 const std::vector<int64_t>& low,
                 const std::vector<int64_t>& high,
                 const std::vector<int64_t>& interior) {
  CheckOwned(v, "Pad");
  CheckOwned(pad_val, "Pad");
  ParsedTensorType src = ParseTensorType(v.type);
  ParsedTensorType pvt = ParseTensorType(pad_val.type);
  if (!pvt.dims.empty() || pvt.elem != src.elem)
    Fail("Pad: pad_val must be scalar of same elem type as " + v.type);
  if (low.size() != src.dims.size() || high.size() != src.dims.size())
    Fail("Pad: low/high rank mismatch for " + v.type);
  std::vector<int64_t> inter = interior.empty() ? std::vector<int64_t>(src.dims.size(), 0) : interior;
  if (inter.size() != src.dims.size()) Fail("Pad: interior rank mismatch for " + v.type);
  std::vector<int64_t> out_dims(src.dims.size());
  for (size_t i = 0; i < src.dims.size(); ++i) {
    if (inter[i] < 0) Fail("Pad: negative interior padding");
    int64_t inner = src.dims[i] > 0 ? src.dims[i] + (src.dims[i] - 1) * inter[i] : 0;
    out_dims[i] = low[i] + inner + high[i];
    if (out_dims[i] < 0) Fail("Pad: negative output dim");
  }
  std::string to = FormatTensorType(out_dims, src.elem);
  return Op("stablehlo.pad " + v.ssa + ", " + pad_val.ssa + ", low = [" + FormatInts(low) +
                "], high = [" + FormatInts(high) + "], interior = [" + FormatInts(inter) +
                "] : (" + v.type + ", " + pad_val.type + ") -> " + to,
            to);
}

Value Graph::DotGeneral(const Value& lhs, const Value& rhs,
                        const std::vector<int64_t>& lhs_batch,
                        const std::vector<int64_t>& rhs_batch,
                        const std::vector<int64_t>& lhs_contract,
                        const std::vector<int64_t>& rhs_contract,
                        std::string_view out_xla_dtype) {
  CheckOwned(lhs, "DotGeneral");
  CheckOwned(rhs, "DotGeneral");
  ParsedTensorType lt = ParseTensorType(lhs.type);
  ParsedTensorType rt = ParseTensorType(rhs.type);
  if (lhs_batch.size() != rhs_batch.size() || lhs_contract.size() != rhs_contract.size())
    Fail("DotGeneral: batch/contract dim count mismatch");
  std::vector<bool> lused(lt.dims.size(), false), rused(rt.dims.size(), false);
  std::vector<int64_t> out_dims;
  for (size_t i = 0; i < lhs_batch.size(); ++i) {
    int64_t lb = lhs_batch[i], rb = rhs_batch[i];
    if (lb < 0 || size_t(lb) >= lt.dims.size() || rb < 0 || size_t(rb) >= rt.dims.size() ||
        lt.dims[size_t(lb)] != rt.dims[size_t(rb)])
      Fail("DotGeneral: batch dim mismatch");
    lused[size_t(lb)] = true;
    rused[size_t(rb)] = true;
    out_dims.push_back(lt.dims[size_t(lb)]);
  }
  for (size_t i = 0; i < lhs_contract.size(); ++i) {
    int64_t lc = lhs_contract[i], rc = rhs_contract[i];
    if (lc < 0 || size_t(lc) >= lt.dims.size() || rc < 0 || size_t(rc) >= rt.dims.size() ||
        lt.dims[size_t(lc)] != rt.dims[size_t(rc)])
      Fail("DotGeneral: contract dim mismatch");
    lused[size_t(lc)] = true;
    rused[size_t(rc)] = true;
  }
  for (size_t i = 0; i < lt.dims.size(); ++i)
    if (!lused[i]) out_dims.push_back(lt.dims[i]);
  for (size_t i = 0; i < rt.dims.size(); ++i)
    if (!rused[i]) out_dims.push_back(rt.dims[i]);
  std::string to = FormatTensorType(out_dims, MlirElemFor(out_xla_dtype));
  std::string dims_attr;
  if (!lhs_batch.empty())
    dims_attr += "batching_dims = [" + FormatInts(lhs_batch) + "] x [" + FormatInts(rhs_batch) +
                 "], ";
  dims_attr +=
      "contracting_dims = [" + FormatInts(lhs_contract) + "] x [" + FormatInts(rhs_contract) + "]";
  return Op("stablehlo.dot_general " + lhs.ssa + ", " + rhs.ssa + ", " + dims_attr + " : (" +
                lhs.type + ", " + rhs.type + ") -> " + to,
            to);
}

Value Graph::Negate(const Value& v) {
  CheckOwned(v, "Negate");
  return Op("stablehlo.negate " + v.ssa + " : " + v.type, v.type);
}
Value Graph::Abs(const Value& v) {
  CheckOwned(v, "Abs");
  return Op("stablehlo.abs " + v.ssa + " : " + v.type, v.type);
}
Value Graph::Cosine(const Value& v) {
  CheckOwned(v, "Cosine");
  return Op("stablehlo.cosine " + v.ssa + " : " + v.type, v.type);
}
Value Graph::Sine(const Value& v) {
  CheckOwned(v, "Sine");
  return Op("stablehlo.sine " + v.ssa + " : " + v.type, v.type);
}
Value Graph::Exp(const Value& v) {
  CheckOwned(v, "Exp");
  return Op("stablehlo.exponential " + v.ssa + " : " + v.type, v.type);
}
Value Graph::Log(const Value& v) {
  CheckOwned(v, "Log");
  return Op("stablehlo.log " + v.ssa + " : " + v.type, v.type);
}
Value Graph::Ceil(const Value& v) {
  CheckOwned(v, "Ceil");
  return Op("stablehlo.ceil " + v.ssa + " : " + v.type, v.type);
}
Value Graph::Tanh(const Value& v) {
  CheckOwned(v, "Tanh");
  return Op("stablehlo.tanh " + v.ssa + " : " + v.type, v.type);
}
Value Graph::Logistic(const Value& v) {
  CheckOwned(v, "Logistic");
  return Op("stablehlo.logistic " + v.ssa + " : " + v.type, v.type);
}
Value Graph::Not(const Value& v) {
  CheckOwned(v, "Not");
  return Op("stablehlo.not " + v.ssa + " : " + v.type, v.type);
}

Value Graph::Add(const Value& a, const Value& b) {
  CheckOwned(a, "Add");
  CheckOwned(b, "Add");
  if (a.type != b.type) Fail("Add: operand type mismatch " + a.type + " vs " + b.type);
  return Op("stablehlo.add " + a.ssa + ", " + b.ssa + " : " + a.type, a.type);
}
Value Graph::Subtract(const Value& a, const Value& b) {
  CheckOwned(a, "Subtract");
  CheckOwned(b, "Subtract");
  if (a.type != b.type) Fail("Subtract: operand type mismatch " + a.type + " vs " + b.type);
  return Op("stablehlo.subtract " + a.ssa + ", " + b.ssa + " : " + a.type, a.type);
}
Value Graph::Multiply(const Value& a, const Value& b) {
  CheckOwned(a, "Multiply");
  CheckOwned(b, "Multiply");
  if (a.type != b.type) Fail("Multiply: operand type mismatch " + a.type + " vs " + b.type);
  return Op("stablehlo.multiply " + a.ssa + ", " + b.ssa + " : " + a.type, a.type);
}
Value Graph::Divide(const Value& a, const Value& b) {
  CheckOwned(a, "Divide");
  CheckOwned(b, "Divide");
  if (a.type != b.type) Fail("Divide: operand type mismatch " + a.type + " vs " + b.type);
  return Op("stablehlo.divide " + a.ssa + ", " + b.ssa + " : " + a.type, a.type);
}
Value Graph::Maximum(const Value& a, const Value& b) {
  CheckOwned(a, "Maximum");
  CheckOwned(b, "Maximum");
  if (a.type != b.type) Fail("Maximum: operand type mismatch " + a.type + " vs " + b.type);
  return Op("stablehlo.maximum " + a.ssa + ", " + b.ssa + " : " + a.type, a.type);
}
Value Graph::Minimum(const Value& a, const Value& b) {
  CheckOwned(a, "Minimum");
  CheckOwned(b, "Minimum");
  if (a.type != b.type) Fail("Minimum: operand type mismatch " + a.type + " vs " + b.type);
  return Op("stablehlo.minimum " + a.ssa + ", " + b.ssa + " : " + a.type, a.type);
}
Value Graph::And(const Value& a, const Value& b) {
  CheckOwned(a, "And");
  CheckOwned(b, "And");
  if (a.type != b.type) Fail("And: operand type mismatch " + a.type + " vs " + b.type);
  return Op("stablehlo.and " + a.ssa + ", " + b.ssa + " : " + a.type, a.type);
}
Value Graph::Or(const Value& a, const Value& b) {
  CheckOwned(a, "Or");
  CheckOwned(b, "Or");
  if (a.type != b.type) Fail("Or: operand type mismatch " + a.type + " vs " + b.type);
  return Op("stablehlo.or " + a.ssa + ", " + b.ssa + " : " + a.type, a.type);
}

Value Graph::Compare(const Value& a, const Value& b, std::string_view direction) {
  CheckOwned(a, "Compare");
  CheckOwned(b, "Compare");
  if (a.type != b.type) Fail("Compare: operand type mismatch " + a.type + " vs " + b.type);
  if (direction != "EQ" && direction != "NE" && direction != "LT" && direction != "LE" &&
      direction != "GT" && direction != "GE")
    Fail("Compare: unknown direction '" + std::string(direction) + "'");
  ParsedTensorType at = ParseTensorType(a.type);
  std::string out_ty = FormatTensorType(at.dims, "i1");
  std::string cmp_kind = (at.elem == "f32" || at.elem == "bf16" || at.elem == "f16")
                             ? "FLOAT"
                             : "SIGNED";
  return Op("stablehlo.compare " + std::string(direction) + ", " + a.ssa + ", " + b.ssa + ", " +
                cmp_kind + " : (" + a.type + ", " + b.type + ") -> " + out_ty,
            out_ty);
}

Value Graph::Select(const Value& pred, const Value& on_true, const Value& on_false) {
  CheckOwned(pred, "Select");
  CheckOwned(on_true, "Select");
  CheckOwned(on_false, "Select");
  if (on_true.type != on_false.type)
    Fail("Select: branch type mismatch " + on_true.type + " vs " + on_false.type);
  ParsedTensorType pt = ParseTensorType(pred.type);
  ParsedTensorType tt = ParseTensorType(on_true.type);
  if (pt.elem != "i1") Fail("Select: predicate must be i1 tensor, got " + pred.type);
  if (!pt.dims.empty() && pt.dims != tt.dims)
    Fail("Select: predicate shape mismatch " + pred.type + " vs " + on_true.type);
  return Op("stablehlo.select " + pred.ssa + ", " + on_true.ssa + ", " + on_false.ssa + " : " +
                pred.type + ", " + on_true.type,
            on_true.type);
}

Value Graph::EmitReduce(const Value& v, const Value& init,
                        const std::vector<int64_t>& dims, std::string_view op_name,
                        const char* what) {
  ParsedTensorType src = ParseTensorType(v.type);
  std::vector<bool> drop(src.dims.size(), false);
  for (int64_t d : dims) {
    if (d < 0 || size_t(d) >= src.dims.size() || drop[size_t(d)])
      Fail(std::string(what) + ": invalid or duplicate dim");
    drop[size_t(d)] = true;
  }
  std::vector<int64_t> out_dims;
  for (size_t i = 0; i < src.dims.size(); ++i)
    if (!drop[i]) out_dims.push_back(src.dims[i]);
  std::string out_ty = FormatTensorType(out_dims, src.elem);
  std::string st = "tensor<" + src.elem + ">";
  std::string id = "%s" + std::to_string(num_ops_++);
  std::string op =
      id + " = \"stablehlo.reduce\"(" + v.ssa + ", " + init.ssa + ") ({\n" +
      "    ^bb0(%la: " + st + ", %lb: " + st + "):\n" +
      "      %acc = " + std::string(op_name) + " %la, %lb : " + st + "\n" +
      "      stablehlo.return %acc : " + st + "\n" +
      "    }) {dimensions = array<i64: " + FormatInts(dims) + ">} : (" +
      v.type + ", " + st + ") -> " + out_ty;
  body_.push_back(op);
  return Value{id, out_ty, this};
}

Value Graph::ReduceSum(const Value& v, const std::vector<int64_t>& dims) {
  CheckOwned(v, "ReduceSum");
  ParsedTensorType src = ParseTensorType(v.type);
  Value init;
  if (src.elem == "f32") init = FloatConstant(0.0f);
  else if (src.elem == "i32") init = Constant(0);
  else if (src.elem == "bf16") init = Convert(FloatConstant(0.0f), "bf16");
  else Fail("ReduceSum: unsupported element type " + src.elem);
  return EmitReduce(v, init, dims, "stablehlo.add", "ReduceSum");
}

Value Graph::ReduceMax(const Value& v, const std::vector<int64_t>& dims) {
  CheckOwned(v, "ReduceMax");
  ParsedTensorType src = ParseTensorType(v.type);
  Value init;
  if (src.elem == "f32") init = FloatConstant(-std::numeric_limits<float>::infinity());
  else if (src.elem == "i32") init = Constant(INT32_MIN);
  else Fail("ReduceMax: unsupported element type " + src.elem);
  return EmitReduce(v, init, dims, "stablehlo.maximum", "ReduceMax");
}

Value Graph::ReduceOr(const Value& v, const std::vector<int64_t>& dims) {
  CheckOwned(v, "ReduceOr");
  ParsedTensorType src = ParseTensorType(v.type);
  if (src.elem != "i1") Fail("ReduceOr: expected i1 tensor, got " + v.type);
  Value init = BoolConstant(false);
  return EmitReduce(v, init, dims, "stablehlo.or", "ReduceOr");
}

std::pair<Value, Value> Graph::SortKeyValue(const Value& keys, const Value& values,
                                            int64_t dim, bool descending, bool is_stable) {
  CheckOwned(keys, "SortKeyValue");
  CheckOwned(values, "SortKeyValue");
  ParsedTensorType kt = ParseTensorType(keys.type);
  ParsedTensorType vt = ParseTensorType(values.type);
  if (kt.dims != vt.dims) Fail("SortKeyValue: keys/values shape mismatch");
  if (dim < 0 || size_t(dim) >= kt.dims.size()) Fail("SortKeyValue: dim out of range");
  std::string kst = "tensor<" + kt.elem + ">";
  std::string vst = "tensor<" + vt.elem + ">";
  std::string dir = descending ? "GT" : "LT";
  std::string kind = (kt.elem == "f32" || kt.elem == "bf16" || kt.elem == "f16")
                         ? "TOTALORDER"
                         : "SIGNED";
  std::string id = "%s" + std::to_string(num_ops_++);
  std::string op =
      id + ":2 = \"stablehlo.sort\"(" + keys.ssa + ", " + values.ssa + ") ({\n" +
      "    ^bb0(%lk: " + kst + ", %rk: " + kst + ", %lv: " + vst + ", %rv: " + vst + "):\n" +
      "      %cmp = stablehlo.compare " + dir + ", %lk, %rk, " + kind + " : (" + kst + ", " +
      kst + ") -> tensor<i1>\n" +
      "      stablehlo.return %cmp : tensor<i1>\n" +
      "    }) {dimension = " + std::to_string(dim) + " : i64, is_stable = " +
      (is_stable ? "true" : "false") + "} : (" + keys.type + ", " + values.type + ") -> (" +
      keys.type + ", " + values.type + ")";
  body_.push_back(op);
  return {Value{id + "#0", keys.type, this}, Value{id + "#1", values.type, this}};
}

Value Graph::CumSum(const Value& v, int64_t dim) {
  CheckOwned(v, "CumSum");
  ParsedTensorType src = ParseTensorType(v.type);
  if (dim < 0 || size_t(dim) >= src.dims.size()) Fail("CumSum: dim out of range");
  Value init;
  if (src.elem == "i32") init = Constant(0);
  else if (src.elem == "f32") init = FloatConstant(0.0f);
  else Fail("CumSum: unsupported element type " + src.elem);
  int64_t n = src.dims[size_t(dim)];
  std::vector<int64_t> win(src.dims.size(), 1);
  win[size_t(dim)] = n;
  std::string pad_rows;
  for (size_t i = 0; i < src.dims.size(); ++i) {
    if (i) pad_rows += ", ";
    pad_rows += "[" + std::to_string(int64_t(i) == dim ? (n - 1) : 0) + ", 0]";
  }
  std::string st = "tensor<" + src.elem + ">";
  std::string id = "%s" + std::to_string(num_ops_++);
  std::string op =
      id + " = \"stablehlo.reduce_window\"(" + v.ssa + ", " + init.ssa + ") ({\n" +
      "    ^bb0(%la: " + st + ", %lb: " + st + "):\n" +
      "      %acc = stablehlo.add %la, %lb : " + st + "\n" +
      "      stablehlo.return %acc : " + st + "\n" +
      "    }) {padding = dense<[" + pad_rows + "]> : tensor<" + std::to_string(src.dims.size()) +
      "x2xi64>, window_dimensions = array<i64: " + FormatInts(win) + ">} : (" + v.type + ", " +
      st + ") -> " + v.type;
  body_.push_back(op);
  return Value{id, v.type, this};
}

Value Graph::ScatterLastDim(const Value& dst, const Value& indices, const Value& updates) {
  CheckOwned(dst, "ScatterLastDim");
  CheckOwned(indices, "ScatterLastDim");
  CheckOwned(updates, "ScatterLastDim");
  ParsedTensorType dt = ParseTensorType(dst.type);
  ParsedTensorType it = ParseTensorType(indices.type);
  ParsedTensorType ut = ParseTensorType(updates.type);
  if (dt.dims.size() < 2) Fail("ScatterLastDim: dst must have rank >= 2");
  if (it.elem != "i32") Fail("ScatterLastDim: indices must be i32 tensor");
  if (ut.elem != dt.elem) Fail("ScatterLastDim: updates/dst elem mismatch");
  if (it.dims != ut.dims || it.dims.size() != dt.dims.size())
    Fail("ScatterLastDim: indices/updates shape mismatch");
  for (size_t i = 0; i + 1 < dt.dims.size(); ++i) {
    if (it.dims[i] != dt.dims[i]) Fail("ScatterLastDim: batch dim mismatch");
  }
  const int64_t R = int64_t(dt.dims.size());
  std::vector<int64_t> batch_dims(size_t(R - 1));
  for (int64_t i = 0; i < R - 1; ++i) batch_dims[size_t(i)] = i;
  std::vector<int64_t> idx_exp = it.dims;
  idx_exp.push_back(1);
  Value idx_col = Reshape(indices, idx_exp);
  std::string st = "tensor<" + dt.elem + ">";
  std::string id = "%s" + std::to_string(num_ops_++);
  std::string op =
      id + " = \"stablehlo.scatter\"(" + dst.ssa + ", " + idx_col.ssa + ", " + updates.ssa +
      ") ({\n" +
      "    ^bb0(%old: " + st + ", %upd: " + st + "):\n" +
      "      stablehlo.return %upd : " + st + "\n" +
      "    }) {indices_are_sorted = false, scatter_dimension_numbers = #stablehlo.scatter<" +
      "update_window_dims = [], " +
      "inserted_window_dims = [" + std::to_string(R - 1) + "], " +
      "input_batching_dims = [" + FormatInts(batch_dims) + "], " +
      "scatter_indices_batching_dims = [" + FormatInts(batch_dims) + "], " +
      "scatter_dims_to_operand_dims = [" + std::to_string(R - 1) + "], " +
      "index_vector_dim = " + std::to_string(R) + ">, unique_indices = false} : (" +
      dst.type + ", " + idx_col.type + ", " + updates.type + ") -> " + dst.type;
  body_.push_back(op);
  return Value{id, dst.type, this};
}

Value Graph::CeilDiv(const Value& n, int64_t d) {
  CheckOwned(n, "CeilDiv");
  if (n.type != "tensor<i32>") Fail("CeilDiv: " + n.ssa + " is " + n.type + ", not an s32 scalar");
  if (d < 1 || d > INT32_MAX) Fail("CeilDiv: divisor " + std::to_string(d) + " is not in 1..2^31-1");
  if (d == 1) return n;
  Value sum = Op("stablehlo.add " + n.ssa + ", " + Constant(int32_t(d - 1)).ssa + " : tensor<i32>",
                 "tensor<i32>");
  return Op("stablehlo.divide " + sum.ssa + ", " + Constant(int32_t(d)).ssa + " : tensor<i32>",
            "tensor<i32>");
}

Value Graph::Reshape(const Value& v, const std::vector<int64_t>& dims) {
  CheckOwned(v, "Reshape");
  // tensor<AxBxT> / tensor<T>: element type after the last 'x' (or '<').
  std::string_view t(v.type);
  if (t.substr(0, 7) != "tensor<" || t.back() != '>') Fail("Reshape: cannot read type " + v.type);
  std::string_view inner = t.substr(7, t.size() - 8);
  int64_t count = 1;
  size_t x;
  while ((x = inner.find('x')) != std::string_view::npos && std::isdigit((unsigned char)inner[0])) {
    count *= std::stoll(std::string(inner.substr(0, x)));
    inner.remove_prefix(x + 1);
  }
  int64_t want = 1;
  for (int64_t d : dims) {
    if (d < 0) Fail("Reshape: dimension " + std::to_string(d) + " is not static");
    want *= d;
  }
  if (want != count)
    Fail("Reshape: " + v.type + " has " + std::to_string(count) + " elements, not " + std::to_string(want));
  std::string to = "tensor<";
  for (int64_t d : dims) to += std::to_string(d) + "x";
  to += std::string(inner) + ">";
  if (to == v.type) return v;
  return Op("stablehlo.reshape " + v.ssa + " : (" + v.type + ") -> " + to, to);
}

Value Graph::Transpose(const Value& v, const std::vector<int64_t>& perm) {
  CheckOwned(v, "Transpose");
  ParsedTensorType src = ParseTensorType(v.type);
  if (perm.size() != src.dims.size())
    Fail("Transpose: perm length mismatch for " + v.type);
  std::vector<bool> seen(src.dims.size(), false);
  std::vector<int64_t> out_dims;
  out_dims.reserve(perm.size());
  bool identity = true;
  for (size_t i = 0; i < perm.size(); ++i) {
    int64_t p = perm[i];
    if (p < 0 || size_t(p) >= src.dims.size() || seen[size_t(p)])
      Fail("Transpose: invalid or duplicate axis " + std::to_string(p) + " for " + v.type);
    seen[size_t(p)] = true;
    if (p != int64_t(i)) identity = false;
    out_dims.push_back(src.dims[size_t(p)]);
  }
  if (identity) return v;
  std::string to = FormatTensorType(out_dims, src.elem);
  return Op("stablehlo.transpose " + v.ssa + ", dims = [" + FormatInts(perm) + "] : (" + v.type +
                ") -> " + to,
            to);
}

void Graph::Output(const Value& v) {
  CheckOwned(v, "Output");
  outputs_.push_back(v);
}

void Graph::Output(const Value& v, const Value& reuse) {
  CheckOwned(v, "Output");
  CheckOwned(reuse, "Output");
  size_t i = 0;
  while (i < inputs_.size() && inputs_[i].ssa != reuse.ssa) ++i;
  if (i == inputs_.size()) Fail("Output: the buffer to reuse must be a graph input");
  if (reuse.type != v.type)
    Fail("Output: " + v.type + " cannot reuse the buffer of " + reuse.ssa + " (" + reuse.type + ")");
  if (aliasing_output_[i] >= 0) Fail("Output: " + reuse.ssa + " is already reused by another output");
  aliasing_output_[i] = int(outputs_.size());
  outputs_.push_back(v);
}

std::string Graph::ToStableHlo() const {
  if (outputs_.empty()) Fail("graph has no outputs");
  std::string mod = name_;
  bool bare = !mod.empty() && (std::isalpha((unsigned char)mod[0]) || mod[0] == '_');
  for (char c : mod) bare = bare && (std::isalnum((unsigned char)c) || c == '_' || c == '$' || c == '.');
  if (!bare) mod = "\"" + tuda::pack::EscapeMlirString(mod) + "\"";
  std::vector<std::string> args, out_types, out_names;
  for (size_t i = 0; i < inputs_.size(); ++i)
    args.push_back(inputs_[i].ssa + ": " + inputs_[i].type +
                   (aliasing_output_[i] >= 0
                        ? " {tf.aliasing_output = " + std::to_string(aliasing_output_[i]) + " : i32}"
                        : ""));
  for (const Value& v : outputs_) {
    out_types.push_back(v.type);
    out_names.push_back(v.ssa);
  }
  std::string ret = out_types.size() == 1 ? out_types[0] : "(" + Join(out_types) + ")";
  std::string s = "module @" + mod +
                  " attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n";
  s += "  func.func public @main(" + Join(args) + ") -> " + ret + " {\n";
  for (const std::string& op : body_) s += "    " + op + "\n";
  s += "    return " + Join(out_names) + " : " + Join(out_types) + "\n";
  s += "  }\n}\n";
  return s;
}

}  // namespace tuda::runtime
