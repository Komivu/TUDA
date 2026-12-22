// Based on jax/_src/tpu_custom_call.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2023 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// Port of jax CustomCallBackendConfig.to_json; see backend_config.h.
// Each block below corresponds 1:1 to an `if` in the Python source, in order.
#include "tuda/pack/backend_config.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "tuda/pack/base64.h"

namespace tuda::pack {
namespace {

const char* Bool(bool b) { return b ? "true" : "false"; }

// _compact_json_object(**cost_estimate): json.dumps(sort_keys=True, indent=0,
// separators=(",", ":")). indent=0 puts every item on its own line.
std::string CompactCostEstimate(const CostEstimate& c) {
  return "{\n\"bytes_accessed\":" + std::to_string(c.bytes_accessed) +
         ",\n\"flops\":" + std::to_string(c.flops) +
         ",\n\"remote_bytes_transferred\":" + std::to_string(c.remote_bytes_transferred) +
         ",\n\"transcendentals\":" + std::to_string(c.transcendentals) + "\n}";
}

}  // namespace

std::string PythonFloatRepr(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v > 0 ? "inf" : "-inf";
  if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";
  // Shortest %.{p}e that round-trips, like Python's repr.
  char buf[64];
  for (int p = 0; p < 17; ++p) {
    std::snprintf(buf, sizeof buf, "%.*e", p, v);
    if (std::strtod(buf, nullptr) == v) break;
  }
  std::string s = buf;  // [-]d[.ddd]e(+|-)XX
  bool neg = s[0] == '-';
  if (neg) s.erase(0, 1);
  size_t e = s.find('e');
  int exp = std::atoi(s.c_str() + e + 1);
  std::string digits;
  for (size_t i = 0; i < e; ++i)
    if (s[i] != '.') digits += s[i];
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  std::string out;
  if (exp >= -4 && exp < 16) {  // Python repr switches to exponent outside this.
    if (exp < 0) {
      out = "0." + std::string(-exp - 1, '0') + digits;
    } else if (size_t(exp) + 1 >= digits.size()) {
      out = digits + std::string(exp + 1 - digits.size(), '0') + ".0";
    } else {
      out = digits.substr(0, exp + 1) + "." + digits.substr(exp + 1);
    }
  } else {
    out = digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    out += eb;
  }
  return neg ? "-" + out : out;
}

BackendConfig BackendConfig::BodyOnly(std::string body) {
  BackendConfig c;
  c.body = std::move(body);
  c.serialization_format.reset();
  c.needs_layout_passes = false;
  c.shape_invariant_numerics = true;
  return c;
}

std::string BackendConfig::ToJson(bool use_core_ids) const {
  (void)use_core_ids;  // Only affects sparse_core_config (unsupported).
  std::string j = "{\"custom_call_config\": {\"body\": \"";
  j += Base64Encode(body);
  j += '"';
  if (has_communication) j += std::string(", \"has_communication\": ") + Bool(true);
  if (collective_id) j += ", \"collective_id\": " + std::to_string(*collective_id);
  if (cost_estimate) j += ", \"cost_estimate\": " + CompactCostEstimate(*cost_estimate);
  if (needs_hlo_passes) j += std::string(", \"needs_hlo_passes\": ") + Bool(true);
  if (serialization_format)
    j += ", \"serialization_format\": " + std::to_string(*serialization_format);
  if (needs_layout_passes) j += std::string(", \"needs_layout_passes\": ") + Bool(true);
  if (!shape_invariant_numerics) j += std::string(", \"shape_invariant_numerics\": ") + Bool(false);
  if (allow_input_fusion) {
    j += ", \"allow_input_fusion\": [";
    for (size_t i = 0; i < allow_input_fusion->size(); ++i) {
      j += Bool((*allow_input_fusion)[i]);
      if (i + 1 != allow_input_fusion->size()) j += ',';
    }
    j += ']';
  }
  if (internal_scratch_in_bytes)
    j += ", \"internal_scratch_in_bytes\": " + std::to_string(*internal_scratch_in_bytes);
  if (output_memory_spaces) {
    bool is_tuple = output_memory_spaces->size() > 1, comma = false;
    for (size_t i = 0; i < output_memory_spaces->size(); ++i) {
      const auto& ms = (*output_memory_spaces)[i];
      if (!ms) continue;
      j += comma ? "," : ", \"output_memory_space_colors\": [";
      j += "{\"color\":" + std::to_string(int(*ms));
      if (is_tuple) j += ",\"shape_index\":[" + std::to_string(i) + "]";
      j += '}';
      comma = true;
    }
    if (comma) j += ']';
  }
  if (input_memory_spaces) {
    bool comma = false;
    for (size_t i = 0; i < input_memory_spaces->size(); ++i) {
      const auto& ms = (*input_memory_spaces)[i];
      if (!ms || *ms == MemorySpace::kSmem) continue;  // jax skips SMEM (TODO there).
      if (*ms != MemorySpace::kHbm && *ms != MemorySpace::kVmem)
        throw std::invalid_argument("input_memory_space_colors only supports HBM, VMEM and SMEM");
      j += comma ? "," : ", \"input_memory_space_colors\": [";
      j += "{\"operand_index\":" + std::to_string(i) + ",\"color\":" + std::to_string(int(*ms)) + "}";
      comma = true;
    }
    if (comma) j += ']';
  }
  if (disable_bounds_checks) j += std::string(", \"disable_bounds_checks\": ") + Bool(true);
  if (disable_semaphore_checks) j += std::string(", \"disable_semaphore_checks\": ") + Bool(true);
  if (skip_device_barrier) j += std::string(", \"skip_device_barrier\": ") + Bool(true);
  if (!debug_locations.empty())
    j += ", \"debug_locations\": \"" + Base64Encode(debug_locations) + "\"";
  j += '}';  // End of custom_call_config.
  // TODO: sparse_core_config (SparseCore kernels) would go here.
  if (vmem_limit_bytes) {
    j += ", \"scoped_memory_configs\": [{\"memory_space\":1, \"offset\": 0, \"size\": ";
    j += std::to_string(*vmem_limit_bytes);
    j += "}]";
  }
  if (flags) {
    j += ", \"flag_configs\": [";
    for (size_t i = 0; i < flags->size(); ++i) {
      const auto& [name, value] = (*flags)[i];
      j += "{\"flag_type\": \"" + name + "\", \"value\": {";
      if (auto* b = std::get_if<bool>(&value)) j += std::string("\"boolean_value\": ") + Bool(*b);
      else if (auto* n = std::get_if<int64_t>(&value)) j += "\"integer_value\": " + std::to_string(*n);
      else j += "\"double_value\": " + PythonFloatRepr(std::get<double>(value));
      j += "}}";
      if (i + 1 != flags->size()) j += ',';
    }
    j += ']';
  }
  // TODO: megachip_parallelism_config (SparseCore with one active core).
  j += '}';
  return j;
}

}  // namespace tuda::pack
