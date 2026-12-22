// backend_config of stablehlo.custom_call @tpu_custom_call.
//
// Mirrors jax `CustomCallBackendConfig.to_json` (jax/_src/tpu_custom_call.py at
// the jax commit pinned in docs/conventions.md) byte for byte, for the fields
// declared below. jax builds the JSON by hand (no json.dumps), so key order and
// spacing are part of the format; ToJson() reproduces them exactly.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace tuda::pack {

// jax `MemorySpace.color`.
enum class MemorySpace : int {
  kHbm = 0,
  kVmem = 1,
  kSemaphoreMem = 2,
  kSmem = 4,
  kHost = 5,
};

// jax `CostEstimate` (TypedDict); emitted with sorted keys.
struct CostEstimate {
  int64_t flops = 0;
  int64_t transcendentals = 0;
  int64_t bytes_accessed = 0;
  int64_t remote_bytes_transferred = 0;
};

using FlagValue = std::variant<bool, int64_t, double>;

struct BackendConfig {
  // Serialized Mosaic module (MLIR bytecode after mosaic-serde). Raw bytes;
  // base64 encoding happens in ToJson().
  std::string body;

  // Defaults below are what a Pallas TensorCore kernel gets with default
  // `pltpu.CompilerParams` (serialization_format=1, needs_layout_passes=True,
  // shape_invariant_numerics=True), i.e. what libtpu expects for a
  // mosaic-serde'd TC kernel.
  bool has_communication = false;
  std::optional<int64_t> collective_id;
  std::optional<CostEstimate> cost_estimate;
  bool needs_hlo_passes = false;
  std::optional<int64_t> serialization_format = 1;
  bool needs_layout_passes = true;
  bool shape_invariant_numerics = true;  // false => key is emitted
  std::optional<std::vector<bool>> allow_input_fusion;
  std::optional<int64_t> internal_scratch_in_bytes;
  // One entry per output / input; nullopt = unconstrained (skipped).
  std::optional<std::vector<std::optional<MemorySpace>>> output_memory_spaces;
  std::optional<std::vector<std::optional<MemorySpace>>> input_memory_spaces;
  bool disable_bounds_checks = false;
  bool disable_semaphore_checks = false;
  bool skip_device_barrier = false;
  std::string debug_locations;  // raw bytes; empty => omitted
  // TODO: sparse_core_config / megachip_parallelism_config (SparseCore only).
  std::optional<int64_t> vmem_limit_bytes;  // -> scoped_memory_configs
  std::optional<std::vector<std::pair<std::string, FlagValue>>> flags;

  // Byte-exact equivalent of jax `to_json(use_core_ids=...)`. `use_core_ids`
  // only matters for SparseCore configs, which are not supported (TODO).
  std::string ToJson(bool use_core_ids = true) const;

  // A config with every optional key off: `{"custom_call_config": {"body": ...}}`.
  static BackendConfig BodyOnly(std::string body);
};

// Python `repr(float)` / `str(float)` formatting (shortest round-trip), used for
// double-valued flags.
std::string PythonFloatRepr(double v);

}  // namespace tuda::pack
