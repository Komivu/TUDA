// tuda-pack: wraps a serialized Mosaic kernel (MLIR bytecode from tpu-opt) into
// a StableHLO module with `stablehlo.custom_call @tpu_custom_call`.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "tuda/pack/backend_config.h"
#include "tuda/pack/stablehlo_builder.h"

namespace {

constexpr const char* kHelp = R"(Usage: tuda-pack [options]

Wraps a serialized Mosaic TPU kernel into a StableHLO module calling
`stablehlo.custom_call @tpu_custom_call`, ready for PJRT_Client_Compile.

Required:
  --kernel-name NAME        kernel_name attribute (e.g. vector_add)
  --body FILE               Mosaic MLIR bytecode (after mosaic-serde) to embed
  --operand TYPE            full-array operand type, repeatable, in call order
  --result TYPE             result type, repeatable (at least one)
                            TYPE is XLA style: f32[32,128], bf16[8,128], s32[]
                            dtypes: pred s4 s8 s16 s32 s64 u8 u16 u32 u64 f16 bf16 f32 f64
                            f8e4m3fn f8e5m2 f4e2m1fn
Optional:
  -o FILE                   output file (default: stdout)
  --mosaic-version N        serde target version the body was serialized with
                            (tpu-opt decides it; tuda-pack does not rewrite the
                            body). Given => warn if --body lacks the MLIR
                            bytecode magic "ML\xEFR".
  --alias IN:OUT            input_output_aliases entry (operand IN aliases result OUT)
  --has-side-effect         set has_side_effect = true
  --module-name NAME        StableHLO module symbol (default: tuda_<kernel-name>)
  --kernel-metadata JSON    add mhlo.frontend_attributes = {kernel_metadata = JSON}
  --vmem-limit-bytes N      scoped_memory_configs (Pallas vmem_limit_bytes)
  --cost FLOPS,TRANS,BYTES[,REMOTE]  cost_estimate
  --collective-id N         "collective_id": N and "has_communication": true
                            (Pallas CompilerParams(collective_id=N); needed
                            by tuda::barrier_semaphore)
  --has-communication       "has_communication": true (a kernel with remote
                            DMAs or semaphore signals)
  --serialization-format N|none      default 1 (Pallas default)
  --no-layout-passes        drop "needs_layout_passes": true (default on, as Pallas TC)
  --body-only               backend_config with only "body" (all optional keys off)
  --print-backend-config    print only the backend_config JSON and exit
  -h, --help                this text

Example:
  tuda-pack --kernel-name vector_add --body vector_add.mosaic.bc \
      --operand f32[32,128] --operand f32[32,128] --result f32[32,128] \
      -o vector_add.stablehlo.mlir
)";

[[noreturn]] void Die(const std::string& msg) {
  std::cerr << "tuda-pack: " << msg << "\n(see --help)\n";
  std::exit(2);
}

tuda::pack::TensorType ParseType(const std::string& s) {
  auto t = tuda::pack::TensorType::Parse(s);
  if (!t) Die("bad tensor type '" + s + "' (expected e.g. f32[32,128])");
  return *t;
}

int64_t ParseInt(const std::string& s) {
  char* end = nullptr;
  long long v = std::strtoll(s.c_str(), &end, 10);
  if (s.empty() || *end) Die("bad integer '" + s + "'");
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  std::string kernel_name, body_path, out_path, module_name, kernel_metadata;
  std::vector<tuda::pack::TensorType> operands, results;
  std::vector<std::pair<int64_t, int64_t>> aliases;
  bool side_effect = false, body_only = false, no_layout = false, print_config = false;
  std::optional<int64_t> vmem_limit, mosaic_version;
  std::optional<std::optional<int64_t>> ser_format;
  std::optional<tuda::pack::CostEstimate> cost;
  std::optional<int64_t> collective_id;
  bool has_communication = false;

  std::vector<std::string> a(argv + 1, argv + argc);
  for (size_t i = 0; i < a.size(); ++i) {
    auto next = [&]() -> std::string {
      if (i + 1 >= a.size()) Die("missing value for " + a[i]);
      return a[++i];
    };
    const std::string& f = a[i];
    if (f == "-h" || f == "--help") { std::cout << kHelp; return 0; }
    else if (f == "--kernel-name") kernel_name = next();
    else if (f == "--body") body_path = next();
    else if (f == "--operand") operands.push_back(ParseType(next()));
    else if (f == "--result") results.push_back(ParseType(next()));
    else if (f == "-o") out_path = next();
    else if (f == "--mosaic-version") mosaic_version = ParseInt(next());
    else if (f == "--alias") {
      std::string v = next();
      size_t c = v.find(':');
      if (c == std::string::npos) Die("--alias expects IN:OUT");
      aliases.emplace_back(ParseInt(v.substr(0, c)), ParseInt(v.substr(c + 1)));
    }
    else if (f == "--has-side-effect") side_effect = true;
    else if (f == "--module-name") module_name = next();
    else if (f == "--kernel-metadata") kernel_metadata = next();
    else if (f == "--vmem-limit-bytes") vmem_limit = ParseInt(next());
    else if (f == "--collective-id") {
      collective_id = ParseInt(next());
      has_communication = true;
    }
    else if (f == "--has-communication") has_communication = true;
    else if (f == "--cost") {
      std::stringstream ss(next());
      std::vector<int64_t> v;
      for (std::string tok; std::getline(ss, tok, ',');) v.push_back(ParseInt(tok));
      if (v.size() < 3 || v.size() > 4) Die("--cost expects FLOPS,TRANS,BYTES[,REMOTE]");
      cost = tuda::pack::CostEstimate{v[0], v[1], v[2], v.size() == 4 ? v[3] : 0};
    }
    else if (f == "--serialization-format") {
      std::string v = next();
      ser_format = v == "none" ? std::optional<int64_t>() : std::optional<int64_t>(ParseInt(v));
    }
    else if (f == "--no-layout-passes") no_layout = true;
    else if (f == "--body-only") body_only = true;
    else if (f == "--print-backend-config") print_config = true;
    else Die("unknown argument '" + f + "'");
  }
  if (kernel_name.empty() || body_path.empty()) Die("--kernel-name and --body are required");

  std::ifstream in(body_path, std::ios::binary);
  if (!in) Die("cannot read " + body_path);
  std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (mosaic_version) {
    // MLIR bytecode starts with "ML\xEFR"; the serde pass stamps the module
    // attribute stable_mosaic.version, whose value is not trivially readable
    // from bytecode, so only sanity-check the magic here.
    if (body.compare(0, 4, "ML\xEFR") != 0)
      std::cerr << "tuda-pack: warning: --body is not MLIR bytecode (no 'ML\\xEFR' magic)\n";
  }

  tuda::pack::BackendConfig cfg;
  if (body_only) cfg = tuda::pack::BackendConfig::BodyOnly("");
  cfg.body = std::move(body);
  if (ser_format) cfg.serialization_format = *ser_format;
  if (no_layout) cfg.needs_layout_passes = false;
  cfg.vmem_limit_bytes = vmem_limit;
  cfg.cost_estimate = cost;
  cfg.has_communication = has_communication;
  cfg.collective_id = collective_id;

  if (print_config) { std::cout << cfg.ToJson() << "\n"; return 0; }
  if (results.empty()) Die("at least one --result is required");

  tuda::pack::StableHloCustomCallBuilder b(kernel_name);
  for (auto& t : operands) b.AddOperand(t);
  for (auto& t : results) b.AddResult(t);
  for (auto [i, o] : aliases) b.AddInputOutputAlias(i, o);
  b.SetBackendConfig(std::move(cfg)).SetHasSideEffect(side_effect);
  if (!module_name.empty()) b.SetModuleName(module_name);
  if (!kernel_metadata.empty()) b.SetKernelMetadata(kernel_metadata);

  std::string text;
  try { text = b.Build(); } catch (const std::exception& e) { Die(e.what()); }
  if (out_path.empty()) { std::cout << text; return 0; }
  std::ofstream out(out_path, std::ios::binary);
  if (!(out << text)) Die("cannot write " + out_path);
  return 0;
}
