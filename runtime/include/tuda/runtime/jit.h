// Runtime JIT compilation and optional online auto-tuning for TUDA kernels.
//
// Compiles a C++ TUDA kernel (file path or inline source string) via tuda-cc
// without going through a shell (preserving spaces in device names such as
// "TPU v6 lite"), caches the resulting StableHLO + compiler config JSON on disk
// under a content-addressed SHA-256 key, and optionally runs tuda_tune.py on a
// tuning-DB miss to persist the fastest verified tile config back to the DB.
#pragma once

#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "tuda/runtime/pjrt.h"

namespace tuda::runtime {

enum class TunePolicy {
  kOff,            // Ignore tune_db; use explicit defines and tune_defaults.
  kDbOnly,         // Look up tune_db via tuda-cc --tune-db; fall back to defaults.
  kAutoTuneOnMiss, // Run tuda_tune.py build+run --db on a DB miss before compiling.
};

struct JitOptions {
  std::string cache_dir;       // Defaults to $TUDA_CACHE_DIR or $HOME/.cache/tuda/jit
  std::string tuda_cc_path;    // Defaults to $TUDA_CC or "tuda-cc"
  std::string python_path;     // Defaults to $TUDA_PYTHON or "python3"
  std::string tuda_tune_path;  // Defaults to $TUDA_TUNE, sibling tuda-tune, or compiler/tuda-tune/tuda_tune.py
  std::string tune_db_path;    // Defaults to $TUDA_TUNE_DB
  std::string tune_device;     // Defaults to $TUDA_TUNE_DEVICE
  TunePolicy tune_policy = TunePolicy::kDbOnly;  // $TUDA_JIT_TUNE=1 -> kAutoTuneOnMiss
  int tune_iters = 20;
  int tune_finals = 5;
  int tune_final_rounds = 5;
};

struct JitKernelSpec {
  std::string source_path;    // Path to .cpp kernel source (or leave empty with inline_source)
  std::string inline_source;  // Optional inline C++ kernel source
  std::string kernel_name;    // Kernel symbol name (-k)
  std::string tune_kernel;    // Optional canonical name for --tune-db lookup
  std::vector<std::string> operands;
  std::vector<std::string> results;
  std::vector<std::pair<std::string, std::string>> defines;
  std::vector<std::pair<std::string, std::string>> tune_defaults;
  std::vector<std::string> include_dirs;
  std::vector<std::string> pack_args;  // Passed via -Xpack <arg>
  std::vector<std::string> compile_args;  // More tuda-cc arguments: {"--kernel-opt", "2"}
  std::vector<std::string> workloads;  // One tuda-tune --workload value per entry.
};

struct JitArtifact {
  std::string stablehlo;
  std::map<std::string, std::string> resolved_defines;
  std::string tune_source;
  std::string cache_key;
  std::string stablehlo_path;
  std::string config_path;
  bool cache_hit = false;
};

class JitCompiler {
 public:
  explicit JitCompiler(JitOptions options = {});

  const JitOptions& options() const { return options_; }

  // Compiles (or loads from memory/disk cache) the kernel to StableHLO text.
  JitArtifact CompileToStableHlo(const JitKernelSpec& spec);

  // Compiles to StableHLO (cached) and compiles/loads a PJRT executable.
  pjrt::Executable GetExecutable(pjrt::Client& client, const JitKernelSpec& spec);

  // The first compilation records the driver's transitive dependencies.
  // Until then this returns a provisional key; use JitArtifact::cache_key
  // for the final key, including any newly tuned configuration.
  std::string CacheKeyFor(const JitKernelSpec& spec) const;

 private:
  JitOptions options_;
  std::mutex mu_;
  std::map<std::string, JitArtifact> mem_cache_;
};

}  // namespace tuda::runtime
