#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <unistd.h>

#include "tuda/runtime/jit.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: jit_real_test TUDA_CC SRC INCLUDE_DIR\n";
    return 2;
  }
  fs::path cache = fs::temp_directory_path() / ("tuda_jit_real_" + std::to_string(getpid()));
  fs::remove_all(cache);

  tuda::runtime::JitOptions opts;
  opts.cache_dir = cache.string();
  opts.tuda_cc_path = argv[1];
  opts.tune_policy = tuda::runtime::TunePolicy::kOff;

  tuda::runtime::JitKernelSpec spec;
  spec.source_path = argv[2];
  spec.kernel_name = "vector_add";
  spec.operands = {"f32[32,128]", "f32[32,128]"};
  spec.results = {"f32[32,128]"};
  spec.include_dirs = {argv[3]};

  tuda::runtime::JitCompiler j1(opts);
  auto a1 = j1.CompileToStableHlo(spec);
  if (a1.cache_hit || a1.stablehlo.find("kernel_name = \"vector_add\"") == std::string::npos) {
    std::cerr << "FAIL: cold compile failed or unexpected StableHLO\n";
    return 1;
  }
  tuda::runtime::JitCompiler j2(opts);
  auto a2 = j2.CompileToStableHlo(spec);
  if (!a2.cache_hit || a2.cache_key != a1.cache_key) {
    std::cerr << "FAIL: expected disk cache hit on second JitCompiler\n";
    return 1;
  }
  fs::remove_all(cache);
  std::cout << "PASS: tuda-cc.jit.real\n";
  return 0;
}
