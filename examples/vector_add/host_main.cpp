// Host side of examples/vector_add: z = x + y on 32x128 f32 arrays through
// PJRT. The device kernel (vector_add_kernel.cpp) becomes Mosaic bytecode via
// tpu-opt; here it is wrapped in a StableHLO tpu_custom_call and run.
//
//   tuda_vector_add_host --stablehlo vector_add.stablehlo.mlir   # from tuda-pack
//   tuda_vector_add_host --mosaic vector_add.mosaic.bc           # pack in-process
//   [--plugin PATH]
//
// Plugin: --plugin, else $TUDA_PJRT_PLUGIN, else $TPU_LIBRARY_PATH, else the
// `libtpu` Python package's libtpu.so, else "libtpu.so" on the loader path.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "tuda/pack/stablehlo_builder.h"
#include "tuda/runtime/pjrt.h"

namespace {

constexpr int64_t kRows = 32, kCols = 128;

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string PackVectorAdd(std::string mosaic_bytecode) {
  tuda::pack::BackendConfig cfg;  // Pallas TC defaults
  cfg.body = std::move(mosaic_bytecode);
  tuda::pack::TensorType t{tuda::pack::DType::kF32, {kRows, kCols}};
  return tuda::pack::StableHloCustomCallBuilder("vector_add")
      .AddOperand(t).AddOperand(t).AddResult(t).SetBackendConfig(cfg).Build();
}

std::string LibtpuFromPythonPackage() {
  FILE* p = popen("python3 -c \"import os, libtpu; "
                  "print(os.path.join(os.path.dirname(libtpu.__file__), 'libtpu.so'))\" 2>/dev/null",
                  "r");
  if (!p) return "";
  char buf[4096] = {0};
  std::string out = fgets(buf, sizeof buf, p) ? buf : "";
  pclose(p);
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return out;
}

std::string ResolvePlugin(const std::string& flag) {
  if (!flag.empty()) return flag;
  for (const char* env : {"TUDA_PJRT_PLUGIN", "TPU_LIBRARY_PATH"})
    if (const char* v = std::getenv(env); v && *v) return v;
  if (std::string py = LibtpuFromPythonPackage(); !py.empty() && std::ifstream(py)) return py;
  return "libtpu.so";
}

}  // namespace

int main(int argc, char** argv) {
  std::string stablehlo_path, mosaic_path, plugin_flag;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--stablehlo") stablehlo_path = next();
    else if (a == "--mosaic") mosaic_path = next();
    else if (a == "--plugin") plugin_flag = next();
    else {
      std::cerr << "usage: " << argv[0] << " (--stablehlo FILE | --mosaic FILE) [--plugin PATH]\n";
      return 2;
    }
  }
  if (stablehlo_path.empty() == mosaic_path.empty()) {
    std::cerr << "exactly one of --stablehlo / --mosaic is required\n";
    return 2;
  }

  try {
    std::string program = stablehlo_path.empty() ? PackVectorAdd(ReadFile(mosaic_path)) : ReadFile(stablehlo_path);
    std::string plugin_path = ResolvePlugin(plugin_flag);
    auto plugin = tuda::pjrt::Plugin::Load(plugin_path);
    auto client = tuda::pjrt::Client::Create(plugin);
    std::cout << "plugin " << plugin_path << " (PJRT " << plugin->major_version() << "."
              << plugin->minor_version() << "), platform " << client.PlatformName() << "\n";

    auto exe = client.Compile(program);
    std::vector<float> x(kRows * kCols), y(kRows * kCols);
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = float(i % 1000) * 0.25f;
      y[i] = 3.0f - float(i % 7);
    }
    auto bx = client.FromHost(x.data(), PJRT_Buffer_Type_F32, {kRows, kCols});
    auto by = client.FromHost(y.data(), PJRT_Buffer_Type_F32, {kRows, kCols});
    auto outs = exe.Execute({&bx, &by});
    if (outs.size() != 1) throw std::runtime_error("expected 1 output, got " + std::to_string(outs.size()));
    std::vector<float> z = outs[0].ToHostAs<float>();
    if (z.size() != x.size()) throw std::runtime_error("bad output size " + std::to_string(z.size()));

    size_t bad = 0;
    for (size_t i = 0; i < z.size(); ++i)
      if (z[i] != x[i] + y[i] && bad++ < 5)
        std::cerr << "mismatch at " << i << ": " << z[i] << " != " << x[i] + y[i] << "\n";
    if (bad) {
      std::cerr << "FAIL: " << bad << " mismatches\n";
      return 1;
    }
    std::cout << "PASS: vector_add " << kRows << "x" << kCols << " f32\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
