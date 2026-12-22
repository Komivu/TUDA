// examples/vector_add on the host through a tuda-cc kernel descriptor:
//
//   tuda-cc vector_add_kernel.cpp --operand f32[32,128] --operand f32[32,128] \
//       --result f32[32,128] --header vector_add.tuda.h
//
// The header carries the StableHLO module and the operand/result types, so the
// host program needs no file at run time and no hard-coded shapes.
//
//   tuda_vector_add_desc_host [--plugin PATH]   (else $TUDA_PJRT_PLUGIN, libtpu.so)
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "tuda/runtime/pjrt.h"
#include "vector_add.tuda.h"

int main(int argc, char** argv) {
  std::string plugin_path = argc > 2 && std::string(argv[1]) == "--plugin" ? argv[2] : "";
  if (plugin_path.empty())
    if (const char* v = std::getenv("TUDA_PJRT_PLUGIN"); v && *v) plugin_path = v;
  if (plugin_path.empty()) plugin_path = "libtpu.so";

  const tuda::runtime::KernelDesc& k = tuda_kernels::vector_add;
  try {
    auto plugin = tuda::pjrt::Plugin::Load(plugin_path);
    auto client = tuda::pjrt::Client::Create(plugin);
    auto exe = client.Compile(k.stablehlo);

    const tuda::runtime::TensorDesc& t = k.operands[0];
    std::vector<float> x(t.num_elements()), y(t.num_elements());
    for (size_t i = 0; i < x.size(); ++i) {
      x[i] = float(i % 1000) * 0.25f;
      y[i] = 3.0f - float(i % 7);
    }
    auto bx = client.FromHost(x.data(), tuda::pjrt::BufferType(k.operands[0]),
                              tuda::pjrt::Dims(k.operands[0]));
    auto by = client.FromHost(y.data(), tuda::pjrt::BufferType(k.operands[1]),
                              tuda::pjrt::Dims(k.operands[1]));
    auto outs = exe.Execute({&bx, &by});
    if (outs.size() != size_t(k.num_results)) throw std::runtime_error("bad result count");
    std::vector<float> z = outs[0].ToHostAs<float>();
    if (int64_t(z.size()) != k.results[0].num_elements())
      throw std::runtime_error("bad output size");
    for (size_t i = 0; i < z.size(); ++i)
      if (z[i] != x[i] + y[i]) {
        std::cerr << "FAIL: mismatch at " << i << "\n";
        return 1;
      }
    std::cout << "PASS: " << k.name << " grid " << k.grid[0] << " ("
              << k.dimension_semantics[0] << "), " << t.dims[0] << "x" << t.dims[1] << " "
              << t.dtype << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
