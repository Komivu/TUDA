// Single-file TPU C++ example — zero #ifdefs, compiled like `nvcc`:
//
//   tuda-cc examples/hello_tpu/hello_tpu.cpp -o hello_tpu
//   TUDA_PJRT_PLUGIN=/path/to/libtpu.so ./hello_tpu
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <tuda/tuda.h>
#include <tuda/ops/ops.h>
#include <tuda/runtime/pjrt.h>

using Rows = tuda::Window<tuda::VmemRef<float, 8, 128>, tuda::i, 0>;

TUDA_GLOBAL(tuda::grid<4>, tuda::semantics<tuda::parallel>,
            tuda::operand<float, 32, 128>,
            tuda::operand<float, 32, 128>,
            tuda::result<float, 32, 128>)
void vector_add(Rows x, Rows y, Rows z) {
  z.store(x.load() + y.load());
}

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
      x[i] = float(i % 257) * 0.5f;
      y[i] = 2.0f - float(i % 13);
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
    for (size_t i = 0; i < z.size(); ++i) {
      if (z[i] != x[i] + y[i]) {
        std::cerr << "FAIL: mismatch at " << i << "\n";
        return 1;
      }
    }
    std::cout << "PASS: hello_tpu " << k.name << " " << t.dims[0] << "x" << t.dims[1] << " "
              << t.dtype << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
