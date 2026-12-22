// Two TUDA kernels in one XLA program: d = matmul_bf16(a, b) + r. Then the
// same with the sum written in place: acc += matmul_bf16(a, b), where
// `accumulate` aliases its operand 0 with its result (TUDA_GLOBAL alias<0, 0>)
// and the graph donates acc's buffer to the output (Graph::Output(v, acc)).
//
//   tuda-cc ../vector_add/matmul_kernel.cpp --operand bf16[256,512] \
//       --operand bf16[512,256] --result f32[256,256] --header matmul_bf16.tuda.h
//   tuda-cc add_kernel.cpp --operand f32[256,256] --operand f32[256,256] \
//       --result f32[256,256] --header add_256.tuda.h
//   tuda-cc accumulate_kernel.cpp --operand f32[256,256] --operand f32[256,256] \
//       --result f32[256,256] --header accumulate.tuda.h
//
// tuda::runtime::Graph puts both tpu_custom_calls in one StableHLO module, so
// XLA compiles them together and places the intermediate in HBM; the program
// is compiled once and kept in an executable cache. The result is checked
// against running the two kernels as separate programs and against the CPU.
//
//   tuda_graph_host [--plugin PATH] [--cache DIR] [--print]
//     --plugin  PJRT plugin (else $TUDA_PJRT_PLUGIN, else libtpu.so)
//     --cache   executable cache directory (else $TUDA_CACHE_DIR, else none)
//     --print   print the graph's StableHLO (without the kernel bodies) and exit
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include "accumulate.tuda.h"
#include "add_256.tuda.h"
#include "matmul_bf16.tuda.h"
#include "tuda/runtime/graph.h"
#include "tuda/runtime/pjrt.h"

namespace {

// Small integers: exact in bf16, and every dot product (|sum| <= 512*16) is
// exact in f32, so the CPU result must match bit for bit.
uint16_t ToBf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t(u >> 16);
}

double Ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string plugin_path, cache_dir;
  bool print = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--plugin" && i + 1 < argc) plugin_path = argv[++i];
    else if (a == "--cache" && i + 1 < argc) cache_dir = argv[++i];
    else if (a == "--print") print = true;
    else { std::cerr << "unknown argument " << a << "\n"; return 2; }
  }
  if (plugin_path.empty())
    if (const char* v = std::getenv("TUDA_PJRT_PLUGIN"); v && *v) plugin_path = v;
  if (plugin_path.empty()) plugin_path = "libtpu.so";
  if (cache_dir.empty())
    if (const char* v = std::getenv("TUDA_CACHE_DIR"); v && *v) cache_dir = v;

  const auto& mm = tuda_kernels::matmul_bf16;
  const auto& add = tuda_kernels::add_256;

  tuda::runtime::Graph g("matmul_add");
  auto a = g.Input(mm.operands[0]);
  auto b = g.Input(mm.operands[1]);
  auto r = g.Input(add.operands[1]);
  // tuda-cc's call functions: one tpu_custom_call each, typed by the kernel's
  // operands (same as g.Call(mm, {a, b})[0]).
  auto c = tuda_kernels::call::matmul_bf16(g, a, b);
  auto d = tuda_kernels::call::add_256(g, c, r);
  g.Output(d);
  std::string program = g.ToStableHlo();
  if (print) {
    std::cout << std::regex_replace(program, std::regex("\\\\\"body\\\\\": \\\\\"[^\\\\]*\\\\\""),
                                    "\\\"body\\\": \\\"...\\\"");
    return 0;
  }

  const int M = 256, K = 512, N = 256;
  std::vector<uint16_t> ha(M * K), hb(K * N);
  std::vector<float> fa(M * K), fb(K * N), hr(M * N), want(M * N);
  for (int i = 0; i < M * K; ++i) fa[i] = float((i * 7 + 3) % 9 - 4), ha[i] = ToBf16(fa[i]);
  for (int i = 0; i < K * N; ++i) fb[i] = float((i * 5 + 1) % 7 - 3), hb[i] = ToBf16(fb[i]);
  for (int i = 0; i < M * N; ++i) hr[i] = 0.5f * float(i % 13) - 3.0f;
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float s = 0;
      for (int k = 0; k < K; ++k) s += fa[m * K + k] * fb[k * N + n];
      want[m * N + n] = s + hr[m * N + n];
    }

  try {
    auto plugin = tuda::pjrt::Plugin::Load(plugin_path);
    auto client = tuda::pjrt::Client::Create(plugin);
    std::cout << "platform: " << client.PlatformName() << " " << client.PlatformVersion() << "\n";

    auto t0 = std::chrono::steady_clock::now();
    bool hit = false;
    auto exe = cache_dir.empty() ? client.Compile(program)
                                 : client.CompileCached(program, cache_dir,
                                                        tuda::pjrt::CompileOptions{}.Serialize(),
                                                        "mlir", &hit);
    std::cout << "graph: 2 kernels in one program, "
              << (cache_dir.empty() ? "compiled" : hit ? "loaded from cache" : "compiled and cached")
              << " in " << Ms(t0) << " ms\n";

    auto ba = client.FromHost(ha.data(), tuda::pjrt::BufferType(mm.operands[0]),
                              tuda::pjrt::Dims(mm.operands[0]));
    auto bb = client.FromHost(hb.data(), tuda::pjrt::BufferType(mm.operands[1]),
                              tuda::pjrt::Dims(mm.operands[1]));
    auto br = client.FromHost(hr.data(), tuda::pjrt::BufferType(add.operands[1]),
                              tuda::pjrt::Dims(add.operands[1]));
    auto got = exe.Execute({&ba, &bb, &br})[0].ToHostAs<float>();

    // The same two kernels as two programs; the intermediate stays on the device.
    auto exe_mm = client.Compile(mm.stablehlo);
    auto exe_add = client.Compile(add.stablehlo);
    auto mid = exe_mm.Execute({&ba, &bb});
    auto sep = exe_add.Execute({&mid[0], &br})[0].ToHostAs<float>();

    size_t bad_sep = 0, bad_cpu = 0;
    for (int i = 0; i < M * N; ++i) {
      bad_sep += std::memcmp(&got[i], &sep[i], 4) != 0;
      bad_cpu += std::memcmp(&got[i], &want[i], 4) != 0;
    }
    std::cout << "graph vs separate programs: " << bad_sep << " of " << M * N << " differ\n"
              << "graph vs CPU: " << bad_cpu << " of " << M * N << " differ\n";
    if (bad_sep || bad_cpu) { std::cout << "FAIL\n"; return 1; }
    std::cout << "PASS: matmul_bf16 -> add_256 as one graph, bitwise equal\n";

    // In place: acc += a @ b. The output is written into acc's buffer.
    const auto& acc_k = tuda_kernels::accumulate;
    if (acc_k.num_aliases != 1 || acc_k.aliases[0] != 0 || acc_k.aliases[1] != 0)
      throw std::runtime_error("accumulate should alias operand 0 with result 0");
    tuda::runtime::Graph g2("matmul_accumulate");
    auto acc = g2.Input(acc_k.operands[0]);
    auto a2 = g2.Input(mm.operands[0]);
    auto b2 = g2.Input(mm.operands[1]);
    auto prod = tuda_kernels::call::matmul_bf16(g2, a2, b2);
    g2.Output(tuda_kernels::call::accumulate(g2, acc, prod), /*reuse=*/acc);
    std::string text2 = g2.ToStableHlo();
    if (text2.find("output_operand_aliases") == std::string::npos ||
        text2.find("{tf.aliasing_output = 0 : i32}") == std::string::npos)
      throw std::runtime_error("in-place graph lacks its aliases");
    auto exe2 = cache_dir.empty() ? client.Compile(text2)
                                  : client.CompileCached(text2, cache_dir);
    auto bacc = client.FromHost(hr.data(), tuda::pjrt::BufferType(acc_k.operands[0]),
                                tuda::pjrt::Dims(acc_k.operands[0]));
    uintptr_t acc_ptr = bacc.DevicePointer();
    auto out2 = exe2.Execute({&bacc, &ba, &bb});
    bool donated = bacc.IsDeleted();
    bool same_memory = out2[0].DevicePointer() == acc_ptr;
    auto got2 = out2[0].ToHostAs<float>();
    size_t bad2 = 0;
    for (int i = 0; i < M * N; ++i) bad2 += std::memcmp(&got2[i], &want[i], 4) != 0;
    // The kernel alone (its own program, input not donated): XLA copies acc
    // first, so the caller's buffer survives.
    auto exe_acc = client.Compile(acc_k.stablehlo);
    auto bacc2 = client.FromHost(hr.data(), tuda::pjrt::BufferType(acc_k.operands[0]),
                                 tuda::pjrt::Dims(acc_k.operands[0]));
    auto mid2 = exe_mm.Execute({&ba, &bb});
    auto got3 = exe_acc.Execute({&bacc2, &mid2[0]})[0].ToHostAs<float>();
    size_t bad3 = 0;
    for (int i = 0; i < M * N; ++i) bad3 += std::memcmp(&got3[i], &want[i], 4) != 0;
    bool kept = !bacc2.IsDeleted() && bacc2.ToHostAs<float>() == hr;
    std::cout << "in place: acc donated " << (donated ? "yes" : "no") << ", output in acc's memory "
              << (same_memory ? "yes" : "no") << ", vs CPU " << bad2 << " differ\n"
              << "accumulate alone: vs CPU " << bad3 << " differ, input kept "
              << (kept ? "yes" : "no") << "\n";
    if (!donated || !same_memory || bad2 || bad3 || !kept) { std::cout << "FAIL\n"; return 1; }
    std::cout << "PASS: acc += matmul_bf16 in place\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
