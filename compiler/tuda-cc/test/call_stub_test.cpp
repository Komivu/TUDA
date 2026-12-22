// The call functions tuda-cc writes into its header (no plugin needed).
#include <cstdio>
#include <string>

#include "add_256.tuda.h"
#include "control.tuda.h"
#include "two_out.tuda.h"

#define CHECK(c) do { if (!(c)) { std::printf("FAIL: %s (line %d)\n", #c, __LINE__); return 1; } } while (0)

int main() {
  using tuda::runtime::Value;
  // Parameter names come from the kernel's C++ signature; arg0 for an
  // unnamed one, arg1 for one named like the Graph parameter.
  Value (*add)(tuda::runtime::Graph&, const Value&, const Value&) = &tuda_kernels::call::add_256;
  (void)add;
  tuda::runtime::Graph g("stubs");
  auto x = g.Input("f32", {8, 128});
  auto y = g.Input("f32", {8, 128});
  auto [s, d] = tuda_kernels::call::two_out(g, x, y);
  g.Output(d);
  g.Output(s);
  std::string t = g.ToStableHlo();
  CHECK(t.find("%v0:2 = stablehlo.custom_call @tpu_custom_call(%arg0, %arg1)") != std::string::npos);
  CHECK(t.find("return %v0#1, %v0#0 :") != std::string::npos);
  bool threw = false;
  try {
    tuda_kernels::call::add_256(g, x, y);  // 8x128, the kernel wants 256x256
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  // Two kernels of one tuda-cc run, from one header.
  tuda::runtime::Graph g2("two kernels");
  auto in = g2.Input("f32", {16, 128});
  g2.Output(tuda_kernels::call::for_continue(g2, tuda_kernels::call::while_acc(g2, in)));
  std::string t2 = g2.ToStableHlo();
  CHECK(tuda_kernels::while_acc.grid[0] == 2 && tuda_kernels::for_continue.num_operands == 1);
  CHECK(t2.find("kernel_name = \"while_acc\"") != std::string::npos);
  CHECK(t2.find("kernel_name = \"for_continue\"") != std::string::npos);
  std::printf("PASS: call stubs\n");
  return 0;
}
