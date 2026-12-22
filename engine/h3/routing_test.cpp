// Emit just the production routing subgraph. It needs no TPU custom calls.
#include <iostream>
#include "routing.h"

int main() {
  tuda::runtime::Graph g("route");
  constexpr int S = 4096, H = 1, BQ = 512, BK = 256;
  auto q = g.Input("bf16", {H, S, 128});
  auto k = g.Input("bf16", {H, S, 128});
  auto v = g.Input("bf16", {H, S, 128});
  auto n = g.Input("s32", {});
  auto prot = g.Input("s32", {S / BK});
  auto ratio = g.Input("f32", {});
  auto r = tuda::engine::EmitH3DeviceRouting(g, q, k, v, n, prot, ratio, H, S, BQ, BK);
  for (auto t : {r.counts, r.route, r.kp, r.vp, r.bias}) g.Output(t);
  std::cout << g.ToStableHlo();
}
