// Softmax over the last axis of x, f32 (32768, 1024), in blocks of 256 rows.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 256, D = 1024;

using Rows = Window<VmemRef<float, BM, D>, i, 0>;

TUDA_GLOBAL(grid<128>, semantics<parallel>)
void softmax(Rows x, Rows o) {
  auto v = x.load();
  auto e = tuda::exp(v - row_max<BM, D>(v));
  o.store(e / row_sum<BM, D>(e));
}
