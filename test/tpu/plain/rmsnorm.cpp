// RMSNorm: x * scale / sqrt(mean(x * x) + eps) over the last axis, with x f32
// (32768, 1024) in blocks of 256 rows and one scale row, f32 (1, 1024).
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 256, D = 1024;

using Rows = Window<VmemRef<float, BM, D>, i, 0>;
using Scale = Window<VmemRef<float, 1, D>, 0, 0>;

TUDA_GLOBAL(grid<128>, semantics<parallel>)
void rmsnorm(Rows x, Scale scale, Rows o) {
  auto v = x.load();
  auto mean_sq = row_sum<BM, D>(v * v) / float(D);
  auto s = broadcast_rows<BM>(scale.load());
  o.store(v * s / tuda::sqrt(mean_sq + 1e-6f));
}
