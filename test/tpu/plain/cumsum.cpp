// Cumulative sum of a 16384x1024 array along axis 0, in blocks of 256 rows; the
// running sum goes from one block to the next in a scratch row.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 256, N = 1024;

using Block = Window<VmemRef<float, BM, N>, i, 0>;

TUDA_GLOBAL(grid<64>, semantics<arbitrary>, scratch<1>)
void cumsum(Block x, Block y, VmemRef<float, 1, N> carry) {
  if (program_id<0>() == 0)
    carry.store(full<float, 1, N>(0.0f));
  auto sum = carry.load();
  for (int r = 0; r < BM; ++r) {
    sum += x.load<1, N>(r, 0);
    y.store<1, N>(sum, r, 0);
  }
  carry.store(sum);
}
