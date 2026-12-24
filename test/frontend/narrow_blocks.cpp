// Blocks that are smaller than an (8, 128) tile: a column of labels, 4 rows of a
// table. tuda-cc accepts them when the array is as small (tuda-cc.narrow_blocks)
// or the rows divide the tile's (.divisor), and explains the rule otherwise
// (tuda-cc.error.narrow_blocks).
#include <tuda/tuda.h>

using namespace tuda;

// o[r] = x[r][label[r]] + the sum over the 4 rows of t at that column.
TUDA_KERNEL("grid=8", "semantics=parallel")
void pick(Window<VmemRef<float, 64, 256>, i, 0> x,
          Window<VmemRef<int32_t, 64, 1>, i, 0> label,
          Window<VmemRef<float, 4, 256>, 0, 0> t,
          Window<VmemRef<float, 64, 1>, i, 0> o) {
  auto hit = iota<64, 256, 1>() == broadcast<64, 256, 64, 1>(label.load());
  auto sums = broadcast<64, 256, 1, 256>(reduce_sum<0, 4, 256>(t.load()));
  auto v = hit ? x.load() + sums : full<float, 64, 256>(0.0f);
  // The row takes its shape from row_sum_col alone.
  auto row = reshape<1, 64>(row_sum_col<64, 256>(v));
  o.store(reshape<64, 1>(row));
}
