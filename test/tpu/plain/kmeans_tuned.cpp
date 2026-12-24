// Assignment step of k-means, tuned: blocks of 2048 points, and |x|^2 left out, which
// is the same for all centroids of a point. Rounding differs without it: a point that
// is equally near to two centroids (within 1e-4) may get the other one.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 2048, K = 256, D = 128;

// The result has one column; a block has at least 128, of which only the first is used.
TUDA_GLOBAL(grid<32>, semantics<parallel>)
void kmeans(Window<VmemRef<float, BM, D>, i, 0> x_ref, Window<VmemRef<float, K, D>, 0, 0> c_ref,
            Window<VmemRef<int32_t, BM, 128>, i, 0> label) {
  auto x = x_ref.load();
  auto c = c_ref.load();
  auto cc = broadcast_rows<BM>(reshape<1, K, K, 1>(row_sum_col<K, D>(c * c)));
  auto dist = cc - 2.0f * matmul_nt<BM, D, K>(x, c);
  label.store<BM, 1>(argmin<1, BM, K>(dist), 0, 0);
}
