// Assignment step of k-means: for each of 65536 points of dimension 128 the index
// of the nearest of 256 centroids, by |x - c|^2 = |x|^2 - 2 x.c + |c|^2.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 512, K = 256, D = 128;

// The result has one column; a block has at least 128, of which only the first is used.
TUDA_GLOBAL(grid<128>, semantics<parallel>)
void kmeans(Window<VmemRef<float, BM, D>, i, 0> x_ref, Window<VmemRef<float, K, D>, 0, 0> c_ref,
            Window<VmemRef<int32_t, BM, 128>, i, 0> label) {
  auto x = x_ref.load();
  auto c = c_ref.load();
  auto xx = broadcast_cols<K>(row_sum_col<BM, D>(x * x));
  auto cc = broadcast_rows<BM>(reshape<1, K, K, 1>(row_sum_col<K, D>(c * c)));
  auto dist = xx - 2.0f * matmul_nt<BM, D, K>(x, c) + cc;
  label.store<BM, 1>(argmin<1, BM, K>(dist), 0, 0);
}
