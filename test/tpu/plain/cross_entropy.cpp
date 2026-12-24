// Cross entropy per row, logsumexp(logits) - logits[label]: logits f32
// (8192, 8192) and labels s32 (8192, 1) in blocks of 64 rows.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 64, V = 8192;

// A block of an (8192, 1) array. A VMEM block is a multiple of 128 wide, so
// only its column 0 holds data.
template <class T> using Column = Window<VmemRef<T, BM, 128>, i, 0>;

TUDA_GLOBAL(grid<128>, semantics<parallel>)
void cross_entropy(Window<VmemRef<float, BM, V>, i, 0> logits,
                   Column<int32_t> labels, Column<float> loss) {
  auto x = logits.load();
  auto m = row_max_col<BM, V>(x);
  auto sum = row_sum_col<BM, V>(tuda::exp(x - broadcast_cols<V>(m)));
  auto lse = m + tuda::log(sum);

  auto label = broadcast_cols<V>(labels.load<BM, 1>(0, 0));
  auto is_label = iota<BM, V, 1>() == label;
  auto picked = row_sum_col<BM, V>(is_label ? x : full<float, BM, V>(0.0f));
  loss.store<BM, 1>(lse - picked, 0, 0);
}
