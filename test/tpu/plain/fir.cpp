// FIR filter with 16 taps along the rows of an 8192x4096 array:
// y[i, j] = sum_k h[k] x[i, j - k], with zeros before the start of a row.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 64, N = 4096, TAPS = 16;

using Block = Window<VmemRef<float, BM, N>, i, 0>;

TUDA_GLOBAL(grid<128>, semantics<parallel>)
void fir(Block x_ref, Window<SmemRef<float, 1, TAPS>, 0, 0> h, Block y_ref) {
  auto x = x_ref.load();
  auto col = iota<BM, N, 1>();
  auto zero = full<float, BM, N>(0.0f);
  auto y = zero;
  for (int k = 0; k < TAPS; ++k) {
    auto delayed = col >= k ? roll<1>(x, k) : zero; // x[i, j - k]
    y += h.load(0, k) * delayed;
  }
  y_ref.store(y);
}
