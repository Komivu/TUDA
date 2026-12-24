// FIR filter with 16 taps along the rows of an 8192x4096 array, tuned:
// sum_k h[k] S^k x with k = 4 a + b is sum_a S^4a (sum_b h[4a + b] (S^b x)), which has
// 6 shifts S instead of 15. Blocks of 128 rows, computed 64 rows at a time. The sums are
// grouped differently: results differ from fir.cpp in the last bits.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 128, CM = 64, N = 4096, TAPS = 16;

using Block = Window<VmemRef<float, BM, N>, i, 0>;
using Values = Tile<float, CM, N>;

// x[i, j - K], with zeros before the start of a row.
template <int K> inline Values delay(Values x) {
  return iota<CM, N, 1>() >= K ? roll<1>(x, K) : full<float, CM, N>(0.0f);
}

TUDA_GLOBAL(grid<64>, semantics<parallel>)
void fir(Block x_ref, Window<SmemRef<float, 1, TAPS>, 0, 0> h, Block y_ref) {
  for (int r = 0; r < BM; r += CM) {
    auto x0 = x_ref.load<CM, N>(r, 0);
    auto x1 = delay<1>(x0);
    auto x2 = delay<2>(x0);
    auto x3 = delay<3>(x0);
    auto four_taps = [&](int k) {
      return h.load(0, k) * x0 + h.load(0, k + 1) * x1 + h.load(0, k + 2) * x2 +
             h.load(0, k + 3) * x3;
    };
    y_ref.store<CM, N>(four_taps(0) + delay<4>(four_taps(4)) + delay<8>(four_taps(8)) +
                           delay<12>(four_taps(12)),
                       r, 0);
  }
}
