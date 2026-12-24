// Black-Scholes price of a European call for every (spot, strike, expiry) of
// three 16384x1024 arrays, in blocks of 256x1024.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 256, BN = 1024;
constexpr float RATE = 0.02f, SIGMA = 0.3f, SQRT2 = 1.41421356f;

using Block = Window<VmemRef<float, BM, BN>, i, 0>;
using Values = Tile<float, BM, BN>;

// Cumulative distribution function of the standard normal.
inline Values norm_cdf(Values x) { return 0.5f * (1.0f + erf(x / SQRT2)); }

TUDA_GLOBAL(grid<64>, semantics<parallel>)
void black_scholes(Block spot, Block strike, Block expiry, Block price) {
  auto s = spot.load();
  auto k = strike.load();
  auto t = expiry.load();
  auto vol = SIGMA * sqrt(t);
  auto d1 = (log(s / k) + (RATE + 0.5f * SIGMA * SIGMA) * t) / vol;
  auto d2 = d1 - vol;
  price.store(s * norm_cdf(d1) - k * exp(-RATE * t) * norm_cdf(d2));
}
