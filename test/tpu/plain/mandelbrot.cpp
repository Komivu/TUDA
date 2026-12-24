// Mandelbrot set for 2048x1024 points c = cr + i ci: how many of the first 64
// iterations of z = z^2 + c, from z = 0, give |z| <= 2.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 256, BN = 1024, MAX_ITER = 64;

template <class T> using Block = Window<VmemRef<T, BM, BN>, i, 0>;

TUDA_GLOBAL(grid<8>, semantics<parallel>)
void mandelbrot(Block<float> cr_ref, Block<float> ci_ref, Block<int32_t> count_ref) {
  auto cr = cr_ref.load();
  auto ci = ci_ref.load();
  auto zr = full<float, BM, BN>(0.0f);
  auto zi = full<float, BM, BN>(0.0f);
  auto count = full<int32_t, BM, BN>(0);
  for (int n = 0; n < MAX_ITER; ++n) {
    auto next_zr = zr * zr - zi * zi + cr;
    zi = 2.0f * zr * zi + ci;
    zr = next_zr;
    // A point that has left the disk stays outside: |z| only grows, and once it
    // overflows to inf or NaN the comparison is false.
    count += (zr * zr + zi * zi <= 4.0f) ? 1 : 0;
  }
  count_ref.store(count);
}
