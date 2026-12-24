// Mandelbrot set for 2048x1024 points, tuned. A point that has left the disk stays
// outside, so the test is needed only after every 8th iteration: points still inside
// save their z. At the end each point repeats the 7 iterations after its saved z with
// the test in each. All loops are unrolled. That no point returns was checked for 1.3e9
// float points, most of them next to |c| = 2, not proved for rounded arithmetic.
#include <tuda/tuda.h>

#include <utility>

using namespace tuda;

constexpr int BM = 128, BN = 1024, MAX_ITER = 64, EVERY = 8;

template <class T> using Block = Window<VmemRef<T, BM, BN>, i, 0>;

// f(0), f(1), ... f(N - 1) with constant arguments: a loop unrolled in full.
template <class F, int... K> inline void repeat_(F &f, std::integer_sequence<int, K...>) {
  (f(std::integral_constant<int, K>{}), ...);
}
template <int N, class F> inline void repeat(F f) {
  repeat_(f, std::make_integer_sequence<int, N>{});
}

TUDA_GLOBAL(grid<16>, semantics<parallel>)
void mandelbrot(Block<float> cr_ref, Block<float> ci_ref, Block<int32_t> count_ref) {
  auto cr = cr_ref.load();
  auto ci = ci_ref.load();
  auto zr = full<float, BM, BN>(0.0f);
  auto zi = full<float, BM, BN>(0.0f);
  auto saved_zr = full<float, BM, BN>(0.0f);
  auto saved_zi = full<float, BM, BN>(0.0f);
  auto saved = full<int32_t, BM, BN>(0); // iterations up to the saved z
  auto step = [&](auto) {
    auto next_zr = zr * zr - zi * zi + cr;
    zi = 2.0f * zr * zi + ci;
    zr = next_zr;
  };
  repeat<MAX_ITER / EVERY>([&](auto) {
    repeat<EVERY>(step);
    auto inside = zr * zr + zi * zi <= 4.0f;
    saved_zr = inside ? zr : saved_zr;
    saved_zi = inside ? zi : saved_zi;
    saved = inside ? saved + EVERY : saved;
  });
  zr = saved_zr;
  zi = saved_zi;
  auto count = saved;
  repeat<EVERY - 1>([&](auto k) {
    step(k);
    count += (zr * zr + zi * zi <= 4.0f) ? 1 : 0;
  });
  count_ref.store(saved >= MAX_ITER ? saved : count);
}
