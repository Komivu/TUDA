// Softened gravitational acceleration of 8192 bodies, tuned. The force between two
// blocks of 512 bodies is computed once and used for both (m_j on i, -m_i on j): block b
// meets blocks b + 1 ... b + 7 (mod 16) this way; itself and block b + 8 one-sided.
// The powers of the distance come from one rsqrt.
#include <tuda/tuda.h>

#include <utility>

using namespace tuda;

constexpr int N = 8192, B = 512, BLOCKS = N / B;
constexpr float EPS2 = 1e-3f;

// f(0), f(1), ... f(N - 1) with constant arguments: a loop unrolled in full.
template <class F, int... K> inline void repeat_(F &f, std::integer_sequence<int, K...>) {
  (f(std::integral_constant<int, K>{}), ...);
}
template <int N, class F> inline void repeat(F f) {
  repeat_(f, std::make_integer_sequence<int, N>{});
}

// The arrays have 4 rows; a block has at least 8, of which the last 4 are padding.
TUDA_GLOBAL(grid<1>, semantics<parallel>, scratch<1>)
void nbody(Window<VmemRef<float, 8, N>, 0, 0> p, Window<VmemRef<float, 8, N>, 0, 0> a,
           VmemRef<float, 8, N> sum) {
  sum.store(full<float, 8, N>(0.0f));
  for (int b = 0; b < BLOCKS; ++b) {
    // Targets go down the rows of a B x B tile, sources along its columns.
    int i0 = b * B;
    auto target = [&](int row) {
      return broadcast_cols<B>(reshape<B, 1>(p.load<1, B>(row, i0)));
    };
    auto xi = target(0);
    auto yi = target(1);
    auto zi = target(2);
    auto mi = target(3);
    auto ax = full<float, B, 1>(0.0f);
    auto ay = full<float, B, 1>(0.0f);
    auto az = full<float, B, 1>(0.0f);
    repeat<BLOCKS / 2 + 1>([&](auto step) {
      constexpr int S = decltype(step)::value;
      int j0 = static_cast<int>(static_cast<unsigned>(b + S) % BLOCKS) * B;
      auto source = [&](int row) { return broadcast_rows<B>(p.load<1, B>(row, j0)); };
      auto dx = source(0) - xi;
      auto dy = source(1) - yi;
      auto dz = source(2) - zi;
      auto r = rsqrt(dx * dx + dy * dy + dz * dz + EPS2);
      auto r3 = r * (r * r);
      auto wj = r3 * source(3);
      ax += row_sum_col<B, B>(wj * dx);
      ay += row_sum_col<B, B>(wj * dy);
      az += row_sum_col<B, B>(wj * dz);
      if constexpr (S > 0 && S < BLOCKS / 2) {
        auto wi = r3 * mi;
        sum.store<1, B>(sum.load<1, B>(0, j0) - reduce_sum<0, B, B>(wi * dx), 0, j0);
        sum.store<1, B>(sum.load<1, B>(1, j0) - reduce_sum<0, B, B>(wi * dy), 1, j0);
        sum.store<1, B>(sum.load<1, B>(2, j0) - reduce_sum<0, B, B>(wi * dz), 2, j0);
      }
    });
    sum.store<1, B>(sum.load<1, B>(0, i0) + reshape<1, B>(ax), 0, i0);
    sum.store<1, B>(sum.load<1, B>(1, i0) + reshape<1, B>(ay), 1, i0);
    sum.store<1, B>(sum.load<1, B>(2, i0) + reshape<1, B>(az), 2, i0);
  }
  a.store(sum.load());
}
