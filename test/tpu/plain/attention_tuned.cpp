// attention.cpp for speed: a step takes all queries of a head, in unrolled
// strips of 256; the weights are normalized after the product with v (128
// columns) instead of before it (2048), and 1 / sqrt(d) is part of the exponent.
// Not the same for huge values: up to 2048 weights are summed before the division,
// so that |v| from about 2e35 on can give inf where attention.cpp does not.
#include <tuda/tuda.h>
#include <utility>

using namespace tuda;

constexpr int BQ = 2048, SB = 256, K = 2048, D = 128;
// log2(e) / sqrt(128): exp(x / sqrt(d)) = exp2(x * kScale)
constexpr float kScale = float(1.4426950408889634 / 11.313708498984761);

using Block = Window<VmemRef<bf16, 1, BQ, D>, i, 0, 0>;

template <int R>
inline void strip(Block q, Block k, Block v, Block o) {
  auto s = matmul_nt<SB, D, K>(q.load<SB, D>(0, R, 0), k.load());
  auto e = tuda::exp2((s - row_max<SB, K>(s)) * kScale);
  auto pv = matmul<SB, K, D>(astype<bf16>(e), v.load());
  auto norm = 1.0f / row_sum_col<SB, K>(e);
  o.store<SB, D>(astype<bf16>(pv * broadcast_cols<D>(norm)), 0, R, 0);
}

template <int... I>
inline void strips(Block q, Block k, Block v, Block o,
                   std::integer_sequence<int, I...>) {
  (strip<I * SB>(q, k, v, o), ...);
}

TUDA_GLOBAL(grid<8>, semantics<parallel>)
void attention(Block q, Block k, Block v, Block o) {
  strips(q, k, v, o, std::make_integer_sequence<int, BQ / SB>{});
}
