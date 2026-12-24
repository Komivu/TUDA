// Eight Jacobi sweeps on an 8192x1024 grid, tuned: own DMAs with three buffers, blocks of
// 512 rows, and sweeps that go from one buffer to another and back. The rows above and
// below come from loads at rows - 1 and + 1; for the columns left and right the lane that
// comes from the next 128-column strip is put in place first, then one rotation is enough.
#include <tuda/tuda.h>

#include <utility>

using namespace tuda;

constexpr int ROWS = 8192, COLS = 1024, BM = 512, SWEEPS = 8, BLOCKS = ROWS / BM;
// A block is read with 8 more rows on each side: every sweep spoils one of them.
constexpr int BUF = BM + 2 * SWEEPS;
// 8 rows of padding above and below, which a sweep reads but nothing depends on.
constexpr int PAD = 8, SLOTS = 3, STRIPS = COLS / 128;

using Grid = AnyRef<float, ROWS, COLS>;
using Buffer = VmemRef<float, BUF + 2 * PAD, COLS>;
using Buffers = VmemRef<float, SLOTS, BUF + 2 * PAD, COLS>;
using Sems = DmaSemArray<SLOTS>;

// f(0), f(1), ... f(N - 1) with constant arguments: a loop unrolled in full.
template <class F, int... K> inline void repeat_(F &f, std::integer_sequence<int, K...>) {
  (f(std::integral_constant<int, K>{}), ...);
}
template <int N, class F> inline void repeat(F f) {
  repeat_(f, std::make_integer_sequence<int, N>{});
}

inline int first_row(int b) { return min(max(b * BM - SWEEPS, 0), ROWS - BUF); }
inline int slot(int b) { return static_cast<int>(static_cast<unsigned>(b) % SLOTS); }

inline void sweep(Buffer from, Buffer to) {
  repeat<STRIPS>([&](auto strip) {
    constexpr int S = decltype(strip)::value, C = 128 * S;
    constexpr int PREV = S > 0 ? C - 128 : C, NEXT = S < STRIPS - 1 ? C + 128 : C;
    auto lane = iota<BUF, 128, 1>();
    auto x = from.load<BUF, 128>(PAD, C);
    auto left = roll<1>(lane == 127 ? from.load<BUF, 128>(PAD, PREV) : x, 1);
    auto right = roll<1>(lane == 0 ? from.load<BUF, 128>(PAD, NEXT) : x, 127);
    auto up = from.load<BUF, 128>(PAD - 1, C);
    auto down = from.load<BUF, 128>(PAD + 1, C);
    auto average = 0.25f * (up + down + left + right);
    // The first and last columns stay fixed.
    if constexpr (S == 0)
      to.store<BUF, 128>(lane == 0 ? x : average, PAD, C);
    else if constexpr (S == STRIPS - 1)
      to.store<BUF, 128>(lane == 127 ? x : average, PAD, C);
    else
      to.store<BUF, 128>(average, PAD, C);
  });
}

TUDA_GLOBAL(no_grid)
void jacobi(Grid u, Grid out) {
  run_scoped<Buffers, Buffer, Sems, Sems>([&](Buffers bufs, Buffer tmp, Sems read, Sems written) {
    auto start_read = [&](int b) {
      dma_start(slice<BUF, COLS>(u, first_row(b), 0), at<BUF, COLS>(bufs, slot(b), PAD, 0),
                at(read, slot(b)));
    };
    auto wait_written = [&](int b) {
      dma_wait(at<BM, COLS>(bufs, slot(b), PAD + b * BM - first_row(b), 0),
               slice<BM, COLS>(out, b * BM, 0), at(written, slot(b)));
    };
    for (int b = 0; b < SLOTS - 1; ++b)
      start_read(b);
    for (int b = 0; b < BLOCKS; ++b) {
      auto x = at(bufs, slot(b));
      dma_wait(slice<BUF, COLS>(u, first_row(b), 0), at<BUF, COLS>(bufs, slot(b), PAD, 0),
               at(read, slot(b)));
      // The first and last rows of the grid stay fixed: they are written back after every
      // sweep. In the other blocks these stores go to the padding.
      auto top = x.load<1, COLS>(PAD, 0);
      auto bottom = x.load<1, COLS>(PAD + BUF - 1, 0);
      int top_row = b == 0 ? PAD : 0;
      int bottom_row = b == BLOCKS - 1 ? PAD + BUF - 1 : PAD + BUF;
      auto fix_rows = [&](Buffer to) {
        to.store<1, COLS>(top, top_row, 0);
        to.store<1, COLS>(bottom, bottom_row, 0);
      };
      repeat<SWEEPS / 2>([&](auto) {
        sweep(x, tmp);
        fix_rows(tmp);
        sweep(tmp, x);
        fix_rows(x);
      });
      dma_start(at<BM, COLS>(bufs, slot(b), PAD + b * BM - first_row(b), 0),
                slice<BM, COLS>(out, b * BM, 0), at(written, slot(b)));
      if (b > 0)
        wait_written(b - 1);
      if (b + SLOTS - 1 < BLOCKS)
        start_read(b + SLOTS - 1);
    }
    wait_written(BLOCKS - 1);
  });
}
