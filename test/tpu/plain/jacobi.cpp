// Eight Jacobi sweeps on an 8192x1024 grid: every point becomes the average of its
// four neighbours, the first and last rows and columns stay fixed.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int ROWS = 8192, COLS = 1024, BM = 256, SWEEPS = 8;
// A block is read with 8 more rows on each side: every sweep spoils one of them.
constexpr int BUF = BM + 2 * SWEEPS;

TUDA_GLOBAL(grid<32>, semantics<parallel>, scratch<1>)
void jacobi(AnyRef<float, ROWS, COLS> u, Window<VmemRef<float, BM, COLS>, i, 0> out,
            VmemRef<float, BUF, COLS> buf) {
  int first = program_id<0>() * BM;                    // first row of the block
  int start = min(max(first - SWEEPS, 0), ROWS - BUF); // first row of buf
  sync_copy(u.slice<BUF, COLS>(start, 0), buf);

  auto row = start + iota<BUF, COLS, 0>();
  auto col = iota<BUF, COLS, 1>();
  auto edge = (row == 0) | (row == ROWS - 1) | (col == 0) | (col == COLS - 1);
  auto x = buf.load();
  for (int s = 0; s < SWEEPS; ++s) {
    auto up = roll<0>(x, 1);
    auto down = roll<0>(x, BUF - 1);
    auto left = roll<1>(x, 1);
    auto right = roll<1>(x, COLS - 1);
    x = edge ? x : 0.25f * (up + down + left + right);
  }
  buf.store(x);
  out.store(buf.load<BM, COLS>(first - start, 0));
}
