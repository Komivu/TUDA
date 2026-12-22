// tuda::run_scoped (Pallas pl.run_scoped): a VMEM buffer that exists only
// while the lambda runs. Two forms, for 32x128 f32 in 8x128 blocks:
//   scoped      the body stores the result itself and returns nothing;
//   scoped_ret  the body returns a Tile, which run_scoped hands back.
// Both compute o = 2 * x + x through the scoped buffer.
#include <tuda/tuda.h>

using namespace tuda;

using Block = VmemRef<float, 8, 128>;
using Rows = Window<Block, i, 0>;

TUDA_GLOBAL(grid<4>, semantics<parallel>)
void scoped(Rows x, Rows o) {
  run_scoped<Block>([&](Block tmp) {
    tmp.store(x.load() * 2.0f);
    o.store(tmp.load() + x.load());
  });
}

TUDA_GLOBAL(grid<4>, semantics<parallel>)
void scoped_ret(Rows x, Rows o) {
  auto r = run_scoped<Block>([&](Block tmp) {
    tmp.store(x.load() * 2.0f);
    return tmp.load() + x.load();
  });
  o.store(r);
}
