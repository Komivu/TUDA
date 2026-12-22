// Dynamic slicing (Pallas pl.ds), masks and N-D blocks.
//
//   dyn_slice  the whole 32x128 input stays in VMEM; step i reads rows
//              [8i, 8i + 8) (x_ref[pl.ds(i * 8, 8), :]) and writes three
//              8-row pieces of its 24-row output block: the rows as they are,
//              the rows + 1 only in lanes < 64 (a masked store,
//              pltpu.store(..., mask=)), and the rows with lanes >= 32 zeroed
//              (jnp.where on a lane iota).
//   nd_block   4-D blocks (1, 2, 16, 128): o[0, 0] = 2 * x[0, 0] and
//              o[0, 1, 8:16] = x[0, 1, 0:8].
#include <tuda/tuda.h>

using namespace tuda;

TUDA_GLOBAL(grid<2>, semantics<arbitrary>, synchronous<0>)
void dyn_slice(Window<VmemRef<float, 32, 128>, 0, 0> x,
               Window<VmemRef<float, 24, 128>, i, 0> o) {
  auto v = x.load<8, 128>(program_id<0>() * 8, 0);
  o.store<8, 128>(v, 0, 0);
  auto lane = iota<8, 128, 1>();
  o.store_masked<8, 128>(v + 1.0f, lane < 64, 8, 0);
  o.store<8, 128>(lane < 32 ? v : full<float, 8, 128>(0.0f), 16, 0);
}

using Block4 = Window<VmemRef<float, 1, 2, 16, 128>, i, 0, 0, 0>;

TUDA_GLOBAL(grid<2>, semantics<arbitrary>)
void nd_block(Block4 x, Block4 o) {
  auto v = x.load<16, 128>(0, 0, 0, 0);
  o.store<16, 128>(v * 2.0f, 0, 0, 0, 0);
  o.store<8, 128>(x.load<8, 128>(0, 1, 0, 0), 0, 1, 8, 0);
}
