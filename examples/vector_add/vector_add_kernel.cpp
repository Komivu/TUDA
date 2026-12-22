// z = x + y over 32x128 f32 arrays, as four 8x128 blocks (grid=4).
// Pallas equivalent:
//   pl.pallas_call(lambda x, y, o: o.__setitem__(..., x[...] + y[...]),
//                  grid=(4,), in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))] * 2,
//                  out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)))
#include <tuda/tuda.h>

// Block i of rows: an 8x128 VMEM window at block index (i, 0), the C++ form of
// Pallas `lambda i: (i, 0)`.
using Rows = tuda::Window<tuda::VmemRef<float, 8, 128>, tuda::i, 0>;

TUDA_GLOBAL(tuda::grid<4>, tuda::semantics<tuda::parallel>)
void vector_add(Rows x, Rows y, Rows z) {
  z.store(x.load() + y.load());
}
