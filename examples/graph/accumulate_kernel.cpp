// acc + x over 256x256 f32, written back into acc's buffer: operand 0 and
// result 0 share one HBM buffer (Pallas input_output_aliases={0: 0}).
#include <tuda/tuda.h>

using Tile = tuda::Window<tuda::VmemRef<float, 128, 128>, tuda::i, tuda::j>;

TUDA_GLOBAL(tuda::grid<2, 2>, tuda::semantics<tuda::parallel, tuda::parallel>,
            tuda::alias<0, 0>)
void accumulate(Tile acc, Tile x, Tile out) {
  out.store(acc.load() + x.load());
}
