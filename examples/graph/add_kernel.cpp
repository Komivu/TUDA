// z = x + y over 256x256 f32 arrays, as 128x128 blocks over a 2x2 grid: the
// vector_add of examples/vector_add at the shape of matmul_bf16's output, so
// the two kernels chain in one graph (see host_graph_main.cpp).
#include <tuda/tuda.h>

using Tile = tuda::Window<tuda::VmemRef<float, 128, 128>, tuda::i, tuda::j>;

TUDA_GLOBAL(tuda::grid<2, 2>, tuda::semantics<tuda::parallel, tuda::parallel>)
void add_256(Tile x, Tile y, Tile z) {
  z.store(x.load() + y.load());
}
