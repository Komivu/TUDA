// Kernels tpu-opt must reject with a clear message (see errors.mlir).
#include <tuda/tuda.h>
using namespace tuda;
using F = Tile<float, 8, 128>;

void undefined_helper(F &);
TUDA_KERNEL("grid=1", "index_map=0,0;0,0")
void calls_undefined(VmemRef<float, 8, 128> x, VmemRef<float, 8, 128> o) {
  F a = load(x);
  undefined_helper(a);
  store(o, a);
}

TUDA_KERNEL("grid=1", "index_map=0,0;0,0;0,0")
void bad_grid_dim(VmemRef<float, 8, 128> x, VmemRef<float, 8, 128> y,
                  VmemRef<float, 8, 128> o) {
  store(o, load(x) + load(y) * (float)program_id<1>());
}

TUDA_INDEX_MAP BlockIndex<2> one_arg_map(int i) { return BlockIndex<2>{i, 0}; }
TUDA_KERNEL("grid=2x2")
void bad_map(Window<VmemRef<float, 8, 128>, &one_arg_map> x,
             Window<VmemRef<float, 8, 128>, i, j> o) {
  store(o, load(x));
}
