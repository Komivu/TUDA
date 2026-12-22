// Index maps written on the parameter types (tuda::Window), for window.mlir.
#include <cstdint>
#include <tuda/tuda.h>

using namespace tuda;
using Tile8 = VmemRef<float, 8, 128>;

// The same kernel twice: index_map= string and Window types.
TUDA_KERNEL("grid=2x3", "semantics=parallel,arbitrary", "prefetch=1",
            "index_map=p0[j],i;0,j;i,0", "scratch=1")
void by_string(SmemRef<std::int32_t, 3> idx, Tile8 x, VmemRef<float, 8, 256> y,
               Tile8 o, Tile8 acc) {
  store(acc, load(x));
  store(o, load(acc) + load<8, 128>(y, 0, 0));
}

TUDA_KERNEL("grid=2x3", "semantics=parallel,arbitrary", "prefetch=1",
            "scratch=1")
void by_type(SmemRef<std::int32_t, 3> idx, Window<Tile8, p<0>[j], i> x,
             Window<VmemRef<float, 8, 256>, 0, j> y, Window<Tile8, i, 0> o,
             Tile8 acc) {
  store(acc, load(x));
  store(o, load(acc) + load<8, 128>(y, 0, 0));
}

// A windowed operand with no Window gets block index 0 in every dim; prefetch
// with a constant element; SMEM window.
TUDA_KERNEL("grid=4", "prefetch=1")
void mixed(SmemRef<std::int32_t, 4> idx, Window<Tile8, p<0>[3], 0> x,
           Tile8 y, Window<SmemRef<float, 2>, 1> s, Window<Tile8, i, 0> o) {
  store(o, load(x) + load(y) * sload(s, 0));
}

// Errors.
TUDA_KERNEL("grid=4", "index_map=i,0;i,0")
void both_forms(Window<Tile8, i, 0> x, Tile8 o) { store(o, load(x)); }

TUDA_KERNEL("grid=4")
void grid_out_of_range(Window<Tile8, j, 0> x, Tile8 o) { store(o, load(x)); }

TUDA_KERNEL("grid=4", "prefetch=1")
void prefetch_out_of_range(SmemRef<std::int32_t, 4> idx,
                           Window<Tile8, p<1>[i], 0> x, Tile8 o) {
  store(o, load(x));
}

TUDA_KERNEL("grid=4", "scratch=1")
void window_scratch(Window<Tile8, i, 0> x, Window<Tile8, i, 0> acc) {
  store(acc, load(x));
}
