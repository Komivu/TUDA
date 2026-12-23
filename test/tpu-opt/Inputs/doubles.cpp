// double literals and double arithmetic (see doubles.mlir).
#include <tuda/tuda.h>
using namespace tuda;
using B = Window<VmemRef<float, 8, 128>, i, 0>;

TUDA_KERNEL("grid=1")
void literals(B x, B o) {
  float half = 0.5, tenth = 0.1, third = 1.0 / 3;
  store(o, load(x) * full<float, 8, 128>(0.7) + tenth + half * third);
}

TUDA_KERNEL("grid=1")
void run_time(B x, B o) {
  float s = program_id<0>() * 0.1;
  store(o, load(x) * s);
}
