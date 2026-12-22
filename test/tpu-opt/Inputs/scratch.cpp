// Kernels for scratch.mlir: scratch operands (TUDA_KERNEL "scratch=N") and
// tuda::run_scoped.
#include <tuda/tuda.h>

using V = tuda::VmemRef<float, 8, 128>;
using S = tuda::SmemRef<int, 4>;

// Scratch accumulator carried across an "arbitrary" grid dimension.
TUDA_KERNEL("grid=2x4", "semantics=parallel,arbitrary", "index_map=i,0;i,0",
            "scratch=1")
void scratch_acc(V x, V o, V acc) {
  if (tuda::program_id<1>() == 0)
    tuda::store(acc, tuda::full<float, 8, 128>(0.0f));
  tuda::store(acc, tuda::load(acc) + tuda::load(x));
  tuda::store(o, tuda::load(acc));
}

// Two scratch operands, one in SMEM; no index_map (all blocks at 0).
TUDA_KERNEL("grid=1", "scratch=2")
void scratch_two(V x, V o, V a, S s) {
  tuda::store(a, tuda::load(x));
  tuda::store(o, tuda::load(a));
}

// Several buffers, a by-value capture, nesting, and run_scoped in a loop.
TUDA_KERNEL("grid=1")
void scoped_mix(V x, V o) {
  auto t = tuda::load(x);
  for (int i = 0; i < 3; ++i) {
    t = tuda::run_scoped<V, V>([=](V a, V b) {
      tuda::store(a, t);
      tuda::store(b, tuda::load(a) + t);
      return tuda::run_scoped<V>([&](V c) {
        tuda::store(c, tuda::load(b));
        return tuda::load(c);
      });
    });
  }
  tuda::store(o, t);
}

// --- errors -----------------------------------------------------------------
TUDA_KERNEL("grid=1", "scratch=3")
void too_much_scratch(V x, V o) { tuda::store(o, tuda::load(x)); }

TUDA_KERNEL("grid=4", "index_map=i,0;i,0;i,0", "scratch=1")
void scratch_with_index_map(V x, V o, V acc) {
  tuda::store(acc, tuda::load(x));
  tuda::store(o, tuda::load(acc));
}

TUDA_KERNEL("grid=1")
void bare_scoped_alloc(V x, V o) {
  V tmp = tuda::intrin::scoped_alloc<V>();
  tuda::store(tmp, tuda::load(x));
  tuda::store(o, tuda::load(tmp));
}
