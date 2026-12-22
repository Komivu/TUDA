// The same kernels in both spellings: compiled with -DTUDA_TEMPLATE_FORM the
// attributes are TUDA_GLOBAL template types, otherwise TUDA_KERNEL strings.
// CTest (frontend.spelling.*) compiles each kernel both ways with tuda-cc
// and requires identical Mosaic.
#include <cstdint>
#include <tuda/tuda.h>

using namespace tuda;

#ifdef TUDA_TEMPLATE_FORM
#define KERNEL_ATTRS(strings, types) TUDA_GLOBAL types
#else
#define KERNEL_ATTRS(strings, types) TUDA_KERNEL strings
#endif

using Rows = Window<VmemRef<float, 8, 128>, i, 0>;
using Block = Window<VmemRef<float, 128, 128>, i, j>;

KERNEL_ATTRS(("grid=4", "semantics=parallel"),
             (tuda::grid<4>, tuda::semantics<tuda::parallel>))
void vector_add(Rows x, Rows y, Rows z) { store(z, load(x) + load(y)); }

KERNEL_ATTRS(("grid=2x2", "semantics=parallel,parallel", "alias=0:0"),
             (tuda::grid<2, 2>, tuda::semantics<tuda::parallel, tuda::parallel>,
              tuda::alias<0, 0>))
void accumulate(Block acc, Block x, Block out) {
  store(out, load(acc) + load(x));
}

// Two alias pairs written as two tuda::alias<> next to each other.
KERNEL_ATTRS(("grid=2x2", "alias=0:1,1:0"),
             (grid<2, 2>, alias<0, 1>, alias<1, 0>))
void swap_add(Block a, Block b, Block x, Block y) {
  store(x, load(b) + load(a));
  store(y, load(a) - load(b));
}

KERNEL_ATTRS(("grid=4", "semantics=arbitrary", "prefetch=1", "scratch=1",
              "core=tc"),
             (tuda::grid<4>, tuda::semantics<tuda::arbitrary>,
              tuda::prefetch<1>, tuda::scratch<1>, tuda::core_tc))
void prefetch_gather(SmemRef<std::int32_t, 4> idx,
                     Window<VmemRef<float, 8, 128>, p<0>[i], 0> x,
                     Window<VmemRef<float, 8, 128>, i, 0> o,
                     SmemRef<std::int32_t, 1> cnt) {
  int s = sload(idx, program_id<0>());
  sstore(cnt, s + 1, 0);
  store(o, load(x) * full<float, 8, 128>(static_cast<float>(sload(cnt, 0))));
}

KERNEL_ATTRS(("grid=1", "semantics=arbitrary", "synchronous=1,2"),
             (tuda::grid<1>, tuda::semantics<tuda::arbitrary>,
              tuda::synchronous<1, 2>))
void smem_scale(Window<SmemRef<float, 4>, 0> a,
                Window<VmemRef<float, 8, 128>, 0, 0> x,
                Window<VmemRef<float, 8, 128>, 0, 0> o) {
  store(o, load(x) * full<float, 8, 128>(sload(a, 1)));
}

KERNEL_ATTRS(("grid=none"), (tuda::no_grid))
void whole_exp(VmemRef<float, 8, 128> x, VmemRef<float, 8, 128> y) {
  store(y, exp(load(x)));
}

// A run-time grid extent (Pallas grid from a traced value).
KERNEL_ATTRS(("grid=4x?", "semantics=parallel,arbitrary", "prefetch=1"),
             (tuda::grid<4, tuda::dyn>,
              tuda::semantics<tuda::parallel, tuda::arbitrary>,
              tuda::prefetch<1>))
void dynamic_steps(SmemRef<std::int32_t, 8> s,
                   Window<VmemRef<float, 128, 256>, i, 0> x,
                   Window<VmemRef<float, 256, 128>, 0, i> y) {
  sstore(s, num_programs<1>(), 0);
  store(y, transpose<128, 256>(load(x)));
}
