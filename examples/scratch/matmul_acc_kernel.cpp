// C = A @ B for A: 256x512 bf16, B: 512x256 bf16, C: 256x256 f32, with K split
// into 4 blocks of 128: grid (i, j, k) = 2x2x4, k innermost and "arbitrary".
// The f32 accumulator is a scratch buffer ("scratch=1": the last parameter),
// which keeps its contents from one grid step to the next: zeroed at k == 0,
// written to C at the last k. Pallas equivalent: pallas_call(...,
// scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32)]) in
// test/difftest/pallas_kernels.py.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 128, BK = 128, BN = 128;

TUDA_GLOBAL(grid<2, 2, 4>, semantics<parallel, parallel, arbitrary>, scratch<1>)
void matmul_acc(Window<VmemRef<bf16, BM, BK>, i, k> x,
                Window<VmemRef<bf16, BK, BN>, k, j> y,
                Window<VmemRef<float, BM, BN>, i, j> o,
                VmemRef<float, BM, BN> acc) {
  if (program_id<2>() == 0)
    acc.store(full<float, BM, BN>(0.0f));
  auto sum = acc.load();
  acc.store(sum + matmul<BM, BK, BN>(x.load(), y.load()));
  if (program_id<2>() == num_programs<2>() - 1)
    o.store(acc.load());
}
