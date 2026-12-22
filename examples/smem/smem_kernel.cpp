// Scalar prefetch and SMEM reads/writes.
//
//   prefetch_gather  Pallas PrefetchScalarGridSpec(num_scalar_prefetch=1):
//                    idx (4 x int32) is in SMEM before the grid starts; step i
//                    reads input block idx[i] (tuda::p<0>[tuda::i], 0) and the
//                    body reads idx[i] too. A scratch SMEM counter is written
//                    and read back: o = x[idx[i]] * (idx[i] + 1).
//   smem_scale       an SMEM block operand (Pallas memory_space=SMEM):
//                    o = x * a[1]. Both VMEM blocks cover the whole array at
//                    index 0, so Pallas single-buffers them; "synchronous=1,2"
//                    says the same.
#include <cstdint>
#include <tuda/tuda.h>

using namespace tuda;

using Block = VmemRef<float, 8, 128>;

TUDA_GLOBAL(grid<4>, semantics<arbitrary>, prefetch<1>, scratch<1>)
void prefetch_gather(SmemRef<std::int32_t, 4> idx, Window<Block, p<0>[i], 0> x,
                     Window<Block, i, 0> o,
                     SmemRef<std::int32_t, 1> cnt) {
  int s = idx[program_id<0>()];
  cnt.store(s + 1, 0);
  o.store(x.load() * static_cast<float>(cnt[0]));
}

TUDA_GLOBAL(grid<1>, semantics<arbitrary>, synchronous<1, 2>)
void smem_scale(Window<SmemRef<float, 4>, 0> a, Window<Block, 0, 0> x,
                Window<Block, 0, 0> o) {
  o.store(x.load() * a[1]);
}
