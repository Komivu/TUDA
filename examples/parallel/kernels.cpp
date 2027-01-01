// The kernels behind strategies.py. Shapes are per device and come from -D flags,
// see SPECS there.
#include <tuda/tuda.h>

using namespace tuda;

// --- C = A @ B -----------------------------------------------------------------
// A: bf16 [MM_M, MM_K], B: bf16 [MM_K, MM_N], C: f32, so that partial sums of
// several devices can be added without rounding them first.
#ifndef MM_K
#define MM_K 1024
#endif
#ifndef MM_GM // MM_M / 512
#define MM_GM 2
#endif
#ifndef MM_GN // MM_N / 512
#define MM_GN 8
#endif
constexpr int kMB = 512, kNB = 512;

TUDA_GLOBAL(grid<MM_GM, MM_GN>, semantics<parallel, parallel>)
void mm(Window<VmemRef<bf16, kMB, MM_K>, i, 0> a, Window<VmemRef<bf16, MM_K, kNB>, 0, j> b,
        Window<VmemRef<float, kMB, kNB>, i, j> c) {
  c.store(matmul<kMB, MM_K, kNB>(a.load(), b.load()));
}

// --- Attention over a part of the keys -------------------------------------------
// q, k, v: bf16 [1, heads, rows, 128], the scale already in q. Returns the output for
// these keys together with the softmax sum l and maximum m, each 128 lanes wide, so
// that the results of several key blocks can be merged later.
#ifndef AT_H
#define AT_H 8
#endif
#ifndef AT_BQ // queries per step
#define AT_BQ 512
#endif
#ifndef AT_BK // keys per step
#define AT_BK 512
#endif
#ifndef AT_GQ
#define AT_GQ 1
#endif
#ifndef AT_GK
#define AT_GK 1
#endif

namespace attn {
constexpr int D = 128, LANES = 128;
using Q = Window<VmemRef<bf16, 1, 1, AT_BQ, D>, i, j, k, 0>;
using KV = Window<VmemRef<bf16, 1, 1, AT_BK, D>, i, j, l, 0>;
using Out = Window<VmemRef<float, 1, 1, AT_BQ, D>, i, j, k, 0>;
using State = VmemRef<float, AT_BQ, LANES>;
}  // namespace attn

TUDA_GLOBAL(grid<1, AT_H, AT_GQ, AT_GK>, semantics<parallel, parallel, parallel, arbitrary>,
            scratch<3>)
void attention_part(attn::Q q, attn::KV k, attn::KV v, attn::Out o, attn::Out l, attn::Out m,
                    attn::State top, attn::State sum, attn::State acc) {
  using namespace attn;
  if (program_id<3>() == 0) {
    top.store(full<float, AT_BQ, LANES>(-__builtin_inff()));
    sum.store(full<float, AT_BQ, LANES>(0.0f));
    acc.store(full<float, AT_BQ, D>(0.0f));
  }
  auto s = matmul_nt<AT_BQ, D, AT_BK>(q.load<AT_BQ, D>(0, 0, 0, 0), k.load<AT_BK, D>(0, 0, 0, 0));
  auto before = top.load();
  auto now = maximum(before, broadcast_cols<LANES>(row_max_col<AT_BQ, AT_BK>(s)));
  auto alpha = tuda::exp(before - now);
  auto p = tuda::exp(s - broadcast_cols<AT_BK>(row_max_col<AT_BQ, LANES>(now)));
  top.store(now);
  sum.store(alpha * sum.load() + broadcast_cols<LANES>(row_sum_col<AT_BQ, AT_BK>(p)));
  acc.store(acc.load() * alpha + matmul<AT_BQ, AT_BK, D>(astype<bf16>(p), v.load<AT_BK, D>(0, 0, 0, 0)));
  if (program_id<3>() == AT_GK - 1) {
    o.store<AT_BQ, D>(acc.load() * reciprocal(sum.load()), 0, 0, 0, 0);
    l.store<AT_BQ, LANES>(sum.load(), 0, 0, 0, 0);
    m.store<AT_BQ, LANES>(top.load(), 0, 0, 0, 0);
  }
}

// --- All-gather inside a kernel ---------------------------------------------------
// The ring of examples/jax_ops/all_gather_kernel.cpp (after the JAX authors'
// Pallas kernel) for any number of devices and shard size. Every device writes
// straight into the output buffers of its two neighbours with remote DMAs.
#ifndef AG_N
#define AG_N 8
#endif
#ifndef AG_R // rows per device
#define AG_R 128
#endif
#ifndef AG_C
#define AG_C 1024
#endif

namespace ring {
constexpr int kHalf = AG_R / 2;
using Shard = VmemRef<float, AG_R, AG_C>;
using Out = VmemRef<float, AG_N, AG_R, AG_C>;

inline int wrap(int x) { return x < 0 ? x + AG_N : x; }

// Lower half-slots travel to the right, upper ones to the left. Round I passes
// on what round I - 1 received.
template <int I>
inline void rounds(Out o, DmaSem send0, DmaSem send1, DmaSem recv0, DmaSem recv1, int me, int left,
                   int right) {
  if constexpr (I > 0) {
    int r = wrap(me - (I - 1)), l = (me + (I - 1)) % AG_N;
    remote_dma_wait(o.at<kHalf, AG_C>(r, kHalf, 0), o.at<kHalf, AG_C>(r, kHalf, 0), send1, recv1, right);
    remote_dma_wait(o.at<kHalf, AG_C>(l, 0, 0), o.at<kHalf, AG_C>(l, 0, 0), send0, recv0, left);
  }
  if constexpr (I < AG_N - 1) {
    int r = wrap(me - I), l = (me + I) % AG_N;
    remote_dma_start(o.at<kHalf, AG_C>(r, kHalf, 0), o.at<kHalf, AG_C>(r, kHalf, 0), send1, recv1, right);
    remote_dma_start(o.at<kHalf, AG_C>(l, 0, 0), o.at<kHalf, AG_C>(l, 0, 0), send0, recv0, left);
    rounds<I + 1>(o, send0, send1, recv0, recv1, me, left, right);
  }
}
}  // namespace ring

TUDA_GLOBAL(no_grid, scratch<4>)
void ring_all_gather(ring::Shard x, ring::Out o, DmaSem send0, DmaSem send1, DmaSem recv0, DmaSem recv1) {
  int me = static_cast<int>(static_cast<unsigned>(device_id()) % unsigned(AG_N));
  int left = ring::wrap(me - 1), right = (me + 1) % AG_N;
  dma_start(x, o[me], recv0);
  dma_wait(x, o[me], recv0);
  // Nobody may write into a neighbour before it has entered the kernel.
  Sem sem = barrier_semaphore();
  sem_signal(sem, 1, left);
  sem_signal(sem, 1, right);
  sem_wait(sem, 2);
  ring::rounds<0>(o, send0, send1, recv0, recv1, me, left, right);
}
