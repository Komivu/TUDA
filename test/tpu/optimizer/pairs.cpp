// Pairs of kernels with the same math: <case>__naive as one would first write
// it, <case>__opt with one thing tuned by hand. The repeat loops only make the
// kernels long enough to time; every round computes something new. run.py times both; the ratio is what libtpu
// leaves on the table and what tuda-cc --kernel-opt should recover.
#include <tuda/tuda.h>
using namespace tuda;
constexpr int M = 256, N = 256, REP = 512;
using B = VmemRef<float, M, N>;
using W = Window<B, i, 0>;
using T = Tile<float, M, N>;
#define KERNEL TUDA_KERNEL("grid=8", "semantics=parallel")
#define KERNEL_S TUDA_KERNEL("grid=8", "semantics=arbitrary", "scratch=1")

// matmul into a zero accumulator, then add
KERNEL void mm_zero_acc__naive(W a, W b, W o) {
  T x = load(a), y = load(b) * (1.0f / N), t = x;
  for (int r = 0; r < REP; ++r) t = x + matmul<M, N, N>(t, y, full<float, M, N>(0.0f));
  store(o, t);
}
KERNEL void mm_zero_acc__opt(W a, W b, W o) {
  T x = load(a), y = load(b) * (1.0f / N), t = x;
  for (int r = 0; r < REP; ++r) t = matmul<M, N, N>(t, y, x);
  store(o, t);
}
// a @ transpose(b)
KERNEL void mm_transpose__naive(W a, W b, W o) {
  T x = load(a), y = load(b) * (1.0f / N), t = x;
  for (int r = 0; r < REP; ++r) t = matmul<M, N, N>(t, transpose<N, N>(y), x);
  store(o, t);
}
KERNEL void mm_transpose__opt(W a, W b, W o) {
  T x = load(a), y = load(b) * (1.0f / N), t = x;
  for (int r = 0; r < REP; ++r) t = matmul_nt<M, N, N>(t, y, x);
  store(o, t);
}
// VMEM scratch written, then read back in the same step
KERNEL_S void store_forward__naive(W a, W b, W o, B s) {
  T x = load(a), y = load(b);
  store(s, x);
  for (int r = 0; r < REP; ++r) { T t = load(s); store(s, t * y + x); }
  store(o, load(s));
}
KERNEL_S void store_forward__opt(W a, W b, W o, B s) {
  T x = load(a), y = load(b), t = x;
  for (int r = 0; r < REP; ++r) t = t * y + x;
  store(o, t);
}
// 8 rows at a time against the whole tile
KERNEL_S void row_loop__naive(W a, W b, W o, B s) {
  store(s, load(a));
  for (int k = 0; k < REP; ++k)
    for (int r = 0; r < M; r += 8)
      store<8, N>(s, load<8, N>(s, r, 0) * load<8, N>(b, r, 0) + 1.0f, r, 0);
  store(o, load(s));
}
KERNEL_S void row_loop__opt(W a, W b, W o, B s) {
  store(s, load(a));
  for (int k = 0; k < REP; ++k) store(s, load(s) * load(b) + 1.0f);
  store(o, load(s));
}
// loop-invariant exp in the loop
KERNEL void licm_exp__naive(W a, W b, W o) {
  T x = load(a), y = load(b), t = y;
  for (int r = 0; r < REP; ++r) t = t * 0.5f + exp(x);
  store(o, t);
}
KERNEL void licm_exp__opt(W a, W b, W o) {
  T x = load(a), y = load(b), t = y, e = exp(x);
  for (int r = 0; r < REP; ++r) t = t * 0.5f + e;
  store(o, t);
}
// the same load repeated across stores to another buffer
KERNEL_S void reload__naive(W a, W b, W o, B s) {
  T t = load(b);
  for (int r = 0; r < REP; ++r) { t = t * load(a) + load(a); store(s, t); t = t - load(a); }
  store(o, t + load(s));
}
KERNEL_S void reload__opt(W a, W b, W o, B s) {
  T t = load(b), x = load(a), last = t;
  for (int r = 0; r < REP; ++r) { t = t * x + x; last = t; t = t - x; }
  store(o, t + last);
}
KERNEL void div_const__naive(W a, W b, W o) {
  T t = load(a), y = load(b);
  for (int r = 0; r < REP; ++r) t = t / 4.0f + y;
  store(o, t);
}
KERNEL void div_const__opt(W a, W b, W o) {
  T t = load(a), y = load(b);
  for (int r = 0; r < REP; ++r) t = t * 0.25f + y;
  store(o, t);
}
KERNEL void pow2__naive(W a, W b, W o) {
  T t = load(a), y = load(b);
  for (int r = 0; r < REP; ++r) t = pow(t, T(full<float, M, N>(2.0f))) * 0.1f + y;
  store(o, t);
}
KERNEL void pow2__opt(W a, W b, W o) {
  T t = load(a), y = load(b);
  for (int r = 0; r < REP; ++r) t = t * t * 0.1f + y;
  store(o, t);
}
KERNEL_S void dead_store__naive(W a, W b, W o, B s) {
  T t = load(a), y = load(b);
  for (int r = 0; r < REP; ++r) { t = t * y + 1.0f; store(s, t); }
  store(o, t);
}
KERNEL_S void dead_store__opt(W a, W b, W o, B s) {
  T t = load(a), y = load(b);
  for (int r = 0; r < REP; ++r) t = t * y + 1.0f;
  store(o, t);
}
// constant trip count: loop against unrolled
KERNEL void unroll__naive(W a, W b, W o) {
  T t = load(a), y = load(b);
  for (int k = 0; k < 64; ++k) { for (int r = 0; r < 8; ++r) t = t * y + 1.0f; }
  store(o, t);
}
KERNEL void unroll__opt(W a, W b, W o) {
  T t = load(a), y = load(b);
  for (int k = 0; k < 64; ++k) {
  t = t * y + 1.0f; t = t * y + 1.0f; t = t * y + 1.0f; t = t * y + 1.0f;
  t = t * y + 1.0f; t = t * y + 1.0f; t = t * y + 1.0f; t = t * y + 1.0f; }
  store(o, t);
}
KERNEL void peel__naive(W a, W b, W o) {
  T x = load(a), y = load(b), t = full<float, M, N>(0.0f);
  for (int r = 0; r < REP; ++r) { if (r == 0) t = x; else t = t * y + x; }
  store(o, t);
}
KERNEL void peel__opt(W a, W b, W o) {
  T x = load(a), y = load(b), t = x;
  for (int r = 1; r < REP; ++r) t = t * y + x;
  store(o, t);
}
KERNEL void rsqrt__naive(W a, W b, W o) {
  T t = load(a), y = load(b);
  for (int r = 0; r < REP; ++r) t = 1.0f / sqrt(t * t + 1.0f) + y;
  store(o, t);
}
KERNEL void rsqrt__opt(W a, W b, W o) {
  T t = load(a), y = load(b);
  for (int r = 0; r < REP; ++r) t = rsqrt(t * t + 1.0f) + y;
  store(o, t);
}
// the host's dispatch floor: a kernel that does almost nothing
KERNEL void floor__naive(W a, W b, W o) { store(o, load(a)); }
KERNEL void floor__opt(W a, W b, W o) { store(o, load(a)); }
// HBM streaming: blocking copies against a software pipeline
constexpr int PM = 2048;
using A = AnyRef<float, PM, N>;
TUDA_KERNEL("grid=none") void hbm_stream__naive(A x, A y, A o) {
  run_scoped<B, B, B>([&](B xb, B yb, B ob) {
    for (int k = 0; k < 32; ++k) for (int s = 0; s < PM / M; ++s) {
      sync_copy(slice<M, N>(x, s * M, 0), xb);
      sync_copy(slice<M, N>(y, s * M, 0), yb);
      store(ob, load(xb) * load(yb) + 1.0f);
      sync_copy(ob, slice<M, N>(o, s * M, 0));
    }
  });
}
TUDA_KERNEL("grid=none") void hbm_stream__opt(A x, A y, A o) {
  for (int k = 0; k < 32; ++k) emit_pipeline<PM / M, M, 3, 3>(x, y, o, [](auto p, auto q) { return p * q + 1.0f; });
}
