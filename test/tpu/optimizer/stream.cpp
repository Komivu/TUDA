// HBM streaming o[s] = body(x[s], y[s]) over blocks of ST_M rows, written in
// every way the compiler or a person could schedule the copies. stream.sh
// builds them for several block sizes and amounts of work per block.
#include <tuda/tuda.h>
using namespace tuda;
#ifndef ST_M
#define ST_M 256
#endif
#ifndef ST_W
#define ST_W 1
#endif
constexpr int M = ST_M, N = 256, R = 65536, G = R / M;
using A = AnyRef<float, R, N>;
using B = VmemRef<float, M, N>;
using T = Tile<float, M, N>;
struct Body {
  T operator()(T p, T q) const {
    T t = p * q + 1.0f;
    for (int w = 1; w < ST_W; ++w) t = t * q + 1.0f;
    return t;
  }
};
TUDA_KERNEL("grid=none") void naive(A x, A y, A o) {
  run_scoped<B, B, B>([&](B xb, B yb, B ob) {
    for (int s = 0; s < G; ++s) {
      sync_copy(slice<M, N>(x, s * M, 0), xb);
      sync_copy(slice<M, N>(y, s * M, 0), yb);
      store(ob, Body()(load(xb), load(yb)));
      sync_copy(ob, slice<M, N>(o, s * M, 0));
    }
  });
}
// the two reads together
TUDA_KERNEL("grid=none") void split(A x, A y, A o) {
  run_scoped<B, B, B, DmaSem, DmaSem>([&](B xb, B yb, B ob, DmaSem xs, DmaSem ys) {
    for (int s = 0; s < G; ++s) {
      dma_start(slice<M, N>(x, s * M, 0), xb, xs);
      dma_start(slice<M, N>(y, s * M, 0), yb, ys);
      dma_wait(slice<M, N>(x, s * M, 0), xb, xs);
      dma_wait(slice<M, N>(y, s * M, 0), yb, ys);
      store(ob, Body()(load(xb), load(yb)));
      sync_copy(ob, slice<M, N>(o, s * M, 0));
    }
  });
}
TUDA_KERNEL("grid=none") void pipe2(A x, A y, A o) { emit_pipeline<G, M, 2, 2>(x, y, o, Body()); }
TUDA_KERNEL("grid=none") void pipe3(A x, A y, A o) { emit_pipeline<G, M, 3, 3>(x, y, o, Body()); }
TUDA_KERNEL("grid=none") void pipe4(A x, A y, A o) { emit_pipeline<G, M, 4, 4>(x, y, o, Body()); }
using W = Window<B, i, 0>;
constexpr int kGrid = G;
#define ST_STR_(x) #x
#define ST_STR(x) ST_STR_(x)
TUDA_KERNEL("grid=" ST_STR(ST_G)) void window(W x, W y, W o) { store(o, Body()(load(x), load(y))); }
