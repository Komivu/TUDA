// What a loop over tiles costs: carried tiles, unrolling, chunk sizes.
// -DKM -DKN: tile, -DKREP: iterations, -DKU: unroll factor, -DKC: chunk rows.
#include <tuda/tuda.h>
using namespace tuda;
#ifndef KM
#define KM 256
#endif
#ifndef KN
#define KN 256
#endif
#ifndef KREP
#define KREP 512
#endif
#ifndef KU
#define KU 1
#endif
#ifndef KC
#define KC 8
#endif
constexpr int M = KM, N = KN, REP = KREP, U = KU, C = KC;
using B = VmemRef<float, M, N>;
using W = Window<B, i, 0>;
using T = Tile<float, M, N>;
#define KERNEL TUDA_KERNEL("grid=8", "semantics=parallel")
#define KERNEL_S(n) TUDA_KERNEL("grid=8", "semantics=arbitrary", "scratch=" #n)
#define R1(x) x
#define R2(x) x x
#define R4(x) R2(x) R2(x)
#define R8(x) R4(x) R4(x)
#define R16(x) R8(x) R8(x)
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define UNROLL(x) CAT(R, KU)(x)

// one tile carried in SSA, body unrolled U times
KERNEL void carry_ssa(W a, W b, W o) {
  T t = load(a), y = load(b);
  for (int r = 0; r < REP / U; ++r) { UNROLL(t = t * y + 1.0f;) }
  store(o, t);
}
// the same, carried in a VMEM scratch buffer
KERNEL_S(1) void carry_mem(W a, W b, W o, B s) {
  T y = load(b);
  store(s, load(a));
  for (int r = 0; r < REP / U; ++r) { T t = load(s); UNROLL(t = t * y + 1.0f;) store(s, t); }
  store(o, load(s));
}
// both the carried tile and the invariant one read from memory each iteration
KERNEL_S(1) void carry_mem2(W a, W b, W o, B s) {
  store(s, load(a));
  for (int r = 0; r < REP / U; ++r) { T t = load(s), y = load(b); UNROLL(t = t * y + 1.0f;) store(s, t); }
  store(o, load(s));
}
// the iterations inside, chunks of C rows outside: everything stays in registers
KERNEL void carry_xchg(W a, W b, W o) {
  for (int c = 0; c < M; c += C) {
    auto t = load<C, N>(a, c, 0), y = load<C, N>(b, c, 0);
    for (int r = 0; r < REP / U; ++r) { UNROLL(t = t * y + 1.0f;) }
    store<C, N>(o, t, c, 0);
  }
}
// two tiles carried
KERNEL void carry2_ssa(W a, W b, W o) {
  T t = load(a), y = load(b), z = y;
  for (int r = 0; r < REP / U; ++r) { UNROLL(t = t * z + 1.0f; z = z * t + 0.5f;) }
  store(o, t + z);
}
KERNEL_S(2) void carry2_mem(W a, W b, W o, B s, B s2) {
  store(s, load(a)); store(s2, load(b));
  for (int r = 0; r < REP / U; ++r) { T t = load(s), z = load(s2); UNROLL(t = t * z + 1.0f; z = z * t + 0.5f;) store(s, t); store(s2, z); }
  store(o, load(s) + load(s2));
}
// row chunks of C rows: 3-op body (light) and 8-op body with exp (heavy)
KERNEL void chunk_light(W a, W b, W o) {
  for (int k = 0; k < REP; ++k)
    for (int r = 0; r < M; r += C) store<C, N>(o, load<C, N>(a, r, 0) * load<C, N>(b, r, 0) + 1.0f, r, 0);
}
KERNEL void chunk_heavy(W a, W b, W o) {
  for (int k = 0; k < REP; ++k)
    for (int r = 0; r < M; r += C) {
      auto x = load<C, N>(a, r, 0), y = load<C, N>(b, r, 0);
      auto e = exp(x * 0.5f), f = x * y + e, g = f * y - x, h = g * e + f;
      store<C, N>(o, h * g + e * y, r, 0);
    }
}
// the loop body depends on a matmul (MXU bound), acc carried
KERNEL void mm_ssa(W a, W b, W o) {
  T x = load(a), y = load(b), acc = full<float, M, N>(0.0f);
  for (int r = 0; r < REP; ++r) acc = matmul<M, N, N>(x, y, acc);
  store(o, acc);
}
KERNEL_S(1) void mm_mem(W a, W b, W o, B s) {
  T x = load(a), y = load(b);
  store(s, T(full<float, M, N>(0.0f)));
  for (int r = 0; r < REP; ++r) store(s, matmul<M, N, N>(x, y, load(s)));
  store(o, load(s));
}
