// What --tuda-mosaic-tile-widen is fitted to: loops over chunks of rows and
// loops that carry tiles, over element types, tile shapes and chunk sizes.
//   -DKT=type -DKM -DKN: element type and tile, -DKC: rows per chunk (default
//   the whole tile), -DKREP: passes over the tile (chunk_*) or iterations in
//   all (carry_*), -DKTR: iterations per entry into the carrying loop,
//   -DKU: unroll factor of that loop. -DKINT for integer element types.
// build_widen.sh builds sets of these, variants.py times them.
#include <tuda/tuda.h>

#include <cstdint>

using namespace tuda;
#ifndef KT
#define KT float
#endif
#ifndef KM
#define KM 256
#endif
#ifndef KN
#define KN 256
#endif
#ifndef KC
#define KC KM
#endif
#ifndef KREP
#define KREP 512
#endif
#ifndef KTR
#define KTR KREP
#endif
#ifndef KU
#define KU 1
#endif
constexpr int M = KM, N = KN, C = KC, REP = KREP;
using B = VmemRef<KT, M, N>;
using W = Window<B, i, 0>;
#define KERNEL TUDA_KERNEL("grid=4", "semantics=parallel")
#define KERNEL_S TUDA_KERNEL("grid=4", "semantics=arbitrary", "scratch=1")
constexpr KT k1 = static_cast<KT>(1), k2 = static_cast<KT>(0.75f), k3 = static_cast<KT>(0.125f);

// ------------------------------------------------------------- row chunks
#define ROWS                      \
  for (int q = 0; q < REP; ++q)   \
    for (int r = 0; r < M; r += C)
#define AT(ref) load<C, N>(ref, r, 0)

#ifndef KBYTES
// 2 ops; 20 ops on 8 live tiles.
KERNEL void chunk_light(W a, W b, W o) { ROWS store<C, N>(o, AT(a) * AT(b) + k1, r, 0); }
KERNEL void chunk_wide(W x, W y, W o) {
  ROWS {
    auto u = AT(x), v = AT(y);
    auto a = u + v, b = u - v, c = u * v, d = a * b, e = b * c, f = c * a, g = d + e, h = e + f;
    store<C, N>(o, (a + b * c) * (d + e * f) + (g + h * a) * (b + d * h) + (c * g + f), r, 0);
  }
}
KERNEL void chunk_inplace(W a, W b, W o) {
  store(o, load(a));
  ROWS store<C, N>(o, AT(o) * AT(b) + AT(a), r, 0);
}
KERNEL_S void chunk_two_loops(W a, W b, W o, B s) {
  for (int q = 0; q < REP; ++q) {
    for (int r = 0; r < M; r += C) store<C, N>(s, AT(a) * AT(b) + k1, r, 0);
    for (int r = 0; r < M; r += C) store<C, N>(o, AT(s) * AT(b) + AT(a), r, 0);
  }
}
#else  // int8 rows computed in int32
KERNEL void chunk_widening(W a, W b, W o) {
  ROWS {
    auto x = astype<std::int32_t>(AT(a)), y = astype<std::int32_t>(AT(b));
    store<C, N>(o, astype<KT>((x * y >> 4) + x), r, 0);
  }
}
#endif

#ifndef KINT
KERNEL void chunk_heavy(W a, W b, W o) {
  ROWS {
    auto x = AT(a), y = AT(b);
    auto e = exp(x * static_cast<KT>(0.5f)), f = x * y + e, g = f * y - x, h = g * e + f;
    store<C, N>(o, h * g + e * y, r, 0);
  }
}
KERNEL void chunk_broadcasts(W a, W b, W o) {
  auto row = load<1, N>(b, 0, 0);
  ROWS {
    auto x = AT(a), y = AT(b);
    auto col = broadcast_cols<N>(extract<0, 0, C, 1, C, N>(y));
    store<C, N>(o, (x + broadcast_rows<C>(row)) * col + y, r, 0);
  }
}
KERNEL void chunk_row_sum(W a, W b, W o) {
  ROWS {
    auto x = AT(a), y = AT(b);
    store<C, N>(o, x * row_sum<C, N>(x * y) + y, r, 0);
  }
}
KERNEL void chunk_softmax(W a, W b, W o) {
  ROWS {
    auto x = AT(a);
    auto e = exp(x - row_max<C, N>(x));
    store<C, N>(o, e * (k1 / row_sum<C, N>(e)), r, 0);
  }
}
KERNEL void chunk_masked(W a, W b, W o) {
  store(o, load(b));
  ROWS {
    auto x = AT(a), y = AT(b);
    store_masked<C, N>(o, x * y + x, x > y, r, 0);
  }
}
#endif

// ---------------------------------------------------------- carried tiles
// carry_<c>_<i>: c tiles carried, i more used in the loop.
#ifndef KBYTES
#define R1(x) x
#define R2(x) x x
#define R4(x) R2(x) R2(x)
#define R8(x) R4(x) R4(x)
#define R16(x) R8(x) R8(x)
#define R32(x) R16(x) R16(x)
#define R64(x) R32(x) R32(x)
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define UNROLL(x) CAT(R, KU)(x)
#define CARRY(name, INIT, BODY, OUT)                      \
  KERNEL void name(W a, W b, W o) {                       \
    for (int q = 0; q < REP / KTR; ++q)                   \
      for (int r = 0; r < M; r += C) {                    \
        auto t = AT(a);                                   \
        INIT                                              \
        for (int k = 0; k < KTR / KU; ++k) { UNROLL(BODY) } \
        store<C, N>(o, OUT, r, 0);                        \
      }                                                   \
  }
#define Y auto y = AT(b);
#define U auto u = AT(b);
CARRY(carry_1_0, , t = t * k2 + k3;, t)
CARRY(carry_1_1, Y, t = t * y + k3;, t)
CARRY(carry_1_2, Y auto z = y * k2;, t = t * y + z;, t)
CARRY(carry_1_3, Y auto z = y * k2; auto w = y * k3;, t = (t * y + z) * w;, t)
CARRY(carry_2_0, U, t = t * u + k3; u = u * k2 + t;, t + u)
CARRY(carry_2_1, U auto y = u * k2;, t = t * u + y; u = u * k2 + t;, t + u)
CARRY(carry_3_0, U auto v = u * k2;, t = t * u + v; u = u * k2 + k3; v = v * k3 + t;, t + u + v)
CARRY(carry_long, Y, t = t * y + k3; t = t * k2 + y; t = t * y + k2; t = t * t + k3;, t)
#ifndef KINT
CARRY(carry_exp, Y, t = exp(t * k3) * y;, t)
CARRY(carry_div, Y, t = y / (t * t + k2);, t)
#endif
#endif
