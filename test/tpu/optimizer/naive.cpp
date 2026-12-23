// Small kernels as a first version is often written: rows in the 8s the
// hardware wants, one blocking copy after the other, everything inside the
// loop. <case>__naive is that version, <case>__opt a hand-tuned one with the
// same results. Operands: f32[32768,512] x 2 -> f32[32768,512].
#include <tuda/tuda.h>
using namespace tuda;
constexpr int N = 512, S = 32768, M = 256, G = S / M;
using B = VmemRef<float, M, N>;
using W = Window<B, i, 0>;
using T = Tile<float, M, N>;
using Row8 = Tile<float, 8, N>;
using A = AnyRef<float, S, N>;
#define KERNEL TUDA_KERNEL("grid=128", "semantics=parallel")
#define WHOLE TUDA_KERNEL("grid=none")

// silu(x) * y + x, copied by hand
template <class V> V gate(V x, V y) { return x / (1.0f + exp(-x)) * y + x; }
WHOLE void stream_gate__naive(A x, A y, A o) {
  run_scoped<B, B, B>([&](B xb, B yb, B ob) {
    for (int s = 0; s < G; ++s) {
      sync_copy(slice<M, N>(x, s * M, 0), xb);
      sync_copy(slice<M, N>(y, s * M, 0), yb);
      for (int r = 0; r < M; r += 8)
        store<8, N>(ob, gate(load<8, N>(xb, r, 0), load<8, N>(yb, r, 0)), r, 0);
      sync_copy(ob, slice<M, N>(o, s * M, 0));
    }
  });
}
WHOLE void stream_gate__opt(A x, A y, A o) {
  emit_pipeline<G, M, 3, 3>(x, y, o, [](auto a, auto b) { return gate(a, b); });
}

// in place: one buffer, read, changed, written back
WHOLE void inplace__naive(A x, A y, A o) {
  run_scoped<B>([&](B b) {
    for (int s = 0; s < G; ++s) {
      sync_copy(slice<M, N>(x, s * M, 0), b);
      store(b, load(b) * 0.5f + 1.0f);
      sync_copy(b, slice<M, N>(o, s * M, 0));
    }
  });
}
WHOLE void inplace__opt(A x, A y, A o) {
  emit_pipeline<G, M, 3>(x, o, [](auto a) { return a * 0.5f + 1.0f; });
}

// an explicit Euler integration, with the first step treated on its own
KERNEL void euler__naive(W x, W y, W o) {
  T u = load(x), v = load(y);
  for (int k = 0; k < 24; ++k) {
    T rate = exp(-v) * 0.1f;
    if (k == 0) u = u + rate * 0.5f;
    else u = u + rate * (v - u);
  }
  store(o, u);
}
KERNEL void euler__opt(W x, W y, W o) {
  for (int c = 0; c < M; c += 32) {
    auto u = load<32, N>(x, c, 0), v = load<32, N>(y, c, 0);
    auto q = exp(-v) * 0.1f;
    u = u + q * 0.5f;
#define STEP u = u + q * (v - u);
#define STEP4 STEP STEP STEP STEP
    STEP4 STEP4 STEP4 STEP4 STEP4 STEP STEP STEP
    store<32, N>(o, u, c, 0);
  }
}

// Newton iterations for 1 / sqrt(x^2 + 1), 8 rows at a time
KERNEL void newton__naive(W x, W y, W o) {
  for (int r = 0; r < M; r += 8) {
    Row8 a = load<8, N>(x, r, 0) * load<8, N>(x, r, 0) + 1.0f;
    Row8 g = full<float, 8, N>(0.5f);
    for (int k = 0; k < 12; ++k) g = g * (1.5f - 0.5f * a * g * g);
    store<8, N>(o, g + load<8, N>(y, r, 0), r, 0);
  }
}
KERNEL void newton__opt(W x, W y, W o) {
  T a = load(x) * load(x) + 1.0f, g = full<float, M, N>(0.5f);
#define NEWTON g = g * (1.5f - 0.5f * a * g * g);
  NEWTON NEWTON NEWTON NEWTON NEWTON NEWTON
  NEWTON NEWTON NEWTON NEWTON NEWTON NEWTON
  store(o, g + load(y));
}

// layer norm, 8 rows at a time
KERNEL void layernorm__naive(W x, W y, W o) {
  for (int r = 0; r < M; r += 8) {
    Row8 v = load<8, N>(x, r, 0);
    Row8 mean = row_sum<8, N>(v) / float(N);
    Row8 d = v - mean;
    Row8 var = row_sum<8, N>(d * d) / float(N);
    store<8, N>(o, d * rsqrt(var + 1e-5f) * load<8, N>(y, r, 0), r, 0);
  }
}
KERNEL void layernorm__opt(W x, W y, W o) {
  T v = load(x);
  T d = v - row_sum<M, N>(v) * (1.0f / N);
  T var = row_sum<M, N>(d * d) * (1.0f / N);
  store(o, d * rsqrt(var + 1e-5f) * load(y));
}
