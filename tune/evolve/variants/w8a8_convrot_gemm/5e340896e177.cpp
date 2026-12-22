// W8A8 GEMM with ConvRot-style rotation (arXiv 2512.03673) for the linear
// layers of a diffusion transformer: y = x @ w^T with x bf16 (M x K) and the
// weight int8 (N x K, per-output-channel scale), out bf16 (M x N).
//
// ConvRot rotates both operands group-wise along K with a 256 x 256 regular
// Hadamard matrix H (H H^T = I), which spreads activation outliers over the
// group, so x H quantises well to int8 per token:
//   y = (x Hb) (w Hb)^T,  Hb = blockdiag(H, ..., H).
// The weight side (w Hb, int8, scale) is done offline. This kernel does the
// activation side and the GEMM in one pass:
//   * on the first column block of a row block (j == 0): rotate each
//     256-wide group of x with one MXU matmul, keep it in an f32 scratch,
//     take the per-row absmax over all of K, quantise to int8 (scratch xq)
//     and keep the per-row scale;
//   * every (i, j): int8 x int8 -> int32 matmul on the MXU, dequantise with
//     row scale x column scale, write bf16.
//
// Shapes are compile-time: -DGM_M, -DGM_K, -DGM_N, blocks -DGM_BM, -DGM_BN
// and the block counts -DGM_NM = M / BM, -DGM_NN = N / BN. The int8 matmul
// runs over K in chunks of -DGM_KC (default 3072), so a large K (the MLP
// down projection) needs no huge tile.
//
// -DGM_NBUF picks how the weight blocks reach VMEM:
//   0 (default): grid (row block i, column block j); every operand is a
//     tuda::Window, so Mosaic double-buffers them across grid steps, the
//     same pipelining Pallas gives a pallas_call (whose pl.Buffered only
//     takes 1 or 2);
//   N >= 2: grid (row block i) only; the weight and the output stay in HBM
//     (tuda::AnyRef) and the kernel runs its own pipeline over the column
//     blocks: N weight buffers, N - 1 blocks fetched ahead, the output block
//     written back from two buffers while the next one is computed
//     (pltpu.emit_pipeline with pl.Buffered(N) for the weight).
// Epilogue, for the linear layers of a whole block (examples/dit/block):
//   -DGM_BIAS=1   adds a bias operand f32[1, N] after the scales:
//                 y = bf16(acc * row scale * col scale + bias)
//   -DGM_EPI=1    GELU (tanh form, jax.nn.gelu's default): out = bf16(gelu(y))
//   -DGM_EPI=2    gated residual, operands res bf16[M, N] and gate f32[1, N]
//                 after the bias: out = bf16(res + gate * y)
// The epilogue operands come after h, in that order, before the output.
// -DGM_NAME renames the kernel (default w8a8_convrot_gemm). -DGM_DYN=1 makes
// the row-block count a run-time extent (below).
// All of GM_BM, GM_BN, GM_KC and GM_NBUF are TUDA_TUNABLE for tuda-tune. On
// the v5e, 2, 3 and 4 buffers time the same; the own loop (any N) is what
// wins on the 12288-deep shape (examples/dit/README.md, Tuning).
#include <tuda/tuda.h>

#include <cstdint>

#ifndef GM_M
#define GM_M 4096
#endif
#ifndef GM_K
#define GM_K 3072
#endif
#ifndef GM_N
#define GM_N 3072
#endif
#ifndef GM_BM
#define GM_BM 512
#endif
#ifndef GM_BN
#define GM_BN 512
#endif
#ifndef GM_NM
#define GM_NM 8
#endif
#ifndef GM_NN
#define GM_NN 6
#endif
#ifndef GM_KC
#define GM_KC 3072
#endif
#ifndef GM_NBUF
#define GM_NBUF 2
#endif
#ifndef GM_BIAS
#define GM_BIAS 0
#endif
#ifndef GM_EPI
#define GM_EPI 0
#endif
// The kernel's name (-DGM_NAME=...), so that one graph can hold several
// variants of this GEMM side by side.
#ifndef GM_NAME
#define GM_NAME w8a8_convrot_gemm
#endif
#define G 256 // rotation group
#define KG (GM_K / G)
#define LANES 128

#ifndef GM_VMEM_LIMIT
#define GM_VMEM_LIMIT 104857600 // the -Xpack --vmem-limit-bytes it is built with
#endif

#define STR2(x) #x
#define STR(x) STR2(x)
// -DGM_DYN=1: the number of row blocks is a run-time grid extent ("?", a
// leading s32[] operand, ceil(rows used / GM_BM)); the arrays keep GM_M rows
// and the blocks past the extent are not computed (docs/dynamic_shapes.md).
#ifndef GM_DYN
#define GM_DYN 0
#endif
#if GM_DYN
#define GRID_ROWS "?"
#else
#define GRID_ROWS STR(GM_NM)
#endif
#if GM_NBUF == 0
#define GRID "grid=" GRID_ROWS "x" STR(GM_NN)
#define WBUFS 2
#else
#define GRID "grid=" GRID_ROWS
#define WBUFS GM_NBUF
#endif

// IDEA: weight read once. Quantise ALL rows of x first (int8 xq for the
// whole M x K stays in VMEM, M*K bytes), then stream each weight column
// block once and run every row chunk against it. The seed re-reads the
// whole weight once per row block (NM times); this reads it once, so HBM
// traffic drops from x + NM*w + out to x + w + out. Phase A (rotate+quant)
// streams x through two VMEM buffers with its own DMAs; the first weight
// blocks are fetched during phase A. No epilogue / dynamic rows here.
TUDA_TUNABLE(GM_BM, 128, 256, 512, 1024);
TUDA_TUNABLE(GM_BN, 256, 512, 1024, 1536, 2048, 3072);
TUDA_TUNABLE(GM_KC, 1536, 2048, 3072, 6144, 12288);
TUDA_TUNABLE(GM_NBUF, 2, 3);
TUDA_TUNE_REQUIRE(GM_M % GM_BM == 0 && GM_N % GM_BN == 0);
TUDA_TUNE_REQUIRE(GM_K % GM_KC == 0 && GM_KC % G == 0);
TUDA_TUNE_REQUIRE(GM_NBUF - 1 <= GM_N / GM_BN);
// xq (all rows), row scales, two x blocks, the weight buffers, two out blocks.
TUDA_TUNE_REQUIRE(GM_M * GM_K + GM_M * 512 + 2 * GM_BM * GM_K * 2 +
                      GM_NBUF * GM_BN * GM_K + 2 * GM_BM * GM_BN * 2 +
                      GM_BM * 1024 * 4 <= GM_VMEM_LIMIT);
TUDA_TUNE_SET(GM_NM, GM_M / GM_BM);
TUDA_TUNE_SET(GM_NN, GM_N / GM_BN);
static_assert(GM_K % G == 0, "K must be a multiple of the 256 group");
static_assert(GM_NBUF >= 2, "this variant runs its own weight pipeline");
static_assert(GM_BIAS == 0 && GM_EPI == 0 && GM_DYN == 0,
              "this variant has no epilogue and no dynamic rows");

using namespace tuda;

using XA = AnyRef<bf16, GM_M, GM_K>;
using WAll = AnyRef<std::int8_t, GM_N, GM_K>;
using WScale = Window<VmemRef<float, 1, GM_N>, 0, 0>;
using Had = Window<VmemRef<bf16, G, G>, 0, 0>;
using OAll = AnyRef<bf16, GM_M, GM_N>;
using XQAll = VmemRef<std::int8_t, GM_M, GM_K>;
using SXAll = VmemRef<float, GM_M, LANES>;
using XBuf = VmemRef<bf16, 2, GM_BM, GM_K>;
using WBuf = VmemRef<std::int8_t, GM_NBUF, GM_BN, GM_K>;
using OBuf = VmemRef<bf16, 2, GM_BM, GM_BN>;

TUDA_KERNEL("grid=1", "semantics=arbitrary", "scratch=8")
void GM_NAME(XA x, WAll w, WScale ws, Had h, OAll o, XQAll xq, SXAll sx,
             XBuf xb, DmaSemArray<2> xsem, WBuf wb, DmaSemArray<GM_NBUF> wsem,
             OBuf ob, DmaSemArray<2> osem) {
  auto hm = load(h);
  // Phase A: rotate and quantise every row block into xq / sx.
  dma_start(slice<GM_BM, GM_K>(x, 0, 0), at(xb, 0), at(xsem, 0));
  for (int i = 0; i < GM_NM; ++i) {
    int s = i % 2;
    if (i + 1 < GM_NM)
      dma_start(slice<GM_BM, GM_K>(x, (i + 1) * GM_BM, 0), at(xb, 1 - s),
                at(xsem, 1 - s));
    if (i == GM_NM - 1) // weight prefetch overlaps the last row block
      for (int p = 0; p < GM_NBUF - 1; ++p)
        dma_start(slice<GM_BN, GM_K>(w, p * GM_BN, 0), at(wb, p), at(wsem, p));
    dma_wait(slice<GM_BM, GM_K>(x, i * GM_BM, 0), at(xb, s), at(xsem, s));
    const int row = i * GM_BM;
    auto amax = full<float, GM_BM, LANES>(0.0f);
    for (int g = 0; g < KG; ++g) {
      auto r = matmul<GM_BM, G, G>(load<GM_BM, G>(xb, s, 0, g * G), hm,
                                   full<float, GM_BM, G>(0.0f));
      amax = maximum(amax, broadcast<GM_BM, LANES, GM_BM, 1>(
                               row_max_col<GM_BM, G>(tuda::abs(r))));
    }
    amax = maximum(amax, full<float, GM_BM, LANES>(1e-12f));
    store<GM_BM, LANES>(sx, amax * full<float, GM_BM, LANES>(1.0f / 127.0f), row, 0);
    auto inv = broadcast<GM_BM, G, GM_BM, 1>(row_max_col<GM_BM, LANES>(
        full<float, GM_BM, LANES>(127.0f) / amax));
    for (int g = 0; g < KG; ++g) {
      auto r = matmul<GM_BM, G, G>(load<GM_BM, G>(xb, s, 0, g * G), hm,
                                   full<float, GM_BM, G>(0.0f));
      auto qi = astype<std::int32_t, GM_BM, G>(tuda::round_even(r * inv));
      store<GM_BM, G>(xq, astype<std::int8_t, GM_BM, G>(qi), row, g * G);
    }
  }
  // Phase B: each weight block once, every row chunk against it.
  for (int j = 0; j < GM_NN; ++j) {
    int ahead = j + GM_NBUF - 1;
    if (ahead < GM_NN) {
      int s = ahead % GM_NBUF;
      dma_start(slice<GM_BN, GM_K>(w, ahead * GM_BN, 0), at(wb, s), at(wsem, s));
    }
    int slot = j % GM_NBUF;
    dma_wait(slice<GM_BN, GM_K>(w, j * GM_BN, 0), at(wb, slot), at(wsem, slot));
    auto cs = broadcast<GM_BM, GM_BN, 1, GM_BN>(load<1, GM_BN>(ws, 0, j * GM_BN));
    for (int i = 0; i < GM_NM; ++i) {
      const int row = i * GM_BM;
      auto acc = full<std::int32_t, GM_BM, GM_BN>(0);
      for (int c = 0; c < GM_K / GM_KC; ++c)
        acc = matmul_nt<GM_BM, GM_KC, GM_BN>(
            load<GM_BM, GM_KC>(xq, row, c * GM_KC),
            load<GM_BN, GM_KC>(wb, slot, 0, c * GM_KC), acc);
      auto rs = broadcast<GM_BM, GM_BN, GM_BM, 1>(
          load<GM_BM, 1>(sx, row, 0));
      auto out = astype<bf16, GM_BM, GM_BN>(astype<float, GM_BM, GM_BN>(acc) * rs * cs);
      int t = j * GM_NM + i; // output block sequence number
      int os = t % 2;
      if (t >= 2) { // the copy-out two blocks back used this buffer
        int tp = t - 2;
        dma_wait(at(ob, os),
                 slice<GM_BM, GM_BN>(o, (tp % GM_NM) * GM_BM, (tp / GM_NM) * GM_BN),
                 at(osem, os));
      }
      store<GM_BM, GM_BN>(ob, out, os, 0, 0);
      dma_start(at(ob, os), slice<GM_BM, GM_BN>(o, row, j * GM_BN), at(osem, os));
    }
  }
  const int last = GM_NM * GM_NN;
  for (int t = last < 2 ? 0 : last - 2; t < last; ++t)
    dma_wait(at(ob, t % 2),
             slice<GM_BM, GM_BN>(o, (t % GM_NM) * GM_BM, (t / GM_NM) * GM_BN),
             at(osem, t % 2));
}
