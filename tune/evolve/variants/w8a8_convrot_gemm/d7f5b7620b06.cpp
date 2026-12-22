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
#define GM_NBUF 0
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

// Block sizes, K chunk and weight buffer depth for tuda-tune (tools/tuda-tune).
// 1792, 2048, 7168 and 14336 are for the MLP of Wan2.2 TI2V-5B (14336 wide).
TUDA_TUNABLE(GM_BM, 256, 512, 1024, 2048);
TUDA_TUNABLE(GM_BN, 256, 512, 1024, 1536, 1792, 2048, 3072);
TUDA_TUNABLE(GM_KC, 1536, 2048, 3072, 6144, 7168, 12288, 14336);
TUDA_TUNABLE(GM_NBUF, 0, 2, 3, 4);
TUDA_TUNE_REQUIRE(GM_M % GM_BM == 0 && GM_N % GM_BN == 0);
TUDA_TUNE_REQUIRE(GM_K % GM_KC == 0 && GM_KC % G == 0);
TUDA_TUNE_REQUIRE(GM_NBUF == 0 || (GM_NBUF >= 2 && GM_NBUF - 1 <= GM_N / GM_BN));
// x and out blocks double-buffered, the weight blocks in WBUFS buffers, plus
// the xq, xr and sx scratch.
TUDA_TUNE_REQUIRE(2 * (GM_BM * GM_K * 2 + GM_BM * GM_BN * 2) +
                      (GM_NBUF == 0 ? 2 : GM_NBUF) * GM_BN * GM_K +
                      GM_BM * GM_K * 5 + GM_BM * 512 +
                      (GM_EPI == 2 ? 2 * GM_BM * (GM_NBUF == 0 ? GM_BN : GM_N) * 2 : 0)
                  <= GM_VMEM_LIMIT);
TUDA_TUNE_SET(GM_NM, GM_M / GM_BM);
TUDA_TUNE_SET(GM_NN, GM_N / GM_BN);
static_assert(GM_K % G == 0, "K must be a multiple of the 256 group");

using namespace tuda;

using XQ = VmemRef<std::int8_t, GM_BM, GM_K>;
using XR = VmemRef<float, GM_BM, GM_K>;
using SX = VmemRef<float, GM_BM, LANES>;

// Rotate the x row block group by group (one MXU matmul each), quantise it
// to int8 per row into xq and keep the row scale in sx (lane-replicated).
template <class X, class H>
inline void rotate_and_quantize(X x, H h, XQ xq, XR xr, SX sx) {
  // IDEA: the rotation is a Sylvester Hadamard (examples/dit reference:
  // H_256 = [[H_128, H_128], [H_128, -H_128]] / 16), so per 256-group with
  // halves a, b:  [a b] H = [(a H') + (b H'), (a H') - (b H')], where
  // H' = h[0:128, 0:128]. Two 128-deep MXU matmuls plus an f32 add and
  // subtract on the VPU instead of one 256 x 256 matmul: half the MXU
  // passes of the rotation. Only valid for the Sylvester-ordered H that the
  // model passes (the operand's contract narrows to that matrix).
  auto hq = load<128, 128>(h, 0, 0);
  auto zero = full<float, GM_BM, 128>(0.0f);
  auto amax = full<float, GM_BM, LANES>(0.0f);
  for (int g = 0; g < KG; ++g) {
    auto pa = matmul<GM_BM, 128, 128>(load<GM_BM, 128>(x, 0, g * G), hq, zero);
    auto pb = matmul<GM_BM, 128, 128>(load<GM_BM, 128>(x, 0, g * G + 128), hq, zero);
    auto r0 = pa + pb;
    auto r1 = pa - pb;
    store<GM_BM, 128>(xr, r0, 0, g * G);
    store<GM_BM, 128>(xr, r1, 0, g * G + 128);
    amax = maximum(amax, maximum(tuda::abs(r0), tuda::abs(r1)));
  }
  // amax holds per-lane maxima; reduce over the lanes once per row block.
  amax = broadcast<GM_BM, LANES, GM_BM, 1>(row_max_col<GM_BM, LANES>(amax));
  amax = maximum(amax, full<float, GM_BM, LANES>(1e-12f));
  store(sx, amax * full<float, GM_BM, LANES>(1.0f / 127.0f));
  auto inv = broadcast<GM_BM, G, GM_BM, 1>(row_max_col<GM_BM, LANES>(
      full<float, GM_BM, LANES>(127.0f) / amax));
  for (int g = 0; g < KG; ++g) {
    auto r = load<GM_BM, G>(xr, 0, g * G);
    auto qi = astype<std::int32_t, GM_BM, G>(tuda::round_even(r * inv));
    store<GM_BM, G>(xq, astype<std::int8_t, GM_BM, G>(qi), 0, g * G);
  }
}

// One output block: int8 x int8 -> int32 over K in GM_KC chunks, then
// dequantise with the row scale (lane 0 of sx) and the column scales
// ws[0, cs_col : cs_col + GM_BN]. w is read at (widx..., k).
template <class W, class CS, class... WIdx>
inline auto gemm_block(XQ xq, SX sx, W w, CS ws, int cs_col, WIdx... widx) {
  auto acc = full<std::int32_t, GM_BM, GM_BN>(0);
  for (int c = 0; c < GM_K / GM_KC; ++c)
    acc = matmul_nt<GM_BM, GM_KC, GM_BN>(load<GM_BM, GM_KC>(xq, 0, c * GM_KC),
                                         load<GM_BN, GM_KC>(w, widx..., c * GM_KC), acc);
  auto rs = broadcast<GM_BM, GM_BN, GM_BM, 1>(
      extract<0, 0, GM_BM, 1, GM_BM, LANES>(load(sx))); // lane 0 of each row
  auto cs = broadcast<GM_BM, GM_BN, 1, GM_BN>(load<1, GM_BN>(ws, 0, cs_col));
  return astype<float, GM_BM, GM_BN>(acc) * rs * cs;
}

using YTile = Tile<float, GM_BM, GM_BN>;

// Epilogue operands in the kernel signature, and their names as arguments.
#if GM_BIAS
#define EPI_BIAS_P(V) V bias,
#define EPI_BIAS_A , bias
#else
#define EPI_BIAS_P(V)
#define EPI_BIAS_A
#endif
#if GM_EPI == 2
#define EPI_RES_P(V, R) R res, V gate,
#define EPI_RES_A , res, gate
#else
#define EPI_RES_P(V, R)
#define EPI_RES_A
#endif
#define EPI_PARAMS(V, R) EPI_BIAS_P(V) EPI_RES_P(V, R)
#define EPI_ARGS EPI_BIAS_A EPI_RES_A

// The epilogue on the dequantised f32 block y (epilogue_impl): bias, then
// GELU or the gated residual. col is the column of y in the [1, N] vectors
// and the residual window (0 when they are windowed per column block).
#if GM_EPI == 0
inline auto epilogue_rest(YTile y, int) { return astype<bf16, GM_BM, GM_BN>(y); }
#elif GM_EPI == 1
inline auto epilogue_rest(YTile y, int) {
  // jax.nn.gelu(approximate=True) of the bf16 linear output.
  auto x = astype<float, GM_BM, GM_BN>(astype<bf16, GM_BM, GM_BN>(y));
  auto half = full<float, GM_BM, GM_BN>(0.5f);
  auto inner = (x + full<float, GM_BM, GM_BN>(0.044715f) * x * x * x) *
               full<float, GM_BM, GM_BN>(0.7978845608028654f);
  return astype<bf16, GM_BM, GM_BN>(
      half * x * (full<float, GM_BM, GM_BN>(1.0f) + tuda::tanh(inner)));
}
#else
template <class ResT, class GateT>
inline auto epilogue_rest(YTile y, int col, ResT res, GateT gate) {
  // Wan: (res.f32 + linear_out(bf16) * gate).astype(bf16)
  auto t = astype<float, GM_BM, GM_BN>(astype<bf16, GM_BM, GM_BN>(y));
  auto r = astype<float, GM_BM, GM_BN>(load<GM_BM, GM_BN>(res, 0, col));
  auto g = broadcast<GM_BM, GM_BN, 1, GM_BN>(load<1, GM_BN>(gate, 0, col));
  return astype<bf16, GM_BM, GM_BN>(r + t * g);
}
#endif

#if GM_BIAS
template <class BiasT, class... Rest>
inline auto epilogue_impl(YTile y, int col, BiasT bias, Rest... rest) {
  auto b = broadcast<GM_BM, GM_BN, 1, GM_BN>(load<1, GM_BN>(bias, 0, col));
  return epilogue_rest(y + b, col, rest...);
}
#else
template <class... Rest>
inline auto epilogue_impl(YTile y, int col, Rest... rest) {
  return epilogue_rest(y, col, rest...);
}
#endif

using Had = Window<VmemRef<bf16, G, G>, 0, 0>;

#if GM_NBUF == 0

using XBlock = Window<VmemRef<bf16, GM_BM, GM_K>, i, 0>;
using WBlock = Window<VmemRef<std::int8_t, GM_BN, GM_K>, j, 0>;
using WScale = Window<VmemRef<float, 1, GM_BN>, 0, j>;
using OBlock = Window<VmemRef<bf16, GM_BM, GM_BN>, i, j>;
using ResBlock = Window<VmemRef<bf16, GM_BM, GM_BN>, i, j>;

TUDA_KERNEL(GRID, "semantics=parallel,arbitrary", "scratch=3")
void GM_NAME(XBlock x, WBlock w, WScale ws, Had h,
                       EPI_PARAMS(WScale, ResBlock) OBlock o, XQ xq, XR xr,
                       SX sx) {
  if (program_id<1>() == 0)
    rotate_and_quantize(x, h, xq, xr, sx);
  store(o, epilogue_impl(gemm_block(xq, sx, w, ws, 0, 0), 0 EPI_ARGS));
}

#else

using XBlock = Window<VmemRef<bf16, GM_BM, GM_K>, i, 0>;
using WAll = AnyRef<std::int8_t, GM_N, GM_K>;
using WScale = Window<VmemRef<float, 1, GM_N>, 0, 0>;
using OAll = AnyRef<bf16, GM_M, GM_N>;
using WBuf = VmemRef<std::int8_t, GM_NBUF, GM_BN, GM_K>;
using OBuf = VmemRef<bf16, 2, GM_BM, GM_BN>;
using ResRows = Window<VmemRef<bf16, GM_BM, GM_N>, i, 0>;

TUDA_KERNEL(GRID, "semantics=parallel", "scratch=7")
void GM_NAME(XBlock x, WAll w, WScale ws, Had h,
                       EPI_PARAMS(WScale, ResRows) OAll o, XQ xq, XR xr,
                       SX sx, WBuf wb, DmaSemArray<GM_NBUF> wsem, OBuf ob,
                       DmaSemArray<2> osem) {
  const int row = program_id<0>() * GM_BM;
  // Fetch the first GM_NBUF - 1 weight blocks while x is rotated.
  for (int p = 0; p < GM_NBUF - 1; ++p)
    dma_start(slice<GM_BN, GM_K>(w, p * GM_BN, 0), at(wb, p), at(wsem, p));
  rotate_and_quantize(x, h, xq, xr, sx);
  for (int j = 0; j < GM_NN; ++j) {
    int ahead = j + GM_NBUF - 1;
    if (ahead < GM_NN) {
      int s = ahead % GM_NBUF;
      dma_start(slice<GM_BN, GM_K>(w, ahead * GM_BN, 0), at(wb, s), at(wsem, s));
    }
    int slot = j % GM_NBUF;
    dma_wait(slice<GM_BN, GM_K>(w, j * GM_BN, 0), at(wb, slot), at(wsem, slot));
    auto out = epilogue_impl(gemm_block(xq, sx, wb, ws, j * GM_BN, slot, 0),
                             j * GM_BN EPI_ARGS);
    int os = j % 2;
    if (j >= 2)  // the copy-out two blocks back used this buffer
      dma_wait(at(ob, os), slice<GM_BM, GM_BN>(o, row, (j - 2) * GM_BN), at(osem, os));
    store<GM_BM, GM_BN>(ob, out, os, 0, 0);
    dma_start(at(ob, os), slice<GM_BM, GM_BN>(o, row, j * GM_BN), at(osem, os));
  }
  for (int j = GM_NN < 2 ? 0 : GM_NN - 2; j < GM_NN; ++j)
    dma_wait(at(ob, j % 2), slice<GM_BM, GM_BN>(o, row, j * GM_BN), at(osem, j % 2));
}

#endif
