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
// Epilogue, for the linear layers of a whole block (engine/block):
//   -DGM_BIAS=1   adds a bias operand f32[1, N] after the scales:
//                 y = bf16(acc * row scale * col scale + bias)
//   -DGM_EPI=1    GELU (tanh form, jax.nn.gelu's default): out = bf16(gelu(y))
//   -DGM_EPI=2    gated residual, operands res bf16[M, N] and gate f32[1, N]
//                 after the bias: out = bf16(res + gate * y)
//   -DGM_EPI=3    SwiGLU: each column block of the weight holds BN / 2 rows of
//                 w1 then the same BN / 2 rows of w3 (interleaved offline per
//                 block), and the output is N / 2 wide:
//                 out = bf16(bf16(silu(bf16(y1))) * bf16(y3)), the bf16
//                 F.silu(w1 x) * w3 x of a SwiGLU feed-forward
// The epilogue operands come after h, in that order, before the output.
// Rotation:
//   -DGM_ROT=0    (default) one 256 x 256 matmul per group: any h
//   -DGM_ROT=1    butterfly, only for the Sylvester Hadamard
//                 H_256 = [[H_128, H_128], [H_128, -H_128]] / 16: per group
//                 with halves a, b, [a b] H = [aH' + bH', aH' - bH'] with
//                 H' = h[0:128, 0:128], two 128-deep matmuls and an f32 add
//                 and subtract (half the MXU passes on the v5e's 128-wide
//                 MXU). Gives the same bits as GM_ROT=0 for that h and the
//                 wrong answer for any other (e.g. a Kronecker power of the
//                 4 x 4 regular Hadamard). Found by compiler/tuda-evolve.
// -DGM_NAME renames the kernel (default w8a8_convrot_gemm). -DGM_DYN=1 makes
// the row-block count a run-time extent (below).
// All of GM_BM, GM_BN, GM_KC and GM_NBUF are TUDA_TUNABLE for tuda-tune. On
// the v5e, 2, 3 and 4 buffers time the same; the own loop (any N) is what
// wins on the 12288-deep shape (engine/README.md, Tuning).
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
#ifndef GM_ROT
#define GM_ROT 0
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

#ifndef GM_DYN
#define GM_DYN 0
#endif
#if GM_DYN
#define GRID_ROWS dyn
#else
#define GRID_ROWS GM_NM
#endif
#if GM_NBUF == 0
#define WBUFS 2
#else
#define WBUFS GM_NBUF
#endif

// Block sizes, K chunk and weight buffer depth for tuda-tune (compiler/tuda-tune).
// Includes 384/640/768/1152/1280/3840/10240 for S3-DiT / Z-Image (4608 bucket,
// 30 heads, 10240 MLP) and 1792/7168/14336 for Wan2.2 TI2V-5B.
TUDA_TUNABLE(GM_BM, 256, 384, 512, 768, 1024, 1152, 1536, 2048, 2304);
TUDA_TUNABLE(GM_BN, 256, 384, 512, 640, 768, 1024, 1280, 1536, 1792, 2048, 3072);
TUDA_TUNABLE(GM_KC, 256, 768, 1536, 1792, 2048, 3072, 3584, 3840, 5376, 6144, 7168, 10240, 12288, 14336);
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
// The output's width and column block: N / 2 and BN / 2 for SwiGLU.
#if GM_EPI == 3
#define GM_OBN (GM_BN / 2)
#define GM_ON (GM_N / 2)
static_assert(GM_BN % 256 == 0, "SwiGLU: BN / 2 must be a multiple of 128");
#else
#define GM_OBN GM_BN
#define GM_ON GM_N
#endif

using namespace tuda;

using XQ = VmemRef<std::int8_t, GM_BM, GM_K>;
using XR = VmemRef<float, GM_BM, GM_K>;
using SX = VmemRef<float, GM_BM, LANES>;

// Rotate the x row block group by group (one MXU matmul each), quantise it
// to int8 per row into xq and keep the row scale in sx (lane-replicated).
template <class X, class H>
inline void rotate_and_quantize(X x, H h, XQ xq, XR xr, SX sx) {
  auto amax = full<float, GM_BM, LANES>(0.0f);
#if GM_ROT == 1
  auto hq = h.template load<128, 128>(0, 0);
  auto zero = full<float, GM_BM, 128>(0.0f);
  for (int g = 0; g < KG; ++g) {
    auto pa = matmul<GM_BM, 128, 128>(x.template load<GM_BM, 128>(0, g * G), hq, zero);
    auto pb = matmul<GM_BM, 128, 128>(x.template load<GM_BM, 128>(0, g * G + 128), hq, zero);
    auto r0 = pa + pb;
    auto r1 = pa - pb;
    xr.store<GM_BM, 128>(r0, 0, g * G);
    xr.store<GM_BM, 128>(r1, 0, g * G + 128);
    amax = maximum(amax, maximum(tuda::abs(r0), tuda::abs(r1)));
  }
  // amax holds per-lane maxima; reduce over the lanes once per row block.
  amax = broadcast_cols<LANES>(row_max_col<GM_BM, LANES>(amax));
#else
  auto amax256 = full<float, GM_BM, G>(0.0f);
  auto hm = h.load();
  auto zero = full<float, GM_BM, G>(0.0f);
  for (int g = 0; g < KG; ++g) {
    auto r = matmul<GM_BM, G, G>(x.template load<GM_BM, G>(0, g * G), hm, zero);
    xr.store<GM_BM, G>(r, 0, g * G);
    amax256 = maximum(amax256, tuda::abs(r));
  }
  // Reduce across lanes once per row block rather than inside every K-group.
  amax = broadcast_cols<LANES>(row_max_col<GM_BM, G>(amax256));
#endif
  amax = maximum(amax, full<float, GM_BM, LANES>(1e-12f));
  sx.store(amax * (1.0f / 127.0f));
  auto inv = broadcast_cols<G>(row_max_col<GM_BM, LANES>(127.0f / amax));
  for (int g = 0; g < KG; ++g) {
    auto r = xr.load<GM_BM, G>(0, g * G);
    auto qi = astype<std::int32_t>(tuda::round_even(r * inv));
    xq.store<GM_BM, G>(astype<std::int8_t>(qi), 0, g * G);
  }
}

// One output block: int8 x int8 -> int32 over K in GM_KC chunks, then
// dequantise with the row scale (lane 0 of sx) and the column scales
// ws[0, cs_col : cs_col + GM_BN]. w is read at (widx..., k).
template <class W, class CS, class... WIdx>
inline auto gemm_block_rs(XQ xq, Tile<float, GM_BM, GM_BN> rs, W w, CS ws,
                          int cs_col, WIdx... widx) {
  auto acc = full<std::int32_t, GM_BM, GM_BN>(0);
  for (int c = 0; c < GM_K / GM_KC; ++c)
    acc = matmul_nt<GM_BM, GM_KC, GM_BN>(xq.load<GM_BM, GM_KC>(0, c * GM_KC),
                                         w.template load<GM_BN, GM_KC>(widx..., c * GM_KC), acc);
  auto cs = broadcast_rows<GM_BM>(ws.template load<1, GM_BN>(0, cs_col));
  return astype<float>(acc) * rs * cs;
}

template <class W, class CS, class... WIdx>
inline auto gemm_block(XQ xq, SX sx, W w, CS ws, int cs_col, WIdx... widx) {
  auto rs = broadcast_cols<GM_BN>(
      extract<0, 0, GM_BM, 1, GM_BM, LANES>(sx.load())); // lane 0 of each row
  return gemm_block_rs(xq, rs, w, ws, cs_col, widx...);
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
inline auto epilogue_rest(YTile y, int) { return astype<bf16>(y); }
#elif GM_EPI == 1
inline auto epilogue_rest(YTile y, int) {
  // jax.nn.gelu(approximate=True) of the bf16 linear output.
  auto x = astype<float>(astype<bf16>(y));
  auto inner = (x + 0.044715f * x * x * x) * 0.7978845608028654f;
  return astype<bf16>(0.5f * x * (1.0f + tuda::tanh(inner)));
}
#elif GM_EPI == 3
inline auto epilogue_rest(YTile y, int) {
  auto t = astype<float>(astype<bf16>(y));
  auto a = extract<0, 0, GM_BM, GM_OBN, GM_BM, GM_BN>(t);
  auto b = extract<0, GM_OBN, GM_BM, GM_OBN, GM_BM, GM_BN>(t);
  auto s = astype<float>(astype<bf16>(a * tuda::sigmoid(a)));
  return astype<bf16>(s * b);
}
#else
template <class ResT, class GateT>
inline auto epilogue_rest(YTile y, int col, ResT res, GateT gate) {
  // Wan: (res.f32 + linear_out(bf16) * gate).astype(bf16)
  auto t = astype<float>(astype<bf16>(y));
  auto r = astype<float>(res.template load<GM_BM, GM_BN>(0, col));
  auto g = broadcast_rows<GM_BM>(gate.template load<1, GM_BN>(0, col));
  return astype<bf16>(r + t * g);
}
#endif

#if GM_BIAS
template <class BiasT, class... Rest>
inline auto epilogue_impl(YTile y, int col, BiasT bias, Rest... rest) {
  auto b = broadcast_rows<GM_BM>(bias.template load<1, GM_BN>(0, col));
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
using OBlock = Window<VmemRef<bf16, GM_BM, GM_OBN>, i, j>;
using ResBlock = Window<VmemRef<bf16, GM_BM, GM_BN>, i, j>;

TUDA_GLOBAL(grid<GRID_ROWS, GM_NN>, semantics<parallel, arbitrary>, scratch<3>)
void GM_NAME(XBlock x, WBlock w, WScale ws, Had h,
                       EPI_PARAMS(WScale, ResBlock) OBlock o, XQ xq, XR xr,
                       SX sx) {
  if (program_id<1>() == 0)
    rotate_and_quantize(x, h, xq, xr, sx);
  o.store(epilogue_impl(gemm_block(xq, sx, w, ws, 0, 0), 0 EPI_ARGS));
}

#else

using XBlock = Window<VmemRef<bf16, GM_BM, GM_K>, i, 0>;
using WAll = AnyRef<std::int8_t, GM_N, GM_K>;
using WScale = Window<VmemRef<float, 1, GM_N>, 0, 0>;
using OAll = AnyRef<bf16, GM_M, GM_ON>;
using WBuf = VmemRef<std::int8_t, GM_NBUF, GM_BN, GM_K>;
using OBuf = VmemRef<bf16, 2, GM_BM, GM_OBN>;
using ResRows = Window<VmemRef<bf16, GM_BM, GM_N>, i, 0>;

TUDA_GLOBAL(grid<GRID_ROWS>, semantics<parallel>, scratch<7>)
void GM_NAME(XBlock x, WAll w, WScale ws, Had h,
                       EPI_PARAMS(WScale, ResRows) OAll o, XQ xq, XR xr,
                       SX sx, WBuf wb, DmaSemArray<GM_NBUF> wsem, OBuf ob,
                       DmaSemArray<2> osem) {
  const int row = program_id<0>() * GM_BM;
  // Fetch the first GM_NBUF - 1 weight blocks while x is rotated.
  for (int p = 0; p < GM_NBUF - 1; ++p)
    dma_start(w.slice<GM_BN, GM_K>(p * GM_BN, 0), wb[p], wsem[p]);
  rotate_and_quantize(x, h, xq, xr, sx);
  auto rs = broadcast_cols<GM_BN>(
      extract<0, 0, GM_BM, 1, GM_BM, LANES>(sx.load()));
  for (int j = 0; j < GM_NN; ++j) {
    int ahead = j + GM_NBUF - 1;
    if (ahead < GM_NN) {
      int s = ahead % GM_NBUF;
      dma_start(w.slice<GM_BN, GM_K>(ahead * GM_BN, 0), wb[s], wsem[s]);
    }
    int slot = j % GM_NBUF;
    dma_wait(w.slice<GM_BN, GM_K>(j * GM_BN, 0), wb[slot], wsem[slot]);
    auto out = epilogue_impl(gemm_block_rs(xq, rs, wb, ws, j * GM_BN, slot, 0),
                             j * GM_BN EPI_ARGS);
    int os = j % 2;
    if (j >= 2)  // the copy-out two blocks back used this buffer
      dma_wait(ob[os], o.slice<GM_BM, GM_OBN>(row, (j - 2) * GM_OBN), osem[os]);
    ob[os].store(out);
    dma_start(ob[os], o.slice<GM_BM, GM_OBN>(row, j * GM_OBN), osem[os]);
  }
  for (int j = GM_NN < 2 ? 0 : GM_NN - 2; j < GM_NN; ++j)
    dma_wait(ob[j % 2], o.slice<GM_BM, GM_OBN>(row, j * GM_OBN), osem[j % 2]);
}

#ifndef GM_Q2_RMS
#define GM_Q2_RMS 0
#endif
#if GM_Q2_RMS == 1 && GM_BIAS == 1 && GM_EPI == 0
// Optional streamed whole-row RMSNorm epilogue (-DGM_Q2_RMS=1): accumulates
// row sum-of-squares across all GM_N columns in VMEM and streams normalized
// [GM_BM, GM_BN] blocks out via double-buffered async DMA, eliminating a
// standalone rms_norm HBM roundtrip (e.g. cross-attention q2 in DiT blocks).
using YTmp = VmemRef<bf16, GM_BM, GM_N>;
TUDA_GLOBAL(grid<GRID_ROWS>, semantics<parallel>, scratch<8>)
void gemm_q2_rms(XBlock x, WAll w, WScale ws, Had h, WScale bias, WScale nq_scale,
                 OAll o, XQ xq, XR xr, SX sx, WBuf wb, DmaSemArray<GM_NBUF> wsem,
                 OBuf ob, DmaSemArray<2> osem, YTmp y_tmp) {
  const int row = program_id<0>() * GM_BM;
  for (int p = 0; p < GM_NBUF - 1; ++p)
    dma_start(w.slice<GM_BN, GM_K>(p * GM_BN, 0), wb[p], wsem[p]);
  rotate_and_quantize(x, h, xq, xr, sx);
  auto rs = broadcast_cols<GM_BN>(
      extract<0, 0, GM_BM, 1, GM_BM, LANES>(sx.load()));
  auto sq_acc = full<float, GM_BM, LANES>(0.0f);
  for (int j = 0; j < GM_NN; ++j) {
    int ahead = j + GM_NBUF - 1;
    if (ahead < GM_NN) {
      int s = ahead % GM_NBUF;
      dma_start(w.slice<GM_BN, GM_K>(ahead * GM_BN, 0), wb[s], wsem[s]);
    }
    int slot = j % GM_NBUF;
    dma_wait(w.slice<GM_BN, GM_K>(j * GM_BN, 0), wb[slot], wsem[slot]);
    auto y = gemm_block_rs(xq, rs, wb, ws, j * GM_BN, slot, 0);
    auto b = broadcast_rows<GM_BM>(bias.load<1, GM_BN>(0, j * GM_BN));
    auto out = astype<bf16>(y + b);
    y_tmp.store<GM_BM, GM_BN>(out, 0, j * GM_BN);
    auto of = astype<float>(out);
    sq_acc = sq_acc + broadcast_cols<LANES>(row_sum_col<GM_BM, GM_BN>(of * of));
  }
  auto inv = broadcast_cols<GM_BN>(row_max_col<GM_BM, LANES>(
      tuda::rsqrt(sq_acc * (1.0f / GM_N) + 1e-6f)));
  for (int j = 0; j < GM_NN; ++j) {
    auto of = astype<float>(y_tmp.load<GM_BM, GM_BN>(0, j * GM_BN));
    auto sc = broadcast_rows<GM_BM>(nq_scale.load<1, GM_BN>(0, j * GM_BN));
    auto n_out = astype<bf16>(of * (inv * sc));
    int os = j % 2;
    if (j >= 2)
      dma_wait(ob[os], o.slice<GM_BM, GM_BN>(row, (j - 2) * GM_BN), osem[os]);
    ob[os].store(n_out);
    dma_start(ob[os], o.slice<GM_BM, GM_BN>(row, j * GM_BN), osem[os]);
  }
  for (int j = GM_NN < 2 ? 0 : GM_NN - 2; j < GM_NN; ++j)
    dma_wait(ob[j % 2], o.slice<GM_BM, GM_BN>(row, j * GM_BN), osem[j % 2]);
}
#endif

#ifndef GM_ZIMAGE_RES
#define GM_ZIMAGE_RES 0
#endif
#ifndef GM_RES_EPS
#define GM_RES_EPS 1e-5f
#endif
#if (GM_ZIMAGE_RES == 1 || GM_ZIMAGE_RES == 2) && GM_BIAS == 0 && GM_EPI == 0
// Streamed whole-row Z-Image sandwich RMSNorm + residual epilogue:
//   GM_ZIMAGE_RES == 1 (gemm_res_norm):
//     x_out = bf16(x_res + bf16(bf16(y * r(y)) * gw))
//   GM_ZIMAGE_RES == 2 (gemm_res_norm_mod):
//     x_out = bf16(x_res + bf16(bf16(y * r(y)) * gw))
//     m_out = bf16(bf16(x_out * r(x_out)) * a)
// Eliminates the standalone res_norm / res_norm_mod HBM roundtrips between
// gemm_o / gemm_ff2 and the next block.
#ifndef GM_RES_NAME
#if GM_ZIMAGE_RES == 2
#define GM_RES_NAME gemm_res_norm_mod
#else
#define GM_RES_NAME gemm_res_norm
#endif
#endif
using ZYTmp = VmemRef<bf16, GM_BM, GM_N>;
#if GM_ZIMAGE_RES == 2
TUDA_GLOBAL(grid<GRID_ROWS>, semantics<parallel>, scratch<8>)
void GM_RES_NAME(XBlock x, WAll w, WScale ws, Had h, ResRows x_res, WScale gw,
                 WScale a, OAll x_out, OAll m_out, XQ xq, XR xr, SX sx, WBuf wb,
                 DmaSemArray<GM_NBUF> wsem, OBuf ob, DmaSemArray<2> osem,
                 ZYTmp y_tmp) {
#else
TUDA_GLOBAL(grid<GRID_ROWS>, semantics<parallel>, scratch<8>)
void GM_RES_NAME(XBlock x, WAll w, WScale ws, Had h, ResRows x_res, WScale gw,
                 OAll x_out, XQ xq, XR xr, SX sx, WBuf wb,
                 DmaSemArray<GM_NBUF> wsem, OBuf ob, DmaSemArray<2> osem,
                 ZYTmp y_tmp) {
#endif
  const int row = program_id<0>() * GM_BM;
  for (int p = 0; p < GM_NBUF - 1; ++p)
    dma_start(w.slice<GM_BN, GM_K>(p * GM_BN, 0), wb[p], wsem[p]);
  rotate_and_quantize(x, h, xq, xr, sx);
  auto rs = broadcast_cols<GM_BN>(
      extract<0, 0, GM_BM, 1, GM_BM, LANES>(sx.load()));
  auto sq_y = full<float, GM_BM, LANES>(0.0f);
  for (int j = 0; j < GM_NN; ++j) {
    int ahead = j + GM_NBUF - 1;
    if (ahead < GM_NN) {
      int s = ahead % GM_NBUF;
      dma_start(w.slice<GM_BN, GM_K>(ahead * GM_BN, 0), wb[s], wsem[s]);
    }
    int slot = j % GM_NBUF;
    dma_wait(w.slice<GM_BN, GM_K>(j * GM_BN, 0), wb[slot], wsem[slot]);
    auto yb = astype<bf16>(gemm_block_rs(xq, rs, wb, ws, j * GM_BN, slot, 0));
    y_tmp.store<GM_BM, GM_BN>(yb, 0, j * GM_BN);
    auto yf = astype<float>(yb);
    sq_y = sq_y + broadcast_cols<LANES>(row_sum_col<GM_BM, GM_BN>(yf * yf));
  }
  auto inv_y = broadcast_cols<GM_BN>(row_max_col<GM_BM, LANES>(
      tuda::rsqrt(sq_y * (1.0f / GM_N) + GM_RES_EPS)));
#if GM_ZIMAGE_RES == 2
  auto sq_x = full<float, GM_BM, LANES>(0.0f);
#endif
  for (int j = 0; j < GM_NN; ++j) {
    auto yf = astype<float>(y_tmp.load<GM_BM, GM_BN>(0, j * GM_BN));
    auto yn = astype<float>(astype<bf16>(yf * inv_y));
    auto br = astype<float>(
        astype<bf16>(yn * broadcast_rows<GM_BM>(gw.load<1, GM_BN>(0, j * GM_BN))));
    auto xn = astype<bf16>(astype<float>(x_res.load<GM_BM, GM_BN>(0, j * GM_BN)) + br);
    int os = j % 2;
    if (j >= 2)
      dma_wait(ob[os], x_out.slice<GM_BM, GM_BN>(row, (j - 2) * GM_BN), osem[os]);
    ob[os].store(xn);
    dma_start(ob[os], x_out.slice<GM_BM, GM_BN>(row, j * GM_BN), osem[os]);
#if GM_ZIMAGE_RES == 2
    y_tmp.store<GM_BM, GM_BN>(xn, 0, j * GM_BN);
    auto xf = astype<float>(xn);
    sq_x = sq_x + broadcast_cols<LANES>(row_sum_col<GM_BM, GM_BN>(xf * xf));
#endif
  }
  for (int j = GM_NN < 2 ? 0 : GM_NN - 2; j < GM_NN; ++j)
    dma_wait(ob[j % 2], x_out.slice<GM_BM, GM_BN>(row, j * GM_BN), osem[j % 2]);
#if GM_ZIMAGE_RES == 2
  auto inv_x = broadcast_cols<GM_BN>(row_max_col<GM_BM, LANES>(
      tuda::rsqrt(sq_x * (1.0f / GM_N) + GM_RES_EPS)));
  for (int j = 0; j < GM_NN; ++j) {
    auto xf = astype<float>(y_tmp.load<GM_BM, GM_BN>(0, j * GM_BN));
    auto mn = astype<bf16>(
        astype<float>(astype<bf16>(xf * inv_x)) *
        broadcast_rows<GM_BM>(a.load<1, GM_BN>(0, j * GM_BN)));
    int os = j % 2;
    if (j >= 2)
      dma_wait(ob[os], m_out.slice<GM_BM, GM_BN>(row, (j - 2) * GM_BN), osem[os]);
    ob[os].store(mn);
    dma_start(ob[os], m_out.slice<GM_BM, GM_BN>(row, j * GM_BN), osem[os]);
  }
  for (int j = GM_NN < 2 ? 0 : GM_NN - 2; j < GM_NN; ++j)
    dma_wait(ob[j % 2], m_out.slice<GM_BM, GM_BN>(row, j * GM_BN), osem[j % 2]);
#endif
}
#endif

#endif
