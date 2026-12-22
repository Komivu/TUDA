"""Target: the W8A8 ConvRot GEMM of the DiT linear layers.

A variant is a C++ file with the same kernel (w8a8_convrot_gemm), the same
operands (x bf16[M,K], wq s8[N,K], ws f32[1,N], h bf16[256,256] -> bf16[M,N])
and the same problem macros (GM_M, GM_K, GM_N, plus the block macros it
declares as TUDA_TUNABLE). The judge checks it against an independent
reference of the math, never against another kernel.
"""
import math

import numpy as np

KERNEL = "w8a8_convrot_gemm"
SEED_SOURCE = "engine/w8a8_convrot_gemm_kernel.cpp"
EXTRA_DEFINES = {"TUDA_MAX_BLOCK_BYTES": 104857600}
# The scoped VMEM limit the tuned configs need (as tuda-tune builds them).
TUDA_CC_ARGS = ("-Xpack", "--vmem-limit-bytes", "-Xpack", "104857600")
G = 256

# Named problems (the DiT layers). key -> dims
PROBLEMS = {
    "ff2": dict(GM_M=4096, GM_K=12288, GM_N=3072),   # MLP down projection
    "ff1": dict(GM_M=4096, GM_K=3072, GM_N=12288),   # MLP up projection
    "attn": dict(GM_M=4096, GM_K=3072, GM_N=3072),   # qkv / out projection
}
# What tune/tpu_<dev>.json and the tuda-tune runs call the same problems.
TUNE_DATA = {"ff2": "gm_12288_3072", "ff1": "gm_3072_12288", "attn": "gm_3072_3072"}


def operands(d):
  M, K, N = d["GM_M"], d["GM_K"], d["GM_N"]
  return ([f"bf16[{M},{K}]", f"s8[{N},{K}]", f"f32[1,{N}]", "bf16[256,256]"],
          [f"bf16[{M},{N}]"])


def specs(d):
  """(dtype, shape) of the inputs and outputs, for the simulator."""
  M, K, N = d["GM_M"], d["GM_K"], d["GM_N"]
  return ([("bf16", (M, K)), ("i8", (N, K)), ("f32", (1, N)), ("bf16", (G, G))],
          [("bf16", (M, N))])


def sim_problems(params, dims):
  """Small problems that run the candidate's own code paths on the CPU.

  Blocks stay as the candidate has them; M, N and K shrink so that there are
  two row blocks (scratch reused across grid steps), at least three column
  blocks (or NBUF + 1, so the weight pipeline wraps around) and two K chunks
  when the candidate chunks K."""
  bm, bn = params.get("GM_BM", 512), params.get("GM_BN", 512)
  kc = params.get("GM_KC", dims["GM_K"])
  nbuf = params.get("GM_NBUF", 0)
  nn = max(3, nbuf + 1)
  if bn >= 1024:
    nn = max(2, nbuf)
  k_small = 1024
  kc_small = 512 if kc < dims["GM_K"] else k_small
  out = []
  for nm in (2,):
    d = dict(GM_M=bm * nm, GM_K=k_small, GM_N=bn * nn)
    p = dict(params, GM_KC=kc_small, GM_NM=nm, GM_NN=nn)
    out.append((d, p))
  return out


def hadamard(n=G):
  h = np.ones((1, 1), np.float32)
  while h.shape[0] < n:
    h = np.block([[h, h], [h, -h]])
  return (h / math.sqrt(n)).astype(np.float32)


def _bf16(x):
  from mosaic_sim import to_bf16
  return to_bf16(np.asarray(x, np.float32))


def _rotate(x, h):
  r, k = x.shape
  return (x.astype(np.float64).reshape(r, k // G, G) @ h.astype(np.float64)
          ).reshape(r, k).astype(np.float32)


def make_inputs(rng, d, dist="normal"):
  """x with the activation shape the kernel is for; the weight is quantised
  offline exactly as the model loader does (rotate, per-row int8)."""
  M, K, N = d["GM_M"], d["GM_K"], d["GM_N"]
  if dist == "normal":
    x = rng.standard_normal((M, K)).astype(np.float32)
  elif dist == "outliers":  # a few hot channels, as in DiT activations
    x = rng.standard_normal((M, K)).astype(np.float32)
    cols = rng.choice(K, size=max(1, K // 100), replace=False)
    x[:, cols] *= 30
  elif dist == "small":
    x = rng.standard_normal((M, K)).astype(np.float32) * 1e-3
  elif dist == "rows":  # very different row magnitudes, a zero row
    x = rng.standard_normal((M, K)).astype(np.float32)
    x *= np.exp(rng.uniform(-6, 6, size=(M, 1))).astype(np.float32)
    x[rng.integers(M)] = 0
  else:
    raise ValueError(dist)
  x = _bf16(x)
  h = hadamard()
  w = rng.standard_normal((N, K)).astype(np.float32) * 0.02
  wr = _rotate(w, h)
  wa = np.maximum(np.abs(wr).max(1, keepdims=True), 1e-12)
  wq = np.rint(wr * (127 / wa)).astype(np.int8)
  ws = (wa / 127).reshape(1, N).astype(np.float32)
  return [x, wq, ws, _bf16(h)]


def reference(inputs):
  """The math, in float64 where it can be: rotate, per-row int8, int GEMM,
  dequantise, bf16."""
  x, wq, ws, h = inputs
  xf = _rotate(x, h)
  amax = np.maximum(np.abs(xf).max(1, keepdims=True), np.float32(1e-12))
  xq = np.rint(xf * (np.float32(127) / amax)).astype(np.int8)
  acc = xq.astype(np.float64) @ wq.astype(np.float64).T
  return _bf16((acc * (amax.astype(np.float64) / 127) * ws).astype(np.float32))


def compare(out, ref):
  """Pass if every element is within a few int8 quantisation steps.

  A rounding flip of one activation in the int8 quantisation moves an output
  by about |w| * amax / 127, so the bound is relative to the row's scale, not
  to the element: max |out - ref| <= 0.02 * max|ref| per row and the mean
  error stays tiny. NaN, Inf or an all-zero output never pass."""
  out = np.asarray(out, np.float64)
  ref = np.asarray(ref, np.float64)
  if out.shape != ref.shape:
    return False, f"shape {out.shape} != {ref.shape}"
  if not np.isfinite(out).all():
    return False, f"{int((~np.isfinite(out)).sum())} non-finite values"
  scale = np.maximum(np.abs(ref).max(1, keepdims=True), 1e-30)
  err = np.abs(out - ref) / scale
  worst, mean = float(err.max()), float(err.mean())
  ok = worst <= 0.02 and mean <= 1e-3
  return ok, f"max {worst:.2e} mean {mean:.2e} (rel to row max)"


# The same math in JAX for the TPU judge (tpu_judge.py imports this file on
# the TPU host).
def jax_reference(x, wq, ws, h):
  import jax.numpy as jnp
  from jax import lax
  r, k = x.shape
  xf = jnp.einsum("rgk,kl->rgl", x.reshape(r, k // G, G), h,
                  preferred_element_type=jnp.float32).reshape(r, k)
  amax = jnp.maximum(jnp.max(jnp.abs(xf), axis=1, keepdims=True), 1e-12)
  xq = jnp.round(xf * (127.0 / amax)).astype(jnp.int8)
  acc = lax.dot_general(xq, wq, (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.int32)
  return (acc.astype(jnp.float32) * (amax / 127.0) * ws).astype(jnp.bfloat16)


def roofline_ms(d, dev):
  """Lower bound: int8 MXU work + rotation, or HBM traffic, whichever is
  larger (dev: a row of estimate.DEVICES)."""
  M, K, N = d["GM_M"], d["GM_K"], d["GM_N"]
  mxu = 2 * M * N * K / dev["i8"] + 2 * M * K * G / dev["bf16"]
  hbm = (M * K * 2 + N * K + M * N * 2) / dev["hbm"]
  return max(mxu, hbm) * 1e3
