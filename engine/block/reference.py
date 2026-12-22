# Reference math for the DiT block of dit_block_graph.cpp (JAX, CPU or TPU).
#
# The block is maxdiffusion's WanTransformerBlock (self-attention with
# RMSNorm-across-heads + RoPE on q and k, text cross-attention against
# cached K/V, GELU(tanh) MLP, adaLN modulation from a [1, 6, C] table +
# timestep embedding):
#
#   wan_block(p, x, kv, temb, freqs)    the bf16 block, written after
#                                        maxdiffusion's code (dot-product
#                                        attention), to check the mapping of
#                                        weights against the real module
#   quantize(p)                          ConvRot + int8 weights for TUDA
#   graph_inputs(p, q, x, kv, temb, freqs)
#                                        the TUDA graph's arguments, in order
#   tuda_block(*graph_inputs)            what the TUDA graph computes, kernel
#                                        by kernel, in f32 with the kernels'
#                                        bf16 roundings
import math

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

f32, bf16 = jnp.float32, jnp.bfloat16
G = 256
D = 128
EPS = 1e-6

# Graph arguments, in the order of dit_block_graph.cpp (name, kind).
INPUT_NAMES = [
    "x", "k_text", "v_text", "shift1", "a1", "gate1", "n2_w", "n2_b",
    "shift3", "a3", "gate3", "ones", "cos", "sin", "had",
    "wqkv", "sqkv", "bqkv", "nq", "nk", "wo", "so", "bo",
    "wq2", "sq2", "bq2", "nq2", "wo2", "so2", "bo2",
    "w1", "s1", "b1", "w2", "s2", "b2",
]


def hadamard(n=G):
  h = np.ones((1, 1), np.float32)
  while h.shape[0] < n:
    h = np.block([[h, h], [h, -h]])
  return h / math.sqrt(n)  # entries +-1/16: exact in bf16


def make_params(seed, C=3072, F=12288):
  """Random Wan-block weights (flax layout: Linear kernel [in, out]), bf16."""
  rng = np.random.default_rng(seed)

  def lin(i, o):
    return (jnp.asarray(rng.standard_normal((i, o), np.float32) / math.sqrt(i), bf16),
            jnp.asarray(0.02 * rng.standard_normal(o, np.float32), bf16))

  def scale(n, s=0.1):  # RMSNorm scales are bf16 params in maxdiffusion
    return jnp.asarray(1 + s * rng.standard_normal(n, np.float32), bf16)

  p = {}
  for pre in ("a1", "a2"):  # self- and cross-attention
    for n in ("q", "k", "v", "o"):
      p[f"{pre}.{n}.w"], p[f"{pre}.{n}.b"] = lin(C, C)
    p[f"{pre}.nq"], p[f"{pre}.nk"] = scale(C), scale(C)
  p["n2.w"] = jnp.asarray(1 + 0.1 * rng.standard_normal(C, np.float32), f32)
  p["n2.b"] = jnp.asarray(0.1 * rng.standard_normal(C, np.float32), f32)
  p["ff1.w"], p["ff1.b"] = lin(C, F)
  p["ff2.w"], p["ff2.b"] = lin(F, C)
  p["table"] = jnp.asarray(rng.standard_normal((1, 6, C), np.float32) / math.sqrt(C), f32)
  return p


def make_inputs(seed, S=4096, L=512, C=3072, outliers=16):
  """Hidden states (with a few large channels, as DiT activations have),
  text context and timestep projection."""
  rng = np.random.default_rng(seed + 1)
  x = rng.standard_normal((1, S, C), np.float32)
  cols = rng.choice(C, outliers, replace=False)
  x[..., cols] *= 20
  ctx = rng.standard_normal((1, L, C), np.float32)
  temb = 0.5 * rng.standard_normal((1, 6, C), np.float32)
  return jnp.asarray(x, bf16), jnp.asarray(ctx, bf16), jnp.asarray(temb, f32)


def rope_freqs_1d(S, d=D, theta=10000.0):
  """freqs_cis [1, 1, S, d/2] for plain 1-D positions (when maxdiffusion's
  3-D WanRotaryPosEmbed is not at hand)."""
  pos = np.arange(S, dtype=np.float64)[:, None]
  inv = theta ** (-np.arange(0, d, 2, dtype=np.float64) / d)
  return jnp.asarray(np.exp(1j * pos * inv[None])[None, None], jnp.complex64)


def rope_tables(freqs):
  """cos / sin_signed [S, 128] bf16: each pair's angle on two lanes,
  sin_signed = (-sin, +sin, ...)."""
  c = jnp.real(freqs[0, 0]).astype(bf16)
  s = jnp.imag(freqs[0, 0]).astype(bf16)
  cos_full = jnp.repeat(c, 2, axis=-1)
  sin_signed = jnp.repeat(s, 2, axis=-1) * jnp.tile(jnp.array([-1.0, 1.0], bf16), D // 2)
  return cos_full, sin_signed


# ---------------------------------------------------------------- bf16 block
def _linear(x, w, b):  # nnx.Linear with bf16 params and activations
  y = lax.dot_general(x, w, (((x.ndim - 1,), (0,)), ((), ())),
                      preferred_element_type=f32).astype(x.dtype)
  return y + b.astype(x.dtype)


def _rms(x, scale, eps=EPS):  # nnx.RMSNorm(dtype=bf16)
  xf = x.astype(f32)
  mul = lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps) * scale
  return (xf * mul).astype(x.dtype)


def _ln(x, eps=EPS):  # FP32LayerNorm without affine
  m = jnp.mean(x, -1, keepdims=True)
  v = jnp.mean(jnp.square(x - m), -1, keepdims=True)
  return (x - m) * lax.rsqrt(v + eps)


def _heads(x, H):  # [B, S, H*D] -> [B, H, S, D]
  B, S, _ = x.shape
  return x.reshape(B, S, H, -1).transpose(0, 2, 1, 3)


def _attn(q, k, v):  # [B, H, S, D] dot-product attention, bf16 in / out
  s = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=f32) / math.sqrt(q.shape[-1])
  p = jax.nn.softmax(s, axis=-1).astype(q.dtype)
  o = jnp.einsum("bhqk,bhkd->bhqd", p, v, preferred_element_type=f32).astype(q.dtype)
  B, H, S, Dh = o.shape
  return o.transpose(0, 2, 1, 3).reshape(B, S, H * Dh)


def _rope(x, freqs):  # maxdiffusion _apply_rope on [B, H, S, D], bf16
  cos = jnp.real(freqs).astype(x.dtype)
  sin = jnp.imag(freqs).astype(x.dtype)
  xr = x.reshape(*x.shape[:-1], -1, 2)
  x0, x1 = xr[..., 0], xr[..., 1]
  return jnp.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], -1).reshape(x.shape)


def text_kv(p, ctx):
  """Cross-attention K / V of the text context (maxdiffusion compute_kv:
  computed once per prompt, cached across steps)."""
  k = _rms(_linear(ctx, p["a2.k.w"], p["a2.k.b"]), p["a2.nk"])
  v = _linear(ctx, p["a2.v.w"], p["a2.v.b"])
  return k, v


def modulation(p, temb):
  return jnp.split(p["table"] + temb.astype(f32), 6, axis=1)  # 6 x [1, 1, C]


def wan_block(p, x, kv, temb, freqs, H=24):
  """maxdiffusion WanTransformerBlock.__call__ in bf16, dot-product attention."""
  sh1, sc1, g1, sh3, sc3, g3 = modulation(p, temb)
  n = (_ln(x.astype(f32)) * (1 + sc1) + sh1).astype(x.dtype)
  q = _linear(n, p["a1.q.w"], p["a1.q.b"])
  k = _linear(n, p["a1.k.w"], p["a1.k.b"])
  v = _linear(n, p["a1.v.w"], p["a1.v.b"])
  q, k = _rms(q, p["a1.nq"]), _rms(k, p["a1.nk"])
  q, k, v = _rope(_heads(q, H), freqs), _rope(_heads(k, H), freqs), _heads(v, H)
  a = _linear(_attn(q, k, v), p["a1.o.w"], p["a1.o.b"])
  x = (x.astype(f32) + a * g1).astype(x.dtype)

  n = (_ln(x.astype(f32)) * p["n2.w"] + p["n2.b"]).astype(x.dtype)
  q = _rms(_linear(n, p["a2.q.w"], p["a2.q.b"]), p["a2.nq"])
  kt, vt = kv
  a = _linear(_attn(_heads(q, H), _heads(kt, H), _heads(vt, H)), p["a2.o.w"], p["a2.o.b"])
  x = x + a

  n = (_ln(x.astype(f32)) * (1 + sc3) + sh3).astype(x.dtype)
  u = jax.nn.gelu(_linear(n, p["ff1.w"], p["ff1.b"]))
  y = _linear(u, p["ff2.w"], p["ff2.b"])
  return (x.astype(f32) + y.astype(f32) * g3).astype(x.dtype)


# ------------------------------------------------------- W8A8 ConvRot weights
def rotate(x, Hm):  # (R, K): each 256-wide group of K times H, f32
  R, K = x.shape
  return jnp.einsum("rgk,kl->rgl", x.reshape(R, K // G, G).astype(f32), Hm,
                    preferred_element_type=f32, precision=lax.Precision.HIGHEST).reshape(R, K)


def quant_rows(xf):  # per-row symmetric int8, scale = amax / 127
  amax = jnp.maximum(jnp.max(jnp.abs(xf), axis=1, keepdims=True), 1e-12)
  return jnp.round(xf * (127.0 / amax)).astype(jnp.int8), amax / 127.0


def quantize_linear(w, b, Hm):
  """flax kernel [in, out] -> (int8 [out, in] of the rotated weight,
  f32 [1, out] channel scale, f32 [1, out] bias)."""
  wq, ws = quant_rows(rotate(w.T, Hm))
  return wq, ws.reshape(1, -1), b.astype(f32).reshape(1, -1)


def quantize(p):
  Hm = jnp.asarray(hadamard(), f32)
  q = {}
  cat = lambda *a: jnp.concatenate(a, axis=1)
  q["qkv"] = quantize_linear(cat(p["a1.q.w"], p["a1.k.w"], p["a1.v.w"]),
                             jnp.concatenate([p["a1.q.b"], p["a1.k.b"], p["a1.v.b"]]), Hm)
  q["o"] = quantize_linear(p["a1.o.w"], p["a1.o.b"], Hm)
  q["q2"] = quantize_linear(p["a2.q.w"], p["a2.q.b"], Hm)
  q["o2"] = quantize_linear(p["a2.o.w"], p["a2.o.b"], Hm)
  q["ff1"] = quantize_linear(p["ff1.w"], p["ff1.b"], Hm)
  q["ff2"] = quantize_linear(p["ff2.w"], p["ff2.b"], Hm)
  return q


def graph_inputs(p, q, x, kv, temb, freqs):
  """The TUDA graph's arguments (INPUT_NAMES order), 2-D, batch 1."""
  sh1, sc1, g1, sh3, sc3, g3 = [m.reshape(1, -1) for m in modulation(p, temb)]
  cos_t, sin_t = rope_tables(freqs)
  C = x.shape[-1]
  r1 = lambda v: v.astype(f32).reshape(1, -1)
  vals = dict(
      x=x[0], k_text=kv[0][0], v_text=kv[1][0],
      shift1=sh1, a1=1 + sc1, gate1=g1, n2_w=r1(p["n2.w"]), n2_b=r1(p["n2.b"]),
      shift3=sh3, a3=1 + sc3, gate3=g3, ones=jnp.ones((1, C), f32),
      cos=cos_t, sin=sin_t, had=jnp.asarray(hadamard(), bf16),
      nq=r1(p["a1.nq"]), nk=r1(p["a1.nk"]), nq2=r1(p["a2.nq"]))
  for name, key in (("qkv", "qkv"), ("o", "o"), ("q2", "q2"), ("o2", "o2"),
                    ("1", "ff1"), ("2", "ff2")):
    vals["w" + name], vals["s" + name], vals["b" + name] = q[key]
  return [vals[n] for n in INPUT_NAMES]


# ------------------------------------------------- what the TUDA graph does
def k_ln_mod(x, a, b):
  xf = x.astype(f32)
  d = xf - jnp.mean(xf, -1, keepdims=True)
  inv = lax.rsqrt(jnp.mean(d * d, -1, keepdims=True) + EPS)
  return (d * inv * a + b).astype(bf16)


def k_rms(x, scale):
  xf = x.astype(f32)
  inv = lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + EPS)
  return (xf * (inv * scale)).astype(bf16)


def k_rope(n, cos_t, sin_t):  # n bf16 [S, C]; per head of 128 lanes
  S, C = n.shape
  nf = n.astype(f32).reshape(S, C // D, D)
  sw = nf.reshape(S, C // D, D // 2, 2)[..., ::-1].reshape(S, C // D, D)
  out = nf * cos_t.astype(f32)[:, None] + sw * sin_t.astype(f32)[:, None]
  return out.reshape(S, C).astype(bf16)


def k_attention(q, k, v, H):  # [S, H*D] layout, the kernel's roundings
  qs = (q.astype(f32) * (1 / math.sqrt(D))).astype(bf16)
  qh, kh, vh = (t.reshape(t.shape[0], H, D).transpose(1, 0, 2) for t in (qs, k, v))
  s = jnp.einsum("hqd,hkd->hqk", qh, kh, preferred_element_type=f32)
  m = jnp.max(s, -1, keepdims=True)
  pr = jnp.exp(s - m)
  l = jnp.sum(pr, -1, keepdims=True)
  o = jnp.einsum("hqk,hkd->hqd", pr.astype(bf16), vh, preferred_element_type=f32) / l
  return o.astype(bf16).transpose(1, 0, 2).reshape(q.shape[0], H * D)


def k_gemm(x, wq, ws, b, Hm, epi=None, res=None, gate=None):
  xq, sx = quant_rows(rotate(x, Hm))
  acc = lax.dot_general(xq, wq, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32)
  y = acc.astype(f32) * sx * ws + b
  t = y.astype(bf16).astype(f32)
  if epi == "gelu":
    return (0.5 * t * (1 + jnp.tanh(0.7978845608028654 * (t + 0.044715 * t * t * t)))).astype(bf16)
  if epi == "res":
    return (res.astype(f32) + t * gate).astype(bf16)
  return t.astype(bf16)


def tuda_steps(*args, H=24):
  """The graph's 13 kernel calls, in order: (kernel name, its arguments, its
  result). tuda_block's result is the last one."""
  a = dict(zip(INPUT_NAMES, args))
  C = a["x"].shape[1]
  steps = []

  def run(name, fn, *xs):
    out = fn(*xs)
    steps.append((name, xs, out))
    return out

  gemm = lambda epi=None: (lambda x, w, s, h, b, *r: k_gemm(x, w, s, b, h.astype(f32), epi, *r))
  m1 = run("ln_mod", k_ln_mod, a["x"], a["a1"], a["shift1"])
  qkv = run("gemm_qkv", gemm(), m1, a["wqkv"], a["sqkv"], a["had"], a["bqkv"])
  q, k = run("qk_norm_rope",
             lambda t, _, nq, nk, c, s: (k_rope(k_rms(t[:, :C], nq), c, s),
                                         k_rope(k_rms(t[:, C:2 * C], nk), c, s)),
             qkv, qkv, a["nq"], a["nk"], a["cos"], a["sin"])
  att = run("attn_self", lambda q, k, t: k_attention(q, k, t[:, 2 * C:], H), q, k, qkv)
  h1 = run("gemm_o", gemm("res"), att, a["wo"], a["so"], a["had"], a["bo"], a["x"], a["gate1"])
  n2 = run("ln_mod", k_ln_mod, h1, a["n2_w"], a["n2_b"])
  q2 = run("gemm_q2", gemm(), n2, a["wq2"], a["sq2"], a["had"], a["bq2"])
  q2 = run("rms_norm", k_rms, q2, a["nq2"])
  att2 = run("attn_cross", lambda q, k, v: k_attention(q, k, v, H), q2, a["k_text"], a["v_text"])
  h2 = run("gemm_o2", gemm("res"), att2, a["wo2"], a["so2"], a["had"], a["bo2"], h1, a["ones"])
  m3 = run("ln_mod", k_ln_mod, h2, a["a3"], a["shift3"])
  u = run("gemm_ff1", gemm("gelu"), m3, a["w1"], a["s1"], a["had"], a["b1"])
  run("gemm_ff2", gemm("res"), u, a["w2"], a["s2"], a["had"], a["b2"], h2, a["gate3"])
  return steps


def tuda_block(*args, H=24):
  return tuda_steps(*args, H=H)[-1][2]

def _rel(a, b):
  a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
  return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def self_test(C=512, F=1024, S=256, L=64):
  """Small-size checks of the TUDA math against the bf16 block (CPU)."""
  H = C // D
  p = make_params(0, C, F)
  x, ctx, temb = make_inputs(0, S, L, C)
  freqs = rope_freqs_1d(S)
  kv = text_kv(p, ctx)
  ok = True
  # RoPE from the [S, 128] tables == maxdiffusion's complex form.
  t = jnp.asarray(np.random.default_rng(3).standard_normal((S, C)), bf16)
  cos_t, sin_t = rope_tables(freqs)
  e = _rel(k_rope(t, cos_t, sin_t), _rope(_heads(t[None], H), freqs)[0].transpose(1, 0, 2).reshape(S, C))
  print(f"rope tables vs complex rope: rel {e:.2e}"); ok &= e < 1e-2
  # The flash attention's math == dot-product attention.
  q, k, v = (jnp.asarray(np.random.default_rng(i).standard_normal((S, C)), bf16) for i in (4, 5, 6))
  e = _rel(k_attention(q, k, v, H), _attn(_heads(q[None], H), _heads(k[None], H), _heads(v[None], H))[0])
  print(f"attention: rel {e:.2e}"); ok &= e < 1e-2
  # The whole block: W8A8 ConvRot vs bf16, on the block's update.
  ref = wan_block(p, x, kv, temb, freqs, H)[0]
  out = tuda_block(*graph_inputs(p, quantize(p), x, kv, temb, freqs), H=H)
  e = _rel(out.astype(f32) - x[0].astype(f32), ref.astype(f32) - x[0].astype(f32))
  print(f"block update, W8A8 ConvRot vs bf16: rel {e:.2e}"); ok &= e < 5e-2
  print("PASS" if ok else "FAIL")
  return ok


if __name__ == "__main__":
  import sys
  if sys.argv[1:] == ["--self-test"]:
    sys.exit(0 if self_test() else 1)
  print(__doc__ if __doc__ else "usage: reference.py --self-test")
