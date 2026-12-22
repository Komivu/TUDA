# Reference math for the whole Wan model of wan_model_graph.cpp (JAX, CPU or
# TPU): the transformer of Wan2.2 TI2V-5B (maxdiffusion's WanModel) for one
# denoising step, text-to-video, one timestep for all tokens.
#
#   make_params(key, cfg)            random weights (flax layouts; the blocks'
#                                     weights stacked on a leading layer axis,
#                                     as maxdiffusion's scanned WanModel has them)
#   wan_model(p, latent, t, kv, freqs, cfg)
#                                     the bf16 forward, written after
#                                     maxdiffusion's code (dot-product attention)
#   text_kv_all(p, ctx)               the text embedding and every block's
#                                     cross-attention k / v (once per prompt)
#   cond(p, t)                        what depends only on the timestep: the time
#                                     embedding and every block's adaLN vectors
#                                     (outside the TUDA graph, a few
#                                     matrix-vector products)
#   quantize_model(p) / graph_inputs(...)
#                                     W8A8 ConvRot weights and the TUDA graph's
#                                     arguments, in its order
#   tuda_model(*graph_inputs)         what the TUDA graph computes, kernel by
#                                     kernel, with the kernels' roundings
#
# The latent the TUDA graph reads and writes is token-major [S, P]: one row per
# 1 x 2 x 2 patch with its (kh, kw, c) values (192) zero-padded to P = 256
# lanes (patchify / unpatchify).
import math
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "block"))
import reference as R  # noqa: E402

f32, bf16 = jnp.float32, jnp.bfloat16
D = R.D
P = 256  # padded patch width (lanes)

# Wan2.2 TI2V-5B's transformer (Wan-AI/Wan2.2-TI2V-5B-Diffusers, transformer/config.json).
TI2V_5B = dict(C=3072, H=24, F=14336, layers=30, cin=48, text_dim=4096, freq_dim=256,
               patch=(1, 2, 2))
SMALL = dict(C=512, H=4, F=1024, layers=2, cin=48, text_dim=64, freq_dim=256, patch=(1, 2, 2))

SHARED_NAMES = ["latent", "cos", "sin", "had", "ones", "wp", "sp", "bp",
                "head_a", "head_shift", "wh", "sh", "bh"]
LAYER_NAMES = ["k_text", "v_text", "shift1", "a1", "gate1", "n2_w", "n2_b",
               "shift3", "a3", "gate3", "nq", "nk", "nq2",
               "wqkv", "sqkv", "bqkv", "wo", "so", "bo", "wq2", "sq2", "bq2",
               "wo2", "so2", "bo2", "w1", "s1", "b1", "w2", "s2", "b2"]


# ------------------------------------------------------------------ weights
def _layer_params(key, C, F):
  """One block's weights, R.make_params' keys and scales, from jax.random."""
  names = []
  for pre in ("a1", "a2"):
    for n in ("q", "k", "v", "o"):
      names += [(f"{pre}.{n}.w", "w", (C, C)), (f"{pre}.{n}.b", "b", (C,))]
    names += [(f"{pre}.nq", "s", (C,)), (f"{pre}.nk", "s", (C,))]
  names += [("n2.w", "n2w", (C,)), ("n2.b", "n2b", (C,)),
            ("ff1.w", "w", (C, F)), ("ff1.b", "b", (F,)),
            ("ff2.w", "w", (F, C)), ("ff2.b", "b", (C,)), ("table", "t", (1, 6, C))]
  p = {}
  for i, (name, kind, shape) in enumerate(names):
    z = jax.random.normal(jax.random.fold_in(key, i), shape, f32)
    if kind == "w":
      p[name] = (z / math.sqrt(shape[0])).astype(bf16)
    elif kind == "b":
      p[name] = (0.02 * z).astype(bf16)
    elif kind == "s":
      p[name] = (1 + 0.1 * z).astype(bf16)
    elif kind == "n2w":
      p[name] = 1 + 0.1 * z
    elif kind == "n2b":
      p[name] = 0.1 * z
    else:
      p[name] = z / math.sqrt(C)
  return p


def layer_params(key, l, cfg):
  return _layer_params(jax.random.fold_in(jax.random.fold_in(key, 1), l), cfg["C"], cfg["F"])


def make_params(key, cfg):
  """{"shared": {...}, "layers": stacked R.make_params-style dict [L, ...]}.
  layer_params(key, l, cfg) gives layer l alone, bit for bit."""
  C, cin, kt, kh, kw = cfg["C"], cfg["cin"], *cfg["patch"]
  pin = kt * kh * kw * cin
  shapes = [("patch.w", (kt, kh, kw, cin, C), pin, bf16), ("patch.b", (C,), 0, bf16),
            ("t1.w", (cfg["freq_dim"], C), cfg["freq_dim"], f32), ("t1.b", (C,), 0, f32),
            ("t2.w", (C, C), C, f32), ("t2.b", (C,), 0, f32),
            ("tp.w", (C, 6 * C), C, f32), ("tp.b", (6 * C,), 0, f32),
            ("txt1.w", (cfg["text_dim"], C), cfg["text_dim"], f32), ("txt1.b", (C,), 0, f32),
            ("txt2.w", (C, C), C, f32), ("txt2.b", (C,), 0, f32),
            ("out.w", (C, pin), C, bf16), ("out.b", (pin,), 0, bf16)]
  k0 = jax.random.fold_in(key, 0)
  sh = {}
  for i, (name, shape, fan_in, dt) in enumerate(shapes):
    z = jax.random.normal(jax.random.fold_in(k0, i), shape, f32)
    sh[name] = (z / math.sqrt(fan_in) if fan_in else 0.02 * z).astype(dt)
  sh["sst"] = jax.random.normal(jax.random.fold_in(k0, 100), (1, 2, C), f32) / math.sqrt(C)
  layers = jax.vmap(lambda l: layer_params(key, l, cfg))(jnp.arange(cfg["layers"]))
  return {"shared": sh, "layers": layers}


def make_inputs(key, cfg, frames, height, width, text_len=512):
  """Latent noise [1, cin, T, H, W] bf16 (maxdiffusion's NCTHW), the text
  encoder's output [1, text_len, text_dim] and a timestep."""
  k1, k2 = jax.random.split(jax.random.fold_in(key, 7))
  lat = jax.random.normal(k1, (1, cfg["cin"], frames, height, width), f32).astype(bf16)
  ctx = jax.random.normal(k2, (1, text_len, cfg["text_dim"]), f32).astype(bf16)
  return lat, ctx, jnp.array([500.0], f32)


# ----------------------------------------------------------- layout helpers
def patchify(latent, patch=(1, 2, 2)):
  """[1, c, T, H, W] -> [S, P] token-major patches, (kh, kw, c) per row."""
  _, c, T, Hh, W = latent.shape
  _, ph, pw = patch
  x = latent[0].transpose(1, 2, 3, 0)  # T, H, W, c
  x = x.reshape(T, Hh // ph, ph, W // pw, pw, c).transpose(0, 1, 3, 2, 4, 5)
  x = x.reshape(T * (Hh // ph) * (W // pw), ph * pw * c)
  return jnp.pad(x, ((0, 0), (0, P - x.shape[1])))


def unpatchify(tok, c, T, Hh, W, patch=(1, 2, 2)):
  _, ph, pw = patch
  x = tok[:, :ph * pw * c].reshape(T, Hh // ph, W // pw, ph, pw, c)
  x = x.transpose(5, 0, 1, 3, 2, 4).reshape(c, T, Hh, W)
  return x[None]


def rope_freqs_3d(T, Hp, Wp, d=D, theta=10000.0, max_len=1024):
  """maxdiffusion's WanRotaryPosEmbed: [1, 1, T*Hp*Wp, d/2] complex."""
  hw = 2 * (d // 6)
  dims = [d - 2 * hw, hw, hw]
  parts = []
  for dim in dims:
    inv = 1.0 / (theta ** (jnp.arange(0, dim, 2, dtype=f32)[: dim // 2] / dim))
    parts.append(jnp.exp(1j * jnp.outer(jnp.arange(max_len), inv)))
  ft, fh, fw = parts
  ft = jnp.broadcast_to(ft[:T, None, None], (T, Hp, Wp, ft.shape[-1]))
  fh = jnp.broadcast_to(fh[None, :Hp, None], (T, Hp, Wp, fh.shape[-1]))
  fw = jnp.broadcast_to(fw[None, None, :Wp], (T, Hp, Wp, fw.shape[-1]))
  return jnp.concatenate([ft, fh, fw], -1).reshape(1, 1, T * Hp * Wp, -1)


# --------------------------------------------------------------- bf16 model
def _dense32(x, w, b):  # nnx.Linear in f32
  return jnp.dot(x.astype(f32), w.astype(f32)) + b.astype(f32)


def time_embedding(sh, t, freq_dim=256):
  """(temb [1, C], timestep_proj [1, 6, C]), f32, as WanTimeTextImageEmbedding."""
  half = freq_dim // 2
  inv = jnp.exp(jnp.arange(half, dtype=f32) * -(math.log(1e4) / half))
  e = t[:, None] * inv
  s = jnp.concatenate([jnp.cos(e), jnp.sin(e)], -1)
  temb = _dense32(jax.nn.silu(_dense32(s, sh["t1.w"], sh["t1.b"])), sh["t2.w"], sh["t2.b"])
  tp = _dense32(jax.nn.silu(temb), sh["tp.w"], sh["tp.b"])
  return temb, tp.reshape(tp.shape[0], 6, -1)


def text_embedding(sh, ctx):
  h = jax.nn.gelu(_dense32(ctx, sh["txt1.w"], sh["txt1.b"]), approximate=True)
  return _dense32(h, sh["txt2.w"], sh["txt2.b"])


def text_kv_all(p, ctx):
  """Every block's cached cross-attention (k, v), stacked [L, 1, Lt, C] bf16."""
  e = text_embedding(p["shared"], ctx).astype(bf16)
  return jax.vmap(lambda lp: R.text_kv(lp, e))(p["layers"])


def wan_model(p, latent, t, kv, freqs, cfg):
  """maxdiffusion WanModel.__call__ (kv_cache given, scalar timestep), bf16,
  dot-product attention. Returns the velocity [1, cin, T, H, W]."""
  sh, H = p["shared"], cfg["H"]
  _, c, T, Hh, W = latent.shape
  pin = sh["out.w"].shape[1]
  tok = patchify(latent, cfg["patch"])[:, :pin][None]
  x = R._linear(tok, sh["patch.w"].reshape(pin, -1), sh["patch.b"])
  temb, tproj = time_embedding(sh, t, cfg["freq_dim"])

  def body(x, layer):
    lp, kvl = layer
    return R.wan_block(lp, x, kvl, tproj, freqs, H), None
  x, _ = lax.scan(body, x, (p["layers"], kv))
  shift, scale = jnp.split(sh["sst"] + temb[:, None], 2, axis=1)
  h = (R._ln(x.astype(f32)) * (1 + scale) + shift).astype(x.dtype)
  out = R._linear(h, sh["out.w"], sh["out.b"])[0]
  return unpatchify(jnp.pad(out, ((0, 0), (0, P - pin))), c, T, Hh, W, cfg["patch"])


# ------------------------------------------------------- the TUDA graph side
def cond(p, t, freq_dim=256):
  """Per step, outside the graph: each block's six adaLN vectors f32 [1, C]
  (shift1, 1 + scale1, gate1, shift3, 1 + scale3, gate3), stacked [L, 6, 1, C],
  and the head's (1 + scale, shift)."""
  sh = p["shared"]
  temb, tproj = time_embedding(sh, t, freq_dim)
  m = p["layers"]["table"][:, 0] + tproj  # [L, 6, C]
  one = jnp.array([0, 1, 0, 0, 1, 0], f32)[None, :, None]
  mods = (m + one)[:, :, None, :]
  shift, scale = jnp.split(sh["sst"] + temb[:, None], 2, axis=1)
  return mods, (1 + scale[0]), shift[0]


def quantize_shared(sh):
  Hm = jnp.asarray(R.hadamard(), f32)
  pin = sh["out.w"].shape[1]
  wp = jnp.pad(sh["patch.w"].reshape(pin, -1), ((0, P - pin), (0, 0)))
  wh = jnp.pad(sh["out.w"], ((0, 0), (0, P - pin)))
  return {"patch": R.quantize_linear(wp, sh["patch.b"], Hm),
          "head": R.quantize_linear(wh, jnp.pad(sh["out.b"], (0, P - pin)), Hm)}


def quantize_layer(lp):
  """R.quantize for one block (unstacked) -> {"qkv": (w, s, b), ...}."""
  return R.quantize(lp)


def layer_values(lp, q, kv, mods):
  """LAYER_NAMES -> arrays for one block."""
  r1 = lambda v: v.astype(f32).reshape(1, -1)
  sh1, a1, g1, sh3, a3, g3 = (mods[i] for i in range(6))
  vals = dict(k_text=kv[0][0], v_text=kv[1][0], shift1=sh1, a1=a1, gate1=g1,
              n2_w=r1(lp["n2.w"]), n2_b=r1(lp["n2.b"]), shift3=sh3, a3=a3, gate3=g3,
              nq=r1(lp["a1.nq"]), nk=r1(lp["a1.nk"]), nq2=r1(lp["a2.nq"]))
  for name, key in (("qkv", "qkv"), ("o", "o"), ("q2", "q2"), ("o2", "o2"),
                    ("1", "ff1"), ("2", "ff2")):
    vals["w" + name], vals["s" + name], vals["b" + name] = q[key]
  return [vals[n] for n in LAYER_NAMES]


def shared_values(qs, latent_tok, freqs, head_a, head_shift):
  cos_t, sin_t = R.rope_tables(freqs)
  C = qs["patch"][0].shape[0]
  vals = dict(latent=latent_tok, cos=cos_t, sin=sin_t, had=jnp.asarray(R.hadamard(), bf16),
              ones=jnp.ones((1, C), f32), head_a=head_a, head_shift=head_shift)
  vals["wp"], vals["sp"], vals["bp"] = qs["patch"]
  vals["wh"], vals["sh"], vals["bh"] = qs["head"]
  return [vals[n] for n in SHARED_NAMES]


def graph_inputs(p, latent_tok, t, kv, freqs, cfg):
  """All of the graph's arguments (small sizes: quantizes every block)."""
  mods, ha, hs = cond(p, t, cfg["freq_dim"])
  args = shared_values(quantize_shared(p["shared"]), latent_tok, freqs, ha, hs)
  for l in range(cfg["layers"]):
    lp = jax.tree.map(lambda a: a[l], p["layers"])
    args += layer_values(lp, quantize_layer(lp), (kv[0][l], kv[1][l]), mods[l])
  return args


def layer_block_args(shared, layer, x):
  """One block's arguments in the block graph's order (R.INPUT_NAMES)."""
  s = dict(zip(SHARED_NAMES, shared))
  a = dict(zip(LAYER_NAMES, layer))
  a.update(x=x, cos=s["cos"], sin=s["sin"], had=s["had"], ones=s["ones"])
  return [a[n] for n in R.INPUT_NAMES]


def tuda_patch(shared):
  s = dict(zip(SHARED_NAMES, shared))
  Hf = s["had"].astype(f32)
  return R.k_gemm(s["latent"], s["wp"], s["sp"], s["bp"], Hf)


def tuda_head(shared, x):
  s = dict(zip(SHARED_NAMES, shared))
  m = R.k_ln_mod(x, s["head_a"], s["head_shift"])
  return R.k_gemm(m, s["wh"], s["sh"], s["bh"], s["had"].astype(f32))


def tuda_model(*args, H=24):
  """The graph's math: patch embedding, the blocks (R.tuda_block), the head."""
  ns, nl = len(SHARED_NAMES), len(LAYER_NAMES)
  shared = list(args[:ns])
  x = tuda_patch(shared)
  for l in range((len(args) - ns) // nl):
    layer = list(args[ns + l * nl: ns + (l + 1) * nl])
    x = R.tuda_block(*layer_block_args(shared, layer, x), H=H)
  return tuda_head(shared, x)


def _rel(a, b):
  a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
  return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def self_test():
  """Small-size checks (CPU): layouts, and the W8A8 model against bf16."""
  cfg = SMALL
  key = jax.random.PRNGKey(0)
  p = make_params(key, cfg)
  ok = True
  l1 = layer_params(key, 1, cfg)
  same = all(bool(jnp.array_equal(l1[k], p["layers"][k][1])) for k in l1)
  print(f"layer_params(1) == make_params layer 1: {same}"); ok &= same
  lat, ctx, t = make_inputs(key, cfg, 2, 16, 16, text_len=64)
  tok = patchify(lat)
  back = unpatchify(tok, cfg["cin"], 2, 16, 16)
  e = bool(jnp.array_equal(back, lat)) and bool(jnp.all(tok[:, 192:] == 0))
  print(f"patchify / unpatchify round trip: {e}"); ok &= e
  freqs = rope_freqs_3d(2, 8, 8)
  kv = text_kv_all(p, ctx)
  ref = wan_model(p, lat, t, kv, freqs, cfg)
  out = tuda_model(*graph_inputs(p, tok, t, kv, freqs, cfg), H=cfg["H"])
  e = _rel(unpatchify(out, cfg["cin"], 2, 16, 16), ref)
  print(f"velocity, W8A8 ConvRot model vs bf16: rel {e:.2e}"); ok &= e < 8e-2
  print("PASS" if ok else "FAIL")
  return ok


if __name__ == "__main__":
  if sys.argv[1:] == ["--self-test"]:
    sys.exit(0 if self_test() else 1)
  print("usage: reference_model.py --self-test")
