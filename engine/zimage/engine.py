#!/usr/bin/env python3
"""A small text-to-image engine for Z-Image-Turbo with the DiT in TUDA.

  engine.py --model SNAPSHOT --build BUILD_DIR --prompt TEXT --out IMAGE.png
            [--size 1024x1024] [--steps 8] [--seed 42] [--backend tuda|xla]

SNAPSHOT is a local copy of Tongyi-MAI/Z-Image-Turbo (Apache-2.0), BUILD_DIR
holds build_zimage.sh's kernels and zimage_graph's zimage_step.stablehlo.mlir.
The pipeline is diffusers' ZImagePipeline (guidance off, as the Turbo model
is used):

  prompt -> Qwen3-4B (JAX, zimage_ref)  -> caption features   once per prompt
         -> caption embedder + 2 context refiner blocks (XLA)  once per prompt
  noise  -> n steps of: model = DiT(latent, t, caption)        the TUDA graph
                        latent += (sigma' - sigma) * -model    (flow matching)
         -> VAE decoder (JAX, zimage_ref) -> image

The DiT step is one TUDA program (zimage_graph.cpp), W8A8 ConvRot: every
linear layer of the 32 transformer blocks and of the patch embedding / head
is an int8 GEMM with per-token activation and per-channel weight scales,
after a 256-wide Hadamard rotation. The weights are quantized here from the
checkpoint when the engine starts. Its token counts are run-time values, so
one compiled program serves every size whose image tokens plus caption
tokens fit the bucket (4608 by default: 1024 x 1024 with up to 512 caption
tokens). --backend xla runs zimage_ref's bf16 DiT instead (the baseline).

The TUDA graph's arguments are SHARED_NAMES, then LAYER_NAMES per block (the
2 noise refiner blocks, then the 30 main blocks). tuda_math_step is the
graph's math written with XLA ops on the same arguments: what the graph must
compute, kernel by kernel, used by compare.py to check it on the TPU.
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np

import jax
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zimage_ref as Z  # noqa: E402

F32, BF = jnp.float32, jnp.bfloat16
G = 256  # rotation group
P = 256  # patch columns in the graph (64 used)

SHARED_NAMES = ["n", "n_img", "latent", "cap", "cos", "sin", "had", "we", "se", "be",
                "wh", "sh", "bh", "a_final", "b_final"]
LAYER_NAMES = ["a1", "gw1", "a2", "gw2", "qn", "kn", "wqkv", "sqkv", "wo", "so",
               "w13", "s13", "w2", "s2"]
VEC_NAMES = ["a1", "gw1", "a2", "gw2"]  # per step; the rest are per model


def hadamard(n=G, kind="sylvester"):
  """The n x n rotation, orthonormal, entries +-1/16 for n = 256 (exact in
  bf16). sylvester: [[H, H], [H, -H]] (the engine's own quantization);
  regular: the Kronecker power of [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],
  [-1,1,1,1]] (every row sums to the same value), the rotation of
  ComfyUI's int8 ConvRot checkpoints."""
  if kind == "sylvester":
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < n:
      h = np.block([[h, h], [h, -h]])
  elif kind == "regular":
    h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], np.float32)
    h = h4
    while h.shape[0] < n:
      h = np.kron(h, h4)
  else:
    raise ValueError(kind)
  assert h.shape[0] == n
  return h / np.sqrt(n)


# ---------------------------------------------------------------------------
# Checkpoint


class Checkpoint:
  """The transformer's tensors, read lazily from the (f32) safetensors."""

  def __init__(self, folder):
    self.folder = folder
    self.cfg = Z.DitConfig(Z.load_config(folder, "transformer"))
    self.tensors = {}
    tdir = os.path.join(folder, "transformer")
    for f in sorted(os.listdir(tdir)):
      if f.endswith(".safetensors"):
        self.tensors.update(Z.read_safetensors(os.path.join(tdir, f)))

  def get(self, name, dtype=BF):
    return jnp.asarray(np.asarray(self.tensors[name]), dtype)

  def prefix(self, pre, dtype=BF):
    return {k[len(pre):]: self.get(k, dtype) for k in self.tensors if k.startswith(pre)}

  def shared(self):
    """Everything outside the 30 main blocks and the noise refiners."""
    skip = ("layers.", "noise_refiner.")
    return {k: self.get(k) for k in self.tensors if not k.startswith(skip)}

  def all(self):
    return {k: self.get(k) for k in self.tensors}


class ConvRotWeights:
  """A ComfyUI int8 ConvRot transformer file (e.g. Comfy-Org/z_image_turbo,
  split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors).
  Every linear layer of the blocks is stored as `<layer>.weight` int8 [N, K]
  (each 256-group of K already multiplied by the regular Hadamard rotation)
  and `<layer>.weight_scale` f32 [N, 1], with `<layer>.comfy_quant` naming
  the format ({"format": "int8_tensorwise", "convrot": true,
  "convrot_groupsize": 256}): exactly the engine's per-channel W8A8 layout.
  Only the four GEMMs of each block are taken from it; the rest (norms,
  embedders, adaLN) comes from the original checkpoint."""

  LINEARS = {"qkv": "attention.qkv", "o": "attention.out",
             "w1": "feed_forward.w1", "w3": "feed_forward.w3", "w2": "feed_forward.w2"}

  def __init__(self, path):
    self.t = Z.read_safetensors(path) if isinstance(path, str) else path  # or {name: array}
    probe = self.t["layers.0.attention.qkv.comfy_quant"]
    q = json.loads(bytes(np.asarray(probe)).decode())
    if not (q.get("format") == "int8_tensorwise" and q.get("convrot") and
            q.get("convrot_groupsize") == G):
      raise ValueError(f"not an int8 ConvRot (group {G}) file: {q}")

  def get(self, pre, which):
    k = pre + self.LINEARS[which]
    return (jnp.asarray(np.asarray(self.t[k + ".weight"])),
            jnp.asarray(np.asarray(self.t[k + ".weight_scale"]), F32).reshape(1, -1))


# ---------------------------------------------------------------------------
# Quantization and packing (on the device, one block at a time)


@jax.jit
def quantize_rows(w, hm):
  """w [N, K] (bf16 or f32) -> (int8 [N, K] of w with each 256-group of K
  rotated by hm, f32 [1, N] channel scale)."""
  n, k = w.shape
  r = jnp.einsum("ngk,kj->ngj", w.astype(F32).reshape(n, k // G, G), hm,
                 precision=jax.lax.Precision.HIGHEST).reshape(n, k)
  amax = jnp.maximum(jnp.max(jnp.abs(r), axis=1), 1e-12)
  q = jnp.round(r * (127.0 / amax)[:, None]).astype(jnp.int8)
  return q, (amax / 127.0).reshape(1, n)


def interleave_ff13(w1, w3, block):
  """[F, C] x 2 -> [2F, C]: each `block` rows hold block / 2 rows of w1, then
  the same rows of w3 (gemm_ff13's SwiGLU epilogue reads them so)."""
  f, c = w1.shape
  h = block // 2
  return jnp.stack([w1.reshape(f // h, h, c), w3.reshape(f // h, h, c)], 1).reshape(2 * f, c)


def pack_block(get, hm, ff13_block):
  """The per-model arguments of one block (LAYER_NAMES minus VEC_NAMES)
  from its bf16 weights; get(name) reads a tensor of the block."""
  out = {}
  wqkv = jnp.concatenate([get("attention.to_q.weight"), get("attention.to_k.weight"),
                          get("attention.to_v.weight")], 0)
  out["wqkv"], out["sqkv"] = quantize_rows(wqkv, hm)
  del wqkv
  out["wo"], out["so"] = quantize_rows(get("attention.to_out.0.weight"), hm)
  w13 = interleave_ff13(get("feed_forward.w1.weight"), get("feed_forward.w3.weight"), ff13_block)
  out["w13"], out["s13"] = quantize_rows(w13, hm)
  del w13
  out["w2"], out["s2"] = quantize_rows(get("feed_forward.w2.weight"), hm)
  out["qn"] = get("attention.norm_q.weight").astype(F32).reshape(1, -1)
  out["kn"] = get("attention.norm_k.weight").astype(F32).reshape(1, -1)
  return out


def pack_block_convrot(cr, pre, get, ff13_block, device):
  """pack_block with the int8 GEMM weights taken from a ConvRot file."""
  put = lambda t: jax.device_put(t, device)
  out = {}
  out["wqkv"], out["sqkv"] = map(put, cr.get(pre, "qkv"))
  out["wo"], out["so"] = map(put, cr.get(pre, "o"))
  (q1, s1), (q3, s3) = cr.get(pre, "w1"), cr.get(pre, "w3")
  out["w13"] = put(interleave_ff13(q1, q3, ff13_block))
  out["s13"] = put(interleave_ff13(s1.reshape(-1, 1), s3.reshape(-1, 1), ff13_block).reshape(1, -1))
  out["w2"], out["s2"] = map(put, cr.get(pre, "w2"))
  out["qn"] = get("attention.norm_q.weight").astype(F32).reshape(1, -1)
  out["kn"] = get("attention.norm_k.weight").astype(F32).reshape(1, -1)
  return out


def pack_model(ck, build, device, convrot=None):
  """All per-model graph arguments, quantized on the device block by block,
  plus what the per-step vectors need (norm weights, adaLN). With convrot
  (a ConvRotWeights), the blocks' int8 weights are that file's and the
  rotation its regular Hadamard; the patch embedding and the head (not
  quantized in the file) are quantized here with the same rotation."""
  cfg = ck.cfg
  if convrot is not None and build.get("rot", 0) == 1:
    raise ValueError("this build's GEMMs use the butterfly rotation (ZI_ROT=1), exact only "
                     "for the Sylvester Hadamard; rebuild with ZI_ROT=0 for --convrot")
  kind = "regular" if convrot is not None else "sylvester"
  hm = jnp.asarray(hadamard(kind=kind), F32)
  C = cfg.dim
  m = {"had": jnp.asarray(hadamard(kind=kind), BF)}
  we = jnp.pad(ck.get("all_x_embedder.2-1.weight"), ((0, 0), (0, P - 64)))
  m["we"], m["se"] = quantize_rows(we, hm)
  m["be"] = ck.get("all_x_embedder.2-1.bias", F32).reshape(1, C)
  wh = jnp.pad(ck.get("all_final_layer.2-1.linear.weight"), ((0, P - 64), (0, 0)))
  m["wh"], m["sh"] = quantize_rows(wh, hm)
  m["bh"] = jnp.pad(ck.get("all_final_layer.2-1.linear.bias", F32), (0, P - 64)).reshape(1, P)
  m["b_final"] = jnp.zeros((1, C), F32)
  blocks, mods = [], []
  names = [f"noise_refiner.{i}." for i in range(cfg.n_refiner)] + \
          [f"layers.{i}." for i in range(cfg.n_layers)]
  for pre in names:
    get = lambda k, pre=pre: jax.device_put(ck.get(pre + k), device)
    if convrot is None:
      blocks.append(jax.block_until_ready(pack_block(get, hm, build["ff13_block"])))
    else:
      blocks.append(jax.block_until_ready(
          pack_block_convrot(convrot, pre, get, build["ff13_block"], device)))
    mods.append({k: get(k) for k in ("adaLN_modulation.0.weight", "adaLN_modulation.0.bias",
                                     "attention_norm1.weight", "attention_norm2.weight",
                                     "ffn_norm1.weight", "ffn_norm2.weight")})
  m["blocks"] = blocks
  # Stacked for one batched product per step.
  m["mod_w"] = jnp.stack([d["adaLN_modulation.0.weight"] for d in mods])   # [L, 4C, 256]
  m["mod_b"] = jnp.stack([d["adaLN_modulation.0.bias"] for d in mods])     # [L, 4C]
  m["norms"] = jnp.stack([jnp.stack([d["attention_norm1.weight"], d["attention_norm2.weight"],
                                     d["ffn_norm1.weight"], d["ffn_norm2.weight"]])
                          for d in mods]).astype(F32)                      # [L, 4, C]
  for k in ("t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias", "t_embedder.mlp.2.weight",
            "t_embedder.mlp.2.bias", "all_final_layer.2-1.adaLN_modulation.1.weight",
            "all_final_layer.2-1.adaLN_modulation.1.bias"):
    m[k] = jax.device_put(ck.get(k), device)
  m["ff13_block"] = int(build["ff13_block"])
  m["rot"] = int(build.get("rot", 1))
  return m


def save_packed(m, folder):
  """pack_model's result to a folder (one .npy per array; bf16 stored as its
  bits), so a rerun reads ~6 GB of int8 instead of the 24.6 GB checkpoint."""
  os.makedirs(folder, exist_ok=True)
  flat = {k: v for k, v in m.items() if k != "blocks"}
  for i, blk in enumerate(m["blocks"]):
    flat.update({f"blocks.{i}.{k}": v for k, v in blk.items()})
  dtypes = {}
  for k, v in flat.items():
    a = np.asarray(v)
    dtypes[k] = str(a.dtype)
    if a.dtype == jnp.bfloat16:
      a = a.view(np.uint16)
    np.save(os.path.join(folder, k + ".npy"), a)
  json.dump({"dtypes": dtypes, "n_blocks": len(m["blocks"])},
            open(os.path.join(folder, "packed.json"), "w"))


def save_packed_safetensors(m, path):
  """Write pack_model's result as a single .safetensors file for zimage_host."""
  flat = {k: v for k, v in m.items() if k != "blocks"}
  for i, blk in enumerate(m["blocks"]):
    flat.update({f"blocks.{i}.{k}": v for k, v in blk.items()})
  meta = {}
  if "ff13_block" in m:
    meta["ff13_block"] = str(int(m["ff13_block"]))
  if "rot" in m:
    meta["rot"] = str(int(m["rot"]))
  Z.write_safetensors(path, flat, metadata=meta or None)


def load_packed(folder, device):
  meta = json.load(open(os.path.join(folder, "packed.json")))
  m, blocks = {}, [{} for _ in range(meta["n_blocks"])]
  for k, dt in meta["dtypes"].items():
    a = np.load(os.path.join(folder, k + ".npy"), mmap_mode="r")
    a = jax.device_put(np.asarray(a).view(BF) if dt == "bfloat16" else np.asarray(a), device)
    if k.startswith("blocks."):
      _, i, name = k.split(".", 2)
      blocks[int(i)][name] = a
    else:
      m[k] = a
  m["blocks"] = blocks
  return m


# ---------------------------------------------------------------------------
# Per step and per prompt inputs


COND_KEYS = ("mod_w", "mod_b", "norms", "t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias",
             "t_embedder.mlp.2.weight", "t_embedder.mlp.2.bias",
             "all_final_layer.2-1.adaLN_modulation.1.weight",
             "all_final_layer.2-1.adaLN_modulation.1.bias")


def make_step_vectors(cfg):
  @jax.jit
  def vectors(m, t):
    adaln = Z.time_embed(m, t, cfg)                                   # [256] bf16
    mod = jax.vmap(lambda w, b: Z.linear(adaln[None], w, b)[0])(m["mod_w"], m["mod_b"])
    s_msa, g_msa, s_mlp, g_mlp = jnp.split(mod, 4, axis=1)
    one = jnp.ones((), BF)
    f = lambda a: a.astype(F32)
    nw = m["norms"]
    vec = jnp.stack([nw[:, 0] * f(one + s_msa), f(jnp.tanh(g_msa)) * nw[:, 1],
                     nw[:, 2] * f(one + s_mlp), f(jnp.tanh(g_mlp)) * nw[:, 3]], 1)  # [L, 4, C]
    fl = Z.linear(Z.silu(adaln)[None], m["all_final_layer.2-1.adaLN_modulation.1.weight"],
                  m["all_final_layer.2-1.adaLN_modulation.1.bias"])[0]
    a_final = (jnp.ones((), BF) + fl).astype(F32).reshape(1, -1)
    # One output per graph argument: indexing a device array per block on
    # the host would cost a dispatch each (~0.3 ms x 128 per step).
    return tuple(tuple(vec[l, i][None] for i in range(4)) for l in range(vec.shape[0])), a_final

  def step_vectors(m, t):
    """The per-step graph vectors for model time t: per block (a1, gw1, a2,
    gw2), each f32 [1, C], and a_final. The block's bf16
    products are folded: a = norm weight * (1 + scale), gw = tanh(gate) *
    norm weight (1 + scale and tanh(gate) rounded to bf16 as in diffusers)."""
    return vectors({k: m[k] for k in COND_KEYS}, t)
  return step_vectors


def rope_rows(cfg, ht, wt, lp, bucket):
  """cos / sin_signed [bucket, 128] f32: image rows, then caption rows, as the
  kernels take them (each angle on two lanes, sin as (-sin, +sin))."""
  ipos, cpos = Z.positions(ht, wt, lp)
  c, s = Z.rope_tables(np.concatenate([ipos, cpos], 0), cfg.axes_dims, cfg.rope_theta)
  cos = np.repeat(c, 2, axis=1)
  sin = np.stack([-s, s], -1).reshape(s.shape[0], -1)
  pad = ((0, bucket - cos.shape[0]), (0, 0))
  return np.pad(cos, pad).astype(np.float32), np.pad(sin, pad).astype(np.float32)


def caption_params(ck, device):
  cfg = ck.cfg
  p = {k: jax.device_put(ck.get(k), device)
       for k in ("cap_embedder.0.weight", "cap_embedder.1.weight", "cap_embedder.1.bias",
                 "cap_pad_token")}
  for i in range(cfg.n_refiner):
    p.update({f"context_refiner.{i}." + k: jax.device_put(v, device)
              for k, v in ck.prefix(f"context_refiner.{i}.").items()})
  return p


def encode_prompt(folder, prompt, device):
  """Caption features [L, 2560] (bf16): Qwen3's hidden_states[-2] over the
  prompt's chat-template tokens, the token ids and the encoder's ms per
  prompt once compiled. The text encoder is freed afterwards."""
  from transformers import AutoTokenizer

  tok = AutoTokenizer.from_pretrained(os.path.join(folder, "tokenizer"))
  ids = Z.prompt_ids(tok, prompt)
  tcfg = Z.Qwen3Config(Z.load_config(folder, "text_encoder"))
  p = Z.load_safetensors(os.path.join(folder, "text_encoder"), dtype=BF, strip="model.",
                         device=device)
  enc = jax.jit(lambda p, ids: Z.text_encode(p, tcfg, ids))
  feats = jax.block_until_ready(enc(p, jnp.asarray(ids)))
  ts = []  # compiled calls: the per-prompt cost (one call alone can be far off)
  for _ in range(5):
    t0 = time.perf_counter()
    feats = jax.block_until_ready(enc(p, jnp.asarray(ids)))
    ts.append((time.perf_counter() - t0) * 1e3)
  ms = float(np.median(ts))
  del p
  gc.collect()
  return feats, ids, ms


def initial_noise(seed, h, w):
  """[16, h, w] f32: torch.randn with the pipeline's CPU generator when torch
  is installed (the same noise as diffusers), numpy otherwise."""
  try:
    import torch

    g = torch.Generator("cpu").manual_seed(seed)
    return torch.randn((1, 16, h, w), generator=g, dtype=torch.float32)[0].numpy()
  except ImportError:
    return np.random.default_rng(seed).standard_normal((16, h, w)).astype(np.float32)


# ---------------------------------------------------------------------------
# The TUDA program


def load_program(path, device):
  from jax._src import compiler, xla_bridge
  from jax._src.interpreters import mlir as jmlir
  from jax._src.lib import _jax as xc
  from jax._src.lib.mlir import ir

  backend = xla_bridge.get_backend()
  with jmlir.make_ir_context():
    module = ir.Module.parse(open(path).read())
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    return compiler.backend_compile_and_load(backend, module, xc.DeviceList((device,)), opts, [])


def call_program(exe, args):
  res = exe.execute_sharded(list(args)).disassemble_into_single_device_arrays()
  return res[0][0]


class StepInputs:
  """Everything a step needs but the latent, for one prompt and size."""

  def __init__(self, m, cfg, build, cap, ht, wt, device):
    S = build["bucket"]
    self.ht, self.wt = ht, wt
    self.n_img = ht * wt
    lp = cap.shape[0]
    self.n = self.n_img + lp
    if self.n_img % Z.SEQ_MULTI_OF or self.n > S:
      raise ValueError(f"{self.n_img} image + {lp} caption tokens do not fit the bucket of {S}")
    rows = jnp.zeros((S, cfg.dim), BF).at[self.n_img:self.n].set(cap.astype(BF))
    cos, sin = rope_rows(cfg, ht, wt, lp, S)
    put = lambda a: jax.device_put(a, device)
    self.shared = dict(n=put(jnp.int32(self.n)), n_img=put(jnp.int32(self.n_img)),
                       cap=put(rows), cos=put(cos), sin=put(sin))
    self.S, self.m, self.cfg = S, m, cfg

  def latent_rows(self, latent):
    x = Z.patchify(latent.astype(BF), self.cfg.patch)
    return jnp.pad(x, ((0, self.S - x.shape[0]), (0, P - x.shape[1])))

  def args(self, latent_rows, vec, a_final):
    m = self.m
    sh = dict(self.shared, latent=latent_rows, a_final=a_final)
    for k in ("had", "we", "se", "be", "wh", "sh", "bh", "b_final"):
      sh[k] = m[k]
    out = [sh[k] for k in SHARED_NAMES]
    for l, blk in enumerate(m["blocks"]):
      for k in LAYER_NAMES:
        out.append(vec[l][VEC_NAMES.index(k)] if k in VEC_NAMES else blk[k])
    return out

  def model_out(self, rows):
    c = self.cfg.in_channels
    return Z.unpatchify(rows[:self.n_img, :64], c, self.ht * 2, self.wt * 2, self.cfg.patch)


# ---------------------------------------------------------------------------
# The graph's math in XLA (each kernel's roundings), on the same arguments


def _rms(x, eps=1e-5):
  xf = x.astype(F32)
  inv = jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps)
  return (xf * inv).astype(BF).astype(F32)


def k_rms_mod(x, a):
  return (_rms(x) * a).astype(BF)


def k_res(x, y, gw):
  return (x.astype(F32) + (_rms(y) * gw).astype(BF).astype(F32)).astype(BF)


def k_headnorm_rope(t, w, cos, sin, H):
  s = t.shape[0]
  x = t.reshape(s, H, 128)
  n = (_rms(x) * w.reshape(1, 1, 128)).astype(BF).astype(F32)
  sw = n.reshape(s, H, 64, 2)[..., ::-1].reshape(s, H, 128)
  return (n * cos[:, None] + sw * sin[:, None]).astype(BF).reshape(s, H * 128)


def k_attn(q, k, v, H):
  s = q.shape[0]
  qh, kh, vh = (a.reshape(s, H, 128) for a in (q, k, v))
  qs = (qh.astype(F32) * (1 / np.sqrt(128))).astype(BF)
  sc = jnp.einsum("qhd,khd->hqk", qs, kh, preferred_element_type=F32)
  p = jnp.exp(sc - sc.max(-1, keepdims=True))
  o = jnp.einsum("hqk,khd->qhd", p.astype(BF), vh, preferred_element_type=F32)
  o = o / p.sum(-1).transpose(1, 0)[..., None]
  return o.astype(BF).reshape(s, H * 128)


def k_gemm(x, wq, ws, had, b=None, epi=None, block=None):
  r = jnp.einsum("sgk,kj->sgj", x.astype(F32).reshape(x.shape[0], -1, G), had.astype(F32),
                 precision=jax.lax.Precision.HIGHEST).reshape(x.shape)
  amax = jnp.maximum(jnp.max(jnp.abs(r), 1, keepdims=True), 1e-12)
  xq = jnp.round(r * (127.0 / amax)).astype(jnp.int8)
  acc = jax.lax.dot_general(xq, wq, (((1,), (1,)), ((), ())), preferred_element_type=jnp.int32)
  y = acc.astype(F32) * (amax / 127.0) * ws
  if b is not None:
    y = y + b
  t = y.astype(BF).astype(F32)
  if epi == "swiglu":
    h = block // 2
    t = t.reshape(t.shape[0], -1, 2, h)
    a, g = t[:, :, 0], t[:, :, 1]
    s = (a * jax.nn.sigmoid(a)).astype(BF).astype(F32)
    return (s * g).astype(BF).reshape(t.shape[0], -1)
  return t.astype(BF)


def k_ln_mod(x, a, b):
  xf = x.astype(F32)
  d = xf - xf.mean(-1, keepdims=True)
  inv = jax.lax.rsqrt((d * d).mean(-1, keepdims=True) + 1e-6)
  return (d * inv * a + b).astype(BF)


def tuda_math_step(args, H, n_refiners, ff13_block):
  """The graph's output rows [n_img, 256] from its argument list, with XLA
  ops on exactly n_img / n rows. args as StepInputs.args builds them; n and
  n_img must be Python ints here."""
  ns = len(SHARED_NAMES)
  a = dict(zip(SHARED_NAMES, args[:ns]))
  L = (len(args) - ns) // len(LAYER_NAMES)
  ls = [dict(zip(LAYER_NAMES, args[ns + i * len(LAYER_NAMES):ns + (i + 1) * len(LAYER_NAMES)]))
        for i in range(L)]
  n, ni = int(a["n"]), int(a["n_img"])
  had = a["had"]
  x = k_gemm(a["latent"][:ni], a["we"], a["se"], had, a["be"])
  m = None
  for l, b in enumerate(ls):
    cnt = ni if l < n_refiners else n
    if l == n_refiners:
      x = jnp.concatenate([x[:ni], a["cap"][ni:n]], 0)
    if l in (0, n_refiners):
      m = k_rms_mod(x, b["a1"])
    cos, sin = a["cos"][:cnt], a["sin"][:cnt]
    qkv = k_gemm(m, b["wqkv"], b["sqkv"], had)
    C = qkv.shape[1] // 3
    q = k_headnorm_rope(qkv[:, :C], b["qn"], cos, sin, H)
    k = k_headnorm_rope(qkv[:, C:2 * C], b["kn"], cos, sin, H)
    att = k_attn(q, k, qkv[:, 2 * C:], H)
    x = k_res(x, k_gemm(att, b["wo"], b["so"], had), b["gw1"])
    m1 = k_rms_mod(x, b["a2"])
    f = k_gemm(k_gemm(m1, b["w13"], b["s13"], had, epi="swiglu", block=ff13_block),
               b["w2"], b["s2"], had)
    x = k_res(x, f, b["gw2"])
    if l + 1 < L and l + 1 != n_refiners:
      m = k_rms_mod(x, ls[l + 1]["a1"])
  mf = k_ln_mod(x[:ni], a["a_final"], a["b_final"])
  return k_gemm(mf, a["wh"], a["sh"], had, a["bh"])


# ---------------------------------------------------------------------------
# Generation


def vae_decode(folder, z, device):
  vcfg = Z.load_config(folder, "vae")
  p = Z.load_safetensors(os.path.join(folder, "vae"), dtype=BF, prefix="decoder.",
                         strip="decoder.", device=device)
  t0 = time.perf_counter()
  img = jax.block_until_ready(jax.jit(lambda p, z: Z.vae_decode(p, z, vcfg))(p, z))
  return np.asarray(img), time.perf_counter() - t0


def sample(step_fn, latent0, steps, on_step=None):
  """The Euler loop; step_fn(latent, t) -> model output. Returns the final
  latent and the per-step wall times (ms)."""
  sig = Z.sigmas(steps)
  ts = Z.model_times(sig)
  lat = jnp.asarray(latent0, F32)
  times = []
  for i in range(steps):
    t0 = time.perf_counter()
    out = step_fn(lat, ts[i])
    lat = jax.block_until_ready(Z.euler_step(lat, out, sig[i], sig[i + 1]))
    times.append((time.perf_counter() - t0) * 1e3)
    if on_step:
      on_step(i, lat, out)
  return lat, times


def tuda_stepper(m, cfg, build, cap, ht, wt, exe, device):
  inp = StepInputs(m, cfg, build, cap, ht, wt, device)
  vecs = make_step_vectors(cfg)
  prep = jax.jit(inp.latent_rows)
  post = jax.jit(inp.model_out)

  def step(lat, t):
    vec, a_final = vecs(m, jnp.float32(t))
    return post(call_program(exe, inp.args(prep(lat), vec, a_final)))
  return step, inp, vecs, prep


def xla_stepper(p, cfg):
  fwd = jax.jit(lambda p, lat, t, cap: Z.dit_forward(p, cfg, lat, t, cap))
  return lambda cap: (lambda lat, t: fwd(p, lat, jnp.float32(t), cap))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", required=True)
  ap.add_argument("--build", help="build_zimage.sh's directory with zimage_step.stablehlo.mlir")
  ap.add_argument("--jit", action="store_true",
                  help="dynamically JIT-compile (and optionally auto-tune) the Z-Image build via engine/jit.py")
  ap.add_argument("--autotune", choices=["off", "db", "miss", "fast"], default="db",
                  help="JIT tuning policy (with --jit): off, db, miss, or roofline-guided fast")
  ap.add_argument("--tune-db", help="tuning database JSON for --jit")
  ap.add_argument("--tune-device", help="TPU device name for --jit (e.g. 'TPU v6 lite')")
  ap.add_argument("--bucket", type=int, default=4608, help="bucket row count for --jit")
  ap.add_argument("--cache-dir", help="JIT artifact cache directory")
  ap.add_argument("--fast-top-k", type=int, default=12, help="Top-K candidates for --autotune fast")
  ap.add_argument("--fuse-res", action="store_true", help="enable ZI_FUSE_RES=1 for --jit")
  ap.add_argument("--prompt", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--size", default="1024x1024")
  ap.add_argument("--steps", type=int, default=8)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--backend", choices=["tuda", "xla"], default="tuda")
  ap.add_argument("--convrot", help="a ComfyUI int8 ConvRot transformer .safetensors: its "
                  "int8 weights in place of the engine's own quantization (tuda backend)")
  ap.add_argument("--save-safetensors", help="export packed weights as .safetensors for zimage_host and exit")
  a = ap.parse_args()
  if a.backend == "tuda" and not a.build:
    if not a.jit:
      ap.error("--build or --jit is required for --backend tuda")
    sys.path.insert(0, os.path.dirname(HERE))
    import jit as tuda_jit  # noqa: E402
    dev_name = a.tune_device
    if not dev_name:
      try:
        dev_name = jax.devices()[0].device_kind
      except Exception:  # noqa: BLE001
        dev_name = ""
    sess = tuda_jit.JitSession(
        cache_dir=a.cache_dir, tune_db=a.tune_db, device=dev_name,
        autotune=a.autotune, fast_top_k=a.fast_top_k,
    )
    a.build = sess.ensure_zimage_build(bucket=a.bucket, fuse_res=a.fuse_res)
  if a.save_safetensors:
    dev = jax.devices()[0]
    ck = Checkpoint(a.model)
    build = json.load(open(os.path.join(a.build, "zimage_build.json")))
    m = pack_model(ck, build, dev, ConvRotWeights(a.convrot) if a.convrot else None)
    save_packed_safetensors(m, a.save_safetensors)
    print(f"wrote {a.save_safetensors}")
    return
  dev = jax.devices()[0]
  W, Hh = (int(v) for v in a.size.split("x"))
  ht, wt = Hh // 16, W // 16
  t_all = time.perf_counter()
  feats, ids, te_ms = encode_prompt(a.model, a.prompt, dev)
  ck = Checkpoint(a.model)
  cfg = ck.cfg
  cp = caption_params(ck, dev)
  cap = jax.block_until_ready(jax.jit(lambda p, f: Z.prepare_caption(p, f, cfg))(cp, feats))
  del cp
  if a.backend == "tuda":
    build = json.load(open(os.path.join(a.build, "zimage_build.json")))
    m = pack_model(ck, build, dev, ConvRotWeights(a.convrot) if a.convrot else None)
    exe = load_program(os.path.join(a.build, "zimage_step.stablehlo.mlir"), dev)
    step, *_ = tuda_stepper(m, cfg, build, cap, ht, wt, exe, dev)
  else:
    p = jax.device_put(ck.all(), dev)
    step = xla_stepper(p, cfg)(cap)
  lat0 = initial_noise(a.seed, Hh // 8, W // 8)
  t0 = time.perf_counter()
  lat, times = sample(step, lat0, a.steps)
  t_dit = time.perf_counter() - t0
  if a.backend == "tuda":
    del m
  else:
    del p
  gc.collect()
  img, t_vae = vae_decode(a.model, lat, dev)
  from PIL import Image

  Image.fromarray(Z.to_uint8(img)).save(a.out)
  print(json.dumps(dict(out=a.out, backend=a.backend, size=a.size, steps=a.steps,
                        prompt_tokens=len(ids), text_encoder_ms=round(te_ms, 1),
                        step_ms=[round(t, 1) for t in times], sampling_s=round(t_dit, 3),
                        vae_s=round(t_vae, 3), total_s=round(time.perf_counter() - t_all, 1))))


if __name__ == "__main__":
  main()
