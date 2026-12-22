#!/usr/bin/env python3
"""engine.py's packing and the TUDA graph's math, checked on the CPU.

A small random Z-Image transformer (dim 768, 6 heads, 2 + 1 refiner blocks,
SwiGLU 2048) goes through engine.py exactly as the real one does: weights
quantized and packed (fused qkv, w1 / w3 interleaved per GEMM block, padded
patch embedding and head), caption rows, RoPE tables and per-step vectors
built, the graph's argument list assembled. tuda_math_step (each kernel's
math in XLA) must then give zimage_ref's bf16 DiT output up to the W8A8
quantization error, for two image sizes in one bucket (the same arguments
apart from the token counts), and the per-step vectors must be the
reference's modulation.
  python3 check_engine.py            (jax and numpy; torch / diffusers
                                       optional: without them the weights are
                                       random numpy, not a diffusers model)
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import jax  # noqa: E402

jax.config.update("jax_platforms", "cpu")
import jax.numpy as jnp  # noqa: E402

import engine as E  # noqa: E402
import zimage_ref as Z  # noqa: E402

CFG = dict(all_patch_size=[2], all_f_patch_size=[1], in_channels=16, dim=768, n_layers=2,
           n_refiner_layers=1, n_heads=6, n_kv_heads=6, norm_eps=1e-5, qk_norm=True,
           cap_feat_dim=64, rope_theta=256.0, t_scale=1000.0, axes_dims=[32, 48, 48],
           axes_lens=[128, 64, 64])
BUCKET = 320
BUILD = {"bucket": BUCKET, "ff13_block": 512}


def random_weights(cfg):
  """Tensor name -> f32 array, the checkpoint's names and shapes."""
  rng = np.random.default_rng(0)
  C, F, D = cfg.dim, cfg.ffn, cfg.head_dim
  w = {}

  def lin(name, o, i, bias=False, scale=1.0):
    w[name + ".weight"] = rng.standard_normal((o, i)) * scale / np.sqrt(i)
    if bias:
      w[name + ".bias"] = rng.standard_normal(o) * 0.1

  def norm(name, n):
    w[name + ".weight"] = 1 + 0.3 * rng.standard_normal(n)

  def blk(pre, mod):
    for x in "qkv":
      lin(pre + f"attention.to_{x}", C, C)
    lin(pre + "attention.to_out.0", C, C)
    norm(pre + "attention.norm_q", D)
    norm(pre + "attention.norm_k", D)
    for x in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"):
      norm(pre + x, C)
    lin(pre + "feed_forward.w1", F, C)
    lin(pre + "feed_forward.w3", F, C)
    lin(pre + "feed_forward.w2", C, F)
    if mod:
      lin(pre + "adaLN_modulation.0", 4 * C, 256, bias=True, scale=0.3)

  for i in range(cfg.n_refiner):
    blk(f"noise_refiner.{i}.", True)
    blk(f"context_refiner.{i}.", False)
  for i in range(cfg.n_layers):
    blk(f"layers.{i}.", True)
  lin("all_x_embedder.2-1", C, 64, bias=True)
  lin("all_final_layer.2-1.linear", 64, C, bias=True)
  lin("all_final_layer.2-1.adaLN_modulation.1", C, 256, bias=True, scale=0.3)
  lin("t_embedder.mlp.0", 1024, 256, bias=True)
  lin("t_embedder.mlp.2", 256, 1024, bias=True)
  norm("cap_embedder.0", cfg.cap_feat_dim)
  lin("cap_embedder.1", C, cfg.cap_feat_dim, bias=True)
  w["x_pad_token"] = rng.standard_normal((1, C)) * 0.5
  w["cap_pad_token"] = rng.standard_normal((1, C)) * 0.5
  return {k: v.astype(np.float32) for k, v in w.items()}


class FakeCheckpoint(E.Checkpoint):
  def __init__(self, cfg, tensors):  # pylint: disable=super-init-not-called
    self.cfg, self.tensors = cfg, tensors


def convrot_file(ck, cfg):
  """What a ComfyUI int8 ConvRot file holds for these weights: each block's
  linear layers rotated by the regular Hadamard, int8 with f32 [N, 1] scales
  (amax here; the real files clip some layers)."""
  h = E.hadamard(kind="regular").astype(np.float64)
  tag = np.frombuffer(b'{"format": "int8_tensorwise", "convrot": true, '
                      b'"convrot_groupsize": 256}', np.uint8)
  out = {}
  t = ck.tensors
  pres = [f"noise_refiner.{i}." for i in range(cfg.n_refiner)] + \
         [f"layers.{i}." for i in range(cfg.n_layers)]
  for pre in pres:
    ws = {"attention.qkv": np.concatenate([t[pre + f"attention.to_{x}.weight"] for x in "qkv"]),
          "attention.out": t[pre + "attention.to_out.0.weight"]}
    for x in ("w1", "w2", "w3"):
      ws["feed_forward." + x] = t[pre + f"feed_forward.{x}.weight"]
    for name, w in ws.items():
      n, k = w.shape
      r = (w.astype(np.float64).reshape(n, k // E.G, E.G) @ h).reshape(n, k)
      sc = np.abs(r).max(1, keepdims=True) / 127
      out[pre + name + ".weight"] = np.round(r / sc).astype(np.int8)
      out[pre + name + ".weight_scale"] = sc.astype(np.float32)
      out[pre + name + ".comfy_quant"] = tag
  return out


def rel(a, b):
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
  cfg = Z.DitConfig(CFG)
  ck = FakeCheckpoint(cfg, random_weights(cfg))
  dev = jax.devices()[0]
  m = E.pack_model(ck, BUILD, dev)
  p = ck.all()
  rng = np.random.default_rng(1)
  cap_feats = jnp.asarray(rng.standard_normal((20, cfg.cap_feat_dim)), Z.BF)
  cap = Z.prepare_caption(E.caption_params(ck, dev), cap_feats, cfg)
  vectors = E.make_step_vectors(cfg)
  ok = True

  # The per-step vectors against the reference's modulation of block 0.
  t = 0.4
  vec, a_final = vectors(m, jnp.float32(t))
  adaln = Z.time_embed(p, t, cfg)
  mod = Z.block_modulation(Z.sub(p, "noise_refiner.0."), adaln)
  want = np.asarray(p["noise_refiner.0.attention_norm1.weight"], np.float32) * \
      np.asarray(mod[0].astype(jnp.float32))
  err = rel(vec[0][0][0], want)
  print(f"step vectors (block 0 a1)        rel err {err:.2e}")
  ok &= err < 1e-2

  # Roundtrip packed safetensors via zero-dependency writer/reader.
  with tempfile.TemporaryDirectory() as td:
    st_path = os.path.join(td, "packed.safetensors")
    E.save_packed_safetensors(m, st_path)
    loaded = Z.read_safetensors(st_path)
    flat_n = len(m) - 1 + sum(len(b) for b in m["blocks"])
    rt_ok = (len(loaded) == flat_n and
             loaded["mod_w"].shape == m["mod_w"].shape and
             np.array_equal(np.asarray(loaded["blocks.0.wqkv"]),
                            np.asarray(m["blocks"][0]["wqkv"])) and
             np.array_equal(np.asarray(loaded["had"]).view(np.uint16),
                            np.asarray(m["had"]).view(np.uint16)))
    print(f"packed safetensors roundtrip     {'ok' if rt_ok else 'FAIL'} ({len(loaded)} tensors)")
    ok &= rt_ok

  # The engine's own quantization at two sizes, then a ConvRot file's
  # weights (regular Hadamard, packed from the file's layout).
  mc = E.pack_model(ck, BUILD, dev, E.ConvRotWeights(convrot_file(ck, cfg)))
  for mm, ht, wt, tag in ((m, 8, 8, "W8A8"), (m, 8, 12, "W8A8"), (mc, 8, 8, "ConvRot file")):
    lat = jnp.asarray(rng.standard_normal((16, 2 * ht, 2 * wt)), jnp.float32)
    inp = E.StepInputs(mm, cfg, BUILD, cap, ht, wt, dev)
    args = inp.args(inp.latent_rows(lat), vec, a_final)
    rows = E.tuda_math_step(args, cfg.n_heads, cfg.n_refiner, BUILD["ff13_block"])
    got = inp.model_out(jnp.pad(rows, ((0, BUCKET - rows.shape[0]), (0, 0))))
    ref = Z.dit_forward(p, cfg, lat, t, cap)
    err = rel(got.astype(jnp.float32), ref.astype(jnp.float32))
    # Wiring errors (a wrong row order, interleave or table) give O(1).
    print(f"{tag:>12} graph math vs bf16 DiT {ht * wt:3d} image + {cap.shape[0]} caption "
          f"tokens: rel err {err:.2e}")
    ok &= err < 5e-2
  print("PASS" if ok else "FAIL")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
