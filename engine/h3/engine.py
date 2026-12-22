#!/usr/bin/env python3
"""Standalone MiniMax H3 Swap inference engine on TUDA (TPU v5e-1 / v6e-1).

Aligned with the MiniMax H3 Swap layout (`sglang-jax` `minimax_h3.py`):
  - Native INT8 ConvRot swap checkpoint (e.g. ComfyUI pruned int8 convrot)
    or on-the-fly quantization from BF16/FP32 weights (GM_ROT=0 regular Hadamard).
  - Single-chip HBM block streaming (`--resident 0` default, 1-block prefetch)
    over bucketed `@h3_block` TUDA executables (`1024`, `oct8`, `oct16` policies).
  - Attention modes: `varlen` (default), `dense`, `routed` (64-key proxy softmax).
  - `--save-safetensors PATH` exports packed weights for pure-C++ `tuda-engine h3`.
  - `--replay-dump name=block_stack.pt[:target_start]` replays ComfyUI dumps.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(ENGINE_DIR)
for _p in (HERE, ENGINE_DIR):
  if _p not in sys.path:
    sys.path.insert(0, _p)

import h3_ref as H  # noqa: E402

EDGE_KEYS = (
    "video_patch_proj.weight",
    "video_patch_proj.bias",
    "audio_patch_proj.weight",
    "audio_patch_proj.bias",
    "condition_proj.weight",
    "condition_proj.bias",
    "final_layer.norm.weight",
    "final_layer.adaln_proj.linear.weight",
    "final_layer.adaln_proj.linear.bias",
    "final_layer.video_out.weight",
    "final_layer.video_out.bias",
    "final_layer.audio_out.weight",
    "final_layer.audio_out.bias",
    "token_refiner.final_norm.weight",
)


def _diff_stats(a: np.ndarray, ref: np.ndarray) -> dict[str, float]:
  x = np.asarray(a, dtype=np.float64).reshape(-1)
  y = np.asarray(ref, dtype=np.float64).reshape(-1)
  den = max(float(np.linalg.norm(y)), 1e-30)
  nx = max(float(np.linalg.norm(x)), 1e-30)
  return {
      "rel_l2": float(np.linalg.norm(x - y) / den),
      "cos": float(np.dot(x, y) / (nx * den)),
      "max_abs": float(np.max(np.abs(x - y))) if x.size else 0.0,
  }


def _pack_block_from_mmap(
    st: H.SafetensorsMmap,
    i: int,
    cfg: H.H3Config,
    ff13_block: int,
    hm: np.ndarray,
) -> dict[str, np.ndarray]:
  pre = f"blocks.{i}."
  if pre + "wqkv" in st and pre + "w13" in st:
    if int(st.metadata.get("ff13_block", ff13_block)) != ff13_block:
      raise ValueError("packed H3 ff13_block does not match the kernel; repack from raw weights")
    return {
        "norm1_w": st.get_f32(pre + "norm1_w").reshape(1, cfg.hidden_size),
        "norm2_w": st.get_f32(pre + "norm2_w").reshape(1, cfg.hidden_size),
        "adaln_w": st.get_f32(pre + "adaln_w"),
        "adaln_b": st.get_f32(pre + "adaln_b").reshape(-1),
        "qn": st.get_f32(pre + "qn").reshape(1, cfg.attention_head_dim),
        "kn": st.get_f32(pre + "kn").reshape(1, cfg.attention_head_dim),
        "wqkv": np.asarray(st.get_raw(pre + "wqkv"), dtype=np.int8),
        "sqkv": st.get_f32(pre + "sqkv").reshape(1, -1),
        "wo": np.asarray(st.get_raw(pre + "wo"), dtype=np.int8),
        "so": st.get_f32(pre + "so").reshape(1, -1),
        "w13": np.asarray(st.get_raw(pre + "w13"), dtype=np.int8),
        "s13": st.get_f32(pre + "s13").reshape(1, -1),
        "w2": np.asarray(st.get_raw(pre + "w2"), dtype=np.int8),
        "s2": st.get_f32(pre + "s2").reshape(1, -1),
    }
  out: dict[str, np.ndarray] = {
      "norm1_w": st.get_f32(pre + "norm1.weight").reshape(1, cfg.hidden_size),
      "norm2_w": st.get_f32(pre + "norm2.weight").reshape(1, cfg.hidden_size),
      "adaln_w": st.get_f32(pre + "adaln_proj.linear.weight"),
      "adaln_b": st.get_f32(pre + "adaln_proj.linear.bias").reshape(-1),
      "qn": st.get_f32(pre + "attn.q_norm.weight").reshape(1, cfg.attention_head_dim),
      "kn": st.get_f32(pre + "attn.k_norm.weight").reshape(1, cfg.attention_head_dim),
  }
  if cfg.convrot_int8:
    wq = np.asarray(st.get_raw(pre + "attn.qkv_proj.weight"), dtype=np.int8)
    sq = st.get_f32(pre + "attn.qkv_proj.weight_scale").reshape(1, -1)
    wo = np.asarray(st.get_raw(pre + "attn.out_proj.weight"), dtype=np.int8)
    so = st.get_f32(pre + "attn.out_proj.weight_scale").reshape(1, -1)
    fc1_w = np.asarray(st.get_raw(pre + "mlp.fc1.weight"), dtype=np.int8)
    fc1_s = st.get_f32(pre + "mlp.fc1.weight_scale").reshape(-1, 1)
    f = cfg.ffn_dim
    w13 = H.interleave_ff13(fc1_w[:f], fc1_w[f:], ff13_block)
    s13 = H.interleave_ff13(fc1_s[:f], fc1_s[f:], ff13_block).reshape(1, -1)
    w2 = np.asarray(st.get_raw(pre + "mlp.fc2.weight"), dtype=np.int8)
    s2 = st.get_f32(pre + "mlp.fc2.weight_scale").reshape(1, -1)
  else:
    wq, sq = H.quantize_convrot_weight(st.get_f32(pre + "attn.qkv_proj.weight"), hm)
    wo, so = H.quantize_convrot_weight(st.get_f32(pre + "attn.out_proj.weight"), hm)
    fc1 = st.get_f32(pre + "mlp.fc1.weight")
    f = cfg.ffn_dim
    w13_f = H.interleave_ff13(fc1[:f], fc1[f:], ff13_block)
    w13, s13 = H.quantize_convrot_weight(w13_f, hm)
    w2, s2 = H.quantize_convrot_weight(st.get_f32(pre + "mlp.fc2.weight"), hm)
  out.update({
      "wqkv": wq, "sqkv": sq.reshape(1, -1).astype(np.float32),
      "wo": wo, "so": so.reshape(1, -1).astype(np.float32),
      "w13": w13, "s13": s13.reshape(1, -1).astype(np.float32),
      "w2": w2, "s2": s2.reshape(1, -1).astype(np.float32),
  })
  return out


class H3Weights:
  """Lazy mmap-backed MiniMax H3 weight provider (edge weights cached, blocks streamed)."""

  def __init__(
      self,
      checkpoint: str | os.PathLike,
      *,
      ff13_block: int = 256,
      rot: int = 0,
      cfg: H.H3Config | None = None,
  ) -> None:
    self.checkpoint = str(checkpoint)
    self.st = H.SafetensorsMmap(self.checkpoint)
    self.cfg = cfg or H.H3Config.from_safetensors(self.checkpoint)
    self.ff13_block = int(ff13_block)
    self.rot = int(rot)
    self.had = H.hadamard_256(self.rot)
    self.inv_freq = (
        self.st.get_f32("rope.inv_freq").reshape(-1)
        if "rope.inv_freq" in self.st
        else H.default_inv_freq(self.cfg.rope_freq_dim, self.cfg.rope_theta)
    )
    self.adaln_t_table = self.st.get_f32("adaln_t_table") if "adaln_t_table" in self.st else None
    self.time_embedder: dict[str, np.ndarray] | None = None
    if self.adaln_t_table is None and "time_embedder.proj_in.weight" in self.st:
      self.time_embedder = {
          k: self.st.get_f32("time_embedder." + k)
          for k in ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias")
      }
    self.edges: dict[str, np.ndarray] = {}
    for k in EDGE_KEYS:
      if k in self.st:
        self.edges[k] = self.st.get_f32(k)
    for j in range(self.cfg.num_refiner_layers):
      for suf in (
          "norm1.weight", "norm2.weight",
          "attn.q_norm.weight", "attn.k_norm.weight",
          "attn.qkv_proj.weight", "attn.out_proj.weight",
          "mlp.fc1.weight", "mlp.fc2.weight",
      ):
        key = f"token_refiner.blocks.{j}.{suf}"
        if key in self.st:
          self.edges[key] = self.st.get_f32(key)

  def load_block(self, i: int) -> dict[str, np.ndarray]:
    return _pack_block_from_mmap(self.st, i, self.cfg, self.ff13_block, self.had)

  def close(self) -> None:
    self.st.close()


def pack_h3_to_safetensors(
    checkpoint: str | os.PathLike,
    out_path: str | os.PathLike,
    *,
    ff13_block: int = 256,
    rot: int = 0,
) -> dict[str, Any]:
  """Pack an H3 checkpoint into the flat layout consumed by `tuda-engine h3`."""
  hw = H3Weights(checkpoint, ff13_block=ff13_block, rot=rot)
  try:
    flat: dict[str, np.ndarray] = {}
    bf16_keys: set[str] = {"had"}
    flat["had"] = H.to_bf16_u16(hw.had)
    flat["rope.inv_freq"] = hw.inv_freq.astype(np.float32)
    if hw.adaln_t_table is not None:
      flat["adaln_t_table"] = hw.adaln_t_table.astype(np.float32)
    if hw.time_embedder is not None:
      for k, v in hw.time_embedder.items():
        flat["time_embedder." + k] = v.astype(np.float32)
    for k, v in hw.edges.items():
      flat[k] = v.astype(np.float32)
    for i in range(hw.cfg.num_layers):
      blk = hw.load_block(i)
      for k, v in blk.items():
        flat[f"blocks.{i}.{k}"] = v
    meta = {
        "model": "h3",
        "layers": str(hw.cfg.num_layers),
        "refiners": str(hw.cfg.num_refiner_layers),
        "hidden": str(hw.cfg.hidden_size),
        "heads": str(hw.cfg.num_attention_heads),
        "ffn": str(hw.cfg.ffn_dim),
        "time_dim": str(hw.cfg.time_embed_dim),
        "ff13_block": str(ff13_block),
        "rot": str(rot),
        "rot_dim": str(hw.cfg.rotary_dim),
    }
    H.write_safetensors(out_path, flat, metadata=meta, bf16_keys=bf16_keys)
    return {"out": str(out_path), "tensors": len(flat), "metadata": meta}
  finally:
    hw.close()


def _make_synthetic_h3_bundle(
    *,
    hidden: int = 256,
    heads: int = 4,
    ffn: int = 512,
    layers: int = 2,
    refiners: int = 1,
    time_dim: int = 8,
    text_dim: int = 256,
    in_channels: int = 4,
    audio_channels: int = 8,
    ff13_block: int = 256,
    rot: int = 0,
    seed: int = 0,
) -> tuple[H.H3Config, dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, np.ndarray]]]:
  """Build an asymmetric synthetic H3 Swap model in memory (C != H*128)."""
  rng = np.random.default_rng(seed)
  cfg = H.H3Config(
      num_layers=layers,
      num_refiner_layers=refiners,
      hidden_size=hidden,
      num_attention_heads=heads,
      attention_head_dim=128,
      ffn_dim=ffn,
      in_channels=in_channels,
      audio_in_channels=audio_channels,
      text_dim=text_dim,
      time_embed_dim=time_dim,
      adaln_curve_grid=65,
      convrot_int8=True,
  )
  hm = H.hadamard_256(rot)
  a = cfg.attention_inner_dim
  q = 3 * a
  vd = cfg.video_patch_dim

  def lin(out_d, in_d, scale=0.04):
    return (rng.standard_normal((out_d, in_d)) * scale).astype(np.float32)

  edges: dict[str, np.ndarray] = {
      "video_patch_proj.weight": lin(hidden, vd),
      "video_patch_proj.bias": np.zeros(hidden, dtype=np.float32),
      "audio_patch_proj.weight": lin(hidden, audio_channels),
      "audio_patch_proj.bias": np.zeros(hidden, dtype=np.float32),
      "condition_proj.weight": lin(hidden, text_dim),
      "condition_proj.bias": np.zeros(hidden, dtype=np.float32),
      "final_layer.norm.weight": np.ones(hidden, dtype=np.float32),
      "final_layer.adaln_proj.linear.weight": lin(2 * hidden, time_dim, scale=0.05),
      "final_layer.adaln_proj.linear.bias": np.zeros(2 * hidden, dtype=np.float32),
      "final_layer.video_out.weight": lin(vd, hidden),
      "final_layer.video_out.bias": np.zeros(vd, dtype=np.float32),
      "final_layer.audio_out.weight": lin(audio_channels, hidden),
      "final_layer.audio_out.bias": np.zeros(audio_channels, dtype=np.float32),
      "token_refiner.final_norm.weight": np.ones(hidden, dtype=np.float32),
  }
  for j in range(refiners):
    p = f"token_refiner.blocks.{j}."
    edges[p + "norm1.weight"] = np.ones(hidden, dtype=np.float32)
    edges[p + "norm2.weight"] = np.ones(hidden, dtype=np.float32)
    edges[p + "attn.q_norm.weight"] = np.ones(128, dtype=np.float32)
    edges[p + "attn.k_norm.weight"] = np.ones(128, dtype=np.float32)
    edges[p + "attn.qkv_proj.weight"] = lin(q, hidden)
    edges[p + "attn.out_proj.weight"] = lin(hidden, a)
    edges[p + "mlp.fc1.weight"] = lin(2 * ffn, hidden)
    edges[p + "mlp.fc2.weight"] = lin(hidden, ffn)

  raw_blocks: list[dict[str, np.ndarray]] = []
  q_blocks: list[dict[str, np.ndarray]] = []
  for _ in range(layers):
    wq_f = lin(q, hidden)
    wo_f = lin(hidden, a)
    fg_f = lin(ffn, hidden)
    fu_f = lin(ffn, hidden)
    f2_f = lin(hidden, ffn)
    n1 = (1.0 + 0.05 * rng.standard_normal((1, hidden))).astype(np.float32)
    n2 = (1.0 + 0.05 * rng.standard_normal((1, hidden))).astype(np.float32)
    aw = lin(18 * hidden, time_dim, scale=0.05)
    ab = (0.02 * rng.standard_normal(18 * hidden)).astype(np.float32)
    qn = (1.0 + 0.05 * rng.standard_normal((1, 128))).astype(np.float32)
    kn = (1.0 + 0.05 * rng.standard_normal((1, 128))).astype(np.float32)
    raw_blocks.append({
        "norm1_w": n1, "norm2_w": n2, "adaln_w": aw, "adaln_b": ab,
        "qn": qn, "kn": kn, "wqkv": wq_f, "wo": wo_f,
        "w13": np.concatenate([fg_f, fu_f], axis=0), "w2": f2_f,
    })
    wq, sq = H.quantize_convrot_weight(wq_f, hm)
    wo, so = H.quantize_convrot_weight(wo_f, hm)
    w13, s13 = H.quantize_convrot_weight(H.interleave_ff13(fg_f, fu_f, ff13_block), hm)
    w2, s2 = H.quantize_convrot_weight(f2_f, hm)
    q_blocks.append({
        "norm1_w": n1, "norm2_w": n2, "adaln_w": aw, "adaln_b": ab,
        "qn": qn, "kn": kn,
        "wqkv": wq, "sqkv": sq.reshape(1, -1),
        "wo": wo, "so": so.reshape(1, -1),
        "w13": w13, "s13": s13.reshape(1, -1),
        "w2": w2, "s2": s2.reshape(1, -1),
    })

  t_table = (0.1 * rng.standard_normal((65, time_dim))).astype(np.float32)
  edges["adaln_t_table"] = t_table
  return cfg, edges, raw_blocks, q_blocks


class TudaH3Blocks:
  """Single-chip block-streaming TUDA runner for MiniMax H3 Swap."""

  def __init__(
      self,
      weights: H3Weights,
      *,
      resident: int | str = 0,
      bucket_policy: str = "oct8",
      bucket_base: int = 1024,
      attention: str = "varlen",
      kv_ratio: float = 0.33,
      min_rows: int = 32768,
      dense_edges: int = 3,
      cache_dir: str | None = None,
      build_dir: str | None = None,
      autotune: str = "db",
      tune_db: str | None = None,
      route_block: int = 1024,
  ) -> None:
    import jax
    import jit as tuda_jit  # noqa: E402

    self.weights = weights
    self.cfg = weights.cfg
    self.hidden = self.cfg.hidden_size
    self.block_count = self.cfg.num_layers
    self.modalities = self.cfg.adaln_modalities
    self.time_embed_dim = self.cfg.time_embed_dim
    self.apply_silu = self.cfg.apply_silu
    self.bucket_policy = bucket_policy
    self.bucket_base = int(bucket_base)
    self.attention_mode = attention
    self.attention_ratio = float(kv_ratio)
    self.attention_min_rows = int(min_rows)
    self.dense_edges = int(dense_edges)
    self.route_block = int(route_block)
    self.cache_dir = cache_dir
    self.build_dir = build_dir
    if self.build_dir:
      meta_path = os.path.join(self.build_dir, "h3_build.json")
      if os.path.isfile(meta_path):
        meta = json.loads(Path(meta_path).read_text())
        if "ff13_block" in meta:
          self.weights.ff13_block = int(meta["ff13_block"])
    self.device = jax.devices()[0]
    if autotune != "off" and tune_db is None:
      dk = str(getattr(self.device, "device_kind", "")).lower()
      cand = os.path.join(ROOT, "tune", "tpu_v6e.json" if "v6" in dk else "tpu_v5e.json")
      if os.path.isfile(cand):
        tune_db = cand
    self.last_ms: dict[str, float] = {}
    self._exes: dict[tuple[int, str], Any] = {}
    self._exe_meta: dict[tuple[int, str], dict[str, Any]] = {}
    self._jit = tuda_jit.JitSession(
        cache_dir=cache_dir, tune_db=tune_db,
        device=getattr(self.device, "device_kind", ""), autotune=autotune,
    )
    from concurrent.futures import ThreadPoolExecutor

    self._pool = ThreadPoolExecutor(max_workers=2)
    self._host_blocks: list[dict[str, np.ndarray] | None] = [None] * self.block_count
    self._dev_blocks: list[tuple[Any, ...] | None] = [None] * self.block_count
    self._cache_host_blocks = os.environ.get("H3_CACHE_HOST_BLOCKS", "0") == "1"
    self.resident = 0 if str(resident) == "auto" else max(0, min(self.block_count, int(resident)))
    self._had_dev = jax.device_put(np.asarray(weights.had, dtype=jax.numpy.bfloat16), self.device)
    for i in range(self.resident):
      self._dev_blocks[i] = self._put_block(i)
    if self.resident:
      jax.block_until_ready([b for b in self._dev_blocks if b is not None])

  def padded_rows(self, s: int) -> int:
    return H.row_bucket(s, self.bucket_policy, self.bucket_base)

  def _block_tuple(self, blk: dict[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    keys = (
        "norm1_w", "norm2_w", "adaln_w", "adaln_b", "qn", "kn",
        "wqkv", "sqkv", "wo", "so", "w13", "s13", "w2", "s2",
    )
    return tuple(blk[k] for k in keys)

  def _put_block(self, i: int):
    import jax

    blk = self._host_blocks[i]
    if blk is None:
      blk = self.weights.load_block(i)
      if self._cache_host_blocks and i >= self.resident:
        self._host_blocks[i] = blk
    return jax.device_put(self._block_tuple(blk), self.device)

  def _get_exe(self, bucket: int, mode: str):
    key = (int(bucket), mode)
    if key in self._exes:
      return self._exes[key]
    from jax._src import compiler, xla_bridge
    from jax._src.interpreters import mlir as jmlir
    from jax._src.lib import _jax as xc
    from jax._src.lib.mlir import ir

    # Routed inference may use a varlen graph for edge layers. A single
    # pre-built graph cannot serve both argument signatures, or all buckets.
    bundle = Path(self.build_dir) if self.build_dir else None
    metadata = {}
    if bundle and (bundle / "h3_build.json").is_file():
      metadata = json.loads((bundle / "h3_build.json").read_text())
    if (bundle and (bundle / "h3_block.stablehlo.mlir").is_file()
        and metadata.get("bucket") == bucket and metadata.get("self_attn") == mode):
      bdir = self.build_dir
      mlir_path = os.path.join(bdir, "h3_block.stablehlo.mlir")
    else:
      bdir = self._jit.ensure_h3_build(
          bucket=bucket,
          hidden=self.cfg.hidden_size,
          heads=self.cfg.num_attention_heads,
          ffn=self.cfg.ffn_dim,
          time_dim=self.cfg.time_embed_dim,
          mod_rows=12,
          rot_dim=self.cfg.rotary_dim,
          rot=self.weights.rot,
          self_attn=mode,
      )
      mlir_path = os.path.join(bdir, "h3_block.stablehlo.mlir")
    meta_path = os.path.join(bdir, "h3_build.json")
    meta: dict[str, Any] = {}
    if os.path.isfile(meta_path):
      meta = json.loads(Path(meta_path).read_text())
      if int(meta.get("rot", self.weights.rot)) != self.weights.rot:
        raise ValueError("H3 bundle rotation does not match the checkpoint")
    backend = xla_bridge.get_backend()
    with jmlir.make_ir_context():
      mod = ir.Module.parse(Path(mlir_path).read_text())
      opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
      exe = compiler.backend_compile_and_load(backend, mod, xc.DeviceList((self.device,)), opts, [])
    self._exes[key] = exe
    self._exe_meta[key] = meta
    return exe

  def _exec_one(self, exe, args):
    res = exe.execute_sharded(list(args)).disassemble_into_single_device_arrays()
    return res[0][0]

  def run_stack(self, x, adaln, idx, cos, sin, cu, *, layout=None, sigma=None):
    import jax
    import jax.numpy as jnp

    sp = int(x.shape[0])
    s = int(np.asarray(cu)[-1])
    use_routed = (
        self.attention_mode == "routed"
        and layout is not None
        and s >= self.attention_min_rows
    )
    base_mode = "varlen" if self.attention_mode == "routed" else self.attention_mode
    exe_base = self._get_exe(sp, base_mode)
    exe_routed = self._get_exe(sp, "routed") if use_routed else None

    # Check cached executables too: bucket changes can change the winning
    # FF13 tile and hence the interleaving of both the weights and scales.
    base_meta = self._exe_meta[(sp, base_mode)]
    want_ff13 = int(base_meta.get("ff13_block", self.weights.ff13_block))
    if use_routed and int(self._exe_meta[(sp, "routed")].get("ff13_block", want_ff13)) != want_ff13:
      raise ValueError("routed and varlen H3 graphs require the same ff13_block")
    if want_ff13 != self.weights.ff13_block:
      self.weights.ff13_block = want_ff13
      self._host_blocks = [None] * self.block_count
      for idx_i in range(self.resident):
        self._dev_blocks[idx_i] = self._put_block(idx_i)
      if self.resident:
        jax.block_until_ready([b for b in self._dev_blocks if b is not None])
    n_dev = jax.device_put(jnp.int32(s), self.device)
    cu_pad = np.zeros(int(base_meta.get("max_seqs", 64)) + 1, dtype=np.int32)
    cu_pad[: len(cu)] = np.asarray(cu, dtype=np.int32)
    cu_dev = jax.device_put(cu_pad, self.device)
    ns_dev = jax.device_put(jnp.asarray([max(1, len(cu) - 1)], jnp.int32), self.device)
    prot_dev = None
    ratio_dev = None
    if use_routed:
      rmeta = self._exe_meta.get((int(sp), "routed"), {})
      rfa_bk = int((rmeta.get("rows") or {}).get("fa_kv", self.route_block))
      prot = H.video_protection(
          layout["segments"], s, sp, block=rfa_bk,
          positions=layout.get("position_ids"), padded=True,
      )
      prot_dev = jax.device_put(prot.astype(np.int32), self.device)
      ratio_dev = jax.device_put(jnp.float32(self.attention_ratio), self.device)

    t0 = time.perf_counter()
    futs: dict[int, Any] = {}

    def prefetch_host(idx_i: int) -> None:
      if (
          idx_i < self.block_count
          and self._dev_blocks[idx_i] is None
          and self._host_blocks[idx_i] is None
          and idx_i not in futs
      ):
        futs[idx_i] = self._pool.submit(self.weights.load_block, idx_i)

    def get_dev_block(idx_i: int):
      if self._dev_blocks[idx_i] is not None:
        return self._dev_blocks[idx_i]
      blk = self._host_blocks[idx_i]
      if blk is None:
        fut = futs.pop(idx_i, None)
        blk = fut.result() if fut is not None else self.weights.load_block(idx_i)
        if self._cache_host_blocks and idx_i >= self.resident:
          self._host_blocks[idx_i] = blk
      return jax.device_put(self._block_tuple(blk), self.device)

    prefetch_host(0)
    prefetch_host(1)
    cur = get_dev_block(0)
    for i in range(self.block_count):
      prefetch_host(i + 1)
      prefetch_host(i + 2)
      routed_here = use_routed and (self.dense_edges <= i < self.block_count - self.dense_edges)
      if routed_here:
        # Device-side routing & 64-key proxy construction runs directly inside
        # @h3_block right after h3_qk_norm_rope — zero host round-trip.
        y = self._exec_one(
            exe_routed, (n_dev, prot_dev, ratio_dev, x, adaln, idx, cos, sin, self._had_dev, *cur)
        )
      elif base_mode == "varlen":
        y = self._exec_one(exe_base, (n_dev, cu_dev, ns_dev, x, adaln, idx, cos, sin, self._had_dev, *cur))
      else:
        y = self._exec_one(exe_base, (n_dev, x, adaln, idx, cos, sin, self._had_dev, *cur))
      del cur
      if i + 1 < self.block_count:
        cur = get_dev_block(i + 1)
      jax.block_until_ready(y)
      x = y
    self.last_ms = {"stack": (time.perf_counter() - t0) * 1e3, "rows": s, "rows_padded": sp}
    return x

  def forward(self, h, t_emb, mod_segments, rope_freqs):
    import jax
    import jax.numpy as jnp

    s = int(h.shape[0])
    sp = self.padded_rows(s)
    hn = np.zeros((sp, self.hidden), dtype=np.float32)
    hn[:s] = np.asarray(h, dtype=np.float32)
    t = np.asarray(t_emb, dtype=np.float32)
    adaln = (t / (1.0 + np.exp(-t))) if self.apply_silu else t
    if adaln.shape[0] < 4:
      adaln = np.pad(adaln, ((0, 4 - adaln.shape[0]), (0, 0)))
    idx = H.modulation_indices(s, sp, mod_segments, adaln.shape[0], self.modalities)
    tab = np.asarray(rope_freqs, dtype=np.float32)
    c = tab[0, :, 0, :, 0, 0]
    sn = tab[0, :, 0, :, 1, 0]
    cos = np.ones((sp, 128), dtype=np.float32)
    sin = np.zeros_like(cos)
    half = c.shape[1]
    cos[:s, :half] = c
    cos[:s, half : 2 * half] = c
    sin[:s, :half] = -sn
    sin[:s, half : 2 * half] = sn
    x_dev = jax.device_put(jnp.asarray(hn, dtype=jnp.bfloat16), self.device)
    out = self.run_stack(
        x_dev,
        jax.device_put(adaln, self.device),
        jax.device_put(idx, self.device),
        jax.device_put(cos, self.device),
        jax.device_put(sin, self.device),
        np.asarray([0, s], dtype=np.int32),
    )
    return np.asarray(jax.device_get(out), dtype=np.float32)[:s]

  def info(self) -> dict[str, Any]:
    return {
        "backend": "tuda",
        "device": str(self.device),
        "blocks": self.block_count,
        "hidden": self.hidden,
        "heads": self.cfg.num_attention_heads,
        "ffn": self.cfg.ffn_dim,
        "rot_dim": self.cfg.rotary_dim,
        "rot": self.weights.rot,
        "attention_mode": self.attention_mode,
        "resident": self.resident,
        "bucket_policy": self.bucket_policy,
    }


class TudaH3SwapEngine:
  """End-to-end conditioned MiniMax H3 Swap denoiser (numpy reference or TPU TUDA)."""

  def __init__(
      self,
      cfg: H.H3Config,
      edges: dict[str, np.ndarray],
      *,
      blocks_q: list[dict[str, np.ndarray]] | None = None,
      blocks_raw: list[dict[str, np.ndarray]] | None = None,
      tuda_blocks: TudaH3Blocks | None = None,
      ff13_block: int = 256,
      rot: int = 0,
      backend: str = "numpy",
      attention: str = "varlen",
      route_block: int = 1024,
      kv_ratio: float = 0.33,
      bucket_policy: str = "oct8",
      bucket_base: int = 1024,
  ) -> None:
    self.cfg = cfg
    self.edges = edges
    self.blocks_q = blocks_q or []
    self.blocks_raw = blocks_raw or []
    self.tuda_blocks = tuda_blocks
    self.ff13_block = int(ff13_block)
    self.had = H.hadamard_256(rot)
    self.backend = backend
    self.attention = attention
    self.route_block = int(route_block)
    self.kv_ratio = float(kv_ratio)
    self.bucket_policy = bucket_policy
    self.bucket_base = int(bucket_base)
    self.inv_freq = edges.get("rope.inv_freq", H.default_inv_freq(cfg.rope_freq_dim, cfg.rope_theta))

  def run_swap(
      self,
      *,
      video_rows: np.ndarray,
      audio_rows: np.ndarray,
      packed: dict[str, Any],
      refined_text: np.ndarray | None = None,
      prompt_embeds: np.ndarray | None = None,
      steps: int = 4,
      video_sigmas: np.ndarray | None = None,
      audio_sigmas: np.ndarray | None = None,
      imgvid_cond_noise_aug: float = 0.0,
      audio_ref_cond_noise_aug: float = 0.0,
  ) -> dict[str, Any]:
    if refined_text is None:
      if prompt_embeds is None:
        raise ValueError("need either refined_text or prompt_embeds")
      refined_text = H.refine_prompt_embeds_np(prompt_embeds, self.edges, self.cfg)
    v_sig = H.flow_sigmas(steps, self.cfg.flow_shift) if video_sigmas is None else np.asarray(video_sigmas, np.float32)
    a_sig = H.flow_sigmas(steps, self.cfg.audio_flow_shift) if audio_sigmas is None else np.asarray(audio_sigmas, np.float32)
    n_steps = len(v_sig) - 1
    live = int(packed["used_len"])
    base = self.route_block if self.attention == "routed" else self.bucket_base
    sp = H.row_bucket(live, self.bucket_policy, base=base)
    cos_t, sin_t = H.build_rope_tables(packed["position_ids"], self.inv_freq, sp, self.cfg.rotary_dim)
    v_mask = np.asarray(packed["video_update_mask"], dtype=bool)[:, None]
    a_mask = np.asarray(packed["audio_update_mask"], dtype=bool)[:, None]
    v_cur = np.asarray(video_rows, dtype=np.float32).copy()
    a_cur = np.asarray(audio_rows, dtype=np.float32).copy()
    step_ms: list[float] = []

    prot = None
    if self.attention == "routed":
      prot = H.video_protection(
          packed["segments"], live, sp, block=self.route_block,
          positions=packed.get("position_ids"), padded=True,
      )

    for step in range(n_steps):
      t0 = time.perf_counter()
      ts = H.conditioned_timestep_inputs(
          packed,
          video_timestep=1.0 - float(v_sig[step]),
          audio_timestep=1.0 - float(a_sig[step]),
          imgvid_cond_noise_aug=imgvid_cond_noise_aug,
          audio_ref_cond_noise_aug=audio_ref_cond_noise_aug,
      )
      adaln_in = H.time_embedding_np(
          ts["unique_timesteps"],
          adaln_t_table=self.edges.get("adaln_t_table"),
          freq_dim=self.cfg.freq_dim,
      )
      idx = np.zeros(sp, dtype=np.int32)
      idx[:live] = ts["combined_indices"]
      inv_idx = np.zeros(sp, dtype=np.int32)
      inv_idx[:live] = ts["inverse_indices"]
      x = H.embed_packed_np(v_cur, a_cur, refined_text, packed, self.edges, sp, self.cfg.hidden_size)

      if self.backend == "tuda":
        import jax
        import jax.numpy as jnp

        assert self.tuda_blocks is not None
        x_dev = jax.device_put(jnp.asarray(x, dtype=jnp.bfloat16), self.tuda_blocks.device)
        out_dev = self.tuda_blocks.run_stack(
            x_dev,
            jax.device_put(adaln_in, self.tuda_blocks.device),
            jax.device_put(idx, self.tuda_blocks.device),
            jax.device_put(cos_t, self.tuda_blocks.device),
            jax.device_put(sin_t, self.tuda_blocks.device),
            packed["cu_seqlens"],
            layout=packed,
            sigma=float(v_sig[step]),
        )
        x = np.asarray(jax.device_get(out_dev), dtype=np.float32)
      elif self.backend == "xla":
        for bw in self.blocks_raw:
          x = H.block_forward_np(
              x, adaln_in, idx, cos_t, sin_t, bw,
              heads=self.cfg.num_attention_heads, rot_dim=self.cfg.rotary_dim, live=live,
          )
      else:
        for bw in self.blocks_q:
          x = H.tuda_math_block_np(
              x, adaln_in, idx, cos_t, sin_t, self.had, bw,
              heads=self.cfg.num_attention_heads, ff13_block=self.ff13_block,
              rot_dim=self.cfg.rotary_dim, live=live, attention=self.attention,
              protected=prot, route_block=self.route_block, kv_ratio=self.kv_ratio,
          )

      v_vel, a_vel = H.final_layer_np(x[:live], adaln_in, inv_idx[:live], packed, self.edges)
      v_upd = H.euler_step(v_cur, v_vel, float(v_sig[step]), float(v_sig[step + 1]))
      v_cur = np.where(v_mask, v_upd, v_cur)
      if a_cur.shape[0] > 0:
        a_upd = H.euler_step(a_cur, a_vel, float(a_sig[step]), float(a_sig[step + 1]))
        a_cur = np.where(a_mask, a_upd, a_cur)
      step_ms.append(round((time.perf_counter() - t0) * 1e3, 3))

    return {
        "video_rows": v_cur,
        "audio_rows": a_cur,
        "video_sigmas": v_sig,
        "audio_sigmas": a_sig,
        "live": live,
        "bucket": sp,
        "step_ms": step_ms,
    }


def _replay_dump(args) -> int:
  import torch

  hw = H3Weights(args.checkpoint, ff13_block=args.ff13_block, rot=args.rot)
  blocks = TudaH3Blocks(
      hw, resident=args.resident, bucket_policy=args.bucket_policy,
      attention=args.attention, kv_ratio=args.kv_ratio,
      cache_dir=args.cache_dir, build_dir=args.build_dir,
      autotune=args.autotune, tune_db=args.tune_db,
  )
  report: dict[str, Any] = {"engine": blocks.info(), "dumps": {}}
  for spec in args.replay_dump:
    name, _, rest = spec.partition("=")
    path, _, ts = rest.partition(":")
    d = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    h_in = d["h_in"].detach().float().numpy()
    t_emb = d["t_emb"].detach().float().numpy()
    last = blocks.block_count - 1
    ref = {int(k): v for k, v in d["outputs"].items()}[last].detach().float().numpy()
    lo = int(ts) if ts else 0
    y = blocks.forward(h_in, t_emb, d["mod_segments"], d["rope_freqs"].detach().float().numpy())
    metrics = _diff_stats(y[lo:], ref[lo:])
    report["dumps"][name] = {"rows": int(h_in.shape[0]), "target_start": lo, "ms": blocks.last_ms, **metrics}
  hw.close()
  if args.report:
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps(report, indent=2))
  return 0


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--checkpoint", help="MiniMax H3 safetensors checkpoint")
  ap.add_argument("--save-safetensors", help="export flat packed .safetensors for tuda-engine h3")
  ap.add_argument("--inputs", help="pre-encoded swap case .safetensors")
  ap.add_argument("--out", help="output denoised swap latents .safetensors")
  ap.add_argument("--report", help="optional JSON report path")
  ap.add_argument("--smoke", action="store_true", help="run asymmetric synthetic swap smoke test")
  ap.add_argument("--backend", choices=["tuda", "xla", "numpy"], default="tuda")
  ap.add_argument("--attention", choices=["varlen", "dense", "routed"], default="varlen")
  ap.add_argument("--bucket-policy", choices=list(H.ROW_BUCKET_POLICIES), default="oct8")
  ap.add_argument("--kv-ratio", type=float, default=0.33)
  ap.add_argument("--resident", default="0")
  ap.add_argument("--ff13-block", type=int, default=256)
  ap.add_argument("--rot", type=int, default=0)
  ap.add_argument("--steps", type=int, default=4)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--cache-dir")
  ap.add_argument("--build-dir")
  ap.add_argument("--tune-db")
  ap.add_argument("--autotune", choices=["off", "db", "miss", "fast"], default="db")
  ap.add_argument("--replay-dump", action="append", default=[], help="name=path[:target_start]")
  args = ap.parse_args(argv)

  if args.save_safetensors:
    if not args.checkpoint:
      ap.error("--save-safetensors requires --checkpoint")
    info = pack_h3_to_safetensors(
        args.checkpoint, args.save_safetensors, ff13_block=args.ff13_block, rot=args.rot
    )
    print(json.dumps(info, indent=2))
    return 0

  if args.replay_dump:
    if not args.checkpoint:
      ap.error("--replay-dump requires --checkpoint")
    return _replay_dump(args)

  if args.smoke:
    rng = np.random.default_rng(args.seed)
    packed = H.build_swap_packed_sequence(
        text_len=12, latent_t=2, latent_h=4, latent_w=4, audio_t=4,
        ref_image_count=1, ref_image_hw=(4, 4), cond_video_t=2, cond_video_hw=(4, 4), ref_audio_t=2,
    )
    if args.backend == "tuda":
      import tempfile

      ff13_blk = 256
      cfg, edges, raw_blocks, q_blocks = _make_synthetic_h3_bundle(
          hidden=256, heads=4, ffn=512, layers=2, refiners=1, ff13_block=ff13_blk, rot=args.rot, seed=args.seed
      )
      prompt = rng.standard_normal((12, cfg.text_dim)).astype(np.float32) * 0.1
      v0 = rng.standard_normal((len(packed["video_positions"]), cfg.video_patch_dim)).astype(np.float32) * 0.5
      a0 = rng.standard_normal((len(packed["audio_positions"]), cfg.audio_in_channels)).astype(np.float32) * 0.5
      hm = H.hadamard_256(args.rot)
      with tempfile.TemporaryDirectory(prefix="tuda_h3_smoke_") as tmp:
        ckpt_path = os.path.join(tmp, "h3_smoke.safetensors")
        raw_st: dict[str, np.ndarray] = {
            "adaln_t_table": edges["adaln_t_table"],
            "rope.inv_freq": H.default_inv_freq(cfg.rope_freq_dim, cfg.rope_theta),
        }
        for k, v in edges.items():
          if k != "adaln_t_table":
            raw_st[k] = v
        for i, b in enumerate(raw_blocks):
          p = f"blocks.{i}."
          raw_st[p + "norm1.weight"] = b["norm1_w"].reshape(-1)
          raw_st[p + "norm2.weight"] = b["norm2_w"].reshape(-1)
          raw_st[p + "adaln_proj.linear.weight"] = b["adaln_w"]
          raw_st[p + "adaln_proj.linear.bias"] = b["adaln_b"]
          raw_st[p + "attn.q_norm.weight"] = b["qn"].reshape(-1)
          raw_st[p + "attn.k_norm.weight"] = b["kn"].reshape(-1)
          wq, sq = H.quantize_convrot_weight(b["wqkv"], hm)
          wo, so = H.quantize_convrot_weight(b["wo"], hm)
          w13, s13 = H.quantize_convrot_weight(b["w13"], hm)
          w2, s2 = H.quantize_convrot_weight(b["w2"], hm)
          raw_st[p + "attn.qkv_proj.weight"] = wq
          raw_st[p + "attn.qkv_proj.weight_scale"] = sq
          raw_st[p + "attn.out_proj.weight"] = wo
          raw_st[p + "attn.out_proj.weight_scale"] = so
          raw_st[p + "mlp.fc1.weight"] = w13
          raw_st[p + "mlp.fc1.weight_scale"] = s13
          raw_st[p + "mlp.fc2.weight"] = w2
          raw_st[p + "mlp.fc2.weight_scale"] = s2
        H.write_safetensors(ckpt_path, raw_st)
        hw = H3Weights(ckpt_path, ff13_block=ff13_blk, rot=args.rot)
        try:
          tb = TudaH3Blocks(
              hw, resident=args.resident, bucket_policy=args.bucket_policy,
              bucket_base=256, attention=args.attention, kv_ratio=args.kv_ratio,
              min_rows=0, dense_edges=0 if args.attention == "routed" else 3,
              cache_dir=args.cache_dir, build_dir=args.build_dir,
              autotune=args.autotune, tune_db=args.tune_db, route_block=256,
          )
          eng = TudaH3SwapEngine(
              hw.cfg, edges, tuda_blocks=tb, ff13_block=hw.ff13_block,
              rot=args.rot, backend="tuda", attention=args.attention,
              route_block=256, kv_ratio=args.kv_ratio,
              bucket_policy=args.bucket_policy, bucket_base=256,
          )
          res = eng.run_swap(video_rows=v0, audio_rows=a0, packed=packed, prompt_embeds=prompt, steps=args.steps)
          blocks_np = [hw.load_block(i) for i in range(hw.cfg.num_layers)]
          eng_np = TudaH3SwapEngine(
              hw.cfg, edges, blocks_q=blocks_np, ff13_block=hw.ff13_block,
              rot=args.rot, backend="numpy", attention=args.attention,
              route_block=256, kv_ratio=args.kv_ratio,
              bucket_policy=args.bucket_policy, bucket_base=256,
          )
          res_np = eng_np.run_swap(video_rows=v0, audio_rows=a0, packed=packed, prompt_embeds=prompt, steps=args.steps)
        finally:
          hw.close()
      vs_numpy = _diff_stats(res["video_rows"], res_np["video_rows"])
      if vs_numpy["rel_l2"] >= 0.05:
        raise SystemExit(f"smoke check failed: tuda vs numpy rel_l2={vs_numpy['rel_l2']:.6f} >= 0.05")
    else:
      cfg, edges, raw_blocks, q_blocks = _make_synthetic_h3_bundle(
          hidden=256, heads=4, ffn=512, layers=2, refiners=1, ff13_block=256, rot=args.rot, seed=args.seed
      )
      prompt = rng.standard_normal((12, cfg.text_dim)).astype(np.float32) * 0.1
      v0 = rng.standard_normal((len(packed["video_positions"]), cfg.video_patch_dim)).astype(np.float32) * 0.5
      a0 = rng.standard_normal((len(packed["audio_positions"]), cfg.audio_in_channels)).astype(np.float32) * 0.5
      eng = TudaH3SwapEngine(
          cfg, edges, blocks_q=q_blocks, blocks_raw=raw_blocks, ff13_block=256,
          rot=args.rot, backend=args.backend,
          attention=args.attention, route_block=64, bucket_policy=args.bucket_policy, bucket_base=64,
      )
      res = eng.run_swap(video_rows=v0, audio_rows=a0, packed=packed, prompt_embeds=prompt, steps=args.steps)
      vs_numpy = None
    v_cond_unchanged = bool(np.array_equal(
        res["video_rows"][~packed["video_update_mask"]], v0[~packed["video_update_mask"]]
    ))
    a_cond_unchanged = bool(np.array_equal(
        res["audio_rows"][~packed["audio_update_mask"]], a0[~packed["audio_update_mask"]]
    ))
    v_target_changed = bool(not np.array_equal(
        res["video_rows"][packed["video_update_mask"]], v0[packed["video_update_mask"]]
    ))
    if not (v_cond_unchanged and a_cond_unchanged and v_target_changed):
      raise SystemExit("smoke check failed: conditioning anchor invariant violated")
    if args.out:
      H.write_safetensors(
          args.out,
          {"video_rows": res["video_rows"], "audio_rows": res["audio_rows"]},
          metadata={"model": "h3", "steps": str(args.steps)},
      )
    summary = {
        "mode": "smoke",
        "backend": eng.backend,
        "attention": args.attention,
        "live": res["live"],
        "bucket": res["bucket"],
        "steps": args.steps,
        "step_ms": res["step_ms"],
        "video_cond_unchanged": v_cond_unchanged,
        "audio_cond_unchanged": a_cond_unchanged,
        "video_target_changed": v_target_changed,
    }
    if vs_numpy is not None:
      summary["vs_numpy"] = vs_numpy
    if args.report:
      Path(args.report).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0

  if not args.checkpoint or not args.inputs or not args.out:
    ap.error("pass --checkpoint, --inputs, and --out (or --smoke / --save-safetensors / --replay-dump)")

  if args.backend == "xla":
    ap.error("--backend xla is the unquantized smoke reference; use numpy or tuda for checkpoints")
  hw = H3Weights(args.checkpoint, ff13_block=args.ff13_block, rot=args.rot)
  inp = H.SafetensorsMmap(args.inputs, strip_prefix="")
  packed = {
      "used_len": int(inp.get_raw("token_tags").shape[0]),
      "segments": json.loads(inp.metadata["segments"]) if "segments" in inp.metadata else [
          [0, int(inp.get_raw("token_tags").shape[0]), "video"]
      ],
      "position_ids": inp.get_f32("position_ids"),
      "token_tags": np.asarray(inp.get_raw("token_tags"), dtype=np.int32),
      "text_positions": np.asarray(inp.get_raw("text_positions"), dtype=np.int32),
      "video_positions": np.asarray(inp.get_raw("video_positions"), dtype=np.int32),
      "audio_positions": np.asarray(inp.get_raw("audio_positions"), dtype=np.int32)
      if "audio_positions" in inp else np.zeros(0, dtype=np.int32),
      "video_update_mask": np.asarray(inp.get_raw("video_update_mask"), dtype=bool),
      "audio_update_mask": np.asarray(inp.get_raw("audio_update_mask"), dtype=bool)
      if "audio_update_mask" in inp else np.zeros(0, dtype=bool),
      "cu_seqlens": np.asarray([0, int(inp.get_raw("token_tags").shape[0])], dtype=np.int32),
  }
  edges = dict(hw.edges)
  edges["rope.inv_freq"] = hw.inv_freq
  if hw.adaln_t_table is not None:
    edges["adaln_t_table"] = hw.adaln_t_table
  tb = None
  blocks_q = None
  if args.backend == "tuda":
    tb = TudaH3Blocks(
        hw, resident=args.resident, bucket_policy=args.bucket_policy,
        attention=args.attention, kv_ratio=args.kv_ratio,
        cache_dir=args.cache_dir, build_dir=args.build_dir,
        autotune=args.autotune, tune_db=args.tune_db,
    )
  else:
    blocks_q = [hw.load_block(i) for i in range(hw.cfg.num_layers)]
  eng = TudaH3SwapEngine(
      hw.cfg, edges, blocks_q=blocks_q, tuda_blocks=tb,
      ff13_block=args.ff13_block, rot=args.rot, backend=args.backend,
      attention=args.attention, kv_ratio=args.kv_ratio, bucket_policy=args.bucket_policy,
  )
  res = eng.run_swap(
      video_rows=inp.get_f32("video_rows"),
      audio_rows=inp.get_f32("audio_rows") if "audio_rows" in inp else np.zeros((0, hw.cfg.audio_in_channels), np.float32),
      packed=packed,
      refined_text=inp.get_f32("refined_text") if "refined_text" in inp else None,
      prompt_embeds=inp.get_f32("prompt_embeds") if "prompt_embeds" in inp else None,
      steps=args.steps,
      video_sigmas=inp.get_f32("video_sigmas") if "video_sigmas" in inp else None,
      audio_sigmas=inp.get_f32("audio_sigmas") if "audio_sigmas" in inp else None,
  )
  H.write_safetensors(
      args.out,
      {"video_rows": res["video_rows"], "audio_rows": res["audio_rows"]},
      metadata={"model": "h3", "steps": str(len(res["video_sigmas"]) - 1)},
  )
  summary = {
      "out": args.out, "backend": args.backend, "attention": args.attention,
      "live": res["live"], "bucket": res["bucket"], "step_ms": res["step_ms"],
  }
  if args.report:
    Path(args.report).write_text(json.dumps(summary, indent=2) + "\n")
  print(json.dumps(summary, indent=2))
  inp.close()
  hw.close()
  return 0


if __name__ == "__main__":
  sys.exit(main())
