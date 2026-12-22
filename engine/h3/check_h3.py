#!/usr/bin/env python3
"""Pure-NumPy CPU verification for TUDA MiniMax H3 Swap engine.

Validates on an asymmetric model (C=256, H=4 -> A=512 != C, F=512, D_t=8,
2 layers, 1 refiner, rot_dim=96):
  1. ComfyUI INT8 ConvRot checkpoint header inspection (prefix stripping).
  2. Partial 96-dim 3-axis split-half RoPE ([96:128] exact passthrough).
  3. Multi-modality x multi-timestep AdaLN modulation indices.
  4. W8A8 ConvRot block vs float reference (varlen & routed + 64-key proxies).
  5. Multi-step conditioned Swap Euler loop (frozen card/cond video anchors).
  6. pack_h3_to_safetensors roundtrip + row_bucket / video_protection checks.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
  sys.path.insert(0, HERE)

import engine as E  # noqa: E402
import h3_ref as H  # noqa: E402


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
  x = np.asarray(a, dtype=np.float64).reshape(-1)
  y = np.asarray(b, dtype=np.float64).reshape(-1)
  return float(np.linalg.norm(x - y) / max(float(np.linalg.norm(y)), 1e-30))


def main() -> int:
  rng = np.random.default_rng(42)
  cfg, edges, raw_blocks, q_blocks = E._make_synthetic_h3_bundle(
      hidden=256, heads=4, ffn=512, layers=2, refiners=1, ff13_block=256, rot=0, seed=42
  )
  assert cfg.hidden_size == 256 and cfg.attention_inner_dim == 512
  hm = H.regular_hadamard_256()

  # 1. ComfyUI ConvRot checkpoint inspection with model.diffusion_model. prefix
  with tempfile.TemporaryDirectory() as tmp:
    ckpt_path = os.path.join(tmp, "h3_swap_synth.safetensors")
    raw_st: dict[str, np.ndarray] = {
        "model.diffusion_model.adaln_t_table": edges["adaln_t_table"],
        "model.diffusion_model.rope.inv_freq": H.default_inv_freq(cfg.rope_freq_dim, cfg.rope_theta),
    }
    for k, v in edges.items():
      if k != "adaln_t_table":
        raw_st["model.diffusion_model." + k] = v
    for i, b in enumerate(raw_blocks):
      p = f"model.diffusion_model.blocks.{i}."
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

    det = H.H3Config.from_safetensors(ckpt_path)
    assert det.num_layers == 2 and det.num_refiner_layers == 1
    assert det.hidden_size == 256 and det.num_attention_heads == 4 and det.ffn_dim == 512
    assert det.adaln_curve_grid == 65 and det.time_embed_dim == 8 and det.convrot_int8 is True
    assert det.rotary_dim == 96
    print("OK: H3Config.from_safetensors auto-detection + prefix strip")

    # 6. pack_h3_to_safetensors roundtrip
    packed_path = os.path.join(tmp, "h3_packed.safetensors")
    E.pack_h3_to_safetensors(ckpt_path, packed_path, ff13_block=256, rot=0)
    pm = H.SafetensorsMmap(packed_path, strip_prefix="")
    assert pm.metadata["ff13_block"] == "256" and pm.metadata["rot"] == "0"
    assert np.array_equal(np.asarray(pm.get_raw("blocks.0.w13")), q_blocks[0]["w13"])
    assert np.allclose(pm.get_f32("blocks.0.s13"), q_blocks[0]["s13"])
    with np.testing.assert_raises_regex(ValueError, "ff13_block"):
      E._pack_block_from_mmap(pm, 0, cfg, 512, hm)
    pm.close()
    print("OK: pack_h3_to_safetensors roundtrip")

  # 2. Partial 96-dim 3-axis split-half RoPE check
  pos = np.array([[0, 1, 2], [3.5, -1.0, 4.0], [7.0, 0.5, -2.5]], dtype=np.float32)
  inv = H.default_inv_freq(16, 10000.0)
  cos_t, sin_t = H.build_rope_tables(pos, inv, bucket=8, rot_dim=96)
  xr = rng.standard_normal((3, 3, 128)).astype(np.float32)
  yr = H.apply_rope_np(xr, cos_t, sin_t, rot_dim=96)
  assert np.allclose(yr[..., 96:], xr[..., 96:], atol=0.0, rtol=0.0), "RoPE tail not preserved"
  ang = (pos[:, :, None] * inv[None, None, :]).reshape(3, 48)
  x1, x2 = xr[..., :48], xr[..., 48:96]
  c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
  assert np.allclose(yr[..., :48], x1 * c - x2 * s, atol=1e-5)
  assert np.allclose(yr[..., 48:96], x2 * c + x1 * s, atol=1e-5)
  print("OK: partial 96-dim 3-axis split-half RoPE")

  # 3. Multi-modality x multi-timestep modulation indices
  packed = H.build_swap_packed_sequence(
      text_len=10, latent_t=2, latent_h=4, latent_w=4, audio_t=4,
      ref_image_count=1, ref_image_hw=(4, 4), cond_video_t=2, cond_video_hw=(4, 4), ref_audio_t=2,
  )
  ts = H.conditioned_timestep_inputs(
      packed, video_timestep=0.8, audio_timestep=0.5,
      imgvid_cond_noise_aug=0.0, audio_ref_cond_noise_aug=0.0,
  )
  comb = ts["combined_indices"]
  assert comb[packed["text_positions"][0]] == 1       # t_idx=0, mod=text(1)
  assert comb[packed["video_positions"][0]] == 6      # t_idx=2 (cond), mod=video(0)
  assert comb[packed["video_positions"][-1]] == 0     # t_idx=0 (target), mod=video(0)
  assert comb[packed["audio_positions"][0]] == 11     # t_idx=3 (ref), mod=audio(2)
  assert comb[packed["audio_positions"][-1]] == 5     # t_idx=1 (target), mod=audio(2)
  print("OK: multi-modality x multi-timestep modulation indices")

  # 4. W8A8 ConvRot block vs float reference (varlen & routed + dead tail NaN check)
  live = int(packed["used_len"])
  sp = H.row_bucket(live, "oct8", base=64)
  cos_b, sin_b = H.build_rope_tables(packed["position_ids"], inv, bucket=sp, rot_dim=96)
  adaln_in = H.time_embedding_np(ts["unique_timesteps"], adaln_t_table=edges["adaln_t_table"])
  idx_b = np.zeros(sp, dtype=np.int32)
  idx_b[:live] = comb
  x = rng.standard_normal((sp, 256)).astype(np.float32) * 0.5
  x[live:] = np.nan

  y_ref = H.block_forward_np(x, adaln_in, idx_b, cos_b, sin_b, raw_blocks[0], heads=4, rot_dim=96, live=live)
  y_varlen = H.tuda_math_block_np(
      x, adaln_in, idx_b, cos_b, sin_b, hm, q_blocks[0],
      heads=4, ff13_block=256, rot_dim=96, live=live, attention="varlen",
  )
  assert np.all(np.isfinite(y_varlen[:live]))
  e_var = rel_l2(y_varlen[:live], y_ref[:live])
  assert e_var < 0.03, f"varlen block rel_l2 too high: {e_var}"
  assert np.all(y_varlen[live:] == 0.0)

  prot = H.video_protection(packed["segments"], live, sp, block=64, positions=packed["position_ids"], padded=True)
  y_routed = H.tuda_math_block_np(
      x, adaln_in, idx_b, cos_b, sin_b, hm, q_blocks[0],
      heads=4, ff13_block=256, rot_dim=96, live=live,
      attention="routed", protected=prot, route_block=64, kv_ratio=0.5,
  )
  assert np.all(np.isfinite(y_routed[:live]))
  e_rt = rel_l2(y_routed[:live], y_ref[:live])
  assert e_rt < 0.05, f"routed block rel_l2 too high: {e_rt}"
  assert np.all(y_routed[live:] == 0.0)
  print(f"OK: block parity varlen rel_l2={e_var:.4f}, routed rel_l2={e_rt:.4f}")

  # The prior synthetic case can have all tiles protected. Exercise actual
  # skipped tiles and an incomplete proxy group with poisoned padding.
  qkv = np.random.default_rng(3).normal(size=(3, 1, 1024, 128)).astype(np.float32)
  qkv[:, :, 721:] = 0
  expected = H.routes_and_proxies_np(*qkv, 721, np.zeros(8), block=128)
  assert 0 < expected[0][0, 0] < 6
  qkv[:, :, 721:] = np.nan
  for got, ref in zip(H.routes_and_proxies_np(*qkv, 721, np.zeros(8), block=128), expected):
    assert np.isfinite(got).all()
    np.testing.assert_array_equal(got, ref)

  # 5. Multi-step conditioned Swap Euler loop
  prompt = rng.standard_normal((10, cfg.text_dim)).astype(np.float32) * 0.1
  v0 = rng.standard_normal((len(packed["video_positions"]), cfg.video_patch_dim)).astype(np.float32) * 0.5
  a0 = rng.standard_normal((len(packed["audio_positions"]), cfg.audio_in_channels)).astype(np.float32) * 0.5
  eng = E.TudaH3SwapEngine(
      cfg, edges, blocks_q=q_blocks, ff13_block=256, rot=0,
      backend="numpy", attention="varlen", bucket_policy="oct8", bucket_base=64,
  )
  res = eng.run_swap(video_rows=v0, audio_rows=a0, packed=packed, prompt_embeds=prompt, steps=3)
  v_mask = packed["video_update_mask"]
  a_mask = packed["audio_update_mask"]
  assert np.array_equal(res["video_rows"][~v_mask], v0[~v_mask])
  assert np.array_equal(res["audio_rows"][~a_mask], a0[~a_mask])
  assert not np.array_equal(res["video_rows"][v_mask], v0[v_mask])
  assert not np.array_equal(res["audio_rows"][a_mask], a0[a_mask])
  assert np.all(np.isfinite(res["video_rows"])) and np.all(np.isfinite(res["audio_rows"]))
  print("OK: multi-step conditioned Swap Euler anchor invariants")

  # Row bucket grid sanity check
  grid = H.row_bucket_grid("oct8", 1, 131072, base=1024)
  assert len(grid) == 40 and grid[0] == 1024 and grid[-1] == 131072, (len(grid), grid[:3], grid[-3:])
  assert math.isclose(H.flow_sigmas(4, 12.0)[0], 1.0, rel_tol=1e-6)
  assert H.flow_sigmas(4, 12.0)[-1] == 0.0
  print("PASS: engine.h3.check_cpu")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
