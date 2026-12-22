#!/usr/bin/env python3
"""CPU Mosaic simulator check for MiniMax H3 kernels (engine/h3/h3_kernels.cpp).

Tests asymmetric geometry (C=256, H=3 -> A=384 != C, BS=128, S=256, MOD_ROWS=12,
ROT_DIM=96) with dynamic live=200 and NaN-poisoned tail rows [200:].
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(ENGINE_DIR)
sys.path.insert(0, os.path.join(ROOT, "compiler", "tuda-evolve"))
import mosaic_sim as ms  # noqa: E402


def compile_mosaic(tuda_cc, tpu_opt, src, kernel, defs, operands, results, out_path):
  cmd = [tuda_cc, src, "-I", os.path.join(ROOT, "include")] + defs + ["-k", kernel]
  for op in operands:
    cmd += ["--operand", op]
  for res in results:
    cmd += ["--result", res]
  cmd += ["--emit", "mosaic", "-o", out_path]
  subprocess.run(cmd, check=True, cwd=ROOT)
  generic = subprocess.run([tpu_opt, out_path, "--mlir-print-op-generic"],
                           check=True, capture_output=True, text=True).stdout
  return ms.Module(generic)


def rms_norm_ref(x, w, eps=1e-5):
  xf = x.astype(np.float32)
  inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
  return ms.to_bf16(xf * (inv * w.astype(np.float32)))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tuda-cc", required=True)
  ap.add_argument("--tpu-opt", required=True)
  args = ap.parse_args()
  os.environ["TUDA_TPU_OPT"] = args.tpu_opt
  ms.TPU_OPT = args.tpu_opt

  S, C, H, BS, MOD_ROWS, ROT_DIM, LIVE = 256, 256, 3, 128, 12, 96, 200
  D = 128
  A = H * D
  Q = 3 * A
  HALF = ROT_DIM // 2
  src = os.path.join(HERE, "h3_kernels.cpp")
  defs = [
      "-DTUDA_MAX_BLOCK_BYTES=104857600",
      f"-DH3_S={S}", f"-DH3_C={C}", f"-DH3_H={H}",
      f"-DH3_BS={BS}", f"-DH3_NS={S // BS}",
      f"-DH3_MOD_ROWS={MOD_ROWS}", f"-DH3_ROT_DIM={ROT_DIM}",
      "-DH3_DYN=1",
  ]
  grid = (-(-LIVE // BS),)
  rng = np.random.default_rng(7)
  x = ms.to_bf16(rng.standard_normal((S, C)).astype(np.float32) * 0.5)
  y = ms.to_bf16(rng.standard_normal((S, C)).astype(np.float32) * 0.5)
  x[LIVE:] = np.nan
  y[LIVE:] = np.nan
  mod_1d = rng.integers(0, MOD_ROWS, size=S, dtype=np.int32)
  mod_idx = np.broadcast_to(mod_1d[:, None], (S, 128)).copy()
  norm_w = (1.0 + 0.2 * rng.standard_normal((1, C))).astype(np.float32)
  gate_tab = (0.3 * rng.standard_normal((MOD_ROWS, 1, C))).astype(np.float32)
  scale_tab = (0.2 * rng.standard_normal((MOD_ROWS, 1, C))).astype(np.float32)
  shift_tab = (0.1 * rng.standard_normal((MOD_ROWS, 1, C))).astype(np.float32)

  with tempfile.TemporaryDirectory() as tmp:
    # 1. h3_rms_mod
    m_rm = compile_mosaic(
        args.tuda_cc, args.tpu_opt, src, "h3_rms_mod", defs,
        ["s32[]", f"bf16[{S},{C}]", f"s32[{S},128]", f"f32[1,{C}]",
         f"f32[{MOD_ROWS},1,{C}]", f"f32[{MOD_ROWS},1,{C}]"],
        [f"bf16[{S},{C}]"],
        os.path.join(tmp, "h3_rms_mod.mlir"),
    )
    (got_rm,) = ms.simulate(
        m_rm, [x, mod_idx, norm_w, scale_tab, shift_tab],
        [("bf16", (S, C))], grid=grid,
    )
    nx = rms_norm_ref(x[:LIVE], norm_w)
    sc = scale_tab[mod_1d[:LIVE], 0, :]
    sh = shift_tab[mod_1d[:LIVE], 0, :]
    ref_rm = ms.to_bf16(nx * (1.0 + sc) + sh)
    err_rm = float(np.max(np.abs(got_rm[:LIVE] - ref_rm)))
    assert np.all(np.isfinite(got_rm[:LIVE])) and err_rm < 2e-2, f"h3_rms_mod err={err_rm}"
    print(f"OK: h3_rms_mod max_abs={err_rm:.4e}")

    # 2. h3_gated_res_mod
    m_grm = compile_mosaic(
        args.tuda_cc, args.tpu_opt, src, "h3_gated_res_mod", defs,
        ["s32[]", f"bf16[{S},{C}]", f"bf16[{S},{C}]", f"s32[{S},128]",
         f"f32[{MOD_ROWS},1,{C}]", f"f32[1,{C}]",
         f"f32[{MOD_ROWS},1,{C}]", f"f32[{MOD_ROWS},1,{C}]"],
        [f"bf16[{S},{C}]", f"bf16[{S},{C}]"],
        os.path.join(tmp, "h3_gated_res_mod.mlir"),
    )
    got_x, got_m = ms.simulate(
        m_grm, [x, y, mod_idx, gate_tab, norm_w, scale_tab, shift_tab],
        [("bf16", (S, C)), ("bf16", (S, C))], grid=grid,
    )
    g = gate_tab[mod_1d[:LIVE], 0, :]
    ref_x = ms.to_bf16(x[:LIVE] + g * y[:LIVE])
    ref_m = ms.to_bf16(rms_norm_ref(ref_x, norm_w) * (1.0 + sc) + sh)
    err_gx = float(np.max(np.abs(got_x[:LIVE] - ref_x)))
    err_gm = float(np.max(np.abs(got_m[:LIVE] - ref_m)))
    assert np.all(np.isfinite(got_x[:LIVE])) and np.all(np.isfinite(got_m[:LIVE]))
    assert err_gx < 1e-2 and err_gm < 2e-2, f"h3_gated_res_mod err={err_gx},{err_gm}"
    print(f"OK: h3_gated_res_mod x_err={err_gx:.4e} m_err={err_gm:.4e}")

    # 3. h3_gated_res
    m_gr = compile_mosaic(
        args.tuda_cc, args.tpu_opt, src, "h3_gated_res", defs,
        ["s32[]", f"bf16[{S},{C}]", f"bf16[{S},{C}]", f"s32[{S},128]",
         f"f32[{MOD_ROWS},1,{C}]"],
        [f"bf16[{S},{C}]"],
        os.path.join(tmp, "h3_gated_res.mlir"),
    )
    (got_gr,) = ms.simulate(
        m_gr, [x, y, mod_idx, gate_tab],
        [("bf16", (S, C))], grid=grid,
    )
    err_gr = float(np.max(np.abs(got_gr[:LIVE] - ref_x)))
    assert np.all(np.isfinite(got_gr[:LIVE])) and err_gr < 1e-2, f"h3_gated_res err={err_gr}"
    print(f"OK: h3_gated_res max_abs={err_gr:.4e}")

    # 4. h3_qk_norm_rope (partial 96-dim split-half RoPE, [96:128] passthrough)
    qkv = ms.to_bf16(rng.standard_normal((S, Q)).astype(np.float32) * 0.5)
    qkv[LIVE:] = np.nan
    qw = (1.0 + 0.1 * rng.standard_normal((1, D))).astype(np.float32)
    kw = (1.0 + 0.1 * rng.standard_normal((1, D))).astype(np.float32)
    ang = rng.uniform(-3.0, 3.0, size=(S, HALF)).astype(np.float32)
    cos_t = np.ones((S, D), dtype=np.float32)
    sin_t = np.zeros((S, D), dtype=np.float32)
    cos_t[:, :HALF] = np.cos(ang)
    cos_t[:, HALF:ROT_DIM] = np.cos(ang)
    sin_t[:, :HALF] = -np.sin(ang)
    sin_t[:, HALF:ROT_DIM] = np.sin(ang)

    m_qk = compile_mosaic(
        args.tuda_cc, args.tpu_opt, src, "h3_qk_norm_rope", defs,
        ["s32[]", f"bf16[{S},{Q}]", f"bf16[{S},{Q}]", f"f32[1,{D}]", f"f32[1,{D}]",
         f"f32[{S},{D}]", f"f32[{S},{D}]"],
        [f"bf16[{S},{A}]", f"bf16[{S},{A}]"],
        os.path.join(tmp, "h3_qk_norm_rope.mlir"),
    )
    got_q, got_k = ms.simulate(
        m_qk, [qkv, qkv, qw, kw, cos_t, sin_t],
        [("bf16", (S, A)), ("bf16", (S, A))], grid=grid,
    )

    def ref_qk(mat, w):
      t = mat[:LIVE].reshape(LIVE, H, D)
      n = rms_norm_ref(t, w[None, :, :])
      r = n[..., :ROT_DIM]
      p = n[..., ROT_DIM:]
      first, second = r[..., :HALF], r[..., HALF:]
      ca = np.cos(ang[:LIVE])[:, None, :]
      sa = np.sin(ang[:LIVE])[:, None, :]
      rot = np.concatenate([first * ca - second * sa, second * ca + first * sa], axis=-1)
      return ms.to_bf16(np.concatenate([rot, p], axis=-1)).reshape(LIVE, A)

    ref_q = ref_qk(qkv[:, :A], qw)
    ref_k = ref_qk(qkv[:, A:2 * A], kw)
    err_q = float(np.max(np.abs(got_q[:LIVE] - ref_q)))
    err_k = float(np.max(np.abs(got_k[:LIVE] - ref_k)))
    # Check passthrough tail [96:128] is preserved per head.
    err_pass = float(np.max(np.abs(
        got_q[:LIVE].reshape(LIVE, H, D)[..., ROT_DIM:] -
        ref_q.reshape(LIVE, H, D)[..., ROT_DIM:]
    )))
    assert np.all(np.isfinite(got_q[:LIVE])) and np.all(np.isfinite(got_k[:LIVE]))
    assert err_q < 2e-2 and err_k < 2e-2 and err_pass < 1e-2
    print(f"OK: h3_qk_norm_rope q_err={err_q:.4e} k_err={err_k:.4e} pass_err={err_pass:.4e}")

  print("PASS: engine.h3.kernels_cpu")


if __name__ == "__main__":
  main()
