#!/usr/bin/env python3
"""End-to-end CPU Mosaic simulator checks for INT8, Varlen, and Routed FA.

  test_fa_advanced_cpu.py --tuda-cc PATH --tpu-opt PATH
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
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


def quantize_rows_ref(x, center=False):
  xf = x.astype(np.float32)
  if center:
    xf = xf - np.mean(xf, axis=0, keepdims=True)
  peak = np.max(np.abs(xf), axis=1, keepdims=True)
  step = np.where(peak > 0.0, peak / np.float32(127.0), np.float32(1.0)).astype(np.float32)
  q = np.clip(np.rint(xf / step), -127, 127).astype(np.int8)
  return q, step


def quantize_v_tile_ref(v_h, bk):
  """v_h: [H, S, D] -> v_s8 [H, S, D], vs [H, NK, 1, D], vsum [H, NK, 1, D]."""
  h, s, d = v_h.shape
  nk = s // bk
  vt = v_h.reshape(h, nk, bk, d).astype(np.float32)
  peak = np.max(np.abs(vt), axis=2, keepdims=True)
  step = np.where(peak > 0.0, peak / 127.0, 1.0).astype(np.float32)
  v_s8 = np.clip(np.rint(vt / step), -127, 127).astype(np.int8)
  vsum = np.sum(v_s8.astype(np.int32), axis=2, keepdims=True)
  return v_s8.reshape(h, s, d), step, vsum


def ref_attention_hsd(q, k, v, live=None, causal=False):
  """q, k, v: [H, S, D]. Returns float64 [H, S, D]."""
  h, s, d = q.shape
  n = s if live is None else live
  out = np.zeros((h, s, d), dtype=np.float64)
  scale = 1.0 / math.sqrt(d)
  for hi in range(h):
    qh = q[hi, :n].astype(np.float64)
    kh = k[hi, :n].astype(np.float64)
    vh = v[hi, :n].astype(np.float64)
    scores = (qh @ kh.T) * scale
    if causal:
      mask = np.arange(n)[:, None] >= np.arange(n)[None, :]
      scores = np.where(mask, scores, -np.inf)
    scores = scores - np.max(scores, axis=1, keepdims=True)
    p = np.exp(scores)
    out[hi, :n] = (p / np.sum(p, axis=1, keepdims=True)) @ vh
  return out


def check_int8_fa(tuda_cc, tpu_opt, work):
  h, s, d, bq, bk = 2, 512, 128, 256, 128
  nk = s // bk
  rng = np.random.default_rng(1)
  q = ms.to_bf16(rng.standard_normal((h, s, d)).astype(np.float32) * 0.5)
  k = ms.to_bf16(rng.standard_normal((h, s, d)).astype(np.float32) * 0.5)
  v = ms.to_bf16(rng.standard_normal((h, s, d)).astype(np.float32) * 0.5)

  src = os.path.join(HERE, "int8_flash_attention_kernel.cpp")
  # 1. Companion row quantizer check.
  qmod = compile_mosaic(
      tuda_cc, tpu_opt, src, "int8_quantize_rows",
      [f"-DIFA_H={h}", f"-DIFA_S={s}", f"-DIFA_BQ={bq}", f"-DIFA_BK={bk}",
       f"-DIFA_NQ={s // bq}", f"-DIFA_NK={nk}", "-DIFA_QROWS=128",
       f"-DIFA_NQROWS={s // 128}"],
      [f"bf16[{s},{d}]"], [f"s8[{s},{d}]", f"f32[1,{s}]"],
      os.path.join(work, "ifa_quant.mlir"),
  )
  qx_out, sx_out = ms.simulate(qmod, [q[0]], [("i8", (s, d)), ("f32", (1, s))])
  qx_ref, sx_ref = quantize_rows_ref(q[0])
  assert np.array_equal(qx_out, qx_ref), "int8_quantize_rows q mismatch"
  assert np.max(np.abs(sx_out - sx_ref.T)) < 1e-6, "int8_quantize_rows scale mismatch"
  print("OK: int8_quantize_rows exact match")

  # Prepare quantized Q and centered K per head.
  qi = np.zeros((h, s, d), dtype=np.int8)
  ki = np.zeros((h, s, d), dtype=np.int8)
  qs = np.zeros((h, 1, s), dtype=np.float32)
  ks = np.zeros((h, 1, s), dtype=np.float32)
  for hi in range(h):
    qi[hi], qs_h = quantize_rows_ref(q[hi])
    qs[hi, 0] = qs_h[:, 0]
    ki_h, ks_h = quantize_rows_ref(k[hi], center=True)
    ki[hi] = ki_h
    ks[hi, 0] = ks_h[:, 0]

  # 2. IFA_QPV=0, IFA_LIVE=1, IFA_DYN=1 with live=300 and NaN in v[300:].
  live = 300
  v_poison = v.copy()
  v_poison[:, live:, :] = np.nan
  m_qpv0 = compile_mosaic(
      tuda_cc, tpu_opt, src, "int8_flash_attention",
      [f"-DIFA_H={h}", f"-DIFA_S={s}", f"-DIFA_BQ={bq}", f"-DIFA_BK={bk}",
       f"-DIFA_NQ={s // bq}", f"-DIFA_NK={nk}", f"-DIFA_NQROWS={s // 128}",
       "-DIFA_QPV=0", "-DIFA_LIVE=1", "-DIFA_DYN=1", "-DIFA_EXP2=1", "-DIFA_ONES=1"],
      ["s32[1]", f"s8[{h},{s},{d}]", f"s8[{h},{s},{d}]", f"bf16[{h},{s},{d}]",
       f"f32[{h},1,{s}]", f"f32[{h},1,{s}]"],
      [f"bf16[{h},{s},{d}]"],
      os.path.join(work, "ifa_qpv0.mlir"),
  )
  (out0,) = ms.simulate(
      m_qpv0,
      [np.array([live], np.int32), qi, ki, v_poison, qs, ks],
      [("bf16", (h, s, d))],
      grid=(h, -(-live // bq), -(-live // bk)),
  )
  ref_live = ref_attention_hsd(q, k, v, live=live)
  err0 = float(np.max(np.abs(out0[:, :live] - ref_live[:, :live])))
  assert np.all(np.isfinite(out0[:, :live])), "IFA_QPV=0 produced non-finite output"
  assert err0 < 0.05, f"IFA_QPV=0 err too large: {err0}"
  print(f"OK: int8_flash_attention QPV=0 LIVE=1 DYN=1 max_abs={err0:.4f}")

  # 3. IFA_QPV=1 (full INT8 QK + PV) with vs and vsum.
  v_s8, vs, vsum = quantize_v_tile_ref(v, bk)
  m_qpv1 = compile_mosaic(
      tuda_cc, tpu_opt, src, "int8_flash_attention",
      [f"-DIFA_H={h}", f"-DIFA_S={s}", f"-DIFA_BQ={bq}", f"-DIFA_BK={bk}",
       f"-DIFA_NQ={s // bq}", f"-DIFA_NK={nk}", f"-DIFA_NQROWS={s // 128}",
       "-DIFA_QPV=1", "-DIFA_LIVE=0", "-DIFA_DYN=0", "-DIFA_EXP2=1", "-DIFA_ONES=1"],
      [f"s8[{h},{s},{d}]", f"s8[{h},{s},{d}]", f"s8[{h},{s},{d}]",
       f"f32[{h},1,{s}]", f"f32[{h},1,{s}]",
       f"f32[{h},{nk},1,{d}]", f"s32[{h},{nk},1,{d}]"],
      [f"bf16[{h},{s},{d}]"],
      os.path.join(work, "ifa_qpv1.mlir"),
  )
  (out1,) = ms.simulate(
      m_qpv1,
      [qi, ki, v_s8, qs, ks, vs, vsum],
      [("bf16", (h, s, d))],
  )
  ref_full = ref_attention_hsd(q, k, v)
  err1 = float(np.max(np.abs(out1 - ref_full)))
  assert np.all(np.isfinite(out1)), "IFA_QPV=1 produced non-finite output"
  assert err1 < 0.06, f"IFA_QPV=1 err too large: {err1}"
  print(f"OK: int8_flash_attention QPV=1 max_abs={err1:.4f}")


def ref_varlen(q, k, v, cu_seqlens, nseqs, h, d, causal=False):
  out = np.zeros_like(q, dtype=np.float64)
  scale = 1.0 / math.sqrt(d)
  for si in range(nseqs):
    s0, s1 = int(cu_seqlens[si]), int(cu_seqlens[si + 1])
    if s1 <= s0:
      continue
    for hi in range(h):
      qh = q[s0:s1, hi * d:(hi + 1) * d].astype(np.float64)
      kh = k[s0:s1, hi * d:(hi + 1) * d].astype(np.float64)
      vh = v[s0:s1, hi * d:(hi + 1) * d].astype(np.float64)
      scores = (qh @ kh.T) * scale
      if causal:
        ln = s1 - s0
        mask = np.arange(ln)[:, None] >= np.arange(ln)[None, :]
        scores = np.where(mask, scores, -np.inf)
      scores -= np.max(scores, axis=1, keepdims=True)
      p = np.exp(scores)
      out[s0:s1, hi * d:(hi + 1) * d] = (p / np.sum(p, axis=1, keepdims=True)) @ vh
  return out


def check_varlen_fa(tuda_cc, tpu_opt, work):
  cap, h, d, bq, bk, max_seqs = 512, 2, 128, 128, 128, 8
  rng = np.random.default_rng(2)
  q = ms.to_bf16(rng.standard_normal((cap, h * d)).astype(np.float32) * 0.5)
  k = ms.to_bf16(rng.standard_normal((cap, h * d)).astype(np.float32) * 0.5)
  v = ms.to_bf16(rng.standard_normal((cap, h * d)).astype(np.float32) * 0.5)
  src = os.path.join(HERE, "varlen_flash_attention_kernel.cpp")
  operands = [
      f"s32[{max_seqs + 1}]", "s32[1]",
      f"bf16[{cap},{h * d}]", f"bf16[{cap},{h * d}]", f"bf16[{cap},{h * d}]",
  ]
  results = [f"bf16[{cap},{h * d}]"]

  for causal in (0, 1):
    mod = compile_mosaic(
        tuda_cc, tpu_opt, src, "varlen_flash_attention",
        [f"-DVFA_CAP={cap}", f"-DVFA_H={h}", f"-DVFA_BQ={bq}", f"-DVFA_BK={bk}",
         f"-DVFA_MAX_SEQS={max_seqs}", f"-DVFA_CAUSAL={causal}",
         "-DVFA_EXP2=1", "-DVFA_ONES=1"],
        operands, results, os.path.join(work, f"vfa_c{causal}.mlir"),
    )
    cases = [
        ("aligned_end", [0, 100, 380, 512], False),
        ("tail_clamp", [0, 100, 512], False),
        ("nan_tail", [0, 90, 290], True),
    ]
    for name, segs, poison_tail in cases:
      cu = np.zeros(max_seqs + 1, dtype=np.int32)
      cu[:len(segs)] = segs
      nseqs = len(segs) - 1
      end = segs[-1]
      qn, kn, vn = q.copy(), k.copy(), v.copy()
      if poison_tail:
        qn[end:] = np.nan
        kn[end:] = np.nan
        vn[end:] = np.nan
      (out,) = ms.simulate(
          mod,
          [cu, np.array([nseqs], np.int32), qn, kn, vn],
          [("bf16", (cap, h * d))],
      )
      ref = ref_varlen(q, k, v, cu, nseqs, h, d, causal=bool(causal))
      err = float(np.max(np.abs(out[:end] - ref[:end])))
      assert np.all(np.isfinite(out[:end])), f"varlen c={causal} {name} non-finite"
      assert err < 2e-2, f"varlen c={causal} {name} err={err}"
      print(f"OK: varlen_flash_attention causal={causal} {name} max_abs={err:.4f}")


def build_routed_inputs(q, k, v, live, bk, group):
  """q, k, v: [H, S, D]. Returns counts, route, kp, vp, bias, k4, v4."""
  h, s, d = q.shape
  nk = s // bk
  nq = nk
  n_live_tiles = (live + bk - 1) // bk
  m = s // group
  sub = ((m + 127) // 128) * 128
  scale = 1.0 / math.sqrt(d)

  valid_tok = np.arange(s) < live
  qc = np.where(valid_tok[None, :, None], q, 0.0)
  kc = np.where(valid_tok[None, :, None], k, 0.0)
  vc = np.where(valid_tok[None, :, None], v, 0.0)

  # Route: keep local neighbor + last live tile (skipping at least one live tile
  # when n_live_tiles >= 3 so the proxy path is exercised).
  counts = np.zeros((h, nq), dtype=np.int32)
  route = np.zeros((h, nq, nk), dtype=np.int32)
  mask = np.zeros((h, nq, nk), dtype=bool)
  for hi in range(h):
    for qi in range(n_live_tiles):
      sel = sorted({qi, n_live_tiles - 1})
      counts[hi, qi] = len(sel)
      route[hi, qi, :len(sel)] = sel
      route[hi, qi, len(sel):] = sel[-1]
      for idx in sel:
        mask[hi, qi, idx] = True

  per = bk // group
  anchor = qc.sum(axis=1, dtype=np.float64) / max(1, live)
  kg = kc.reshape(h, m, group, d).astype(np.float64)
  vg = vc.reshape(h, m, group, d).astype(np.float64)
  sc = np.einsum("hmgd,hd->hmg", kg, anchor) * scale
  mx = sc.max(axis=-1, keepdims=True)
  pw = np.exp(sc - mx)
  den = pw.sum(axis=-1, keepdims=True)
  wt = pw / den
  kp_m = ms.to_bf16(np.einsum("hmg,hmgd->hmd", wt, kg).astype(np.float32))
  vp_m = ms.to_bf16(np.einsum("hmg,hmgd->hmd", wt, vg).astype(np.float32))
  mass = mx[..., 0] + np.log(den[..., 0])
  pivot = np.einsum("hmd,hd->hm", kp_m.astype(np.float64), anchor)
  alive_tile = np.arange(nk) < n_live_tiles
  skip_mask = mask | (~alive_tile[None, None, :])
  bias_m = np.where(
      np.repeat(skip_mask, per, axis=-1),
      -np.inf,
      (mass - pivot * scale)[:, None, :],
  ).astype(np.float32)

  pad = sub - m
  kp = np.pad(kp_m, ((0, 0), (0, pad), (0, 0)))
  vp = np.pad(vp_m, ((0, 0), (0, pad), (0, 0)))
  bias = np.pad(bias_m, ((0, 0), (0, 0), (0, pad)), constant_values=-np.inf)
  # Poison dead proxy rows in vp with NaN to ensure masking protects P @ V.
  for hi in range(h):
    for gi in range(sub):
      if np.all(~np.isfinite(bias[hi, :n_live_tiles, gi])):
        vp[hi, gi] = np.nan

  q4 = q.reshape(h, nk, bk, d).copy()
  k4 = k.reshape(h, nk, bk, d).copy()
  v4 = v.reshape(h, nk, bk, d).copy()
  for hi in range(h):
    for t in range(s):
      if t >= live:
        q4[hi, t // bk, t % bk] = np.nan
        k4[hi, t // bk, t % bk] = np.nan
        v4[hi, t // bk, t % bk] = np.nan

  return counts, route, kp, vp, bias[:, :, None, :], q4, k4, v4, mask


def ref_routed(q, k, v, kp, vp, bias, mask, live, bk):
  h, s, d = q.shape
  nk = s // bk
  n_live_tiles = (live + bk - 1) // bk
  scale = 1.0 / math.sqrt(d)
  out = np.zeros((h, s, d), dtype=np.float64)
  for hi in range(h):
    for qi in range(n_live_tiles):
      qh = q[hi, qi * bk:(qi + 1) * bk].astype(np.float64)
      s_parts = []
      v_parts = []
      for ki in range(nk):
        if mask[hi, qi, ki]:
          kh = k[hi, ki * bk:(ki + 1) * bk].astype(np.float64)
          vh = v[hi, ki * bk:(ki + 1) * bk].astype(np.float64)
          sc = (qh @ kh.T) * scale
          valid = (ki * bk + np.arange(bk)) < live
          sc = np.where(valid[None, :], sc, -np.inf)
          s_parts.append(sc)
          v_parts.append(np.where(valid[:, None], vh, 0.0))
      b = bias[hi, qi, 0]
      alive_p = np.isfinite(b)
      if np.any(alive_p):
        ps = (qh @ kp[hi, alive_p].astype(np.float64).T) * scale + b[None, alive_p]
        s_parts.append(ps)
        v_parts.append(vp[hi, alive_p].astype(np.float64))
      all_s = np.concatenate(s_parts, axis=1)
      all_v = np.concatenate(v_parts, axis=0)
      all_s -= np.max(all_s, axis=1, keepdims=True)
      p = np.exp(all_s)
      out[hi, qi * bk:(qi + 1) * bk] = (p / np.sum(p, axis=1, keepdims=True)) @ all_v
  return out


def check_routed_fa(tuda_cc, tpu_opt, work):
  h, s, d, bq, bk, group = 2, 512, 128, 128, 128, 64
  nq = s // bq
  nk = s // bk
  sub = ((s // group + 127) // 128) * 128
  rng = np.random.default_rng(3)
  q = ms.to_bf16(rng.standard_normal((h, s, d)).astype(np.float32) * 0.5)
  k = ms.to_bf16(rng.standard_normal((h, s, d)).astype(np.float32) * 0.5)
  v = ms.to_bf16(rng.standard_normal((h, s, d)).astype(np.float32) * 0.5)

  src = os.path.join(HERE, "routed_flash_attention_kernel.cpp")
  mod = compile_mosaic(
      tuda_cc, tpu_opt, src, "routed_flash_attention",
      [f"-DRFA_H={h}", f"-DRFA_S={s}", f"-DRFA_BQ={bq}", f"-DRFA_BK={bk}",
       f"-DRFA_NQ={nq}", f"-DRFA_NK={nk}",
       f"-DRFA_GROUP={group}", "-DRFA_PROXY=1", "-DRFA_LIVE=1",
       "-DRFA_EXP2=1", "-DRFA_ONES=1"],
      [f"s32[{h},{nq}]", "s32[1]", f"s32[{h},{nq},{nk}]",
       f"bf16[{h},{nq},{bq},{d}]", f"bf16[{h},{nk},{bk},{d}]", f"bf16[{h},{nk},{bk},{d}]",
       f"bf16[{h},{sub},{d}]", f"bf16[{h},{sub},{d}]", f"f32[{h},{nq},1,{sub}]"],
      [f"bf16[{h},{nq},{bq},{d}]"],
      os.path.join(work, "rfa_proxy.mlir"),
  )

  for live in (420, 260):
    counts, route, kp, vp, bias, q4, k4, v4, mask = build_routed_inputs(q, k, v, live, bk, group)
    (out4,) = ms.simulate(
        mod,
        [counts, np.array([live], np.int32), route, q4, k4, v4, kp, vp, bias],
        [("bf16", (h, nq, bq, d))],
    )
    out = out4.reshape(h, s, d)
    ref = ref_routed(q, k, v, kp, vp, bias, mask, live, bk)
    err = float(np.max(np.abs(out[:, :live] - ref[:, :live])))
    assert np.all(np.isfinite(out[:, :live])), f"routed live={live} non-finite"
    assert err < 2e-2, f"routed live={live} err={err}"
    n_live_tiles = (live + bq - 1) // bq
    if n_live_tiles < nq:
      dead_max = float(np.max(np.abs(out4[:, n_live_tiles:])))
      assert dead_max == 0.0, f"routed live={live} dead tile nonzero: {dead_max}"
    print(f"OK: routed_flash_attention live={live} max_abs={err:.4f}")


def check_rope_half(tuda_cc, tpu_opt, work):
  h, s, d, bs = 2, 512, 128, 256
  ns = s // bs
  rng = np.random.default_rng(4)
  angles = rng.standard_normal((s, d // 2)).astype(np.float32)
  cos_h = np.cos(angles).astype(np.float32)
  sin_h = np.sin(angles).astype(np.float32)
  cos_full = np.concatenate([cos_h, cos_h], axis=1)
  sin_full = np.concatenate([-sin_h, sin_h], axis=1)
  x0 = ms.to_bf16(rng.standard_normal((h, s, d)).astype(np.float32) * 0.5)
  x1 = ms.to_bf16(rng.standard_normal((h, s, d)).astype(np.float32) * 0.5)
  src = os.path.join(HERE, "dit_attention_aux_kernel.cpp")
  mod = compile_mosaic(
      tuda_cc, tpu_opt, src, "rope_half",
      [f"-DRA_H={h}", f"-DRA_S={s}", f"-DRA_D={d}", f"-DRA_BS={bs}",
       f"-DRA_NS={ns}", "-DRA_NUM=2", "-DRA_DYN=0", "-DRA_LIVE=0"],
      [f"f32[{s},{d}]", f"f32[{s},{d}]",
       f"bf16[{h},{s},{d}]", f"bf16[{h},{s},{d}]"],
      [f"bf16[{h},{s},{d}]", f"bf16[{h},{s},{d}]"],
      os.path.join(work, "rope_half.mlir"),
  )
  o0, o1 = ms.simulate(
      mod, [cos_full, sin_full, x0, x1],
      [("bf16", (h, s, d)), ("bf16", (h, s, d))],
  )
  for tag, inp, out in (("x0", x0, o0), ("x1", x1, o1)):
    xf = inp.astype(np.float64)
    sw = np.roll(xf, d // 2, axis=2)
    ref = xf * cos_full[None] + sw * sin_full[None]
    err = float(np.max(np.abs(out - ref)))
    assert np.all(np.isfinite(out)) and err < 1e-2, f"rope_half {tag} err={err}"
  print(f"OK: rope_half max_abs={err:.4f}")


def check_dual_cross(tuda_cc, tpu_opt, work):
  s, h, d, bq, l1, l2, v1, v2 = 256, 2, 128, 128, 256, 128, 200, 128
  nq = s // bq
  rng = np.random.default_rng(5)
  q = ms.to_bf16(rng.standard_normal((s, h * d)).astype(np.float32) * 0.5)
  k1 = ms.to_bf16(rng.standard_normal((h, l1, d)).astype(np.float32) * 0.5)
  val1 = ms.to_bf16(rng.standard_normal((h, l1, d)).astype(np.float32) * 0.5)
  k2 = ms.to_bf16(rng.standard_normal((h, l2, d)).astype(np.float32) * 0.5)
  val2 = ms.to_bf16(rng.standard_normal((h, l2, d)).astype(np.float32) * 0.5)
  k1_p, v1_p = k1.copy(), val1.copy()
  k1_p[:, v1:] = np.nan
  v1_p[:, v1:] = np.nan

  src = os.path.join(HERE, "dit_attention_aux_kernel.cpp")
  mod = compile_mosaic(
      tuda_cc, tpu_opt, src, "dual_cross_attention",
      [f"-DDCA_S={s}", f"-DDCA_H={h}", f"-DDCA_D={d}", f"-DDCA_BQ={bq}",
       f"-DDCA_NQ={nq}", f"-DDCA_L1={l1}", f"-DDCA_L2={l2}",
       f"-DDCA_VALID1={v1}", f"-DDCA_VALID2={v2}",
       "-DDCA_EXP2=1", "-DDCA_ONES=1", "-DDCA_DYN=0"],
      [f"bf16[{s},{h * d}]",
       f"bf16[{h},{l1},{d}]", f"bf16[{h},{l1},{d}]",
       f"bf16[{h},{l2},{d}]", f"bf16[{h},{l2},{d}]"],
      [f"bf16[{s},{h * d}]"],
      os.path.join(work, "dual_cross.mlir"),
  )
  (out,) = ms.simulate(mod, [q, k1_p, v1_p, k2, val2], [("bf16", (s, h * d))])
  ref = np.zeros((s, h * d), dtype=np.float64)
  scale = 1.0 / math.sqrt(d)
  for hi in range(h):
    qh = q[:, hi * d:(hi + 1) * d].astype(np.float64)
    def attend(kh, vh, valid):
      sc = (qh @ kh[:valid].astype(np.float64).T) * scale
      sc -= np.max(sc, axis=1, keepdims=True)
      p = np.exp(sc)
      return (p / np.sum(p, axis=1, keepdims=True)) @ vh[:valid].astype(np.float64)
    ref[:, hi * d:(hi + 1) * d] = attend(k1[hi], val1[hi], v1) + attend(k2[hi], val2[hi], v2)
  err = float(np.max(np.abs(out - ref)))
  assert np.all(np.isfinite(out)) and err < 2e-2, f"dual_cross err={err}"
  print(f"OK: dual_cross_attention (masked L1={v1}/{l1}) max_abs={err:.4f}")


def check_nabla_fa(tuda_cc, tpu_opt, work):
  src = os.path.join(HERE, "nabla_flash_attention_kernel.cpp")
  for head_dim in (128, 64):
    b, h, s, blk = 1, 2, 512, 128
    nb = s // blk
    pad_d = ((head_dim + 127) // 128) * 128
    rng = np.random.default_rng(6 + head_dim)
    q = ms.to_bf16(rng.standard_normal((b, h, nb, blk, pad_d)).astype(np.float32) * 0.5)
    k = ms.to_bf16(rng.standard_normal((b, h, nb, blk, pad_d)).astype(np.float32) * 0.5)
    v = ms.to_bf16(rng.standard_normal((b, h, nb, blk, pad_d)).astype(np.float32) * 0.5)
    q_in, k_in, v_in = q.copy(), k.copy(), v.copy()
    if head_dim < pad_d:
      q_in[..., head_dim:] = np.nan
      k_in[..., head_dim:] = np.nan
      v_in[..., head_dim:] = np.nan

    counts = np.zeros((b, h, nb), dtype=np.int32)
    route = np.zeros((b, h, nb, nb), dtype=np.int32)
    mask = np.zeros((b, h, nb, nb), dtype=bool)
    for bi in range(b):
      for hi in range(h):
        for qi in range(nb):
          sel = sorted({qi, (qi + 1) % nb})
          counts[bi, hi, qi] = len(sel)
          route[bi, hi, qi, :len(sel)] = sel
          route[bi, hi, qi, len(sel):] = sel[-1]
          for idx in sel:
            mask[bi, hi, qi, idx] = True

    tsh = f"bf16[{b},{h},{nb},{blk},{pad_d}]"
    mod = compile_mosaic(
        tuda_cc, tpu_opt, src, "nabla_flash_attention",
        [f"-DNFA_B={b}", f"-DNFA_H={h}", f"-DNFA_S={s}", f"-DNFA_BLK={blk}",
         f"-DNFA_NB={nb}", f"-DNFA_D={head_dim}", "-DNFA_EXP2=1", "-DNFA_ONES=1"],
        [f"s32[{b},{h},{nb}]", f"s32[{b},{h},{nb},{nb}]", tsh, tsh, tsh],
        [tsh],
        os.path.join(work, f"nabla_d{head_dim}.mlir"),
    )
    (out,) = ms.simulate(
        mod, [counts, route, q_in, k_in, v_in],
        [("bf16", (b, h, nb, blk, pad_d))],
    )
    ref = np.zeros((b, h, nb, blk, head_dim), dtype=np.float64)
    scale = 1.0 / math.sqrt(head_dim)
    for bi in range(b):
      for hi in range(h):
        for qi in range(nb):
          qh = q[bi, hi, qi, :, :head_dim].astype(np.float64)
          sel = [ki for ki in range(nb) if mask[bi, hi, qi, ki]]
          kh = np.concatenate([k[bi, hi, ki, :, :head_dim] for ki in sel], axis=0).astype(np.float64)
          vh = np.concatenate([v[bi, hi, ki, :, :head_dim] for ki in sel], axis=0).astype(np.float64)
          sc = (qh @ kh.T) * scale
          sc -= np.max(sc, axis=1, keepdims=True)
          p = np.exp(sc)
          ref[bi, hi, qi] = (p / np.sum(p, axis=1, keepdims=True)) @ vh
    err = float(np.max(np.abs(out[..., :head_dim] - ref)))
    assert np.all(np.isfinite(out[..., :head_dim])), f"nabla d={head_dim} non-finite"
    assert err < 2e-2, f"nabla d={head_dim} err={err}"
    print(f"OK: nabla_flash_attention D={head_dim} max_abs={err:.4f}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tuda-cc", required=True)
  ap.add_argument("--tpu-opt", required=True)
  args = ap.parse_args()
  with tempfile.TemporaryDirectory() as work:
    check_int8_fa(args.tuda_cc, args.tpu_opt, work)
    check_varlen_fa(args.tuda_cc, args.tpu_opt, work)
    check_routed_fa(args.tuda_cc, args.tpu_opt, work)
    check_rope_half(args.tuda_cc, args.tpu_opt, work)
    check_dual_cross(args.tuda_cc, args.tpu_opt, work)
    check_nabla_fa(args.tuda_cc, args.tpu_opt, work)
  print("PASS: fa_advanced_cpu")


if __name__ == "__main__":
  sys.exit(main())
