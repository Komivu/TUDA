#!/usr/bin/env python3
"""Single source of truth for DiT engine build configs (compile, graph, pack).

Resolves every kernel's tile/pipeline parameters with strict precedence:
  1. Explicit user environment variables (e.g. ZI_BS, FA_BQ, GF_BM, GF_BN)
  2. Matching entry in TUDA_TUNE_DB for TUDA_TUNE_DEVICE (exact match, then
     stripped leading s32[]/s32[1] dynamic fallback, then flash_attention_dit
     fallback for attn/attn_self when shapes match)
  3. Built-in device preset default (v6e or v5e)

Writes into OUT_DIR:
  - resolved_config.json  full per-kernel resolved defines + provenance
  - resolved.sh           shell-quoted POSIX assignments (safe for "TPU v6 lite")
  - zimage_rows.h / zimage_build.json  (for target=zimage)
  - block_rows.h / block_build.json    (for target=dit_block)

Run `--verify-built OUT_DIR` after compilation to confirm that every
`<kernel>.cfg.json` written by `tuda-cc --write-config`, every `*_rows.h`
macro, and `zimage_build.json` (`ff13_block`) agree with `resolved_config.json`.
"""

import argparse
import json
import os
import re
import shlex
import sys


def _load_db(path):
  if not path:
    return None
  with open(path) as f:
    db = json.load(f)
  if not db.get("tuda_tune_db") or not isinstance(db.get("entries"), list):
    raise ValueError(f"{path}: not a tuda-tune database")
  return db


def _lookup_exact(db, kernel, device, operands, results, defines):
  if not db or not device:
    return None
  sdefs = {k: str(v) for k, v in defines.items()}
  for e in db["entries"]:
    if e.get("kernel") != kernel or e.get("device") != device:
      continue
    prob = e.get("problem") or {}
    if prob.get("operands") != operands or prob.get("results") != results:
      continue
    pdefs = prob.get("defines") or {}
    if all(sdefs.get(k) == str(v) for k, v in pdefs.items()):
      return e
  return None


def _lookup_tuning(db, kernel, device, operands, results, defines, fa_fallback=None):
  e = _lookup_exact(db, kernel, device, operands, results, defines)
  if e is not None:
    return e, "exact"
  if operands and operands[0] == "s32[]":
    n = 0
    while n < len(operands) and operands[n] in ("s32[]", "s32[1]"):
      n += 1
    if n < len(operands):
      e = _lookup_exact(db, kernel, device, operands[n:], results, defines)
      if e is not None:
        return e, f"static_fallback(skip={n})"
  if fa_fallback is not None and db and device:
    fb_s, fb_h = str(fa_fallback["S"]), str(fa_fallback["H"])
    for cand in db["entries"]:
      if cand.get("kernel") != "flash_attention_dit" or cand.get("device") != device:
        continue
      pd = (cand.get("problem") or {}).get("defines") or {}
      if str(pd.get("FA_B", "1")) == "1" and str(pd.get("FA_H")) == fb_h and str(pd.get("FA_S")) == fb_s:
        return cand, "flash_attention_dit_fallback"
  return None, "none"


def _int_env(env, key):
  v = env.get(key)
  return int(v) if v not in (None, "") else None


def _resolve_dev(env):
  dev = env.get("TUDA_DEVICE", "")
  if not dev and env.get("TUDA_TUNE_DEVICE", "") == "TPU v6 lite":
    dev = "v6e"
  return dev or "v5e"


def _div_check(name, total, block):
  if block <= 0 or total % block != 0:
    raise ValueError(f"{name}: total {total} is not divisible by block {block}")
  return total // block


def _resolve_kernel(name, tune_kernel, problem_defines, operands, results,
                    defaults, env_map, env, db, tune_device, fa_fallback=None):
  vals = {k: str(v) for k, v in defaults.items()}
  source = "default"
  match_info = "none"
  entry, match_info = _lookup_tuning(
      db, tune_kernel, tune_device, operands, results, problem_defines,
      fa_fallback=fa_fallback,
  )
  if entry is not None:
    source = "tune_db"
    for k, v in (entry.get("defines") or {}).items():
      if k in defaults:
        vals[k] = str(v)
  env_overrides = []
  for param, env_key in env_map.items():
    ev = env.get(env_key)
    if ev not in (None, ""):
      vals[param] = str(ev)
      env_overrides.append(env_key)
  if env_overrides:
    source = "env" if entry is None else "tune_db+env"
  return {
      "name": name,
      "tune_kernel": tune_kernel,
      "source": source,
      "match": match_info,
      "defines": vals,
      "env_overrides": env_overrides,
      "db_ms": entry.get("ms") if entry is not None else None,
  }


def resolve_zimage(env, db_path=None, tune_device=None):
  S = _int_env(env, "ZI_S") or 4608
  H = _int_env(env, "ZI_H") or 30
  F = _int_env(env, "ZI_F") or 10240
  P = 256
  C = H * 128
  Q = 3 * H * 128
  ROT = int(env["ZI_ROT"]) if env.get("ZI_ROT") not in (None, "") else 1
  FUSE_RES = int(env["ZI_FUSE_RES"]) if env.get("ZI_FUSE_RES") not in (None, "") else 0
  dev = _resolve_dev(env)
  tune_db = db_path if db_path is not None else env.get("TUDA_TUNE_DB", "")
  tune_dev = tune_device if tune_device is not None else env.get("TUDA_TUNE_DEVICE", "")
  if tune_db and not tune_dev:
    tune_dev = "TPU v6 lite" if dev == "v6e" else "TPU v5 lite"
  db = _load_db(tune_db) if tune_db else None

  if dev == "v6e":
    fa_def = {"FA_BQ": 2304, "FA_BK": 1536, "FA_EXP2": 1, "FA_T": 0, "FA_ONES": 1, "FA_NKC": 1}
    ge_def = {"GM_BM": 1152, "GM_BN": 1280, "GM_KC": P, "GM_NBUF": 0}
    gq_def = {"GM_BM": 1152, "GM_BN": 640, "GM_KC": C, "GM_NBUF": 2}
    go_def = {"GM_BM": 768 if FUSE_RES else 1152, "GM_BN": 640, "GM_KC": C, "GM_NBUF": 2}
    gf_def = {"GM_BM": 1152, "GM_BN": 1024, "GM_KC": C, "GM_NBUF": 2}
    g2_def = {"GM_BM": 512, "GM_BN": 384, "GM_KC": F, "GM_NBUF": 3}
    gh_def = {"GM_BM": 1152, "GM_BN": P, "GM_KC": C, "GM_NBUF": 0}
  else:
    fa_def = {"FA_BQ": 2304, "FA_BK": 1152, "FA_EXP2": 0, "FA_T": 0, "FA_ONES": 0, "FA_NKC": 1}
    ge_def = {"GM_BM": 512, "GM_BN": 1280, "GM_KC": P, "GM_NBUF": 0}
    gq_def = {"GM_BM": 384, "GM_BN": 1280, "GM_KC": C, "GM_NBUF": 0}
    go_def = {"GM_BM": 384 if FUSE_RES else 1152, "GM_BN": 640 if FUSE_RES else 1280, "GM_KC": C, "GM_NBUF": 2 if FUSE_RES else 0}
    gf_def = {"GM_BM": 384, "GM_BN": 2048, "GM_KC": C, "GM_NBUF": 0}
    g2_def = {"GM_BM": 384, "GM_BN": 384, "GM_KC": F, "GM_NBUF": 2}
    gh_def = {"GM_BM": 512, "GM_BN": P, "GM_KC": C, "GM_NBUF": 0}

  ew_k = _resolve_kernel(
      "rms_mod", "rms_mod",
      {"ZI_S": S, "ZI_H": H, "ZI_DYN": 1},
      ["s32[]", f"bf16[{S},{C}]", f"f32[1,{C}]"],
      [f"bf16[{S},{C}]"],
      {"ZI_BS": 256}, {"ZI_BS": "ZI_BS"},
      env, db, tune_dev,
  )
  BS = int(ew_k["defines"]["ZI_BS"])
  NS = _div_check("ZI_BS", S, BS)
  ew_k["defines"]["ZI_NS"] = str(NS)

  attn_k = _resolve_kernel(
      "attn", "attn",
      {"DB_S": S, "DB_H": H, "DB_DYN": 1, "FA_KV_DYN": 1,
       "FA_NAME": "attn", "FA_VOFF": 2 * H, "FA_SKV": S},
      ["s32[]", "s32[]", "s32[1]", f"bf16[{S},{C}]", f"bf16[{S},{C}]", f"bf16[{S},{Q}]"],
      [f"bf16[{S},{C}]"],
      fa_def,
      {"FA_BQ": "FA_BQ", "FA_BK": "FA_BK", "FA_EXP2": "FA_EXP2",
       "FA_T": "FA_T", "FA_ONES": "FA_ONES", "FA_NKC": "FA_NKC"},
      env, db, tune_dev, fa_fallback={"S": S, "H": H},
  )
  FA_BQ = int(attn_k["defines"]["FA_BQ"])
  FA_BK = int(attn_k["defines"]["FA_BK"])
  attn_k["defines"]["FA_NQ"] = str(_div_check("FA_BQ", S, FA_BQ))
  attn_k["defines"]["FA_NK"] = str(_div_check("FA_BK", S, FA_BK))

  def gemm_k(name, K, N, epi, bias, defs, prefix):
    NO = N // 2 if epi == 3 else N
    ops = ["s32[]", f"bf16[{S},{K}]", f"s8[{N},{K}]", f"f32[1,{N}]", "bf16[256,256]"]
    if bias:
      ops.append(f"f32[1,{N}]")
    rk = _resolve_kernel(
        name, "w8a8_convrot_gemm",
        {"TUDA_MAX_BLOCK_BYTES": 104857600, "GM_DYN": 1,
         "GM_M": S, "GM_K": K, "GM_N": N, "GM_BIAS": bias, "GM_EPI": epi, "GM_ROT": ROT},
        ops, [f"bf16[{S},{NO}]"],
        defs,
        {"GM_BM": f"{prefix}_BM", "GM_BN": f"{prefix}_BN",
         "GM_KC": f"{prefix}_KC", "GM_NBUF": f"{prefix}_NBUF"},
        env, db, tune_dev,
    )
    bm = int(rk["defines"]["GM_BM"])
    bn = int(rk["defines"]["GM_BN"])
    rk["defines"]["GM_NM"] = str(_div_check(f"{name}.GM_BM", S, bm))
    rk["defines"]["GM_NN"] = str(_div_check(f"{name}.GM_BN", N, bn))
    return rk

  ge_k = gemm_k("gemm_embed", P, C, 0, 1, ge_def, "GE")
  gq_k = gemm_k("gemm_qkv", C, Q, 0, 0, gq_def, "GQ")
  go_k = gemm_k("gemm_o", C, C, 0, 0, go_def, "GO")
  gf_k = gemm_k("gemm_ff13", C, 2 * F, 3, 0, gf_def, "GF")
  g2_k = gemm_k("gemm_ff2", F, C, 0, 0, g2_def, "G2")
  gh_k = gemm_k("gemm_head", C, P, 0, 1, gh_def, "GH")

  if FUSE_RES:
    kernels = {k["name"]: k for k in (ew_k, attn_k, ge_k, gq_k, gf_k, gh_k)}
    for alias_name, base_k in (
        ("gemm_o_res_mod", go_k),
        ("gemm_ff2_res_mod", g2_k),
        ("gemm_ff2_res", g2_k),
    ):
      kernels[alias_name] = dict(base_k, name=alias_name)
  else:
    kernels = {k["name"]: k for k in (ew_k, attn_k, ge_k, gq_k, go_k, gf_k, g2_k, gh_k)}
    for alias_name, base_k in (("res_norm_mod", ew_k), ("res_norm", ew_k)):
      kernels[alias_name] = dict(base_k, name=alias_name)
  # Companion element-wise kernels: qk_headnorm_rope/merge_rows use ZI_*,
  # while ln_mod lives in dit_block_kernels.cpp and uses DB_*.
  for alias_name in ("qk_headnorm_rope", "merge_rows"):
    kernels[alias_name] = dict(ew_k, name=alias_name)
  kernels["ln_mod"] = dict(
      ew_k, name="ln_mod", defines={"DB_BS": str(BS), "DB_NS": str(NS)}
  )

  rows = {
      "ew": BS,
      "fa_q": FA_BQ,
      "fa_kv": FA_BK,
      "embed": int(ge_k["defines"]["GM_BM"]),
      "qkv": int(gq_k["defines"]["GM_BM"]),
      "o": int(go_k["defines"]["GM_BM"]),
      "ff13": int(gf_k["defines"]["GM_BM"]),
      "ff2": int(g2_k["defines"]["GM_BM"]),
      "head": int(gh_k["defines"]["GM_BM"]),
  }
  ff13_block = int(gf_k["defines"]["GM_BN"])
  sh_vars = {
      "DEV": dev,
      "S": S, "H": H, "F": F, "P": P, "C": C, "Q": Q,
      "ROT": ROT, "FUSE_RES": FUSE_RES,
      "BS": BS,
      "FA_BQ": FA_BQ, "FA_BK": FA_BK,
      "FA_EXP2": int(attn_k["defines"]["FA_EXP2"]),
      "FA_T": int(attn_k["defines"]["FA_T"]),
      "FA_ONES": int(attn_k["defines"]["FA_ONES"]),
      "FA_NKC": int(attn_k["defines"]["FA_NKC"]),
      "GE_BM": rows["embed"], "GE_BN": int(ge_k["defines"]["GM_BN"]), "GE_KC": int(ge_k["defines"]["GM_KC"]), "GE_NBUF": int(ge_k["defines"]["GM_NBUF"]),
      "GQ_BM": rows["qkv"], "GQ_BN": int(gq_k["defines"]["GM_BN"]), "GQ_KC": int(gq_k["defines"]["GM_KC"]), "GQ_NBUF": int(gq_k["defines"]["GM_NBUF"]),
      "GO_BM": rows["o"], "GO_BN": int(go_k["defines"]["GM_BN"]), "GO_KC": int(go_k["defines"]["GM_KC"]), "GO_NBUF": int(go_k["defines"]["GM_NBUF"]),
      "GF_BM": rows["ff13"], "GF_BN": ff13_block, "GF_KC": int(gf_k["defines"]["GM_KC"]), "GF_NBUF": int(gf_k["defines"]["GM_NBUF"]),
      "G2_BM": rows["ff2"], "G2_BN": int(g2_k["defines"]["GM_BN"]), "G2_KC": int(g2_k["defines"]["GM_KC"]), "G2_NBUF": int(g2_k["defines"]["GM_NBUF"]),
      "GH_BM": rows["head"], "GH_BN": int(gh_k["defines"]["GM_BN"]), "GH_KC": int(gh_k["defines"]["GM_KC"]), "GH_NBUF": int(gh_k["defines"]["GM_NBUF"]),
      "RESOLVED_TUNE_DB": tune_db,
      "RESOLVED_TUNE_DEVICE": tune_dev,
  }
  build_meta = {
      "bucket": S, "heads": H, "ffn": F, "ff13_block": ff13_block,
      "fa_exp2": sh_vars["FA_EXP2"], "fa_t": sh_vars["FA_T"],
      "fa_ones": sh_vars["FA_ONES"], "fa_nkc": sh_vars["FA_NKC"],
      "rot": ROT, "fuse_res": FUSE_RES, "device": dev,
      "tune_db": tune_db, "tune_device": tune_dev,
      "rows": rows,
      "kernel_sources": {n: k["source"] for n, k in kernels.items()},
  }
  rows_h = "\n".join([
      f"#define ZI_BUCKET {S}",
      f"#define ZI_FUSE_RES_BUILD {FUSE_RES}",
      f"#define ROWS_EW {rows['ew']}",
      f"#define ROWS_FA_Q {rows['fa_q']}",
      f"#define ROWS_FA_KV {rows['fa_kv']}",
      f"#define ROWS_GE {rows['embed']}",
      f"#define ROWS_GQ {rows['qkv']}",
      f"#define ROWS_GO {rows['o']}",
      f"#define ROWS_GF {rows['ff13']}",
      f"#define ROWS_GF_BN {ff13_block}",
      f"#define ROWS_G2 {rows['ff2']}",
      f"#define ROWS_GH {rows['head']}",
  ]) + "\n"
  return {
      "target": "zimage",
      "device": dev,
      "tune_db": tune_db,
      "tune_device": tune_dev,
      "sh_vars": sh_vars,
      "rows": rows,
      "ff13_block": ff13_block,
      "kernels": kernels,
      "build_meta": build_meta,
      "rows_h": rows_h,
      "rows_h_name": "zimage_rows.h",
      "build_json_name": "zimage_build.json",
  }


def resolve_dit_block(env, db_path=None, tune_device=None):
  S = _int_env(env, "DB_S") or 4096
  H = _int_env(env, "DB_H") or 24
  L = _int_env(env, "DB_L") or 512
  F = _int_env(env, "DB_F") or 12288
  C = H * 128
  Q = 3 * H * 128
  ROT = int(env["GM_ROT"]) if env.get("GM_ROT") not in (None, "") else 1
  DYN = int(env["DB_DYN"]) if env.get("DB_DYN") not in (None, "") else 0
  FUSE_Q2 = int(env["DB_FUSE_Q2_RMS"]) if env.get("DB_FUSE_Q2_RMS") not in (None, "") else 0
  dev = _resolve_dev(env)
  tune_db = db_path if db_path is not None else env.get("TUDA_TUNE_DB", "")
  tune_dev = tune_device if tune_device is not None else env.get("TUDA_TUNE_DEVICE", "")
  if tune_db and not tune_dev:
    tune_dev = "TPU v6 lite" if dev == "v6e" else "TPU v5 lite"
  db = _load_db(tune_db) if tune_db else None

  if dev == "v6e":
    fa_def = {"FA_BQ": 2048, "FA_BK": 2048, "FA_EXP2": 1, "FA_T": 0, "FA_ONES": 1, "FA_NKC": 1}
    fa2_bq_def = 2048
    gq_def = {"GM_BM": 2048, "GM_BN": 512, "GM_KC": C, "GM_NBUF": 2}
    go_def = {"GM_BM": 2048, "GM_BN": 512, "GM_KC": C, "GM_NBUF": 2}
    g1_def = {"GM_BM": 2048, "GM_BN": 512, "GM_KC": C, "GM_NBUF": 3}
    g2_def = {"GM_BM": 512, "GM_BN": 512, "GM_KC": F, "GM_NBUF": 4 if F == 12288 else 3}
  else:
    fa_def = {"FA_BQ": 2048, "FA_BK": 1024, "FA_EXP2": 0, "FA_T": 0, "FA_ONES": 0, "FA_NKC": 1}
    fa2_bq_def = 2048
    gq_def = {"GM_BM": 1024, "GM_BN": 1024, "GM_KC": C, "GM_NBUF": 0}
    go_def = {"GM_BM": 1024, "GM_BN": 512, "GM_KC": C, "GM_NBUF": 3}
    g1_def = {"GM_BM": 1024, "GM_BN": 1024, "GM_KC": C, "GM_NBUF": 0}
    g2_def = {"GM_BM": 512, "GM_BN": 256, "GM_KC": F, "GM_NBUF": 2}

  BS = _int_env(env, "DB_BS") or 256
  NS = _div_check("DB_BS", S, BS)
  lead = ["s32[]"] if DYN else []
  sa_lead = ["s32[]", "s32[]", "s32[1]"] if DYN else []

  attn_k = _resolve_kernel(
      "attn_self", "attn_self",
      {"DB_S": S, "DB_H": H, "DB_BS": BS, "DB_NS": NS,
       "FA_NAME": "attn_self", "FA_SKV": S, "FA_VOFF": 2 * H},
      sa_lead + [f"bf16[{S},{C}]", f"bf16[{S},{C}]", f"bf16[{S},{Q}]"],
      [f"bf16[{S},{C}]"],
      fa_def,
      {"FA_BQ": "FA_BQ", "FA_BK": "FA_BK", "FA_EXP2": "FA_EXP2",
       "FA_T": "FA_T", "FA_ONES": "FA_ONES", "FA_NKC": "FA_NKC"},
      env, db, tune_dev, fa_fallback={"S": S, "H": H},
  )
  FA_BQ = int(attn_k["defines"]["FA_BQ"])
  FA_BK = int(attn_k["defines"]["FA_BK"])
  attn_k["defines"]["FA_NQ"] = str(_div_check("FA_BQ", S, FA_BQ))
  attn_k["defines"]["FA_NK"] = str(_div_check("FA_BK", S, FA_BK))
  FA2_BQ = _int_env(env, "FA2_BQ") or fa2_bq_def
  _div_check("FA2_BQ", S, FA2_BQ)

  def gemm_k(name, K, N, epi, defs, prefix):
    ops = lead + [f"bf16[{S},{K}]", f"s8[{N},{K}]", f"f32[1,{N}]", "bf16[256,256]", f"f32[1,{N}]"]
    if epi == 2:
      ops += [f"bf16[{S},{N}]", f"f32[1,{N}]"]
    rk = _resolve_kernel(
        name, "w8a8_convrot_gemm",
        {"TUDA_MAX_BLOCK_BYTES": 104857600, "GM_M": S, "GM_K": K, "GM_N": N,
         "GM_BIAS": 1, "GM_EPI": epi, "GM_ROT": ROT},
        ops, [f"bf16[{S},{N}]"],
        defs,
        {"GM_BM": f"{prefix}_BM", "GM_BN": f"{prefix}_BN",
         "GM_KC": f"{prefix}_KC", "GM_NBUF": f"{prefix}_NBUF"},
        env, db, tune_dev,
    )
    bm = int(rk["defines"]["GM_BM"])
    bn = int(rk["defines"]["GM_BN"])
    rk["defines"]["GM_NM"] = str(_div_check(f"{name}.GM_BM", S, bm))
    rk["defines"]["GM_NN"] = str(_div_check(f"{name}.GM_BN", N, bn))
    return rk

  gq_k = gemm_k("gemm_qkv", C, Q, 0, gq_def, "GQ")
  go_k = gemm_k("gemm_o", C, C, 2, go_def, "GO")
  gq2_k = gemm_k("gemm_q2", C, C, 0, go_def, "GO")
  go2_k = dict(go_k, name="gemm_o2")
  g1_k = gemm_k("gemm_ff1", C, F, 1, g1_def, "G1")
  g2_k = gemm_k("gemm_ff2", F, C, 2, g2_def, "G2")

  kernels = {k["name"]: k for k in (attn_k, gq_k, go_k, gq2_k, go2_k, g1_k, g2_k)}
  if FUSE_Q2:
    kernels["gemm_q2_rms"] = dict(go_k, name="gemm_q2_rms")

  rows = {
      "ln": BS, "fa_q": FA_BQ, "fa_kv": FA_BK, "fa2_q": FA2_BQ,
      "gqkv": int(gq_k["defines"]["GM_BM"]),
      "go": int(go_k["defines"]["GM_BM"]),
      "gq2": int((go_k if FUSE_Q2 else gq2_k)["defines"]["GM_BM"]),
      "gff1": int(g1_k["defines"]["GM_BM"]),
      "gff2": int(g2_k["defines"]["GM_BM"]),
  }
  sh_vars = {
      "DEV": dev, "S": S, "H": H, "L": L, "F": F, "C": C, "Q": Q,
      "BS": BS, "ROT": ROT, "DYN": DYN, "FUSE_Q2": FUSE_Q2,
      "FA_BQ": FA_BQ, "FA_BK": FA_BK, "FA2_BQ": FA2_BQ,
      "FA_EXP2": int(attn_k["defines"]["FA_EXP2"]),
      "FA_T": int(attn_k["defines"]["FA_T"]),
      "FA_ONES": int(attn_k["defines"]["FA_ONES"]),
      "FA_NKC": int(attn_k["defines"]["FA_NKC"]),
      "GQ_BM": rows["gqkv"], "GQ_BN": int(gq_k["defines"]["GM_BN"]), "GQ_KC": int(gq_k["defines"]["GM_KC"]), "GQ_NBUF": int(gq_k["defines"]["GM_NBUF"]),
      **{"GQ2_" + k: int(gq2_k["defines"]["GM_" + k]) for k in ("BM", "BN", "KC", "NBUF")},
      "GO_BM": rows["go"], "GO_BN": int(go_k["defines"]["GM_BN"]), "GO_KC": int(go_k["defines"]["GM_KC"]), "GO_NBUF": int(go_k["defines"]["GM_NBUF"]),
      "G1_BM": rows["gff1"], "G1_BN": int(g1_k["defines"]["GM_BN"]), "G1_KC": int(g1_k["defines"]["GM_KC"]), "G1_NBUF": int(g1_k["defines"]["GM_NBUF"]),
      "G2_BM": rows["gff2"], "G2_BN": int(g2_k["defines"]["GM_BN"]), "G2_KC": int(g2_k["defines"]["GM_KC"]), "G2_NBUF": int(g2_k["defines"]["GM_NBUF"]),
      "RESOLVED_TUNE_DB": tune_db,
      "RESOLVED_TUNE_DEVICE": tune_dev,
  }
  build_meta = {
      "bucket": S, "heads": H, "text_len": L, "ffn": F,
      "fa_exp2": sh_vars["FA_EXP2"], "fa_t": sh_vars["FA_T"],
      "fa_ones": sh_vars["FA_ONES"], "fa_nkc": sh_vars["FA_NKC"],
      "rot": ROT, "dyn": DYN, "fuse_q2_rms": FUSE_Q2,
      "device": dev, "tune_db": tune_db, "tune_device": tune_dev,
      "rows": rows,
      "kernel_sources": {n: k["source"] for n, k in kernels.items()},
  }
  rows_h = "\n".join([
      f"#define DB_BUCKET {S}",
      f"#define DB_DYN_BUILD {DYN}",
      f"#define DB_FUSE_Q2_RMS_BUILD {FUSE_Q2}",
      f"#define ROWS_LN {rows['ln']}",
      f"#define ROWS_FA_Q {rows['fa_q']}",
      f"#define ROWS_FA_KV {rows['fa_kv']}",
      f"#define ROWS_FA2_Q {rows['fa2_q']}",
      f"#define ROWS_GQKV {rows['gqkv']}",
      f"#define ROWS_GO {rows['go']}",
      f"#define ROWS_GQ2 {rows['gq2']}",
      f"#define ROWS_GFF1 {rows['gff1']}",
      f"#define ROWS_GFF2 {rows['gff2']}",
  ]) + "\n"
  return {
      "target": "dit_block",
      "device": dev,
      "tune_db": tune_db,
      "tune_device": tune_dev,
      "sh_vars": sh_vars,
      "rows": rows,
      "kernels": kernels,
      "build_meta": build_meta,
      "rows_h": rows_h,
      "rows_h_name": "block_rows.h",
      "build_json_name": "block_build.json",
  }


def _pick_divisor(total, preferred, candidates, align=1):
  if preferred > 0 and total % preferred == 0 and preferred % align == 0:
    return preferred
  for c in candidates:
    if 0 < c <= total and total % c == 0 and c % align == 0:
      return c
  return total


def _routed_smem_ok(S, H, bq, bk, max_smem=786432):
  if not (bq > 0 and bk > 0 and S % bq == 0 and S % bk == 0):
    return False
  nq, nk = S // bq, S // bk
  if H * nq * nk * 4 > max_smem:
    return False
  # Mosaic TPU pads 3D SMEM route[H, NQ, NK] to (8, 128) tiles on (NQ, NK).
  nq_pad = ((nq + 7) // 8) * 8
  nk_pad = ((nk + 127) // 128) * 128
  return H * nq_pad * nk_pad * 4 <= 983040


def _pick_routed_bk(S, H, fa_bq, preferred, cands=(512, 1024, 1536, 2048, 3072, 4096, 256, 128), max_smem=786432):
  if _routed_smem_ok(S, H, fa_bq, preferred, max_smem):
    return preferred
  for c in cands:
    if 0 < c <= S and _routed_smem_ok(S, H, fa_bq, c, max_smem):
      return c
  return S


def _pick_routed_bq_bk(S, H, pref_bq, pref_bk):
  fa_bq = _pick_divisor(S, pref_bq, (2048, 1536, 1024, 512, 256, 128))
  fa_bk = _pick_routed_bk(S, H, fa_bq, pref_bk)
  if not _routed_smem_ok(S, H, fa_bq, fa_bk):
    for cq in (3072, 4096, 2048, 1536, 1024):
      if 0 < cq <= S and S % cq == 0:
        ck = _pick_routed_bk(S, H, cq, pref_bk)
        if _routed_smem_ok(S, H, cq, ck):
          return cq, ck
  return fa_bq, fa_bk


def _lookup_h3_tuning(db, kernel, device, operands, results, defines,
                      *, S=None, C=None, H=None, K=None, N=None,
                      epi=None, bias=None, rot=None, mod_rows=None,
                      max_seqs=None):
  e, info = _lookup_tuning(db, kernel, device, operands, results, defines)
  if e is not None:
    if kernel == "routed_flash_attention":
      cd = e.get("defines") or {}
      try:
        bq = int(cd.get("RFA_BQ", 0))
        bk = int(cd.get("RFA_BK", 0))
      except (TypeError, ValueError):
        bq = bk = 0
      if _routed_smem_ok(S, H, bq, bk):
        return e, info
    else:
      return e, info
  if not db or not device:
    return None, "none"
  entries = [x for x in db["entries"] if x.get("kernel") == kernel and x.get("device") == device]
  if not entries:
    return None, "none"

  if kernel == "w8a8_convrot_gemm":
    cands = []
    for cand in entries:
      pd = (cand.get("problem") or {}).get("defines") or {}
      cd = cand.get("defines") or {}
      try:
        ck = int(pd.get("GM_K", -1))
        cn = int(pd.get("GM_N", -1))
        cm = int(pd.get("GM_M", -1))
        bm = int(cd.get("GM_BM", 0))
        bn = int(cd.get("GM_BN", 0))
      except (TypeError, ValueError):
        continue
      if ck != K or cn != N or bm <= 0 or bn <= 0:
        continue
      if S % bm != 0 or N % bn != 0:
        continue
      cepi = pd.get("GM_EPI")
      cbias = pd.get("GM_BIAS")
      crot = pd.get("GM_ROT")
      cdyn = pd.get("GM_DYN")
      exact_epi = (cepi is not None and int(cepi) == int(epi))
      exact_bias = (cbias is not None and int(cbias) == int(bias))
      exact_rot = (crot is not None and int(crot) == int(rot))
      exact_dyn = (cdyn is not None and int(cdyn) == 1)
      if not exact_epi:
        if cepi is not None or int(epi) != 0:
          continue
      if not exact_bias:
        if cbias is not None or int(bias) != 0:
          continue
      if crot is not None and int(crot) != int(rot):
        continue
      rank = (
          1 if (exact_epi and exact_bias and exact_rot and exact_dyn) else 0,
          1 if cm == S else 0,
          1 if cm <= S else 0,
          cm if cm <= S else -cm,
      )
      cands.append((rank, cand))
    if cands:
      cands.sort(key=lambda x: x[0], reverse=True)
      return cands[0][1], "h3_gemm_cross_bucket"

  elif kernel == "h3_rms_mod":
    cands = []
    for cand in entries:
      pd = (cand.get("problem") or {}).get("defines") or {}
      cd = cand.get("defines") or {}
      try:
        cs = int(pd.get("H3_S", -1))
        bs = int(cd.get("H3_BS", 0))
      except (TypeError, ValueError):
        continue
      if (str(pd.get("H3_C")) != str(C) or str(pd.get("H3_H")) != str(H) or
          str(pd.get("H3_MOD_ROWS")) != str(mod_rows) or bs <= 0 or S % bs != 0):
        continue
      rank = (1 if cs == S else 0, 1 if cs <= S else 0, cs if cs <= S else -cs)
      cands.append((rank, cand))
    if cands:
      cands.sort(key=lambda x: x[0], reverse=True)
      return cands[0][1], "h3_rms_mod_cross_bucket"

  elif kernel == "varlen_flash_attention":
    cands = []
    for cand in entries:
      pd = (cand.get("problem") or {}).get("defines") or {}
      cd = cand.get("defines") or {}
      try:
        cap = int(pd.get("VFA_CAP", -1))
        bq = int(cd.get("VFA_BQ", 0))
        bk = int(cd.get("VFA_BK", 0))
      except (TypeError, ValueError):
        continue
      if (str(pd.get("VFA_H")) != str(H) or str(pd.get("VFA_CAUSAL", "0")) != "0" or
          bq <= 0 or bk <= 0 or S % bq != 0 or S % bk != 0):
        continue
      rank = (1 if cap == S else 0, 1 if cap <= S else 0, cap if cap <= S else -cap)
      cands.append((rank, cand))
    if cands:
      cands.sort(key=lambda x: x[0], reverse=True)
      return cands[0][1], "h3_varlen_cross_bucket"

  elif kernel == "routed_flash_attention":
    cands = []
    for cand in entries:
      pd = (cand.get("problem") or {}).get("defines") or {}
      cd = cand.get("defines") or {}
      try:
        rs = int(pd.get("RFA_S", -1))
        bq = int(cd.get("RFA_BQ", 0))
        bk = int(cd.get("RFA_BK", 0))
      except (TypeError, ValueError):
        continue
      if (str(pd.get("RFA_H")) != str(H) or str(pd.get("RFA_GROUP", "64")) != "64" or
          str(pd.get("RFA_PROXY", "1")) != "1" or str(pd.get("RFA_LIVE", "1")) != "1" or
          not _routed_smem_ok(S, H, bq, bk)):
        continue
      rank = (1 if rs == S else 0, 1 if rs <= S else 0, rs if rs <= S else -rs)
      cands.append((rank, cand))
    if cands:
      cands.sort(key=lambda x: x[0], reverse=True)
      return cands[0][1], "h3_routed_match"

  return None, "none"


def _resolve_h3_kernel(name, tune_kernel, problem_defines, operands, results,
                       defaults, env_map, env, db, tune_device, **kwargs):
  vals = {k: str(v) for k, v in defaults.items()}
  source = "default"
  entry, match_info = _lookup_h3_tuning(
      db, tune_kernel, tune_device, operands, results, problem_defines, **kwargs
  )
  if entry is not None:
    source = "tune_db"
    for k, v in (entry.get("defines") or {}).items():
      if k in defaults:
        vals[k] = str(v)
  env_overrides = []
  for param, env_key in env_map.items():
    ev = env.get(env_key)
    if ev not in (None, ""):
      vals[param] = str(ev)
      env_overrides.append(env_key)
  if env_overrides:
    source = "env" if entry is None else "tune_db+env"
  return {
      "name": name,
      "tune_kernel": tune_kernel,
      "source": source,
      "match": match_info,
      "defines": vals,
      "env_overrides": env_overrides,
      "db_ms": entry.get("ms") if entry is not None else None,
  }


def resolve_h3(env, db_path=None, tune_device=None):
  S = _int_env(env, "H3_S") or 4096
  C = _int_env(env, "H3_C") or 5376
  H = _int_env(env, "H3_H") or 56
  F = _int_env(env, "H3_F") or 14336
  TIME_DIM = _int_env(env, "H3_TIME_DIM") or 8
  MOD_ROWS = _int_env(env, "H3_MOD_ROWS") or 12
  ROT_DIM = int(env["H3_ROT_DIM"]) if env.get("H3_ROT_DIM") not in (None, "") else 96
  ROT = int(env["H3_ROT"]) if env.get("H3_ROT") not in (None, "") else 0
  SELF_ATTN = (env.get("H3_SELF_ATTN") or "varlen").strip().lower()
  if SELF_ATTN not in ("varlen", "dense", "routed"):
    raise ValueError(f"H3_SELF_ATTN must be varlen, dense, or routed, got {SELF_ATTN!r}")
  MAX_SEQS = _int_env(env, "H3_MAX_SEQS") or 64
  # Heads per routed attention call. 0 or unset: all of them.
  RH = _int_env(env, "H3_ROUTE_HEADS") or H
  if H % RH:
    raise ValueError(f"H3_ROUTE_HEADS={RH} must divide H3_H={H}")
  A = H * 128
  Q = 3 * A
  dev = _resolve_dev(env)
  tune_db = db_path if db_path is not None else env.get("TUDA_TUNE_DB", "")
  tune_dev = tune_device if tune_device is not None else env.get("TUDA_TUNE_DEVICE", "")
  if tune_db and not tune_dev:
    tune_dev = "TPU v6 lite" if dev == "v6e" else "TPU v5 lite"
  db = _load_db(tune_db) if tune_db else None

  bm_cands = (1024, 512, 384, 256, 128)
  bn_cands = (1024, 768, 640, 512, 384, 256, 128)
  kc_cands = (5376, 3584, 1792, 1536, 1024, 768, 512, 256)
  def _clamp_nbuf(nb, total_n, bn):
    if nb >= 2 and (total_n // bn) < (nb - 1):
      return 0
    return nb

  if dev == "v6e":
    gq_bm = _pick_divisor(S, 1024, bm_cands, align=128)
    gq_bn = _pick_divisor(Q, 768, bn_cands, align=128)
    go_bm = _pick_divisor(S, 1024, bm_cands, align=128)
    go_bn = _pick_divisor(C, 768, bn_cands, align=128)
    gf_bm = _pick_divisor(S, 1024, bm_cands, align=128)
    gf_bn = _pick_divisor(2 * F, 1024, (1024, 768, 512, 256), align=256)
    g2_bm = _pick_divisor(S, 512, bm_cands, align=128)
    g2_bn = _pick_divisor(C, 256, bn_cands, align=128)
    gq_def = {"GM_BM": gq_bm, "GM_BN": gq_bn, "GM_KC": _pick_divisor(C, C, kc_cands, align=256), "GM_NBUF": _clamp_nbuf(2, Q, gq_bn)}
    go_def = {"GM_BM": go_bm, "GM_BN": go_bn, "GM_KC": _pick_divisor(A, A, (7168, 3584, 1792, 1024, 512, 256), align=256), "GM_NBUF": _clamp_nbuf(2, C, go_bn)}
    gf_def = {"GM_BM": gf_bm, "GM_BN": gf_bn, "GM_KC": _pick_divisor(C, C, kc_cands, align=256), "GM_NBUF": _clamp_nbuf(2, 2 * F, gf_bn)}
    g2_def = {"GM_BM": g2_bm, "GM_BN": g2_bn, "GM_KC": _pick_divisor(F, F, (14336, 7168, 3584, 1792, 1024, 512, 256), align=256), "GM_NBUF": _clamp_nbuf(3, C, g2_bn)}
    if SELF_ATTN == "routed":
      fa_bq, fa_bk = _pick_routed_bq_bk(S, RH, 1024, 1024)
    else:
      fa_bq = _pick_divisor(S, 2048, (2048, 1024, 512, 256, 128))
      fa_bk = _pick_divisor(S, 2048, (2048, 1024, 512, 256, 128))
    fa_def = {
        "FA_BQ": fa_bq,
        "FA_BK": fa_bk,
        "FA_EXP2": 1, "FA_T": 0, "FA_ONES": 1, "FA_NKC": 1,
    }
  else:
    gq_bm = _pick_divisor(S, 1024, bm_cands, align=128)
    gq_bn = _pick_divisor(Q, 1024, bn_cands, align=128)
    go_bm = _pick_divisor(S, 1024, bm_cands, align=128)
    go_bn = _pick_divisor(C, 768, bn_cands, align=128)
    gf_bm = _pick_divisor(S, 1024, bm_cands, align=128)
    gf_bn = _pick_divisor(2 * F, 256, (256, 512, 768, 1024), align=256)
    g2_bm = _pick_divisor(S, 512, bm_cands, align=128)
    g2_bn = _pick_divisor(C, 384, bn_cands, align=128)
    gq_def = {"GM_BM": gq_bm, "GM_BN": gq_bn, "GM_KC": _pick_divisor(C, C, kc_cands, align=256), "GM_NBUF": 0}
    go_def = {"GM_BM": go_bm, "GM_BN": go_bn, "GM_KC": _pick_divisor(A, A, (7168, 3584, 1792, 1024, 512, 256), align=256), "GM_NBUF": _clamp_nbuf(3, C, go_bn)}
    gf_def = {"GM_BM": gf_bm, "GM_BN": gf_bn, "GM_KC": _pick_divisor(C, C, kc_cands, align=256), "GM_NBUF": _clamp_nbuf(4, 2 * F, gf_bn)}
    g2_def = {"GM_BM": g2_bm, "GM_BN": g2_bn, "GM_KC": _pick_divisor(F, F, (14336, 7168, 3584, 1792, 1024, 512, 256), align=256), "GM_NBUF": _clamp_nbuf(3, C, g2_bn)}
    fa_bq = _pick_divisor(S, 2048, (2048, 1536, 1024, 512, 256, 128))
    if SELF_ATTN == "varlen":
      fa_bk = _pick_divisor(S, 512, (2048, 1536, 1024, 512, 256, 128))
      fa_exp2 = 0
    elif SELF_ATTN == "routed":
      fa_bq, fa_bk = _pick_routed_bq_bk(S, RH, 2048, 512)
      fa_exp2 = 1
    else:
      fa_bk = _pick_divisor(S, 1024, (2048, 1536, 1024, 512, 256, 128))
      fa_exp2 = 0
    fa_def = {
        "FA_BQ": fa_bq,
        "FA_BK": fa_bk,
        "FA_EXP2": fa_exp2,
        "FA_T": 0,
        "FA_ONES": 0,
        "FA_NKC": 1,
    }

  ew_k = _resolve_h3_kernel(
      "h3_rms_mod", "h3_rms_mod",
      {"H3_S": S, "H3_C": C, "H3_H": H, "H3_MOD_ROWS": MOD_ROWS, "H3_DYN": 1},
      ["s32[]", f"bf16[{S},{C}]", f"s32[{S},128]", f"f32[1,{C}]",
       f"f32[{MOD_ROWS},1,{C}]", f"f32[{MOD_ROWS},1,{C}]"],
      [f"bf16[{S},{C}]"],
      {"H3_BS": _pick_divisor(S, 128 if (dev == "v6e" and C > 4096) else 256, (256, 128), align=16)}, {"H3_BS": "H3_BS"},
      env, db, tune_dev,
      S=S, C=C, H=H, mod_rows=MOD_ROWS,
  )
  BS = int(ew_k["defines"]["H3_BS"])
  NS = _div_check("H3_BS", S, BS)
  ew_k["defines"]["H3_NS"] = str(NS)

  if SELF_ATTN == "varlen":
    attn_ops = [f"s32[{MAX_SEQS + 1}]", "s32[1]", f"bf16[{S},{A}]", f"bf16[{S},{A}]", f"bf16[{S},{Q}]"]
    attn_res = [f"bf16[{S},{A}]"]
    attn_k = _resolve_h3_kernel(
        "attn_self", "varlen_flash_attention",
        {"VFA_CAP": S, "VFA_H": H, "VFA_MAX_SEQS": MAX_SEQS, "VFA_CAUSAL": 0, "VFA_DYN": 0},
        attn_ops, attn_res,
        {"VFA_BQ": fa_def["FA_BQ"], "VFA_BK": fa_def["FA_BK"], "VFA_EXP2": fa_def["FA_EXP2"], "VFA_ONES": fa_def["FA_ONES"]},
        {"VFA_BQ": "FA_BQ", "VFA_BK": "FA_BK", "VFA_EXP2": "FA_EXP2", "VFA_ONES": "FA_ONES"},
        env, db, tune_dev,
        S=S, H=H, max_seqs=MAX_SEQS,
    )
    FA_BQ = int(attn_k["defines"]["VFA_BQ"])
    FA_BK = int(attn_k["defines"]["VFA_BK"])
    FA_EXP2 = int(attn_k["defines"]["VFA_EXP2"])
    FA_ONES = int(attn_k["defines"]["VFA_ONES"])
    FA_T, FA_NKC = 0, 1
  elif SELF_ATTN == "routed":
    nq_def = _div_check("FA_BQ", S, fa_def["FA_BQ"])
    nk_def = _div_check("FA_BK", S, fa_def["FA_BK"])
    sub = ((S // 64) + 127) // 128 * 128
    attn_ops = [
        f"s32[{RH},{nq_def}]", "s32[1]", f"s32[{RH},{nq_def},{nk_def}]",
        f"bf16[{RH},{nq_def},{fa_def['FA_BQ']},128]",
        f"bf16[{RH},{nk_def},{fa_def['FA_BK']},128]",
        f"bf16[{RH},{nk_def},{fa_def['FA_BK']},128]",
        f"bf16[{RH},{sub},128]", f"bf16[{RH},{sub},128]",
        f"f32[{RH},{nq_def},1,{sub}]",
    ]
    attn_res = [f"bf16[{RH},{nq_def},{fa_def['FA_BQ']},128]"]
    attn_k = _resolve_h3_kernel(
        "attn_self", "routed_flash_attention",
        {"RFA_H": RH, "RFA_S": S, "RFA_GROUP": 64, "RFA_PROXY": 1, "RFA_LIVE": 1},
        attn_ops, attn_res,
        {"RFA_BQ": fa_def["FA_BQ"], "RFA_BK": fa_def["FA_BK"], "RFA_EXP2": fa_def["FA_EXP2"], "RFA_ONES": fa_def["FA_ONES"]},
        {"RFA_BQ": "FA_BQ", "RFA_BK": "FA_BK", "RFA_EXP2": "FA_EXP2", "RFA_ONES": "FA_ONES"},
        env, db, tune_dev,
        S=S, H=RH,
    )
    FA_BQ = int(attn_k["defines"]["RFA_BQ"])
    FA_BK = int(attn_k["defines"]["RFA_BK"])
    attn_k["defines"]["RFA_NQ"] = str(_div_check("RFA_BQ", S, FA_BQ))
    attn_k["defines"]["RFA_NK"] = str(_div_check("RFA_BK", S, FA_BK))
    FA_EXP2 = int(attn_k["defines"]["RFA_EXP2"])
    FA_ONES = int(attn_k["defines"]["RFA_ONES"])
    FA_T, FA_NKC = 0, 1
  else:
    attn_k = _resolve_kernel(
        "attn_self", "attn_self",
        {"DB_S": S, "DB_H": H, "DB_DYN": 1, "FA_KV_DYN": 1,
         "FA_NAME": "attn_self", "FA_VOFF": 2 * H, "FA_SKV": S},
        ["s32[]", "s32[]", "s32[1]", f"bf16[{S},{A}]", f"bf16[{S},{A}]", f"bf16[{S},{Q}]"],
        [f"bf16[{S},{A}]"],
        fa_def,
        {"FA_BQ": "FA_BQ", "FA_BK": "FA_BK", "FA_EXP2": "FA_EXP2",
         "FA_T": "FA_T", "FA_ONES": "FA_ONES", "FA_NKC": "FA_NKC"},
        env, db, tune_dev, fa_fallback={"S": S, "H": H},
    )
    FA_BQ = int(attn_k["defines"]["FA_BQ"])
    FA_BK = int(attn_k["defines"]["FA_BK"])
    attn_k["defines"]["FA_NQ"] = str(_div_check("FA_BQ", S, FA_BQ))
    attn_k["defines"]["FA_NK"] = str(_div_check("FA_BK", S, FA_BK))
    FA_EXP2 = int(attn_k["defines"]["FA_EXP2"])
    FA_T = int(attn_k["defines"]["FA_T"])
    FA_ONES = int(attn_k["defines"]["FA_ONES"])
    FA_NKC = int(attn_k["defines"]["FA_NKC"])

  def gemm_k(name, K, N, epi, defs, prefix):
    NO = N // 2 if epi == 3 else N
    ops = ["s32[]", f"bf16[{S},{K}]", f"s8[{N},{K}]", f"f32[1,{N}]", "bf16[256,256]"]
    rk = _resolve_h3_kernel(
        name, "w8a8_convrot_gemm",
        {"TUDA_MAX_BLOCK_BYTES": 104857600, "GM_DYN": 1,
         "GM_M": S, "GM_K": K, "GM_N": N, "GM_BIAS": 0, "GM_EPI": epi, "GM_ROT": ROT},
        ops, [f"bf16[{S},{NO}]"],
        defs,
        {"GM_BM": f"{prefix}_BM", "GM_BN": f"{prefix}_BN",
         "GM_KC": f"{prefix}_KC", "GM_NBUF": f"{prefix}_NBUF"},
        env, db, tune_dev,
        S=S, K=K, N=N, epi=epi, bias=0, rot=ROT,
    )
    bm = int(rk["defines"]["GM_BM"])
    bn = int(rk["defines"]["GM_BN"])
    rk["defines"]["GM_NM"] = str(_div_check(f"{name}.GM_BM", S, bm))
    rk["defines"]["GM_NN"] = str(_div_check(f"{name}.GM_BN", N, bn))
    return rk

  gq_k = gemm_k("gemm_qkv", C, Q, 0, gq_def, "GQ")
  go_k = gemm_k("gemm_o", A, C, 0, go_def, "GO")
  gf_k = gemm_k("gemm_ff13", C, 2 * F, 3, gf_def, "GF")
  g2_k = gemm_k("gemm_ff2", F, C, 0, g2_def, "G2")

  kernels = {k["name"]: k for k in (ew_k, attn_k, gq_k, go_k, gf_k, g2_k)}
  for alias_name in ("h3_gated_res_mod", "h3_gated_res", "h3_qk_norm_rope"):
    kernels[alias_name] = dict(ew_k, name=alias_name)

  rows = {
      "ew": BS,
      "fa_q": FA_BQ,
      "fa_kv": FA_BK,
      "qkv": int(gq_k["defines"]["GM_BM"]),
      "o": int(go_k["defines"]["GM_BM"]),
      "ff13": int(gf_k["defines"]["GM_BM"]),
      "ff2": int(g2_k["defines"]["GM_BM"]),
  }
  ff13_block = int(gf_k["defines"]["GM_BN"])
  sh_vars = {
      "DEV": dev,
      "S": S, "C": C, "H": H, "A": A, "Q": Q, "F": F, "RH": RH,
      "TIME_DIM": TIME_DIM, "MOD_ROWS": MOD_ROWS, "ROT_DIM": ROT_DIM,
      "ROT": ROT, "SELF_ATTN": SELF_ATTN, "MAX_SEQS": MAX_SEQS,
      "BS": BS,
      "FA_BQ": FA_BQ, "FA_BK": FA_BK,
      "FA_EXP2": FA_EXP2, "FA_T": FA_T, "FA_ONES": FA_ONES, "FA_NKC": FA_NKC,
      "GQ_BM": rows["qkv"], "GQ_BN": int(gq_k["defines"]["GM_BN"]), "GQ_KC": int(gq_k["defines"]["GM_KC"]), "GQ_NBUF": int(gq_k["defines"]["GM_NBUF"]),
      "GO_BM": rows["o"], "GO_BN": int(go_k["defines"]["GM_BN"]), "GO_KC": int(go_k["defines"]["GM_KC"]), "GO_NBUF": int(go_k["defines"]["GM_NBUF"]),
      "GF_BM": rows["ff13"], "GF_BN": ff13_block, "GF_KC": int(gf_k["defines"]["GM_KC"]), "GF_NBUF": int(gf_k["defines"]["GM_NBUF"]),
      "G2_BM": rows["ff2"], "G2_BN": int(g2_k["defines"]["GM_BN"]), "G2_KC": int(g2_k["defines"]["GM_KC"]), "G2_NBUF": int(g2_k["defines"]["GM_NBUF"]),
      "RESOLVED_TUNE_DB": tune_db,
      "RESOLVED_TUNE_DEVICE": tune_dev,
  }
  build_meta = {
      "bucket": S, "hidden": C, "heads": H, "ffn": F, "ff13_block": ff13_block,
      "time_dim": TIME_DIM, "mod_rows": MOD_ROWS, "rot_dim": ROT_DIM,
      "rot": ROT, "max_seqs": MAX_SEQS, "self_attn": SELF_ATTN, "route_heads": RH,
      "fa_exp2": FA_EXP2, "fa_t": FA_T, "fa_ones": FA_ONES, "fa_nkc": FA_NKC,
      "device": dev, "tune_db": tune_db, "tune_device": tune_dev,
      "rows": rows,
      "kernel_sources": {n: k["source"] for n, k in kernels.items()},
  }
  rows_h = "\n".join([
      f"#define H3_BUCKET {S}",
      f"#define H3_HIDDEN {C}",
      f"#define H3_HEADS {H}",
      f"#define H3_FFN {F}",
      f"#define H3_MOD_ROWS_BUILD {MOD_ROWS}",
      f"#define H3_ROT_DIM_BUILD {ROT_DIM}",
      f"#define ROWS_EW {rows['ew']}",
      f"#define ROWS_FA_Q {rows['fa_q']}",
      f"#define ROWS_FA_KV {rows['fa_kv']}",
      f"#define ROWS_GQ {rows['qkv']}",
      f"#define ROWS_GO {rows['o']}",
      f"#define ROWS_GF {rows['ff13']}",
      f"#define ROWS_GF_BN {ff13_block}",
      f"#define ROWS_G2 {rows['ff2']}",
  ]) + "\n"
  return {
      "target": "h3",
      "device": dev,
      "tune_db": tune_db,
      "tune_device": tune_dev,
      "sh_vars": sh_vars,
      "rows": rows,
      "ff13_block": ff13_block,
      "kernels": kernels,
      "build_meta": build_meta,
      "rows_h": rows_h,
      "rows_h_name": "h3_rows.h",
      "build_json_name": "h3_build.json",
  }


def write_outputs(res, out_dir):
  os.makedirs(out_dir, exist_ok=True)
  cfg_path = os.path.join(out_dir, "resolved_config.json")
  with open(cfg_path, "w") as f:
    json.dump({
        "target": res["target"],
        "device": res["device"],
        "tune_db": res["tune_db"],
        "tune_device": res["tune_device"],
        "rows": res["rows"],
        **({"ff13_block": res["ff13_block"]} if "ff13_block" in res else {}),
        "kernels": res["kernels"],
    }, f, indent=2)
    f.write("\n")
  sh_path = os.path.join(out_dir, "resolved.sh")
  with open(sh_path, "w") as f:
    for k, v in res["sh_vars"].items():
      f.write(f"{k}={shlex.quote(str(v))}\n")
  with open(os.path.join(out_dir, res["rows_h_name"]), "w") as f:
    f.write(res["rows_h"])
  with open(os.path.join(out_dir, res["build_json_name"]), "w") as f:
    json.dump(res["build_meta"], f, indent=2)
    f.write("\n")
  return cfg_path


def _parse_defines_h(path):
  out = {}
  with open(path) as f:
    for line in f:
      m = re.match(r"\s*#define\s+(\w+)\s+(\S+)", line)
      if m:
        out[m.group(1)] = m.group(2)
  return out


def verify_built(out_dir):
  cfg_path = os.path.join(out_dir, "resolved_config.json")
  with open(cfg_path) as f:
    resolved = json.load(f)
  target = resolved["target"]
  for kname, kmeta in resolved["kernels"].items():
    kcfg_path = os.path.join(out_dir, f"{kname}.cfg.json")
    if not os.path.exists(kcfg_path):
      raise ValueError(f"missing compiler config dump: {kcfg_path}")
    with open(kcfg_path) as f:
      kcfg = json.load(f)
    actual = kcfg.get("defines") or {}
    for dk, dv in (kmeta.get("defines") or {}).items():
      if str(actual.get(dk)) != str(dv):
        raise ValueError(
            f"kernel {kname}: compiled define {dk}={actual.get(dk)!r} != resolved {dv!r}"
        )
  if target == "zimage":
    rh = _parse_defines_h(os.path.join(out_dir, "zimage_rows.h"))
    with open(os.path.join(out_dir, "zimage_build.json")) as f:
      bm = json.load(f)
    rows = resolved["rows"]
    checks = {
        "ROWS_EW": rows["ew"], "ROWS_FA_Q": rows["fa_q"], "ROWS_FA_KV": rows["fa_kv"],
        "ROWS_GE": rows["embed"], "ROWS_GQ": rows["qkv"], "ROWS_GO": rows["o"],
        "ROWS_GF": rows["ff13"], "ROWS_GF_BN": resolved["ff13_block"],
        "ROWS_G2": rows["ff2"], "ROWS_GH": rows["head"],
    }
    for macro, exp in checks.items():
      if str(rh.get(macro)) != str(exp):
        raise ValueError(f"zimage_rows.h {macro}={rh.get(macro)!r} != resolved {exp!r}")
    if int(bm.get("ff13_block", -1)) != int(resolved["ff13_block"]):
      raise ValueError(f"zimage_build.json ff13_block={bm.get('ff13_block')} != {resolved['ff13_block']}")
    if bm.get("rows") != rows:
      raise ValueError(f"zimage_build.json rows={bm.get('rows')} != {rows}")
  elif target == "dit_block":
    rh = _parse_defines_h(os.path.join(out_dir, "block_rows.h"))
    with open(os.path.join(out_dir, "block_build.json")) as f:
      bm = json.load(f)
    rows = resolved["rows"]
    checks = {
        "ROWS_LN": rows["ln"], "ROWS_FA_Q": rows["fa_q"], "ROWS_FA_KV": rows["fa_kv"],
        "ROWS_FA2_Q": rows["fa2_q"], "ROWS_GQKV": rows["gqkv"],
        "ROWS_GQ2": rows["gq2"], "ROWS_GO": rows["go"], "ROWS_GFF1": rows["gff1"], "ROWS_GFF2": rows["gff2"],
    }
    for macro, exp in checks.items():
      if str(rh.get(macro)) != str(exp):
        raise ValueError(f"block_rows.h {macro}={rh.get(macro)!r} != resolved {exp!r}")
    if bm.get("rows") != rows:
      raise ValueError(f"block_build.json rows={bm.get('rows')} != {rows}")
  elif target == "h3":
    rh = _parse_defines_h(os.path.join(out_dir, "h3_rows.h"))
    with open(os.path.join(out_dir, "h3_build.json")) as f:
      bm = json.load(f)
    rows = resolved["rows"]
    checks = {
        "ROWS_EW": rows["ew"], "ROWS_FA_Q": rows["fa_q"], "ROWS_FA_KV": rows["fa_kv"],
        "ROWS_GQ": rows["qkv"], "ROWS_GO": rows["o"],
        "ROWS_GF": rows["ff13"], "ROWS_GF_BN": resolved["ff13_block"],
        "ROWS_G2": rows["ff2"],
    }
    for macro, exp in checks.items():
      if str(rh.get(macro)) != str(exp):
        raise ValueError(f"h3_rows.h {macro}={rh.get(macro)!r} != resolved {exp!r}")
    if int(bm.get("ff13_block", -1)) != int(resolved["ff13_block"]):
      raise ValueError(f"h3_build.json ff13_block={bm.get('ff13_block')} != {resolved['ff13_block']}")
    if bm.get("rows") != rows:
      raise ValueError(f"h3_build.json rows={bm.get('rows')} != {rows}")
  return resolved


def main(argv=None):
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("--target", choices=["zimage", "dit_block", "h3"])
  p.add_argument("--out")
  p.add_argument("--verify-built")
  p.add_argument("--tune-db")
  p.add_argument("--tune-device")
  a = p.parse_args(argv)
  if a.verify_built:
    verify_built(a.verify_built)
    print(f"verified built config: {a.verify_built}")
    return 0
  if not a.target or not a.out:
    p.error("--target and --out are required (or use --verify-built DIR)")
  resolver = {"zimage": resolve_zimage, "dit_block": resolve_dit_block, "h3": resolve_h3}[a.target]
  res = resolver(os.environ, db_path=a.tune_db, tune_device=a.tune_device)
  write_outputs(res, a.out)
  return 0


if __name__ == "__main__":
  sys.exit(main())
