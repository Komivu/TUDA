#!/usr/bin/env python3
"""Head-to-head TPU benchmark: TUDA vs sglang-jax attention kernels.

Compares TUDA's dense, INT8 (QPV=0/1), Varlen (packed), and Routed Sparse
FlashAttention kernels against sglang-jax. Upstream sglang-jax provides a
baseline for the varlen suite only (bench_fa.py times its dense kernel). The INT8, routed, NABLA and auxiliary baselines come from an
unpublished branch; without it those suites time TUDA alone and say so. The
dense suite compares with jax.nn.dot_product_attention.

Example:
  python3 engine/bench/compare_sglang_jax.py \\
    --suite dense,int8,varlen,routed --seq-lens 4096,8192 --heads 24 \\
    --sglang-jax-dir /path/to/sglang-jax --json results.json
"""
import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_DIR = os.path.dirname(HERE)
ROOT = os.path.dirname(ENGINE_DIR)
D = 128


def _setup_jax():
  import jax
  import jaxlib
  from jax._src import tpu_custom_call
  if jaxlib.__version__ == "0.12.1":
    tpu_custom_call.ir_version_override = lambda: 20
  return jax


def _bench(jax, fn, warmup, iters, reps=3):
  r = fn()
  jax.block_until_ready(r)
  for _ in range(max(0, warmup - 1)):
    r = fn()
  jax.block_until_ready(r)
  best = 1e9
  for _ in range(reps):
    t0 = time.perf_counter()
    for _ in range(iters):
      r = fn()
    jax.block_until_ready(r)
    best = min(best, (time.perf_counter() - t0) / iters)
  return best * 1e3, r


def _compile_tuda(tuda_cc, src, kernel, defs, operands, results, out_mlir,
                  vmem_limit=104857600, extra_args=()):
  cmd = [tuda_cc, src, "-I", os.path.join(ROOT, "include")] + defs + ["-k", kernel]
  for op in operands:
    cmd += ["--operand", op]
  for res in results:
    cmd += ["--result", res]
  cmd += ["-Xpack", "--vmem-limit-bytes", "-Xpack", str(vmem_limit)]
  cmd += list(extra_args) + ["-o", out_mlir]
  subprocess.run(cmd, check=True, cwd=ROOT)
  return out_mlir


def _load_tuda_exe(jax, mlir_path):
  from jax._src import compiler, xla_bridge
  from jax._src.interpreters import mlir as jmlir
  from jax._src.lib import _jax as xc
  from jax._src.lib.mlir import ir
  dev = jax.devices()[0]
  backend = xla_bridge.get_backend()
  with jmlir.make_ir_context():
    module = ir.Module.parse(open(mlir_path).read())
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    return compiler.backend_compile_and_load(
        backend, module, xc.DeviceList((dev,)), opts, []
    )


def _tuda_run(exe, *xs):
  res = exe.execute_sharded(list(xs))
  return res.disassemble_into_single_device_arrays()[0][0]


def _maybe_import_sglang_module(sglang_dir, rel_path, mod_name):
  def skip(why):
    print(f"no sglang-jax baseline for {os.path.basename(rel_path)}: {why}", file=sys.stderr, flush=True)

  if not sglang_dir:
    return skip("--sglang-jax-dir not given")
  full = os.path.join(os.path.expanduser(sglang_dir), rel_path)
  if not os.path.isfile(full):
    return skip(f"{full} does not exist")
  py_root = os.path.join(os.path.expanduser(sglang_dir), "python")
  if py_root not in sys.path:
    sys.path.insert(0, py_root)
  try:
    spec = importlib.util.spec_from_file_location(mod_name, full)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod
  except Exception as e:
    return skip(repr(e))


def _quantize_np(x, axis):
  peak = np.max(np.abs(x), axis=axis, keepdims=True)
  step = np.where(peak > 0.0, peak / 127.0, 1.0).astype(np.float32)
  q = np.clip(np.rint(x / step), -127, 127).astype(np.int8)
  return q, step


def _ref_attention_hsd(jax, q, k, v, causal=False):
  import jax.numpy as jnp
  s = jnp.einsum("hqd,hkd->hqk", q.astype(jnp.float32), k.astype(jnp.float32))
  s = s / math.sqrt(D)
  if causal:
    n = q.shape[1]
    mask = jnp.arange(n)[:, None] >= jnp.arange(n)[None, :]
    s = jnp.where(mask[None], s, -jnp.inf)
  p = jax.nn.softmax(s, axis=-1)
  return jnp.einsum("hqk,hkd->hqd", p, v.astype(jnp.float32))


def run_dense(jax, args, work, records):
  import jax.numpy as jnp
  h = args.heads
  for s in args.seq_lens:
    bq = min(2048 if s % 2048 == 0 else 1536 if s % 1536 == 0 else 1024, s)
    bk = min(2048 if s % 2048 == 0 else 1536 if s % 1536 == 0 else 1024, s)
    rng = np.random.default_rng(0)
    q = jnp.asarray(rng.standard_normal((1, h, s, D)).astype(np.float32), dtype=jnp.bfloat16)
    k = jnp.asarray(rng.standard_normal((1, h, s, D)).astype(np.float32), dtype=jnp.bfloat16)
    v = jnp.asarray(rng.standard_normal((1, h, s, D)).astype(np.float32), dtype=jnp.bfloat16)
    want = jax.jit(lambda a, b, c: _ref_attention_hsd(jax, a[0], b[0], c[0]))(q, k, v)
    flops = 4 * h * s * s * D

    mlir = _compile_tuda(
        args.tuda_cc, os.path.join(ENGINE_DIR, "flash_attention_dit_kernel.cpp"),
        "flash_attention_dit",
        [f"-DFA_B=1", f"-DFA_H={h}", f"-DFA_S={s}", f"-DFA_BQ={bq}", f"-DFA_BK={bk}",
         f"-DFA_NQ={s // bq}", f"-DFA_NK={s // bk}",
         "-DFA_EXP2=1", "-DFA_T=0", "-DFA_ONES=1", "-DFA_NKC=1"],
        [f"bf16[1,{h},{s},{D}]"] * 3, [f"bf16[1,{h},{s},{D}]"],
        os.path.join(work, f"dense_{s}.mlir"),
    )
    exe = _load_tuda_exe(jax, mlir)
    ms, out = _bench(jax, lambda: _tuda_run(exe, q, k, v), args.warmup, args.iters)
    err = float(jnp.max(jnp.abs(out[0].astype(jnp.float32) - want)))
    rec = dict(suite="dense", impl="tuda", s=s, h=h, ms=ms,
               tflops=flops / (ms * 1e-3) / 1e12, max_abs_err=err)
    print(json.dumps(rec), flush=True)
    records.append(rec)

    # Fallback baseline: JAX XLA dot_product_attention.
    xla_fn = jax.jit(lambda a, b, c: jax.nn.dot_product_attention(
        jnp.transpose(a, (0, 2, 1, 3)), jnp.transpose(b, (0, 2, 1, 3)),
        jnp.transpose(c, (0, 2, 1, 3))
    ))
    ms_x, out_x = _bench(jax, lambda: xla_fn(q, k, v), args.warmup, args.iters)
    err_x = float(jnp.max(jnp.abs(jnp.transpose(out_x[0], (1, 0, 2)).astype(jnp.float32) - want)))
    rec_x = dict(suite="dense", impl="jax_xla", s=s, h=h, ms=ms_x,
                 tflops=flops / (ms_x * 1e-3) / 1e12, max_abs_err=err_x)
    print(json.dumps(rec_x), flush=True)
    records.append(rec_x)


def run_int8(jax, args, work, records):
  import jax.numpy as jnp
  h = args.heads
  sgl_mod = _maybe_import_sglang_module(
      args.sglang_jax_dir,
      "python/sgl_jax/srt/multimodal/kernels/h3_int8_attention.py",
      "sgl_h3_int8_attention",
  )
  for s in args.seq_lens:
    bq = min(1024, s)
    bk = min(1024, s)
    nk = s // bk
    rng = np.random.default_rng(1)
    q_np = (rng.standard_normal((h, s, D)) * 0.5).astype(np.float32)
    k_np = (rng.standard_normal((h, s, D)) * 0.5).astype(np.float32)
    v_np = (rng.standard_normal((h, s, D)) * 0.5).astype(np.float32)
    qi_np, qs_np = _quantize_np(q_np, axis=2)
    kc_np = k_np - np.mean(k_np, axis=1, keepdims=True)
    ki_np, ks_np = _quantize_np(kc_np, axis=2)
    vt_np = v_np.reshape(h, nk, bk, D)
    vi_t, vs_np = _quantize_np(vt_np, axis=2)
    vsum_np = np.sum(vi_t.astype(np.int32), axis=2, keepdims=True)

    q_bf = jnp.asarray(q_np, jnp.bfloat16)
    k_bf = jnp.asarray(k_np, jnp.bfloat16)
    v_bf = jnp.asarray(v_np, jnp.bfloat16)
    qi = jnp.asarray(qi_np)
    ki = jnp.asarray(ki_np)
    vi = jnp.asarray(vi_t.reshape(h, s, D))
    qs = jnp.asarray(np.transpose(qs_np, (0, 2, 1)))
    ks = jnp.asarray(np.transpose(ks_np, (0, 2, 1)))
    vs = jnp.asarray(vs_np)
    vsum = jnp.asarray(vsum_np)
    want = jax.jit(lambda a, b, c: _ref_attention_hsd(jax, a, b, c))(q_bf, k_bf, v_bf)
    flops = 4 * h * s * s * D

    for qpv in (0, 1):
      ops = [f"s8[{h},{s},{D}]", f"s8[{h},{s},{D}]",
             f"s8[{h},{s},{D}]" if qpv else f"bf16[{h},{s},{D}]",
             f"f32[{h},1,{s}]", f"f32[{h},1,{s}]"]
      if qpv:
        ops += [f"f32[{h},{nk},1,{D}]", f"s32[{h},{nk},1,{D}]"]
      mlir = _compile_tuda(
          args.tuda_cc, os.path.join(ENGINE_DIR, "int8_flash_attention_kernel.cpp"),
          "int8_flash_attention",
          [f"-DIFA_H={h}", f"-DIFA_S={s}", f"-DIFA_BQ={bq}", f"-DIFA_BK={bk}",
           f"-DIFA_NQ={s // bq}", f"-DIFA_NK={nk}", f"-DIFA_NQROWS={s // 128}",
           f"-DIFA_QPV={qpv}", "-DIFA_LIVE=0", "-DIFA_DYN=0", "-DIFA_EXP2=1", "-DIFA_ONES=1"],
          ops, [f"bf16[{h},{s},{D}]"],
          os.path.join(work, f"int8_qpv{qpv}_{s}.mlir"),
      )
      exe = _load_tuda_exe(jax, mlir)
      call_args = (qi, ki, vi, qs, ks, vs, vsum) if qpv else (qi, ki, v_bf, qs, ks)
      ms, out = _bench(jax, lambda: _tuda_run(exe, *call_args), args.warmup, args.iters)
      err = float(jnp.max(jnp.abs(out.astype(jnp.float32) - want)))
      rec = dict(suite="int8", impl=f"tuda_qpv{qpv}", s=s, h=h, ms=ms,
                 tops=flops / (ms * 1e-3) / 1e12, max_abs_err=err)
      print(json.dumps(rec), flush=True)
      records.append(rec)

    if sgl_mod is not None:
      q_shd = jnp.transpose(q_bf, (1, 0, 2))
      k_shd = jnp.transpose(k_bf, (1, 0, 2))
      v_shd = jnp.transpose(v_bf, (1, 0, 2))
      live = jnp.array([s], jnp.int32)
      scale = 1.0 / math.sqrt(D)
      for qpv in (False, True):
        try:
          fn = jax.jit(lambda a, b, c, lv: sgl_mod.int8_attention(
              a, b, c, lv, scale=scale, quantize_pv=qpv
          ))
          ms_s, out_s = _bench(jax, lambda: fn(q_shd, k_shd, v_shd, live),
                               args.warmup, args.iters)
          err_s = float(jnp.max(jnp.abs(jnp.transpose(out_s, (1, 0, 2)).astype(jnp.float32) - want)))
          rec_s = dict(suite="int8", impl=f"sglang_qpv{int(qpv)}", s=s, h=h, ms=ms_s,
                       tops=flops / (ms_s * 1e-3) / 1e12, max_abs_err=err_s)
        except Exception as e:
          rec_s = dict(suite="int8", impl=f"sglang_qpv{int(qpv)}", s=s, h=h,
                       error=str(e)[:300])
        print(json.dumps(rec_s), flush=True)
        records.append(rec_s)


def run_varlen(jax, args, work, records):
  import jax.numpy as jnp
  h = args.heads
  max_seqs = 64
  sgl_mod = _maybe_import_sglang_module(
      args.sglang_jax_dir,
      "python/sgl_jax/srt/multimodal/kernels/varlen_attention.py",
      "sgl_varlen_attention",
  )
  for cap in args.seq_lens:
    bq = min(256, cap)
    bk = min(256, cap)
    rng = np.random.default_rng(2)
    q_np = (rng.standard_normal((cap, h * D)) * 0.5).astype(np.float32)
    k_np = (rng.standard_normal((cap, h * D)) * 0.5).astype(np.float32)
    v_np = (rng.standard_normal((cap, h * D)) * 0.5).astype(np.float32)
    cuts = [0, cap // 4, (cap * 5) // 8, cap]
    cu = np.zeros(max_seqs + 1, dtype=np.int32)
    cu[:len(cuts)] = cuts
    nseqs = jnp.array([len(cuts) - 1], jnp.int32)
    q_bf = jnp.asarray(q_np, jnp.bfloat16)
    k_bf = jnp.asarray(k_np, jnp.bfloat16)
    v_bf = jnp.asarray(v_np, jnp.bfloat16)
    cu_j = jnp.asarray(cu)

    mlir = _compile_tuda(
        args.tuda_cc, os.path.join(ENGINE_DIR, "varlen_flash_attention_kernel.cpp"),
        "varlen_flash_attention",
        [f"-DVFA_CAP={cap}", f"-DVFA_H={h}", f"-DVFA_BQ={bq}", f"-DVFA_BK={bk}",
         f"-DVFA_MAX_SEQS={max_seqs}", "-DVFA_CAUSAL=0",
         "-DVFA_EXP2=1", "-DVFA_ONES=1"],
        [f"s32[{max_seqs + 1}]", "s32[1]", f"bf16[{cap},{h * D}]",
         f"bf16[{cap},{h * D}]", f"bf16[{cap},{h * D}]"],
        [f"bf16[{cap},{h * D}]"],
        os.path.join(work, f"varlen_{cap}.mlir"),
    )
    exe = _load_tuda_exe(jax, mlir)
    ms, out = _bench(jax, lambda: _tuda_run(exe, cu_j, nseqs, q_bf, k_bf, v_bf),
                     args.warmup, args.iters)
    rec = dict(suite="varlen", impl="tuda", s=cap, h=h, ms=ms, segs=cuts)
    print(json.dumps(rec), flush=True)
    records.append(rec)

    if sgl_mod is not None:
      try:
        q3 = q_bf.reshape(cap, h, D)
        k3 = k_bf.reshape(cap, h, D)
        v3 = v_bf.reshape(cap, h, D)
        fn = jax.jit(lambda a, b, c, cu_, ns_: sgl_mod.varlen_attention(
            a, b, c, cu_, ns_, sm_scale=1.0 / math.sqrt(D)
        ))
        ms_s, _ = _bench(jax, lambda: fn(q3, k3, v3, cu_j, nseqs),
                         args.warmup, args.iters)
        rec_s = dict(suite="varlen", impl="sglang", s=cap, h=h, ms=ms_s, segs=cuts)
      except Exception as e:
        rec_s = dict(suite="varlen", impl="sglang", s=cap, h=h, error=str(e)[:300])
      print(json.dumps(rec_s), flush=True)
      records.append(rec_s)


def run_routed(jax, args, work, records):
  import jax.numpy as jnp
  h = args.heads
  group = 64
  sgl_mod = _maybe_import_sglang_module(
      args.sglang_jax_dir,
      "python/sgl_jax/srt/multimodal/kernels/h3_routed_attention.py",
      "sgl_h3_routed_attention",
  )
  for s in args.seq_lens:
    bq = min(1024, s)
    bk = min(1024, s)
    nq = s // bq
    nk = s // bk
    sub = ((s // group + 127) // 128) * 128
    rng = np.random.default_rng(3)
    q_np = (rng.standard_normal((h, nq, bq, D)) * 0.5).astype(np.float32)
    k_np = (rng.standard_normal((h, nk, bk, D)) * 0.5).astype(np.float32)
    v_np = (rng.standard_normal((h, nk, bk, D)) * 0.5).astype(np.float32)
    sel_k = max(1, nk // 2)
    counts = np.full((h, nq), sel_k, dtype=np.int32)
    route = np.zeros((h, nq, nk), dtype=np.int32)
    for hi in range(h):
      for qi in range(nq):
        ids = sorted({qi % nk, *((qi + t) % nk for t in range(sel_k))})[:sel_k]
        route[hi, qi, :len(ids)] = ids
        route[hi, qi, len(ids):] = ids[-1]
        counts[hi, qi] = len(ids)

    kp = jnp.asarray(rng.standard_normal((h, sub, D)) * 0.1, jnp.bfloat16)
    vp = jnp.asarray(rng.standard_normal((h, sub, D)) * 0.1, jnp.bfloat16)
    bias = jnp.full((h, nq, 1, sub), -1.0, jnp.float32)
    live = jnp.array([s], jnp.int32)
    q4 = jnp.asarray(q_np, jnp.bfloat16)
    k4 = jnp.asarray(k_np, jnp.bfloat16)
    v4 = jnp.asarray(v_np, jnp.bfloat16)
    counts_j = jnp.asarray(counts)
    route_j = jnp.asarray(route)

    mlir = _compile_tuda(
        args.tuda_cc, os.path.join(ENGINE_DIR, "routed_flash_attention_kernel.cpp"),
        "routed_flash_attention",
        [f"-DRFA_H={h}", f"-DRFA_S={s}", f"-DRFA_BQ={bq}", f"-DRFA_BK={bk}",
         f"-DRFA_NQ={nq}", f"-DRFA_NK={nk}",
         f"-DRFA_GROUP={group}", "-DRFA_PROXY=1", "-DRFA_LIVE=1",
         "-DRFA_EXP2=1", "-DRFA_ONES=1"],
        [f"s32[{h},{nq}]", "s32[1]", f"s32[{h},{nq},{nk}]",
         f"bf16[{h},{nq},{bq},{D}]", f"bf16[{h},{nk},{bk},{D}]",
         f"bf16[{h},{nk},{bk},{D}]", f"bf16[{h},{sub},{D}]",
         f"bf16[{h},{sub},{D}]", f"f32[{h},{nq},1,{sub}]"],
        [f"bf16[{h},{nq},{bq},{D}]"],
        os.path.join(work, f"routed_{s}.mlir"),
    )
    exe = _load_tuda_exe(jax, mlir)
    ms, _ = _bench(
        jax,
        lambda: _tuda_run(exe, counts_j, live, route_j, q4, k4, v4, kp, vp, bias),
        args.warmup, args.iters,
    )
    rec = dict(suite="routed", impl="tuda", s=s, h=h, ms=ms, route_k=sel_k, nk=nk)
    print(json.dumps(rec), flush=True)
    records.append(rec)

    if sgl_mod is not None:
      try:
        q_shd = jnp.transpose(q4.reshape(h, s, D), (1, 0, 2))
        k_shd = jnp.transpose(k4.reshape(h, s, D), (1, 0, 2))
        v_shd = jnp.transpose(v4.reshape(h, s, D), (1, 0, 2))
        prot = jnp.zeros((nq,), dtype=jnp.bool_)
        fn = jax.jit(lambda a, b, c, lv, pr: sgl_mod.routed_attention(
            a, b, c, lv, pr, ratio=0.5, scale=1.0 / math.sqrt(D),
            block=bk, group=group, live_routing=True,
        ))
        ms_s, _ = _bench(jax, lambda: fn(q_shd, k_shd, v_shd, live, prot),
                         args.warmup, args.iters)
        rec_s = dict(suite="routed", impl="sglang", s=s, h=h, ms=ms_s,
                     route_k=sel_k, nk=nk)
      except Exception as e:
        rec_s = dict(suite="routed", impl="sglang", s=s, h=h, error=str(e)[:300])
      print(json.dumps(rec_s), flush=True)
      records.append(rec_s)


def run_nabla(jax, args, work, records):
  import jax.numpy as jnp
  h = args.heads
  sgl_mod = _maybe_import_sglang_module(
      args.sglang_jax_dir,
      "python/sgl_jax/srt/multimodal/kernels/nabla_flash_attention.py",
      "sgl_nabla_flash_attention",
  )
  for s in args.seq_lens:
    blk = 1536 if s % 1536 == 0 else (1024 if s % 1024 == 0 else 512)
    nb = s // blk
    rng = np.random.default_rng(4)
    q_np = (rng.standard_normal((1, h, nb, blk, D)) * 0.5).astype(np.float32)
    k_np = (rng.standard_normal((1, h, nb, blk, D)) * 0.5).astype(np.float32)
    v_np = (rng.standard_normal((1, h, nb, blk, D)) * 0.5).astype(np.float32)
    sel_k = max(1, nb // 2)
    counts = np.full((1, h, nb), sel_k, dtype=np.int32)
    route = np.zeros((1, h, nb, nb), dtype=np.int32)
    for hi in range(h):
      for qi in range(nb):
        ids = sorted({(qi + t) % nb for t in range(sel_k)})
        route[0, hi, qi, :len(ids)] = ids
        route[0, hi, qi, len(ids):] = ids[-1]
        counts[0, hi, qi] = len(ids)
    q5, k5, v5 = jnp.asarray(q_np, jnp.bfloat16), jnp.asarray(k_np, jnp.bfloat16), jnp.asarray(v_np, jnp.bfloat16)
    cnt_j, rt_j = jnp.asarray(counts), jnp.asarray(route)
    tsh = f"bf16[1,{h},{nb},{blk},{D}]"
    mlir = _compile_tuda(
        args.tuda_cc, os.path.join(ENGINE_DIR, "nabla_flash_attention_kernel.cpp"),
        "nabla_flash_attention",
        [f"-DNFA_B=1", f"-DNFA_H={h}", f"-DNFA_S={s}", f"-DNFA_BLK={blk}",
         f"-DNFA_NB={nb}", f"-DNFA_D={D}", "-DNFA_EXP2=1", "-DNFA_ONES=1"],
        [f"s32[1,{h},{nb}]", f"s32[1,{h},{nb},{nb}]", tsh, tsh, tsh], [tsh],
        os.path.join(work, f"nabla_{s}.mlir"),
    )
    exe = _load_tuda_exe(jax, mlir)
    ms, _ = _bench(jax, lambda: _tuda_run(exe, cnt_j, rt_j, q5, k5, v5), args.warmup, args.iters)
    rec = dict(suite="nabla", impl="tuda", s=s, h=h, ms=ms, blk=blk, route_k=sel_k, nb=nb)
    print(json.dumps(rec), flush=True)
    records.append(rec)
    if sgl_mod is not None:
      try:
        q4 = q5.reshape(1, h, s, D)
        k4 = k5.reshape(1, h, s, D)
        v4 = v5.reshape(1, h, s, D)
        fn = jax.jit(lambda a, b, c: sgl_mod.nabla_frame_attention(
            a, b, c, block_size=blk
        ))
        ms_s, _ = _bench(jax, lambda: fn(q4, k4, v4), args.warmup, args.iters)
        rec_s = dict(suite="nabla", impl="sglang", s=s, h=h, ms=ms_s, blk=blk)
      except Exception as e:
        rec_s = dict(suite="nabla", impl="sglang", s=s, h=h, error=str(e)[:300])
      print(json.dumps(rec_s), flush=True)
      records.append(rec_s)


def run_dual_cross(jax, args, work, records):
  import jax.numpy as jnp
  h = args.heads
  l1, l2 = 512, 256
  sgl_mod = _maybe_import_sglang_module(
      args.sglang_jax_dir,
      "python/sgl_jax/srt/multimodal/kernels/dit_attention_aux.py",
      "sgl_dit_attention_aux",
  )
  for s in args.seq_lens:
    bq = min(1024, s)
    rng = np.random.default_rng(5)
    q = jnp.asarray(rng.standard_normal((s, h * D)) * 0.5, jnp.bfloat16)
    k1 = jnp.asarray(rng.standard_normal((h, l1, D)) * 0.5, jnp.bfloat16)
    v1 = jnp.asarray(rng.standard_normal((h, l1, D)) * 0.5, jnp.bfloat16)
    k2 = jnp.asarray(rng.standard_normal((h, l2, D)) * 0.5, jnp.bfloat16)
    v2 = jnp.asarray(rng.standard_normal((h, l2, D)) * 0.5, jnp.bfloat16)
    qsh = f"bf16[{s},{h * D}]"
    kv1 = f"bf16[{h},{l1},{D}]"
    kv2 = f"bf16[{h},{l2},{D}]"
    mlir = _compile_tuda(
        args.tuda_cc, os.path.join(ENGINE_DIR, "dit_attention_aux_kernel.cpp"),
        "dual_cross_attention",
        [f"-DDCA_S={s}", f"-DDCA_H={h}", f"-DDCA_D={D}", f"-DDCA_BQ={bq}",
         f"-DDCA_NQ={s // bq}", f"-DDCA_L1={l1}", f"-DDCA_L2={l2}",
         "-DDCA_EXP2=1", "-DDCA_ONES=1", "-DDCA_DYN=0"],
        [qsh, kv1, kv1, kv2, kv2], [qsh],
        os.path.join(work, f"dual_cross_{s}.mlir"),
    )
    exe = _load_tuda_exe(jax, mlir)
    ms, _ = _bench(jax, lambda: _tuda_run(exe, q, k1, v1, k2, v2), args.warmup, args.iters)
    rec = dict(suite="dual_cross", impl="tuda", s=s, h=h, ms=ms, l1=l1, l2=l2)
    print(json.dumps(rec), flush=True)
    records.append(rec)
    if sgl_mod is not None:
      try:
        fn = jax.jit(lambda q_, a, b, c, d: sgl_mod.dual_cross_attention(
            q_, (a, b), (c, d), heads=h, block_q=bq
        ))
        ms_s, _ = _bench(jax, lambda: fn(q, k1, v1, k2, v2), args.warmup, args.iters)
        rec_s = dict(suite="dual_cross", impl="sglang", s=s, h=h, ms=ms_s, l1=l1, l2=l2)
      except Exception as e:
        rec_s = dict(suite="dual_cross", impl="sglang", s=s, h=h, error=str(e)[:300])
      print(json.dumps(rec_s), flush=True)
      records.append(rec_s)


def run_rope_half(jax, args, work, records):
  import jax.numpy as jnp
  h = args.heads
  sgl_mod = _maybe_import_sglang_module(
      args.sglang_jax_dir,
      "python/sgl_jax/srt/multimodal/kernels/dit_attention_aux.py",
      "sgl_dit_attention_aux",
  )
  for s in args.seq_lens:
    bs = min(1024, s)
    rng = np.random.default_rng(6)
    ang = rng.standard_normal((s, D // 2)).astype(np.float32)
    c_f = jnp.asarray(np.concatenate([np.cos(ang), np.cos(ang)], axis=1), jnp.float32)
    s_f = jnp.asarray(np.concatenate([-np.sin(ang), np.sin(ang)], axis=1), jnp.float32)
    x0 = jnp.asarray(rng.standard_normal((h, s, D)) * 0.5, jnp.bfloat16)
    x1 = jnp.asarray(rng.standard_normal((h, s, D)) * 0.5, jnp.bfloat16)
    tb = f"f32[{s},{D}]"
    xs = f"bf16[{h},{s},{D}]"
    mlir = _compile_tuda(
        args.tuda_cc, os.path.join(ENGINE_DIR, "dit_attention_aux_kernel.cpp"),
        "rope_half",
        [f"-DRA_H={h}", f"-DRA_S={s}", f"-DRA_D={D}", f"-DRA_BS={bs}",
         f"-DRA_NS={s // bs}", "-DRA_NUM=2", "-DRA_DYN=0", "-DRA_LIVE=0"],
        [tb, tb, xs, xs], [xs, xs],
        os.path.join(work, f"rope_half_{s}.mlir"),
    )
    exe = _load_tuda_exe(jax, mlir)
    ms, _ = _bench(jax, lambda: _tuda_run(exe, c_f, s_f, x0, x1), args.warmup, args.iters)
    rec = dict(suite="rope_half", impl="tuda", s=s, h=h, ms=ms, bs=bs)
    print(json.dumps(rec), flush=True)
    records.append(rec)
    if sgl_mod is not None:
      try:
        fn = jax.jit(lambda a, b, c, d: sgl_mod.rope_half((a, b), c, d, block_s=bs))
        ms_s, _ = _bench(jax, lambda: fn(x0, x1, c_f, s_f), args.warmup, args.iters)
        rec_s = dict(suite="rope_half", impl="sglang", s=s, h=h, ms=ms_s, bs=bs)
      except Exception as e:
        rec_s = dict(suite="rope_half", impl="sglang", s=s, h=h, error=str(e)[:300])
      print(json.dumps(rec_s), flush=True)
      records.append(rec_s)


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--suite", default="dense,int8,varlen,routed,nabla,dual_cross,rope_half")
  ap.add_argument("--seq-lens", default="4096")
  ap.add_argument("--heads", type=int, default=24)
  ap.add_argument("--sglang-jax-dir", default="")
  ap.add_argument("--tuda-cc", default=os.path.join(ROOT, "build/compiler/tuda-cc/tuda-cc"))
  ap.add_argument("--warmup", type=int, default=3)
  ap.add_argument("--iters", type=int, default=20)
  ap.add_argument("--json", default="")
  args = ap.parse_args()
  args.seq_lens = [int(x) for x in args.seq_lens.split(",") if x.strip()]
  suites = [x.strip() for x in args.suite.split(",") if x.strip()]

  jax = _setup_jax()
  records = []
  with tempfile.TemporaryDirectory() as work:
    for suite in suites:
      if suite == "dense":
        run_dense(jax, args, work, records)
      elif suite == "int8":
        run_int8(jax, args, work, records)
      elif suite == "varlen":
        run_varlen(jax, args, work, records)
      elif suite == "routed":
        run_routed(jax, args, work, records)
      elif suite == "nabla":
        run_nabla(jax, args, work, records)
      elif suite == "dual_cross":
        run_dual_cross(jax, args, work, records)
      elif suite == "rope_half":
        run_rope_half(jax, args, work, records)
      else:
        raise SystemExit(f"unknown suite: {suite}")
  if args.json:
    with open(args.json, "w") as f:
      json.dump(records, f, indent=2)


if __name__ == "__main__":
  main()
