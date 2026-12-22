#!/usr/bin/env python3
"""Run TUDA-compiled kernels on a real TPU next to Pallas.

For each kernel the Pallas entry in test/difftest/pallas_kernels.py (or
pallas_prims.py) is lowered on the TPU with jax, so the XLA code around the
kernel (wrappers of jax's own ops, metadata, slicing) is the real one. Two
executables are built from that lowering:

  pallas: as jax lowered it.
  tuda:   the same module with the backend_config of the tpu_custom_call
          replaced by the one TUDA produced (<name>.tuda.stablehlo.mlir from
          the difftest work dir), so only the kernel body differs.

Both run on the same inputs; the script reports whether libtpu compiled the
TUDA body, the largest difference between the outputs, and the device time of the
kernel and of the whole module from a profiler trace.

  python tpu_validate.py --tuda DIR [--json OUT] variant[:kernel_name] ...

DIR is the difftest work dir (build/test/difftest): <variant>[.<kernel>]/
<kernel or variant>.tuda.stablehlo.mlir. Without :kernel_name the module must
have exactly one tpu_custom_call.
"""
import argparse
import glob
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import jax
import jax.numpy as jnp
from jax._src.interpreters import mlir as jmlir
from jax._src.lib.mlir import ir

# jax at the pinned commit asks Mosaic for serialization version 22 on libtpu
# 0.0.55, which jaxlib 0.12.1 can't write, so Pallas kernels fail to lower;
# 0.0.55 reads version 20 as well.
import jaxlib
from jax._src import tpu_custom_call
if jaxlib.__version__ == "0.12.1":
  tpu_custom_call.ir_version_override = lambda: 20

HERE = os.path.dirname(os.path.abspath(__file__))
DIFFTEST = os.path.join(HERE, "..", "difftest")


def _load(name, path):
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  sys.modules[name] = mod
  spec.loader.exec_module(mod)
  return mod


output_metrics = _load("output_metrics", os.path.join(HERE, "output_metrics.py")).output_metrics
PK = _load("pallas_kernels", os.path.join(DIFFTEST, "pallas_kernels.py"))


# --- inputs ------------------------------------------------------------------
def _rand(rng, shape, dtype, lo=None, hi=None):
  dtype = jnp.dtype(dtype)
  if jnp.issubdtype(dtype, jnp.floating):
    x = rng.standard_normal(shape).astype(np.float32)
    if dtype.itemsize == 1 or "float4" in dtype.name:  # fp8 / fp4: stay small
      x = np.clip(x, -4, 4)
    return jnp.asarray(x).astype(dtype)
  if dtype == jnp.uint32:
    return jnp.asarray(rng.integers(0, 2**32, shape, dtype=np.uint64)
                       .astype(np.uint32))
  if dtype.itemsize < 4 or "int4" in dtype.name:  # s8 / s4
    return jnp.asarray(rng.integers(-8 if lo is None else lo,
                                    8 if hi is None else hi, shape)
                       .astype(np.int32)).astype(dtype)
  return jnp.asarray(rng.integers(-50 if lo is None else lo,
                                  50 if hi is None else hi, shape)
                     .astype(np.int32)).astype(dtype)


def _paged_inputs(rng, specs):
  q, kp, vp, lens, idx = specs
  return [_rand(rng, *q), _rand(rng, *kp), _rand(rng, *vp),
          jnp.array([256, 1, 100, 17], jnp.int32),
          jnp.asarray(rng.permutation(64)[:64].reshape(4, 16).astype(np.int32))]


def _ragged_inputs(rng, specs):
  q, kv = specs[0], specs[1]
  return [_rand(rng, *q), _rand(rng, *kv),
          jnp.array([64, 100, 16, 256], jnp.int32),
          jnp.asarray(rng.permutation(128)[:64].reshape(4, 16).astype(np.int32)),
          jnp.array([0, 16, 32, 48, 64], jnp.int32),
          jnp.array([4], jnp.int32)]


# Operands that are indices, sizes or metadata: random values would read out
# of bounds.
SPECIAL = {
    "prefetch_gather": lambda rng, s: [jnp.array([3, 0, 2, 1], jnp.int32),
                                       _rand(rng, *s[1])],
    "flash_attention_segment_ids": lambda rng, s: [
        _rand(rng, *s[0]), _rand(rng, *s[1]), _rand(rng, *s[2]),
        _rand(rng, *s[3], lo=0, hi=2), _rand(rng, *s[4], lo=0, hi=2)],
    "jax_gmm": lambda rng, s: [_rand(rng, *s[0]), _rand(rng, *s[1]),
                               jnp.array([128, 100, 200, 84], jnp.int32)],
    "jax_tgmm": lambda rng, s: [_rand(rng, *s[0]), _rand(rng, *s[1]),
                                jnp.array([128, 100, 200, 84], jnp.int32)],
    "jax_paged_attention": _paged_inputs,
    "jax_ragged_paged_attention": _ragged_inputs,
    "prim_take_along": lambda rng, s: [_rand(rng, *s[0]),
                                       _rand(rng, *s[1], lo=0, hi=128)],
    "prim_dynamic_slice": lambda rng, s: [
        _rand(rng, *s[0]), jnp.full(s[1][0], 72, jnp.int32)],
    "prim_multiple_of": lambda rng, s: [
        _rand(rng, *s[0]), jnp.full(s[1][0], 40, jnp.int32)],
}


def make_inputs(variant, specs, seed=0):
  rng = np.random.default_rng(seed)
  if variant in SPECIAL:
    return SPECIAL[variant](rng, specs)
  return [_rand(rng, s, d) for s, d in specs]


# --- the TUDA custom call ----------------------------------------------------
def tuda_backend_config(path):
  with jmlir.make_ir_context() as ctx:
    module = ir.Module.parse(open(path).read())
    calls = _custom_calls(module)
    if len(calls) != 1:
      raise ValueError(f"{path}: {len(calls)} tpu_custom_calls")
    return ir.StringAttr(calls[0].attributes["backend_config"]).value


def find_tuda_file(root, variant, kernel):
  """The difftest work dir layout: <variant>[.<kernel>]/<kernel|variant>.tuda..."""
  k = kernel or variant
  for d in (f"{variant}.{k}", variant):
    path = os.path.join(root, d, f"{k}.tuda.stablehlo.mlir")
    if os.path.exists(path):
      return path
  raise FileNotFoundError(f"no {k}.tuda.stablehlo.mlir for {variant} in {root}")


def _custom_calls(module):
  out = []
  def walk(op):
    for region in op.regions:
      for block in region.blocks:
        for o in block.operations:
          if o.operation.name == "stablehlo.custom_call":
            tgt = o.operation.attributes["call_target_name"]
            if ir.StringAttr(tgt).value == "tpu_custom_call":
              out.append(o.operation)
          walk(o.operation)
  walk(module.operation)
  return out


def _kernel_name(op):
  # jax puts kernel_name in mhlo.frontend_attributes.
  a = op.attributes
  if "kernel_name" in a:
    return ir.StringAttr(a["kernel_name"]).value
  if "mhlo.frontend_attributes" in a:
    fa = ir.DictAttr(a["mhlo.frontend_attributes"])
    if "kernel_name" in fa:
      return ir.StringAttr(fa["kernel_name"]).value
  return None


def swap_body(lowered, kernel_name, cfg):
  """Replace the backend_config of the tpu_custom_call named kernel_name."""
  module = lowered._lowering.stablehlo()
  calls = _custom_calls(module)
  names = [_kernel_name(c) for c in calls]
  if kernel_name is None:
    if len(calls) != 1:
      raise ValueError(f"{len(calls)} tpu_custom_calls ({names}); name one")
    target = calls[0]
  else:
    hits = [c for c, n in zip(calls, names) if n == kernel_name]
    if len(hits) != 1:
      raise ValueError(f"kernel {kernel_name!r}: found {names}")
    target = hits[0]
  with module.context:
    target.attributes["backend_config"] = ir.StringAttr.get(cfg)
  return names


# --- run ---------------------------------------------------------------------
def _device_time(fn, args, n=30):
  """Device time per run from a profiler trace, in microseconds.

  Returns (module, kernels): the median duration of the whole XLA module and
  the summed duration of its tpu_custom_call ops per run (from the TPU plane's
  "XLA Modules" and "XLA Ops" lines).
  """
  for _ in range(3):
    jax.block_until_ready(fn(*args))
  d = tempfile.mkdtemp(prefix="tuda_prof_")
  jax.profiler.start_trace(d)
  for _ in range(n):
    jax.block_until_ready(fn(*args))
  jax.profiler.stop_trace()
  path = glob.glob(os.path.join(d, "**", "*.xplane.pb"), recursive=True)[0]
  data = jax.profiler.ProfileData.from_file(path)
  modules, kernels = [], 0.0
  for plane in data.planes:
    if not plane.name.startswith("/device:TPU:0"):
      continue
    for line in plane.lines:
      if line.name == "XLA Modules":
        modules = [e.duration_ns for e in line.events]
      elif line.name == "XLA Ops":
        kernels = sum(e.duration_ns for e in line.events
                      if 'custom_call_target="tpu_custom_call"' in e.name)
  shutil.rmtree(d, ignore_errors=True)
  if not modules:
    return float("nan"), float("nan")
  return float(np.median(modules)) / 1e3, kernels / len(modules) / 1e3


def run_one(variant, kernel_name, tuda_dir, timing_n):
  fn, specs = PK.KERNELS[variant]
  args = make_inputs(variant, specs)
  res = {"variant": variant, "kernel": kernel_name or variant}
  # A fresh wrapper per lowering: jax caches lowerings and executables per
  # function, and the TUDA lowering is edited in place.
  fresh = lambda: jax.jit(lambda *a: fn(*a))
  t0 = time.perf_counter()
  pallas = fresh().lower(*args).compile()
  out_p = jax.block_until_ready(pallas(*args))
  res["pallas_compile_s"] = time.perf_counter() - t0
  path = find_tuda_file(tuda_dir, variant, kernel_name)
  cfg = tuda_backend_config(path)
  lowered = fresh().lower(*args)
  res["custom_calls"] = swap_body(lowered, kernel_name, cfg)
  t0 = time.perf_counter()
  try:
    tuda = lowered.compile()
  except Exception as e:  # libtpu rejected the module
    res["accepted"] = False
    res["error"] = str(e)[-2000:]
    return res
  # The executable must hold the TUDA body, not a cached Pallas one.
  body = json.loads(cfg)["custom_call_config"]["body"][:64]
  if body not in tuda.as_text():
    raise RuntimeError("compiled module does not contain the TUDA body")
  res["accepted"] = True
  out_t = jax.block_until_ready(tuda(*args))
  res["tuda_compile_s"] = time.perf_counter() - t0
  leaves_p = jax.tree_util.tree_leaves(out_p)
  leaves_t = jax.tree_util.tree_leaves(out_t)
  if jax.tree_util.tree_structure(out_t) != jax.tree_util.tree_structure(out_p):
    raise ValueError("different output trees")
  res.update(output_metrics(leaves_t, leaves_p))
  if timing_n:
    # Pallas, TUDA, Pallas again: take the faster Pallas run.
    pm, pk = _device_time(pallas, args, timing_n)
    tm, tk = _device_time(tuda, args, timing_n)
    pm2, pk2 = _device_time(pallas, args, timing_n)
    res["pallas_kernel_us"] = min(pk, pk2)
    res["tuda_kernel_us"] = tk
    res["pallas_module_us"] = min(pm, pm2)
    res["tuda_module_us"] = tm
    res["speed_vs_pallas"] = res["pallas_kernel_us"] / tk if tk else None
  return res


def main(argv):
  p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  p.add_argument("--tuda", required=True)
  p.add_argument("--json")
  p.add_argument("--timing", type=int, default=30,
                 help="profiled runs per executable (0: no timing)")
  p.add_argument("kernels", nargs="+")
  a = p.parse_args(argv)
  print("jax", jax.__version__, jax.devices(), flush=True)
  results = []
  for k in a.kernels:
    variant, _, kname = k.partition(":")
    try:
      r = run_one(variant, kname or None, a.tuda, a.timing)
    except Exception as e:
      r = {"variant": variant, "kernel": kname or variant,
           "harness_error": traceback.format_exc()[-2000:]}
    results.append(r)
    short = {k: v for k, v in r.items() if k not in ("error", "harness_error")}
    print(json.dumps(short), flush=True)
    if "error" in r:
      print("  libtpu error:", r["error"][-600:], flush=True)
    if "harness_error" in r:
      print("  harness error:", r["harness_error"][-800:], flush=True)
    if a.json:
      with open(a.json, "w") as f:
        json.dump(results, f, indent=1)
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
