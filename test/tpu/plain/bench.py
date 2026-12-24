#!/usr/bin/env python3
"""Plainly written kernels against the optimizer, Pallas and XLA.

  bench.py build OUT [NAME...]    compile NAME.cpp at --kernel-opt 0 and 2 and
                                  with --fast-math (tuda-cc; no TPU needed)
  bench.py check OUT [NAME...]    plain, tuned (if present) and Pallas against JAX
  bench.py run OUT [NAME...]      time everything on the TPU, one JSON line each

A kernel is NAME.cpp here (a function NAME) and an entry of KERNELS in one of
the *_kernels.py files:

  "NAME": dict(
      inputs=lambda rng: [numpy or jax arrays],   # the operands, in order
      jax=lambda *xs: ...,       # the same function in jax.numpy; one array or a tuple
      pallas=lambda *xs: ...,    # optional: a Pallas kernel of the same structure
      rtol=1e-5,                 # max |difference| / max |reference|, per result
      args=[...])                # optional: more tuda-cc arguments

Variants: plain (level 0), opt (level 2), fast (level 2 and --fast-math), tuned
(NAME_tuned.cpp at level 0, if there is one), pallas, xla (jax.jit of the JAX
function, no kernel at all). 'floor' measures a tiny call (adding one to an
8 x 128 array); times near it say little about the kernel.
"""
import argparse
import concurrent.futures as cf
import glob
import importlib
import json
import os
import statistics
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, os.path.join(ROOT, "test/tpu/optimizer")]
LEVELS = {"plain": ["--kernel-opt", "0"], "opt": ["--kernel-opt", "2"],
          "fast": ["--kernel-opt", "2", "--fast-math"], "tuned": ["--kernel-opt", "0"]}
SHORT = {"float32": "f32", "bfloat16": "bf16", "int32": "s32", "int8": "s8", "uint32": "u32"}


def kernels(names):
  all_ = {}
  for f in sorted(glob.glob(os.path.join(HERE, "*_kernels.py"))):
    all_.update(importlib.import_module(os.path.basename(f)[:-3]).KERNELS)
  return {n: all_[n] for n in (names or all_)}


def spec(t):
  return f"{SHORT[str(t.dtype)]}[{','.join(map(str, t.shape))}]"


def as_tuple(x):
  return tuple(x) if isinstance(x, (tuple, list)) else (x,)


def sources(name, only):
  """The source tree determines which variants to expect, not the build directory."""
  for v in LEVELS:
    if only and v not in only:
      continue
    src = os.path.join(HERE, name + ("_tuned" if v == "tuned" else "") + ".cpp")
    if v != "tuned" or os.path.isfile(src):
      yield v, src


def build(out, todo, only):
  import jax
  os.makedirs(out, exist_ok=True)
  cc = os.environ.get("TUDA_CC", os.path.join(ROOT, "build/compiler/tuda-cc/tuda-cc"))
  jobs = []
  for name, k in todo.items():
    xs = k["inputs"](np.random.default_rng(0))
    ys = as_tuple(jax.eval_shape(k["jax"], *xs))
    sig = [a for x in xs for a in ("--operand", spec(x))] + [a for y in ys for a in ("--result", spec(y))]
    for v, src in sources(name, only):
      jobs.append((name, v, [cc, src, "-k", name, *sig, *k.get("args", []), *LEVELS[v],
                             "-o", os.path.join(out, f"{name}.{v}.mlir")]))
  bad = 0
  with cf.ThreadPoolExecutor(8) as ex:
    for (name, v, _), r in zip(jobs, ex.map(lambda j: subprocess.run(j[2], capture_output=True, text=True), jobs)):
      if r.returncode:
        bad += 1
        print(f"{name}.{v}: {(r.stderr or r.stdout).strip()[:1500]}")
  print(f"{len(jobs) - bad} of {len(jobs)} built")
  return bad


def load_all(out, name, k, xs, only=None):
  """{variant: PJRT executable}, all called the same way."""
  import jax
  import jaxlib
  import pairs
  if jaxlib.__version__ == "0.12.1":   # it cannot write version 22, see tpu_validate.py
    from jax._src import tpu_custom_call
    tpu_custom_call.ir_version_override = lambda: 20
  exes = {}
  for v, _ in sources(name, only):
    p = os.path.join(out, f"{name}.{v}.mlir")
    if not os.path.isfile(p):
      raise FileNotFoundError(f"{p}: run bench.py build first or select variants with --only")
    exes[v] = pairs.load(p)
  for v, f in (("pallas", k.get("pallas")), ("xla", k["jax"])):
    if f is not None and (not only or v in only or v == "xla"):
      exes[v] = jax.jit(f).lower(*xs).compile().runtime_executable()
  if len(exes) == 1 and only and any(v != "xla" for v in only):
    raise ValueError(f"{name} has none of the selected comparison variants")
  return exes


def errors(got, ref):
  """max |difference| / max |reference| per result; inf for mismatched non-finite values."""
  if len(got) != len(ref):
    raise ValueError(f"expected {len(ref)} outputs, got {len(got)}")
  out = []
  for g, r in zip(got, ref):
    if g.shape != r.shape or g.dtype != r.dtype:
      out.append(float("inf"))
      continue
    g, r = (np.asarray(a, np.float64) for a in (g, r))
    fin = np.isfinite(r)
    if not (np.isfinite(g) == fin).all() or not np.array_equal(g[~fin], r[~fin], equal_nan=True):
      out.append(float("inf"))
      continue
    d = np.abs(np.subtract(g, r, out=np.zeros_like(r), where=fin)).max(initial=0)
    out.append(float(d / max(np.abs(np.where(fin, r, 0)).max(initial=0), 1e-30)))
  return out


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("cmd", choices=["build", "check", "run"])
  ap.add_argument("out")
  ap.add_argument("names", nargs="*")
  ap.add_argument("--only", action="append", choices=[*LEVELS, "pallas", "xla"],
                  help="build or run only this variant (repeatable; xla is always the reference)")
  a = ap.parse_args()
  todo = kernels(a.names)
  if a.cmd == "build":
    sys.exit(build(a.out, todo, a.only) > 0)
  import jax
  import pairs
  dev = jax.devices()[0]
  tiny = jax.device_put(np.zeros((8, 128), np.float32), dev)
  noop = jax.jit(lambda x: x + 1).lower(tiny).compile().runtime_executable()
  floor = statistics.median(pairs.timed(noop, [tiny], 200) for _ in range(7))
  bad = 0
  for name, k in todo.items():
    rec = {"kernel": name, "floor_us": round(floor, 1)}
    try:
      xs = [jax.device_put(x, dev) for x in k["inputs"](np.random.default_rng(0))]
      only = a.only
      if a.cmd == "check" and not only:
        only = ["plain", "tuned", "pallas", "xla"]
      exes = load_all(a.out, name, k, xs, only)
      outs = {v: [np.asarray(o) for o in pairs.run(e, xs)] for v, e in exes.items()}
      rec["error"] = {v: max(errors(o, outs["xla"])) for v, o in outs.items() if v != "xla"}
      rec["ok"] = all(e <= k["rtol"] for e in rec["error"].values())
      if "opt" in outs and "plain" in outs:
        rec["opt_bits_equal"] = all(x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
                                    for x, y in zip(outs["plain"], outs["opt"]))
        rec["ok"] = rec["ok"] and rec["opt_bits_equal"]
      if a.cmd == "run":
        n = {v: max(3, int(20000 / pairs.timed(e, xs, 3))) for v, e in exes.items()}
        ts = {v: [] for v in exes}
        for r in range(11):
          for v in np.random.default_rng(r).permutation(list(exes)):
            ts[v].append(pairs.timed(exes[v], xs, n[v]))
        rec["us"] = {v: round(statistics.median(t), 1) for v, t in ts.items()}
        rec["spread"] = {v: round((np.percentile(t, 75) - np.percentile(t, 25)) / np.median(t), 3) for v, t in ts.items()}
    except Exception as e:  # noqa: BLE001
      rec.update(ok=False, failure=f"{type(e).__name__}: {e}"[:600])
    bad += not rec["ok"]
    print(json.dumps(rec), flush=True)
  sys.exit(bad > 0)


if __name__ == "__main__":
  main()
