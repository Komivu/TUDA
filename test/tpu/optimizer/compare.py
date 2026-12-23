#!/usr/bin/env python3
"""compare.py BASE_DIR OPT_DIR: the same kernels (NAME.mlir) from two builds, on
the TPU: output bytes, median time per call (interleaved) and compile time.
Integer operands get values in [0, 8), which is valid for weights only."""
import glob, json, os, re, statistics, sys, time
import numpy as np, jax
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pairs import load, run, timed

DT = {"f32": np.float32, "bf16": jax.numpy.bfloat16, "i32": np.int32, "i8": np.int8}


def inputs(path):
  sig = re.search(r"func\.func public @main\((.*?)\)\s*->", open(path).read(), re.S).group(1)
  out = []
  for k, ty in enumerate(re.findall(r"tensor<([^>]*)>", sig)):
    *dims, dt = ty.split("x")
    shape = [int(d) for d in dims]
    r = np.random.default_rng(k)
    x = r.integers(0, 8, shape) if dt[0] == "i" else r.normal(0, 1, shape)
    out.append(jax.device_put(np.asarray(x).astype(DT[dt]), jax.devices()[0]))
  return out


base, opt = sys.argv[1:3]
for f in sorted(glob.glob(os.path.join(base, "*.mlir"))):
  g = os.path.join(opt, os.path.basename(f))
  rec = {"kernel": os.path.basename(f)[:-5]}
  body = lambda p: re.search(r'body\\": \\"([^\\]*)', open(p).read()).group(1)
  try:
    rec["changed"] = body(f) != body(g)
    bufs, exe = inputs(f), {}
    for name, p in (("base", f), ("opt", g)):
      t = time.perf_counter()
      exe[name] = load(p)
      rec[name + "_compile_s"] = round(time.perf_counter() - t, 2)
    outs = {n: [np.asarray(o) for o in run(e, bufs)] for n, e in exe.items()}
    rec["bit_equal"] = all(a.tobytes() == b.tobytes() for a, b in zip(outs["base"], outs["opt"]))
    n = max(5, int(15000 / timed(exe["base"], bufs, 5)))
    ts = {"base": [], "opt": []}
    for k in range(10):
      for v in (("base", "opt") if k % 2 else ("opt", "base")):
        ts[v].append(timed(exe[v], bufs, n))
    rec.update({v + "_us": round(statistics.median(t), 1) for v, t in ts.items()})
    rec["speedup"] = round(rec["base_us"] / rec["opt_us"], 3)
  except Exception as e:  # noqa: BLE001
    rec["error"] = str(e)[:300]
  print(json.dumps(rec), flush=True)
