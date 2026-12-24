#!/usr/bin/env python3
"""compare.py BASE_DIR OPT_DIR: the same kernels (NAME.mlir) from two builds, on
the TPU: output bytes, median time per call (interleaved) and compile time.
Integer operands get values in [0, 8), which is valid for weights only."""
import glob, json, os, re, sys, time
import numpy as np
from pairs import inputs, load, run, time_pair


def sample(rng, shape, dt):
  return rng.integers(0, 8, shape) if dt.startswith("i") else rng.normal(0, 1, shape)


base, opt = sys.argv[1:3]
for f in sorted(glob.glob(os.path.join(base, "*.mlir"))):
  g = os.path.join(opt, os.path.basename(f))
  rec = {"kernel": os.path.basename(f)[:-5]}
  body = lambda p: re.search(r'body\\": \\"([^\\]*)', open(p).read()).group(1)
  try:
    rec["changed"] = body(f) != body(g)
    bufs, exe = inputs(f, {}, sample), {}
    for name, p in (("base", f), ("opt", g)):
      t = time.perf_counter()
      exe[name] = load(p)
      rec[name + "_compile_s"] = round(time.perf_counter() - t, 2)
    outs = {n: [np.asarray(o) for o in run(e, bufs)] for n, e in exe.items()}
    rec["bit_equal"] = len(outs["base"]) == len(outs["opt"]) and all(
        a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        for a, b in zip(outs["base"], outs["opt"]))
    times, _ = time_pair(exe, bufs, 10, 15000, 5, 1)
    rec.update(times)
  except Exception as e:  # noqa: BLE001
    rec["error"] = str(e)[:300]
  print(json.dumps(rec), flush=True)
