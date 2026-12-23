"""timeit.py FILE.mlir...: median device-bound us per call for each module (all interleaved)."""
import json, re, statistics, sys, time
import numpy as np, jax
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pairs import load, timed
DT = {"f32": np.float32, "bf16": jax.numpy.bfloat16, "i32": np.int32, "i8": np.int8}
items = []
cache = {}
for f in sys.argv[1:]:
    sig = re.search(r"func\.func public @main\((.*?)\)\s*->", open(f).read(), re.S).group(1)
    bufs = []
    for k, ty in enumerate(re.findall(r"tensor<([^>]*)>", sig)):
        if (k, ty) not in cache:
            *dims, dt = ty.split("x")
            x = np.random.default_rng(k).uniform(0.1, 0.9, [int(d) for d in dims])
            cache[k, ty] = jax.device_put(np.asarray(x).astype(DT[dt]), jax.devices()[0])
        bufs.append(cache[k, ty])
    try: items.append((f, load(f), bufs))
    except Exception as e: print(json.dumps({"f": f, "error": str(e)[:200]}), flush=True)
ts = {f: [] for f, _, _ in items}
ns = {}
for f, e, b in items:
    timed(e, b, 3); ns[f] = max(5, int(15000 / max(timed(e, b, 10), 1)))
for k in range(9):
    for f, e, b in (items if k % 2 else items[::-1]): ts[f].append(timed(e, b, ns[f]))
for f in ts: print(json.dumps({"f": f.split("/")[-1][:-5], "us": round(statistics.median(ts[f]), 1)}), flush=True)
