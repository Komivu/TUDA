"""stream.py DIR [SUFFIX...]: time the kernels stream.sh built, interleaved, and
compare their output bytes. Files that differ only in the kernel name (the part
before the first "_m") are one group and must agree. One JSON line per group:
median us per call, and the kernels whose output differs from the first."""
import collections, glob, hashlib, json, os, re, statistics, sys
import jax, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pairs import load, run, timed

groups = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.mlir"))):
    kernel, _, rest = os.path.basename(f)[:-5].partition("_m")
    if len(sys.argv) == 2 or "m" + rest in sys.argv[2:]:
        groups["m" + rest].append((kernel, f))
cache = {}

def buffers(path):
    sig = re.search(r"func\.func public @main\((.*?)\)\s*->", open(path).read(), re.S).group(1)
    out = []
    for k, ty in enumerate(re.findall(r"tensor<([^>]*)>", sig)):
        if (k, ty) not in cache:
            *dims, dt = ty.split("x")
            x = np.random.default_rng(k).uniform(0.1, 0.9, [int(d) for d in dims])
            dt = {"f32": np.float32, "bf16": jax.numpy.bfloat16, "i32": np.int32}[dt]
            cache[k, ty] = jax.device_put(x.astype(dt), jax.devices()[0])
        out.append(cache[k, ty])
    return out

for g, items in groups.items():
    rec, exes, digest = {"case": g}, [], {}
    for kernel, f in items:
        try:
            e, b = load(f), buffers(f)
            digest[kernel] = hashlib.sha1(b"".join(np.asarray(o).tobytes() for o in run(e, b))).hexdigest()
            exes.append((kernel, e, b))
        except Exception as ex:
            rec[kernel] = str(ex)[:160]
    rec["differs"] = [k for k in digest if digest[k] != next(iter(digest.values()))]
    ts = {k: [] for k, _, _ in exes}
    n = {k: max(3, int(12000 / max(timed(e, b, 5), 1))) for k, e, b in exes}
    for r in range(7):
        for k, e, b in (exes if r % 2 else exes[::-1]):
            ts[k].append(timed(e, b, n[k]))
    rec.update({k: round(statistics.median(t), 1) for k, t in ts.items()})
    print(json.dumps(rec), flush=True)
