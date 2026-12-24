"""stream.py DIR [SUFFIX...]: time the kernels stream.sh built, interleaved, and
compare their output bytes. Files that differ only in the kernel name (the part
before the first "_m") are one group and must agree. One JSON line per group:
median us per call, and the kernels whose output differs from the first."""
import collections, glob, hashlib, json, os, sys
import numpy as np
from pairs import inputs, interleaved, load, run

groups = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.mlir"))):
    kernel, _, rest = os.path.basename(f)[:-5].partition("_m")
    if len(sys.argv) == 2 or "m" + rest in sys.argv[2:]:
        groups["m" + rest].append((kernel, f))
cache = {}

for g, items in groups.items():
    rec, exes, digest = {"case": g}, [], {}
    for kernel, f in items:
        try:
            e, b = load(f), inputs(f, cache)
            digest[kernel] = hashlib.sha1(b"".join(np.asarray(o).tobytes() for o in run(e, b))).hexdigest()
            exes.append((kernel, e, b))
        except Exception as ex:
            rec[kernel] = str(ex)[:160]
    rec["differs"] = [k for k in digest if digest[k] != next(iter(digest.values()))]
    rec.update({k: round(us, 1) for k, us in interleaved(exes, 7, 12000).items()})
    print(json.dumps(rec), flush=True)
