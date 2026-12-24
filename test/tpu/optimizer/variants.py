"""variants.py DIR [REGEX]: runs DIR/<group>__<variant>.mlir on the TPU. The
variants of a group must give the same output bytes (else "(DIFF)" and exit
code 1). Prints the median device-bound us per call, interleaved, and the
compile time when it is above 0.5 s. NO_TIME=1 only compares; ROUNDS and LIMIT
(seconds, then it stops between groups) tune the timing."""
import glob, os, re, sys, time
import numpy as np
from pairs import inputs, interleaved, load, run

NO_TIME = os.environ.get("NO_TIME") == "1"
ROUNDS = int(os.environ.get("ROUNDS", 7))
LIMIT = float(os.environ.get("LIMIT", 170))

def sample(rng, shape, dt):
    if dt in ("f32", "bf16"):
        return rng.uniform(-0.9, 0.9, shape).astype(np.float32)
    return rng.integers(-100, 100, shape)


def main():
    start, bad, count, groups = time.time(), 0, 0, {}
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "*__*.mlir"))):
        g, v = os.path.basename(f)[:-5].split("__")
        if re.search(sys.argv[2] if len(sys.argv) > 2 else "", g): groups.setdefault(g, []).append((v, f))
    for g, files in groups.items():
        if time.time() - start > LIMIT:
            print("out of time at", g, flush=True)
            break
        cache, items, text = {}, [], {}
        for v, f in files:
            t = time.time()
            try: items.append((v, load(f), inputs(f, cache, sample)))
            except Exception as e:
                text[v], bad = "ERROR " + " ".join(str(e).split())[:300], bad + 1
                continue
            t = time.time() - t
            text[v] = f"/{t:.1f}s" if t > 0.5 else ""
        outs = [[np.asarray(o).tobytes() for o in run(e, b)] for _, e, b in items]
        for (v, _, _), o in zip(items, outs):
            if o != outs[0]: text[v], bad = "(DIFF)" + text[v], bad + 1
        count += 1
        if not NO_TIME:
            for v, us in interleaved(items, ROUNDS, 8000, warmup=2).items():
                text[v] = f"{us:.0f}{text[v]}"
        if not NO_TIME or any("DIFF" in t or "ERROR" in t for t in text.values()):
            print(g, " ".join(f"{v}:{t}" for v, t in text.items()), flush=True)
    print(f"{count} groups, {bad} bad", flush=True)
    sys.exit(bad != 0)

if __name__ == "__main__":
    main()
