"""variants.py DIR [REGEX]: runs DIR/<group>__<variant>.mlir on the TPU. The
variants of a group must give the same output bytes (else "(DIFF)" and exit
code 1). Prints the median device-bound us per call, interleaved, and the
compile time when it is above 0.5 s. NO_TIME=1 only compares; ROUNDS and LIMIT
(seconds, then it stops between groups) tune the timing."""
import glob, os, re, statistics, sys, time
import jax, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pairs import load, run, timed

DT = {"f32": np.float32, "bf16": jax.numpy.bfloat16, "i32": np.int32, "i8": np.int8}
NO_TIME = os.environ.get("NO_TIME") == "1"
ROUNDS = int(os.environ.get("ROUNDS", 7))
LIMIT = float(os.environ.get("LIMIT", 170))

def inputs(path, cache):
    sig = re.search(r"func\.func public @main\((.*?)\)\s*->", open(path).read(), re.S).group(1)
    out = []
    for k, ty in enumerate(re.findall(r"tensor<([^>]*)>", sig)):
        if (k, ty) not in cache:
            *dims, dt = ty.split("x")
            dims, rng = [int(d) for d in dims], np.random.default_rng(k)
            x = rng.uniform(-0.9, 0.9, dims).astype(np.float32) if dt in ("f32", "bf16") else rng.integers(-100, 100, dims)
            cache[k, ty] = jax.device_put(np.asarray(x).astype(DT[dt]), jax.devices()[0])
        out.append(cache[k, ty])
    return out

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
            try: items.append((v, load(f), inputs(f, cache)))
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
            n, ts = {}, {v: [] for v, _, _ in items}
            for v, e, b in items:
                timed(e, b, 2)
                n[v] = max(3, int(8000 / max(timed(e, b, 5), 1)))
            for k in range(ROUNDS):
                for v, e, b in items if k % 2 else items[::-1]: ts[v].append(timed(e, b, n[v]))
            for v in ts: text[v] = f"{statistics.median(ts[v]):.0f}{text[v]}"
        if not NO_TIME or any("DIFF" in t or "ERROR" in t for t in text.values()):
            print(g, " ".join(f"{v}:{t}" for v, t in text.items()), flush=True)
    print(f"{count} groups, {bad} bad", flush=True)
    sys.exit(bad != 0)

if __name__ == "__main__":
    main()
