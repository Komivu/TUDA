"""Shared StableHLO benchmark helpers.

pairs.py DIR [CASE...] compares CASE__naive.mlir with CASE__opt.mlir.
pairs.py --time FILE.mlir... times arbitrary modules, interleaving calls.
"""
import glob, json, os, re, statistics, sys, time
import jax, numpy as np
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir

DT = {"f32": np.float32, "bf16": jax.numpy.bfloat16, "i32": np.int32, "i8": np.int8}


def inputs(path, cache, sample=None):
    """Share buffers by operand position and type within a benchmark group."""
    with open(path) as f:
        sig = re.search(r"func\.func public @main\((.*?)\)\s*->", f.read(), re.S)
    if not sig:
        raise ValueError(f"{path}: missing public @main signature")
    out = []
    for k, ty in enumerate(re.findall(r"tensor<([^>]*)>", sig.group(1))):
        if (k, ty) not in cache:
            *dims, dt = ty.split("x")
            shape, rng = list(map(int, dims)), np.random.default_rng(k)
            x = sample(rng, shape, dt) if sample else rng.uniform(0.1, 0.9, shape)
            cache[k, ty] = jax.device_put(np.asarray(x, dtype=DT[dt]), jax.devices()[0])
        out.append(cache[k, ty])
    return out


def load(path):
    with jmlir.make_ir_context(), open(path) as f:
        m = ir.Module.parse(f.read())
        opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
        return compiler.backend_compile_and_load(xla_bridge.get_backend(), m, xc.DeviceList((jax.devices()[0],)), opts, [])


def run(exe, bufs):
    return [o[0] for o in exe.execute_sharded(bufs).disassemble_into_single_device_arrays()]


def timed(exe, bufs, n):
    t = time.perf_counter()
    for _ in range(n):
        out = run(exe, bufs)
    out[-1].block_until_ready()
    return (time.perf_counter() - t) / n * 1e6


def interleaved(items, rounds, budget_us, *, warmup=0, probe=5, minimum=3):
    """Median microseconds per call. Reverse execution order on alternate rounds."""
    samples = {name: [] for name, _, _ in items}
    counts = {}
    for name, exe, bufs in items:
        if warmup:
            timed(exe, bufs, warmup)
        counts[name] = max(minimum, int(budget_us / max(timed(exe, bufs, probe), 1)))
    for r in range(rounds):
        for name, exe, bufs in items if r % 2 else reversed(items):
            samples[name].append(timed(exe, bufs, counts[name]))
    return {name: statistics.median(ts) for name, ts in samples.items()}


def time_files(paths):
    items, cache = [], {}
    for path in paths:
        try:
            items.append((path, load(path), inputs(path, cache)))
        except Exception as e:
            print(json.dumps({"f": path, "error": str(e)[:200]}), flush=True)
    for path, us in interleaved(items, 9, 15000, warmup=3, probe=10, minimum=5).items():
        print(json.dumps({"f": os.path.splitext(os.path.basename(path))[0], "us": round(us, 1)}), flush=True)


def time_pair(exes, bufs, rounds, budget_us, minimum, digits):
    """Compare two executables at the same call count, calibrated on the first."""
    base, opt = exes
    n = max(minimum, int(budget_us / max(timed(exes[base], bufs, minimum), 1)))
    samples = {base: [], opt: []}
    for r in range(rounds):
        for key in (base, opt) if r % 2 else (opt, base):
            samples[key].append(timed(exes[key], bufs, n))
    result = {key + "_us": round(statistics.median(ts), digits) for key, ts in samples.items()}
    result["speedup"] = round(result[base + "_us"] / result[opt + "_us"], 3)
    return result, samples


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    if sys.argv[1] == "--time":
        return time_files(sys.argv[2:])
    directory, only = sys.argv[1], set(sys.argv[2:])
    rng = np.random.default_rng(0)
    bufs = [jax.device_put(rng.uniform(0.1, 0.9, (2048, 256)).astype(np.float32), jax.devices()[0]) for _ in range(2)]
    for path in sorted(glob.glob(os.path.join(directory, "*__naive.mlir"))):
        case = os.path.basename(path).removesuffix("__naive.mlir")
        if only and case not in only:
            continue
        rec = {"case": case}
        try:
            exes = {"naive": load(path), "opt": load(os.path.join(directory, case + "__opt.mlir"))}
            a, b = (np.asarray(run(exe, bufs)[0]) for exe in exes.values())
            rec["bitwise_equal"] = a.tobytes() == b.tobytes()
            rec["max_rel"] = float(np.max(np.abs(a - b) / (np.abs(b) + 1e-6)))
            times, samples = time_pair(exes, bufs, 12, 20000, 20, 2)
            rec.update(times)
            quartiles = (statistics.quantiles(ts, n=4) for ts in samples.values())
            rec["spread"] = round(max(q3 / q1 for q1, _, q3 in quartiles), 3)
        except Exception as e:
            rec["error"] = str(e)[:300]
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
