"""gap.py DIR: time every DIR/<case>__{naive,opt}.mlir on the TPU, interleaved.
Prints one JSON line per case: median us per call, ratio, max relative difference."""
import glob, json, os, statistics, sys, time
import jax, numpy as np
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir

def load(path):
    with jmlir.make_ir_context():
        m = ir.Module.parse(open(path).read())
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

def main():
  d = sys.argv[1]
  only = set(sys.argv[2:])
  rng = np.random.default_rng(0)
  bufs = [jax.device_put(rng.uniform(0.1, 0.9, (2048, 256)).astype(np.float32), jax.devices()[0]) for _ in range(2)]
  for f in sorted(glob.glob(os.path.join(d, "*__naive.mlir"))):
      case = os.path.basename(f)[:-len("__naive.mlir")]
      if only and case not in only: continue
      rec = {"case": case}
      try:
          exes = {}
          for v in ("naive", "opt"):
              p = os.path.join(d, f"{case}__{v}.mlir")
              exes[v] = load(p)
          outs = {v: np.asarray(run(e, bufs)[0]) for v, e in exes.items()}
          rec["bitwise_equal"] = bool(np.array_equal(outs["naive"], outs["opt"]))
          rec["max_rel"] = float(np.max(np.abs(outs["naive"] - outs["opt"]) / (np.abs(outs["opt"]) + 1e-6)))
          n = max(20, int(20000 / max(timed(exes["naive"], bufs, 20), 1)))
          ts = {"naive": [], "opt": []}
          for k in range(12):
              for v in (("naive", "opt") if k % 2 else ("opt", "naive")):
                  ts[v].append(timed(exes[v], bufs, n))
          for v in ts: rec[v + "_us"] = round(statistics.median(ts[v]), 2)
          rec["speedup"] = round(rec["naive_us"] / rec["opt_us"], 3)
          rec["spread"] = round(max(statistics.quantiles(t, n=4)[2] / statistics.quantiles(t, n=4)[0] for t in ts.values()), 3)
      except Exception as e:
          rec["error"] = str(e)[:300]
      print(json.dumps(rec), flush=True)

if __name__ == "__main__":
  main()
