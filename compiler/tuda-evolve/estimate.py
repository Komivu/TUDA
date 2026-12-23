#!/usr/bin/env python3
"""Static time estimate of a TUDA kernel from mosaic_sim's cost count.

The model is a pipeline of grid steps (all times in seconds):

  step    = max(compute, hbm)     windows and a kernel's own DMAs run beside
                                  the compute of the step before
  compute = (mxu    * weight-stationary MXU time at the peak rate
             + vpu  * vector ops + eup * exp, tanh, divisions ...
             + load, store * 4 KiB words
             + call * matmuls + dma * DMAs)
            * (1 + big * how far the live tiles are above 34 MB)
  hbm     = hbm * bytes / peak bandwidth
  total   = sum(steps) + step_s * steps + prologue * (first step's hbm)

The last factor is empirical: on a v5e both flash attention and the W8A8 GEMM
get 7 to 20% slower once a step holds more than about 40 MB in tiles.

calibrate fits the parameters to measured tuda-tune directories. For a v5e they
come from 2,036 configurations of six problems (dense and int8 flash attention,
the GEMM at three shapes). Fitted on five of them, the model's first choice for
the sixth is 0 to 8% slower than the best (3% on average); the defaults in the
sources are 7 to 59% slower (23%). A kernel unlike all of these is a guess: one
fitted on the GEMM alone picks attention tiles up to 23% off. Use it to choose
without a TPU, or to choose what to measure on one.

The v6e has an older fit on the GEMM only (model 1, summed units without the
tile factor).

  estimate.py calibrate --device v5e TUNE_DIR... -o tune/evolve/estimator.json
"""
import argparse
import json
import os
import sys

import numpy as np

# Peak numbers per chip (one TensorCore): int8 and bf16 MXU ops/s, HBM bytes/s,
# MXU tile, VMEM bytes.
DEVICES = {
    "v5e": dict(kind="TPU v5 lite", i8=394e12, bf16=197e12, hbm=819e9, tile=128,
                vmem=100 * 1024 * 1024, vregs=128 * 1024, vmem_bw=4e12),
    "v6e": dict(kind="TPU v6 lite", i8=1836e12, bf16=918e12, hbm=1640e9, tile=256,
                vmem=100 * 1024 * 1024, vregs=256 * 1024, vmem_bw=8e12),
}
PARAMS = ("mxu", "vpu", "ldst", "eup", "hbm", "step_s", "prologue")
CALIBRATION = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "tune", "evolve", "estimator.json")
# Starting point (and the fallback when a device has no calibration).
DEFAULT = {"mxu": 0.3, "vpu": 1e-9, "ldst": 1e-9, "eup": 1e-9, "hbm": 1.3,
           "step_s": 2e-7, "prologue": 0.0}


def step_features(cost, dev):
  d = DEVICES[dev]
  rows = "mxu_rows128" if d["tile"] == 128 else "mxu_rows256"
  rate = d["bf16"] / (2 * d["tile"] * d["tile"])  # tile-rows per second
  F = np.array([[s[rows] / rate, s["vpu32"] / 1024, (s["vld"] + s["vst"]) / 4096,
                 s["eup"] / 1024, (s["hbm_rd"] + s["hbm_wr"]) / d["hbm"],
                 max(0, s.get("peak_vreg_bytes", 0) - d["vregs"]) * 2.0 / d["vmem_bw"]]
                for s in cost["per_step"]], np.float64)
  U, cnt = np.unique(F, axis=0, return_counts=True)
  return U, cnt, len(F), F[0, 4] if len(F) else 0.0


def model_ms(theta, feats):
  U, cnt, n, first = feats
  t = theta
  c = U[:, 0] * t[0] + U[:, 1] * t[1] + U[:, 2] * t[2] + U[:, 3] * t[3] + U[:, 5]
  h = U[:, 4] * t[4]
  return float(((np.maximum(c, h) * cnt).sum() + t[5] * n + t[6] * first) * 1e3)


# Model 2: see the module's docstring. Order of the parameters and features.
PARAMS2 = ("mxu", "vpu", "eup", "load", "store", "call", "dma", "hbm",
           "step_s", "prologue", "big")
DEFAULT2 = {"mxu": 0.4, "vpu": 0.1, "eup": 0.7, "load": 0.05, "store": 0.5,
            "call": 1.0, "dma": 0.1, "hbm": 1.2, "step_s": 3.0, "prologue": 1.0,
            "big": 0.1}


def step_features2(cost, dev):
  """(features per distinct step, how often each occurs, first step's HBM)."""
  d = DEVICES[dev]
  rows = "mxu_rows128" if d["tile"] == 128 else "mxu_rows256"
  rate = d["bf16"] / (2 * d["tile"] * d["tile"])
  F = np.array([[s[rows] / rate, (s["vpu32"] + s["vpu16"] + s["vpu8"]) / 1024e9,
                 s["eup"] / 1024e9, s["vld"] / 4096e9, s["vst"] / 4096e9,
                 s["mxu_calls"] * 1e-7, s["dmas"] * 1e-7,
                 (s["hbm_rd"] + s["hbm_wr"]) / d["hbm"],
                 min(max((s.get("peak_vreg_bytes", 0) - 34e6) / 14e6, 0), 1)]
                for s in cost["per_step"]], np.float64)
  U, cnt = np.unique(F, axis=0, return_counts=True)
  return U, cnt, F[0, 7] if len(F) else 0.0


def model2_ms(theta, feats):
  U, cnt, first = feats
  c = U[:, :7] @ theta[:7] * (1 + theta[10] * U[:, 8])
  s = np.maximum(c, U[:, 7] * theta[7])
  return float(((s * cnt).sum() + theta[8] * 1e-7 * cnt.sum() + theta[9] * first) * 1e3)


def load_calibration(path):
  if path and os.path.exists(path):
    with open(path) as f:
      return json.load(f)
  return {}


def theta_for(cal, dev):
  p = cal.get(dev, {}).get("params", DEFAULT)
  return np.array([p[k] for k in PARAMS])


def estimate_ms(cost, dev, cal):
  """Estimated ms, plus a breakdown {mxu, hbm, ...} in ms (summed per step,
  before the max) and whether the VMEM footprint fits."""
  fits = cost.get("vmem_bytes", 0) <= DEVICES[dev]["vmem"]
  entry = cal.get(dev, {})
  if entry.get("model") == 2:
    th = np.array([entry["params"][k] for k in PARAMS2])
    f = step_features2(cost, dev)
    U, cnt, _ = f
    parts = {k: float((U[:, i] * cnt).sum() * th[i] * 1e3)
             for i, k in enumerate(PARAMS2[:8])}
    parts["spill"] = float((U[:, :7] @ th[:7] * th[10] * U[:, 8] * cnt).sum() * 1e3)
    n, ms = int(cnt.sum()), model2_ms(th, f)
  else:
    th = theta_for(cal, dev)
    f = step_features(cost, dev)
    U, cnt, n, _ = f
    parts = {k: float((U[:, i] * cnt).sum() * th[i] * 1e3)
             for i, k in enumerate(("mxu", "vpu", "ldst", "eup", "hbm"))}
    parts["spill"] = float((U[:, 5] * cnt).sum() * 1e3)
    ms = model_ms(th, f)
  parts["peak_vreg_bytes"] = int(cost.get("peak_vreg_bytes", 0))
  parts["steps"] = n
  return ms, parts, fits


# ------------------------------------------------- tuda-tune directories

def _spec(t):
  name, dims = t.rstrip("]").split("[")
  return ({"s8": "i8", "s32": "i32", "u32": "i32"}.get(name, name),
          tuple(int(x) for x in dims.split(",") if x))


def costs_of_candidate(cand_dir, problem, cand):
  """[(weight, cost)] of one candidate of a tuda-tune build: one entry, or one
  per --workload for a grid with run-time extents. Reads the kernel out of the
  StableHLO module, so it needs tpu-opt but no compile."""
  import base64
  import re
  import subprocess
  import tempfile
  import mosaic_sim as ms
  with open(os.path.join(cand_dir, cand["file"])) as f:
    body = re.search(r'body\\+"\s*:\s*\\+"([^"\\]+)', f.read()).group(1)
  with tempfile.NamedTemporaryFile(suffix=".bc") as bc:
    bc.write(base64.b64decode(body))
    bc.flush()
    text = subprocess.run([ms.TPU_OPT, bc.name, "--allow-unregistered-dialect",
                           "--mosaic-serde=serialize=false", "--mlir-print-op-generic"],
                          check=True, capture_output=True, text=True).stdout
  mod = ms.Module(text)
  operands = [_spec(t) for t in problem["operands"]]
  results = [_spec(t) for t in problem["results"]]
  dynamic = sum(b < 0 for b in mod.grid)
  if not dynamic:
    return [(1.0, ms.count(mod, operands, results))]
  if not cand.get("workloads"):
    raise ValueError("the grid has run-time extents: build with --workload")
  out = []
  for w in cand["workloads"]:
    extents = iter(int(w["scalars"][str(i)]) for i in range(dynamic))
    grid = [next(extents) if b < 0 else b for b in mod.grid]
    out.append((w["weight"], ms.count(mod, operands[dynamic:], results, grid=grid)))
  return out


def device_name(kind):
  """v5e / v6e for either that or the TPU kind as jax names it."""
  for name, d in DEVICES.items():
    if kind.lower() in (name, d["kind"].lower()):
      return name
  raise ValueError(f"no cost model for device {kind!r} (have {', '.join(DEVICES)})")


def rank_candidates(cand_dir, manifest, kind, calibration=None, jobs=None):
  """[(estimated ms, candidate)] of a tuda-tune build, fastest first. Leaves
  out what does not fit in VMEM. Raises if no candidate can be estimated."""
  import concurrent.futures
  dev = device_name(kind)
  cal = load_calibration(calibration or CALIBRATION)
  cands = [c for c in manifest["candidates"] if "file" in c]
  ranked, problem = [], None
  with concurrent.futures.ProcessPoolExecutor(jobs) as ex:
    futures = [ex.submit(costs_of_candidate, cand_dir, manifest["problem"], c) for c in cands]
    for c, f in zip(cands, futures):
      try:
        costs = f.result()
      except Exception as e:  # noqa: BLE001 -- an op the simulator does not know
        problem = f"{c['id']}: {type(e).__name__}: {e}"
        continue
      est = [(w, estimate_ms(k, dev, cal)) for w, k in costs]
      if all(e[2] for _, e in est):
        ranked.append((sum(w * e[0] for w, e in est) / sum(w for w, _ in est), c))
  if not ranked:
    raise ValueError(f"no candidate could be estimated ({problem or 'none fits in VMEM'})")
  return sorted(ranked, key=lambda r: r[0])


# ---------------------------------------------------------------- fitting

def nelder_mead(f, x0, iters=1500, step=0.5):
  n = len(x0)
  S = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * step for i in range(n)]
  V = [f(x) for x in S]
  for _ in range(iters):
    o = np.argsort(V)
    S, V = [S[i] for i in o], [V[i] for i in o]
    c = np.mean(S[:-1], 0)
    xr = c + (c - S[-1])
    fr = f(xr)
    if fr < V[0]:
      xe = c + 2 * (c - S[-1])
      fe = f(xe)
      S[-1], V[-1] = (xe, fe) if fe < fr else (xr, fr)
    elif fr < V[-2]:
      S[-1], V[-1] = xr, fr
    else:
      xc = c + 0.5 * (S[-1] - c)
      fc = f(xc)
      if fc < V[-1]:
        S[-1], V[-1] = xc, fc
      else:
        S = [S[0]] + [S[0] + 0.5 * (s - S[0]) for s in S[1:]]
        V = [V[0]] + [f(s) for s in S[1:]]
  return S[int(np.argmin(V))]


def fit(groups, starts=4):
  """groups: {problem: [(feats, ms, id)]}. Least squares on log time (errors
  above 30% count as 30%, so that hopeless configurations do not steer the
  fit), every problem with the same weight."""
  rows = [(f, ms, 1 / len(s)) for s in groups.values() for f, ms, _ in s]
  F = np.concatenate([f[0] for f, _, _ in rows])
  cnt = np.concatenate([f[1] for f, _, _ in rows]).astype(float)
  seg = np.cumsum([0] + [len(f[0]) for f, _, _ in rows[:-1]])
  first = np.array([f[2] for f, _, _ in rows])
  ms = np.array([m for _, m, _ in rows])
  w = np.array([x for _, _, x in rows])
  n = np.add.reduceat(cnt, seg)
  x0 = np.log([DEFAULT2[k] for k in PARAMS2])

  def loss(lt):
    t = np.exp(lt)
    s = np.maximum(F[:, :7] @ t[:7] * (1 + t[10] * F[:, 8]), F[:, 7] * t[7])
    est = (np.add.reduceat(s * cnt, seg) + t[8] * 1e-7 * n + t[9] * first) * 1e3
    err = np.minimum(np.abs(np.log(est / ms)), 0.3) ** 2
    return float((w * err).sum() / w.sum() + 1e-4 * ((lt - x0) ** 2).mean())

  best = None
  for k in range(starts):
    lt = x0 + (np.random.default_rng(k).normal(0, 0.7, len(x0)) if k else 0)
    for _ in range(3):
      lt = nelder_mead(loss, lt, 1200, 0.4)
    if best is None or loss(lt) < loss(best):
      best = lt
  return dict(zip(PARAMS2, (float(v) for v in np.exp(best)))), loss(best)


def spearman(a, b):
  ra = np.argsort(np.argsort(a))
  rb = np.argsort(np.argsort(b))
  return float(np.corrcoef(ra, rb)[0, 1])


def rank_report(params, samples, default):
  """How good the model's choices are on one problem: slowdown against the
  best measured configuration."""
  th = np.array([params[k] for k in PARAMS2])
  est = np.array([model2_ms(th, f) for f, _, _ in samples])
  ms = np.array([m for _, m, _ in samples])
  order, best = np.argsort(est), ms.min()
  over = lambda m: round(float(m / best - 1), 4)
  rep = dict(n=len(ms), spearman=round(spearman(est, ms), 3), best_ms=round(float(best), 4),
             first_choice=over(ms[order[0]]), best_of_5=over(ms[order[:5]].min()),
             best_of_12=over(ms[order[:12]].min()))
  ids = [i for _, _, i in samples]
  if default in ids:
    rep["source_default"] = over(ms[ids.index(default)])
  return rep


def cmd_calibrate(a):
  sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "tuda-tune"))
  import concurrent.futures
  import tuda_tune as tt
  groups, defaults = {}, {}
  for d in a.dirs:
    m = tt.load_manifest(d)
    done, _, _ = tt.read_results(os.path.join(d, tt.RESULTS), manifest=m)
    todo = [(c, done[c["id"]]["ms"]) for c in m["candidates"]
            if c["id"] in done and tt._is_verified_ok(done[c["id"]]) and "file" in c]
    name = os.path.basename(os.path.normpath(d))
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as ex:
      costs = list(ex.map(costs_of_candidate, [d] * len(todo), [m["problem"]] * len(todo),
                          [c for c, _ in todo]))
    groups[name] = [(step_features2(k[0][1], a.device), ms, c["id"])
                    for (c, ms), k in zip(todo, costs)]
    defaults[name] = m.get("default")
    print(f"{name}: {len(todo)} configurations", flush=True)
  report = {}
  if len(groups) > 1:
    for hold in groups:
      p, _ = fit({g: s for g, s in groups.items() if g != hold})
      report[hold] = rank_report(p, groups[hold], defaults[hold])
      print(hold, "held out:", json.dumps(report[hold]), flush=True)
  p, loss = fit(groups)
  cal = load_calibration(a.out)
  cal[a.device] = {"model": 2, "params": p, "loss": round(loss, 5), "held_out": report}
  with open(a.out, "w") as f:
    json.dump(cal, f, indent=1)
    f.write("\n")
  print(json.dumps(p))


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  sub = ap.add_subparsers(dest="cmd", required=True)
  c = sub.add_parser("calibrate", help="fit the model to measured tuda-tune directories")
  c.add_argument("dirs", nargs="+", help="tuda-tune directories with results.jsonl")
  c.add_argument("--device", required=True, choices=sorted(DEVICES))
  c.add_argument("-o", "--out", default=CALIBRATION)
  c.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
  a = ap.parse_args(argv)
  return cmd_calibrate(a)


if __name__ == "__main__":
  sys.exit(main())
