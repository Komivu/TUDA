#!/usr/bin/env python3
"""Static time estimate of a TUDA kernel from mosaic_sim's cost count.

The model, per device, is a pipeline of grid steps:

  step   = max(compute, hbm)        (the block-spec pipeline and a kernel's
                                     own DMAs overlap HBM with compute)
  compute = a * mxu_rows / rows_per_s     weight-stationary MXU passes:
                                          every RHS tile, m + tile rows
          + b * vpu32 / 1024 + c * vld_st / 4096 + e * eup / 1024
  hbm    = h * bytes / hbm_bw
  total  = sum(steps) + s * n_steps + p * (first step's hbm)

a..p are fitted per device on measured tuda-tune results (calibrate), so the
estimate ranks variants and prunes them, not predicts milliseconds exactly.
On the measured W8A8 GEMM runs, a model fitted on two of the three shapes
ranks the held-out one with Spearman 0.80-0.84 (v5e) and 0.84-0.94 (v6e);
see compiler/tuda-evolve/README.md. Use it to drop the clearly worse half,
never to call a winner: the judge on a real TPU does that.

  estimate.py calibrate --device v5e --target w8a8_convrot_gemm \
      --data ff2=RESULTS.jsonl --data ff1=... -o tune/evolve/estimator.json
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
  th = theta_for(cal, dev)
  f = step_features(cost, dev)
  U, cnt, n, _ = f
  parts = {k: float((U[:, i] * cnt).sum() * th[i] * 1e3)
           for i, k in enumerate(("mxu", "vpu", "ldst", "eup", "hbm"))}
  parts["spill"] = float((U[:, 5] * cnt).sum() * 1e3)
  parts["peak_vreg_bytes"] = int(cost.get("peak_vreg_bytes", 0))
  parts["steps"] = n
  fits = cost.get("vmem_bytes", 0) <= DEVICES[dev]["vmem"]
  return model_ms(th, f), parts, fits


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


def fit(samples, restarts=3, iters=1500):
  """samples: [(feats, ms)]. Least squares on log time; parameters kept
  positive through their logs."""
  def loss(lt):
    th = np.exp(lt)
    return float(np.mean([(np.log(model_ms(th, f)) - np.log(ms)) ** 2 for f, ms in samples]))
  lt = np.log(np.array([DEFAULT[k] if DEFAULT[k] > 0 else 1e-6 for k in PARAMS]))
  for _ in range(restarts):
    lt = nelder_mead(loss, lt, iters)
  th = np.exp(lt)
  return {k: float(v) for k, v in zip(PARAMS, th)}, loss(lt)


def spearman(a, b):
  ra = np.argsort(np.argsort(a))
  rb = np.argsort(np.argsort(b))
  return float(np.corrcoef(ra, rb)[0, 1])


def rank_report(theta, groups):
  """{group: dict(spearman, top5_in_est_top10, best_ms, est_pick_ms)}."""
  out = {}
  for g, samples in groups.items():
    est = np.array([model_ms(theta, f) for f, _ in samples])
    ms = np.array([m for _, m in samples])
    top = set(np.argsort(ms)[:5].tolist())
    top_est = set(np.argsort(est)[:10].tolist())
    out[g] = dict(n=len(ms), spearman=round(spearman(est, ms), 3),
                  median_abs_err=round(float(np.median(np.abs(est / ms - 1))), 3),
                  top5_in_est_top10=len(top & top_est),
                  best_ms=round(float(ms.min()), 4),
                  est_pick_ms=round(float(ms[int(np.argmin(est))]), 4))
  return out


def read_tune_results(path):
  rows = []
  with open(path) as f:
    for line in f:
      try:
        r = json.loads(line)
      except json.JSONDecodeError:
        continue
      if "params" in r and r.get("ms") and r.get("matches_reference", True):
        rows.append(r)
  return rows


def cmd_calibrate(a):
  sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
  import evolve_lib as lib
  tgt = lib.load_target(a.target)
  groups = {}
  for spec in a.data:
    prob, path = spec.split("=", 1)
    dims = tgt.PROBLEMS[prob]
    rows = read_tune_results(path)
    src = os.path.join(lib.ROOT, tgt.SEED_SOURCE)
    samples = []
    costs = lib.parallel(lambda r: lib.cost_of(tgt, src, dims, r["params"]), rows, a.jobs)
    for r, c in zip(rows, costs):
      if isinstance(c, Exception):
        print(f"skip {r['id']}: {c}", file=sys.stderr)
        continue
      samples.append((step_features(c, a.device), r["ms"]))
    groups[prob] = samples
  report = {}
  if len(groups) > 1:
    for hold in groups:
      train = [s for g, ss in groups.items() if g != hold for s in ss]
      p, _ = fit(train, a.restarts, a.iters)
      report["held_out_" + hold] = rank_report(np.array([p[k] for k in PARAMS]),
                                               {hold: groups[hold]})[hold]
  p, l = fit([s for ss in groups.values() for s in ss], a.restarts, a.iters)
  report["all"] = rank_report(np.array([p[k] for k in PARAMS]), groups)
  cal = load_calibration(a.out)
  data = [d.split("=", 1)[0] + "=" + os.path.basename(d.split("=", 1)[1]) for d in a.data]
  cal[a.device] = {"params": p, "log_mse": round(l, 5), "target": a.target,
                   "data": data, "report": report}
  with open(a.out, "w") as f:
    json.dump(cal, f, indent=1)
  print(json.dumps(report, indent=1))


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  sub = ap.add_subparsers(dest="cmd", required=True)
  c = sub.add_parser("calibrate", help="fit the model to measured tuda-tune results")
  c.add_argument("--device", required=True, choices=sorted(DEVICES))
  c.add_argument("--target", required=True)
  c.add_argument("--data", action="append", required=True,
                 help="PROBLEM=results.jsonl (tuda-tune run output)")
  c.add_argument("-o", "--out", required=True)
  c.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
  c.add_argument("--restarts", type=int, default=3)
  c.add_argument("--iters", type=int, default=1500)
  a = ap.parse_args(argv)
  return cmd_calibrate(a)


if __name__ == "__main__":
  sys.exit(main())
