#!/usr/bin/env python3
"""Choose attention dispatch plans and test the choice in fresh processes.

`tuda-engine attn --tune-plan` compares all plans inside one process, which
cancels drift from round to round but not from process to process. This driver
repeats it, selects on the first --processes runs and replays every plan in
--replays more. Two objectives stay separate:

  chain_us        latency of --calls dependent attention calls
  independent_us  time per single-call request, up to --depth in flight

JAX runs the same graphs and checks them against NumPy first. Nothing here
updates the kernel tune DB or inference defaults.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile


def save(path, data):
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(path.name + ".tmp")
  tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
  tmp.replace(path)


def combine(runs):
  """One row per plan, in the engine's order (simplest first): medians over processes."""
  names = [[t["name"] for t in run["tuning"]["search"]] for run in runs]
  if not names or any(n != names[0] for n in names):
    raise ValueError("processes measured different plans")
  table = []
  for trials in zip(*(run["tuning"]["search"] for run in runs)):
    row = dict(name=trials[0]["name"], errors=[t["error"] for t in trials if "error" in t])
    if not row["errors"]:
      for key in ("median_us", "p95_us", "relative"):
        values = [t[key] for t in trials]
        if not all(math.isfinite(v) and v > 0 for v in values):
          raise ValueError(f"invalid {key} for {row['name']}: {values}")
        row[key] = statistics.median(values)
      row["relative_range"] = [min(t["relative"] for t in trials), max(t["relative"] for t in trials)]
    table.append(row)
  if table[0]["errors"]:
    raise ValueError(f"baseline failed: {table[0]['errors']}")
  return table


def choose(table, tolerance, max_p95_us=0):
  """The first plan within `tolerance` of the fastest, as tuda::plan::Choose.

  `tied` lists all of those. `fastest` is None if no plan meets the limit."""
  ok = [r for r in table if not r["errors"] and (not max_p95_us or r["p95_us"] <= max_p95_us)]
  if not ok:
    return dict(selected=table[0]["name"], fastest=None, tied=[])
  best = min(ok, key=lambda r: r["relative"])
  tied = [r["name"] for r in ok if r["relative"] <= best["relative"] * (1 + tolerance)]
  baseline = table[0]["name"]
  worth_it = [r["name"] for r in ok if r["name"] in tied and
              (r["name"] == baseline or ok[0]["name"] != baseline or r["relative"] * (1 + tolerance) <= 1)]
  return dict(selected=worth_it[0], fastest=best["name"], tied=tied)


def replay_summary(choice, table, max_p95_us=0):
  """The choice against the best plan that meets the latency limit on replay."""
  rows = {r["name"]: r for r in table if not r["errors"]}
  chosen = rows.get(choice["selected"])
  if chosen is None:
    raise ValueError(f"selected plan {choice['selected']} failed on replay")
  allowed = [r for r in rows.values() if not max_p95_us or r["p95_us"] <= max_p95_us]
  best = min(allowed, key=lambda r: r["relative"], default=None)
  return dict(selected_us=chosen["median_us"], selected_p95_us=chosen["p95_us"],
              speedup=1 / chosen["relative"], within_limit=chosen in allowed,
              best=best and best["name"], best_us=best and best["median_us"],
              regret=best and chosen["relative"] / best["relative"] - 1)


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--engine", type=Path, default=Path("build/engine/tuda-engine"))
  p.add_argument("--bundle", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--calls", type=int, default=8, help="length of the dependent chain")
  p.add_argument("--inflight", type=int, default=8, help="most dependent dispatches queued at once")
  p.add_argument("--depth", type=int, default=32, help="most independent requests in flight")
  p.add_argument("--processes", type=int, default=3, help="engine processes used for selection")
  p.add_argument("--replays", type=int, default=2, help="fresh processes that replay every plan")
  p.add_argument("--iters", type=int, default=48, help="runs per plan and round")
  p.add_argument("--warmup", type=int, default=16)
  p.add_argument("--rounds", type=int, default=12)
  p.add_argument("--tolerance", type=float, default=.05,
                 help="prefer a simpler plan within this fraction of the fastest")
  p.add_argument("--max-p95-us", type=float, default=0, help="latency limit per request; 0 is off")
  p.add_argument("--input-pattern", choices=("walk", "mixed", "periodic"), default="walk")
  args = p.parse_args()
  if min(args.calls, args.inflight, args.depth, args.processes, args.replays, args.iters, args.rounds) < 1:
    p.error("counts must be positive")
  if args.calls < 2 or args.warmup < 0 or not args.tolerance >= 0 or not args.max_p95_us >= 0:
    p.error("need calls >= 2 and nonnegative warmup, tolerance and p95 limit")
  if args.iters < args.depth:
    p.error("a window of --depth needs at least as many --iters")
  engine = [args.engine.resolve(), "attn", "--kind", "dense", "--bundle", args.bundle.resolve()]

  def measure(cmd):
    # The process that owns the TPU must exit before the next one opens it.
    return json.loads(subprocess.check_output(cmd, text=True).strip().splitlines()[-1])

  report = dict(status="reference", settings={k: v for k, v in vars(args).items()
                                              if not isinstance(v, Path)}, reference={}, objectives={})
  objectives = {"chain_us": (args.calls, args.inflight, 1), "independent_us": (1, 1, args.depth)}
  save(args.out, report)  # replaces an older result right away
  try:
    with tempfile.TemporaryDirectory() as tmp:
      for calls in (1, args.calls):
        module = Path(tmp) / f"chain-{calls}.mlir"
        subprocess.run([*engine, "--graph-calls", str(calls), "--emit-mlir", module], check=True)
        ref = measure([sys.executable, Path(__file__).with_name("bench_dispatch.py"), module,
                       "--calls", str(calls), "--iters", "1", "--rounds", "1", "--warmup", "0",
                       "--input-pattern", args.input_pattern])
        if ref["module_sha256"] != hashlib.sha256(module.read_bytes()).hexdigest():
          raise ValueError("JAX measured a different module")
        report["reference"][str(calls)] = ref
    first = report["reference"]["1"]

    def run(objective):
      calls, inflight, depth = objectives[objective]
      row = measure([*engine, "--tune-plan", "--chain", str(calls), "--inflight", str(inflight),
                     "--async-depth", str(depth), "--input-pattern", args.input_pattern,
                     "--iters", str(args.iters), "--warmup", str(args.warmup),
                     "--rounds", str(args.rounds)])
      ref = report["reference"][str(calls)]
      for key, want in (("bf16_fnv1a64", ref["bf16_fnv1a64"]), ("input_pattern", args.input_pattern),
                        ("stages", calls), ("pjrt_platform_version", first["platform_version"])):
        if row[key] != want:
          raise ValueError(f"{objective}: engine {key} {row[key]!r} does not match {want!r}")
      return row

    report["status"] = "searching"
    save(args.out, report)
    for objective in objectives:
      runs = [run(objective) for _ in range(args.processes)]
      table = combine(runs)
      choice = choose(table, args.tolerance, args.max_p95_us)
      # Different processes disagreeing is a property of the measurement, not
      # an error. Report it next to the choice.
      choice["fastest_by_process"] = [r["tuning"]["fastest"] for r in runs]
      report["objectives"][objective] = dict(choice=choice, search=table, search_runs=runs)
      print(f"{objective}: selected {choice['selected']} before replay; tied: {choice['tied']}; "
            f"fastest by process: {choice['fastest_by_process']}", flush=True)
    report["status"] = "replaying"
    save(args.out, report)

    for objective, entry in report["objectives"].items():
      entry["replay_runs"] = [run(objective) for _ in range(args.replays)]
      entry["replay"] = combine(entry["replay_runs"])
      entry["result"] = r = replay_summary(entry["choice"], entry["replay"], args.max_p95_us)
      print(f"{objective}: {entry['choice']['selected']} replays at {r['selected_us']:.1f} us "
            f"({r['speedup']:.2f}x, p95 {r['selected_p95_us']:.1f} us); " +
            (f"best {r['best']} {r['best_us']:.1f} us, regret {r['regret']:.1%}" if r["best"] else "") +
            ("" if r["within_limit"] else f" ABOVE the p95 limit of {args.max_p95_us} us"), flush=True)
      save(args.out, report)
    report["status"] = "complete"
  except BaseException as e:  # an interrupted run is not a result either
    report.update(status="failed", error=str(e) or type(e).__name__)
    raise
  finally:
    save(args.out, report)


if __name__ == "__main__":
  main()
