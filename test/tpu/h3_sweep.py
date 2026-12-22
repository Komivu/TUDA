"""Measure grouping four resident H3 layers on one TPU (synthetic data).

Run test/tpu/h3_sweep.py --out sweep.json with TUDA_PJRT_PLUGIN set, or use
--reference-only to run just the NumPy path without a compiler or TPU.
The forward sweep picks a grouping before the reverse sweep measures it.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

# Avoid oversubscription on the reference's many small matrix products.
if __name__ == "__main__":
  os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
  os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

import h3_smoke as h3


STEP = re.compile(r"  h3 step (\d+): ([\d.eE+-]+) ms \(4blk_stack=([\d.eE+-]+) ms(?:, num_dispatches=(\d+))?\)")
COMPILE = re.compile(r"(compiled and cached|loaded from cache) (h3_step|h3_block) .*? in ([\d.eE+-]+) ms")
GROUPS = (1, 2, 4)
ORDER = GROUPS + GROUPS[::-1]


def save(path, data):
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(path.name + ".tmp")
  tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
  tmp.replace(path)


def eligible(run):
  return (math.isfinite(run["median_step_ms"]) and run["median_step_ms"] > 0 and
          all(run[k]["exact_vs_g1"] and 0 <= run[k]["rel_l2"] < h3.MAX_REL_L2 for k in h3.MODALITIES))


def pick_group(forward):
  # Choose by full denoising step, not stack time. Break ties with the smaller group.
  if tuple(r["group"] for r in forward) != GROUPS:
    raise ValueError("selection requires only the forward sweep")
  costs = {r["group"]: r["median_step_ms"] * 1000 for r in forward if eligible(r)}
  if not costs:
    raise ValueError("no eligible group in forward sweep")
  chosen = min(costs, key=lambda g: (costs[g], g))
  return dict(chosen_group=chosen, selection_us=costs[chosen], forward_us=costs)


def evaluate_group(choice, reverse):
  if tuple(r["group"] for r in reverse) != GROUPS[::-1] or not all(map(eligible, reverse)):
    raise ValueError("all three reverse measurements must be valid")
  costs = {r["group"]: r["median_step_ms"] * 1000 for r in reverse}
  actual = costs[choice["chosen_group"]]
  # Grouping only changes the stack. The rest of a step is host projection and
  # the final layer, whose drift would otherwise look like a grouping gain.
  stack = {r["group"]: r["median_stack_ms"] * 1000 for r in reverse}
  return dict(actual_us=actual, reverse_us=costs, reverse_stack_us=stack,
              outside_stack_us={g: costs[g] - stack[g] for g in GROUPS},
              speedups={f"vs_g{g}": costs[g] / actual for g in GROUPS},
              stack_speedups={f"vs_g{g}": stack[g] / stack[choice["chosen_group"]] for g in GROUPS})


def timings(stdout, order, steps, warmup):
  group = ORDER[order]
  expected_cache = order >= len(GROUPS)
  graph = "h3_step" if group > 1 else "h3_block"
  compile_lines = COMPILE.findall(stdout)
  if (len(compile_lines) != 1 or compile_lines[0][1] != graph or
      (compile_lines[0][0] == "loaded from cache") != expected_cache):
    raise ValueError(f"Unexpected compile/cache behavior: {compile_lines}")
  times = STEP.findall(stdout)
  if [int(t[0]) for t in times] != list(range(steps)):
    raise ValueError(f"Expected {steps} timings, got {times}")
  if any(int(t[3] or 4) != 4 // group for t in times):
    raise ValueError("Wrong dispatch count")
  step = [float(t[1]) for t in times]
  stack = [float(t[2]) for t in times]
  if not all(math.isfinite(t) and t > 0 for t in step + stack):
    raise ValueError("Invalid step or stack timing")
  return dict(group=group, order=order, cache_hit=expected_cache,
              compile_or_load_ms=float(compile_lines[0][2]), dispatches=4 // group,
              step_ms=step, stack_ms=stack, median_step_ms=statistics.median(step[warmup:]),
              median_stack_ms=statistics.median(stack[warmup:]))


def summarize(runs, warmup):
  # Descriptive only: pool warm steps across both orders, never for selection.
  summary = {}
  for group in GROUPS:
    med = {}
    for key in ("step_ms", "stack_ms"):
      samples = [v for run in runs if run["group"] == group for v in run[key][warmup:]]
      med[key] = statistics.median(samples)
      med[key + "_speedup"] = summary[1][key] / med[key] if group > 1 else 1.
    summary[group] = med
  return summary


def run(tmp, args, size, report):
  start = time.monotonic()
  fixture = h3.make_case(tmp, sparse=size == "sparse", layers=4)
  for attention in h3.ATTENTION_MODES:
    t0 = time.monotonic()
    ref = fixture.reference(attention, args.steps)
    ref_s = time.monotonic() - t0
    print(f"{size} {attention}: NumPy reference {ref_s:.2f}s", flush=True)
    if any(not np.isfinite(ref[k + "_rows"]).all() for k in h3.MODALITIES):
      raise ValueError("Invalid NumPy reference")
    if args.reference_only:
      continue
    fixture.build_bundle(args.build, attention)
    runs = []
    case = dict(size=size, attention=attention, bucket=int(fixture.bucket),
                live=int(fixture.layout["used_len"]), numpy_s=ref_s, runs=runs)
    report["cases"].append(case)
    baseline = {}
    try:
      sweep(case, runs, fixture, attention, ref, baseline, tmp, args, report)
    except (ValueError, AssertionError, subprocess.SubprocessError) as e:
      # Keep what was measured and go on with the other cases.
      report["errors"].append(dict(size=size, attention=attention, error=f"{type(e).__name__}: {e}"))
      print(f"{size} {attention} FAILED: {e}", flush=True)
    save(args.out, report)
  print(f"size={size} wall_s={time.monotonic()-start:.1f}", flush=True)


def sweep(case, runs, fixture, attention, ref, baseline, tmp, args, report):
  size = case["size"]
  for idx, group in enumerate(ORDER):
    out = tmp / f"{attention}-{idx}.safetensors"
    stdout, wall_s = fixture.execute(args.build, attention, out, steps=args.steps,
                                     resident=4, group=group, timeout=90)
    record = timings(stdout, idx, args.steps, args.warmup)
    record["wall_s"] = wall_s
    record.update(fixture.compare(out, ref, baseline))
    for name in h3.MODALITIES:
      eq, err = record[name]["exact_vs_g1"], record[name]["rel_l2"]
      if not eq or err >= h3.MAX_REL_L2:
        report["errors"].append(dict(size=size, attention=attention, order=idx,
                                     group=group, modality=name, rel_l2=err, exact=eq))
    runs.append(record)
    save(args.out, report)
    if len(runs) == len(GROUPS):
      case["autotune"] = pick_group(runs)
      save(args.out, report)
      print("Forward selection frozen:", case["autotune"], flush=True)
    print(f"{size} {attention} group={group} cache_hit={record['cache_hit']} "
          f"median step/stack {record['median_step_ms']:.5g}/{record['median_stack_ms']:.5g} ms "
          f"eligible={eligible(record)} wall={wall_s:.1f}s", flush=True)
  case["median_warm_steps"] = summarize(runs, args.warmup)
  case["autotune"].update(evaluate_group(case["autotune"], runs[len(GROUPS):]))
  print(size, attention, json.dumps(case["median_warm_steps"]), flush=True)
  print("Held-out reverse sweep:", json.dumps(case["autotune"]), flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--build", type=Path, default=h3.ROOT / "build")
  parser.add_argument("--out", type=Path, default=Path("h3-sweep.json"))
  parser.add_argument("--steps", type=int, default=9)
  parser.add_argument("--warmup", type=int, default=2, help="initial steps excluded per run")
  parser.add_argument("--size", choices=("small", "sparse", "both"), default="both")
  parser.add_argument("--reference-only", action="store_true")
  args = parser.parse_args()
  if not 0 <= args.warmup < args.steps:
    parser.error("require 0 <= warmup < steps")
  if not args.reference_only and not os.environ.get("TUDA_PJRT_PLUGIN"):
    parser.error("set TUDA_PJRT_PLUGIN to libtpu.so")
  args.build = args.build.resolve()
  report = dict(layers=4, resident=4, **h3.MODEL, input_seed=h3.INPUT_SEED,
                warmup=args.warmup, steps=args.steps, order=ORDER, cases=[], errors=[])
  for size in (("small", "sparse") if args.size == "both" else (args.size,)):
    with tempfile.TemporaryDirectory() as tmp:
      run(Path(tmp), args, size, report)
  if report["errors"]:
    raise SystemExit("CHECK FAILED: " + json.dumps(report["errors"]))
  if not args.reference_only:
    print("PASS: NumPy, frozen anchors, exact grouped output, cache and dispatch counts")


if __name__ == "__main__":
  main()
