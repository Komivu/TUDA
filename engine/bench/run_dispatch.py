#!/usr/bin/env python3
"""Matched C++/JAX PJRT dispatch benchmark. Run sequentially on one TPU.

Use an isolated directory containing the dense flash_attention_dit bundle.
Example from repo root:
  python engine/bench/run_dispatch.py --bundle /tmp/dense --out /tmp/results.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--engine", type=Path, default=Path("build/engine/tuda-engine"))
  p.add_argument("--bundle", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--iters", type=int, default=256)
  p.add_argument("--rounds", type=int, default=12, help="a multiple of 6 balances the --compare-window order")
  p.add_argument("--warmup", type=int, default=32)
  p.add_argument("--depth", type=int, default=8)
  p.add_argument("--calls", type=int, default=8)
  p.add_argument("--compare-window", action="store_true",
                 help="interleave sync, grouped and FIFO window runs for each async mode")
  p.add_argument("--input-pattern", choices=("walk", "mixed", "periodic"), default="walk",
                 help="deterministic BF16 inputs, see host_inputs in bench_dispatch.py")
  args = p.parse_args()
  if not os.environ.get("TUDA_PJRT_PLUGIN"):
    p.error("set TUDA_PJRT_PLUGIN to the libtpu.so used by this Python environment")
  if args.depth < 2 or args.calls < 2 or args.iters < args.depth or args.warmup < 0 or args.rounds < 1:
    p.error("need calls and depth >= 2, iters >= depth, warmup >= 0 and rounds >= 1")
  if args.compare_window and args.iters <= args.depth:
    p.error("--compare-window requires --iters > --depth")
  if args.compare_window and args.rounds % 6:
    print(f"warning: {args.rounds} rounds do not balance the order of the three policies", file=sys.stderr)
  engine = [args.engine.resolve(), "attn", "--kind", "dense", "--bundle", args.bundle.resolve()]
  sizes = ["--warmup", str(args.warmup), "--iters", str(args.iters), "--rounds", str(args.rounds),
           "--input-pattern", args.input_pattern]
  results = {"input_pattern": args.input_pattern, "cpp": {}, "jax": {}}

  def measure(cmd):
    # The process owning the single TPU must exit before the next one opens it.
    text = subprocess.check_output(cmd, text=True)
    return json.loads(text.strip().splitlines()[-1])

  def save():
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".tmp")
    partial.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    partial.replace(args.out)

  with tempfile.TemporaryDirectory() as tmp:
    # Reference runs also validate exact graph wiring and compare against NumPy.
    for calls in (1, args.calls):
      module = Path(tmp) / f"chain-{calls}.mlir"
      subprocess.run(engine + ["--graph-calls", str(calls), "--emit-mlir", module], check=True)
      digest = hashlib.sha256(module.read_bytes()).hexdigest()
      ref = measure([sys.executable, Path(__file__).with_name("bench_dispatch.py"), module,
                     "--calls", str(calls), "--depth", str(args.depth), *sizes])
      if digest != ref["module_sha256"]:
        raise RuntimeError("module changed during measurement")
      results["jax"][str(calls)] = ref
      save()

    def cpp(key, host, graph, depth):
      flags = ["--compare-window"] if args.compare_window and depth > 1 else []
      row = measure(engine + [*flags, "--bench", "--check-output", "--graph-calls", str(graph),
                              "--host-calls", str(host), "--async-depth", str(depth), *sizes])
      expected = results["jax"][str(host * graph)]["bf16_fnv1a64"]
      if row["bf16_fnv1a64"] != expected:
        raise ValueError(f"{key}: C++/JAX fingerprint mismatch: {row['bf16_fnv1a64']} != {expected}")
      jax_platform = results["jax"]["1"]["platform_version"]
      if row["pjrt_platform_version"] != jax_platform:
        raise ValueError(f"TUDA_PJRT_PLUGIN is not JAX's libtpu: {row['pjrt_platform_version']!r} != {jax_platform!r}")
      results["cpp"][key] = row
      print(f"{key}: {row['median_round_us_per_call']:.3f} us per attention", flush=True)
      save()

    cpp("sync", 1, 1, 1)
    max_depth = args.iters - 1 if args.compare_window else args.iters
    for depth in sorted({2, 4, 8, 16, 32, args.depth}):
      if depth <= max_depth:
        cpp(f"depth_{depth}", 1, 1, depth)
    cpp("host_chain", args.calls, 1, 1)
    cpp("graph_chain", 1, args.calls, 1)
    cpp("graph_grouped", 1, args.calls, args.depth)
    cpp("sync_recheck", 1, 1, 1)


if __name__ == "__main__":
  main()
