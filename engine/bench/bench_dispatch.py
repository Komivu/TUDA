#!/usr/bin/env python3
"""Time JAX dispatch of the original tuda-engine attn --kind dense --emit-mlir graph.

  python engine/bench/bench_dispatch.py module.mlir --iters 100 --warmup 10 --depth 8 --rounds 5

One invocation runs the entire module. --calls K expects K attention calls
already chained in that module; it does not add K Python calls. Timings include
dispatch, waiting and output release, but not compilation or host transfers.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time


def graph_shape(module, calls):
  """Reject wrong graphs before handing raw buffers to the loaded executable."""
  from jax._src.lib.mlir import ir

  fn = module.body.operations[0]
  if fn.name.value != "main" or len(fn.type.inputs) != 3:
    raise ValueError("expected @main(q, k, v)")
  ty = ir.RankedTensorType(fn.type.inputs[0])
  shape = tuple(ty.shape)
  if (len(shape) != 4 or min(shape) <= 0 or shape[-1] != 128 or str(ty.element_type) != "bf16"
      or list(fn.type.inputs) != [ty] * 3 or list(fn.type.results) != [ty]):
    raise ValueError("expected three identically shaped bf16[B,H,S,128] inputs and one such output")
  block = fn.entry_block
  q, k, v = block.arguments
  ops = list(block.operations)
  if len(ops) != calls + 1:
    raise ValueError(f"--calls {calls} does not match the emitted module")
  for op in ops[:-1]:
    if (op.operation.name != "stablehlo.custom_call"
        or ir.StringAttr(op.attributes["call_target_name"]).value != "tpu_custom_call"
        or list(op.operands) != [q, k, v] or len(op.results) != 1 or op.result.type != ty):
      raise ValueError("expected a chain q = tpu_custom_call(q, k, v)")
    q = op.result
  if ops[-1].operation.name != "func.return" or list(ops[-1].operands) != [q]:
    raise ValueError("expected the final attention result")
  return shape


PATTERNS = ("walk", "mixed", "periodic")


def host_inputs(shape, pattern="walk"):
  """Q, K, V as in tuda::bench::DenseInput (dispatch.h), which describes the patterns."""
  import numpy as np
  from ml_dtypes import bfloat16

  # Match C++ uint32 wraparound. All values are exactly representable in BF16.
  i = np.arange(math.prod(shape), dtype=np.uint32).reshape(shape)
  if pattern == "walk":
    x = i * np.uint32(0x9e3779b9)
    x ^= x >> 16
    x *= np.uint32(0x85ebca6b)
    x ^= x >> 13
    x *= np.uint32(0xc2b2ae35)
    x ^= x >> 16
    k = np.where(x & 1, np.float32(1.0625), np.float32(-1.0625)).astype(bfloat16)
    return [np.roll(k, -17, axis=2), k, np.roll(k, -1, axis=2)]
  tensors = []
  for j in range(3):
    if pattern == "mixed":
      x = (3 * i + j + 1) * np.uint32(0x9e3779b9)
      x ^= x >> 16
    elif pattern == "periodic":
      x = (3 + 2 * j) * (i % 31) + 7 * j
    else:
      raise ValueError(f"invalid input pattern {pattern}")
    tensors.append((((x % 31).astype(np.float32) - 15) / 16).astype(bfloat16))
  return tensors


def fingerprint(raw):
  """FNV-1a over little-endian BF16 words, as tuda::bench::Fingerprint."""
  import numpy as np

  digest = 0xcbf29ce484222325
  for byte in raw.view(np.uint16).astype("<u2", copy=False).tobytes():
    digest = ((digest ^ byte) * 0x100000001b3) & 0xffffffffffffffff
  return f"{digest:016x}"


def validate(inputs, result, calls):
  """Compare with NumPy. Also report how far the reference is from two wrong
  answers, one call fewer and mean(V): a check cannot tell apart what lies
  within its own tolerance."""
  import numpy as np
  from ml_dtypes import bfloat16

  q, k, v = [x.astype(np.float32) for x in inputs]
  # Bound host scratch space for long sequences; round at kernel boundaries.
  for _ in range(calls):
    previous = q.copy()
    for b, h in np.ndindex(q.shape[:2]):
      for start in range(0, q.shape[2], 256):
        rows = q[b, h, start:start + 256]
        scores = rows @ k[b, h].T / np.float32(math.sqrt(q.shape[-1]))
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        rows[:] = ((p @ v[b, h]) / p.sum(axis=-1, keepdims=True)).astype(bfloat16)
  raw = np.asarray(result)
  if raw.shape != q.shape or raw.dtype != bfloat16 or not np.isfinite(raw).all():
    raise ValueError("unexpected output shape, dtype or non-finite value")
  got = raw.astype(np.float32)
  err = got - q
  max_err = float(np.max(np.abs(err)))
  reference_rms = float(np.sqrt(np.mean(q * q, dtype=np.float64)))
  norm = max(float(np.linalg.norm(q)), 1e-30)
  rel_l2 = float(np.linalg.norm(err)) / norm
  fewer_calls = float(np.linalg.norm(previous - q)) / norm
  mean_v = float(np.linalg.norm(v.mean(axis=2, keepdims=True) - q)) / norm
  if max_err > .01 or rel_l2 > .10:
    raise ValueError(f"NumPy mismatch: max_abs_err={max_err}, rel_l2={rel_l2}, "
                     f"reference_rms={reference_rms}")
  return dict(max_abs_err=max_err, rel_l2=rel_l2, reference_rms=reference_rms,
              rel_l2_one_call_fewer=fewer_calls, rel_l2_mean_v=mean_v,
              counts_calls=min(fewer_calls, mean_v) > .20,
              output_sum=float(got.sum(dtype=np.float64)),
              output_max_abs=float(np.abs(got).max()), bf16_fnv1a64=fingerprint(raw))


def time_round(submit, iters, depth):
  samples = []
  elapsed_ns = 0
  for start in range(0, iters, depth):
    count = min(depth, iters - start)
    t0 = time.perf_counter_ns()
    if count == 1:
      submit().block_until_ready()
    else:
      # Keep every result alive until the entire group has been submitted and drained.
      pending = [submit() for _ in range(count)]
      for i in range(count):
        pending[i].block_until_ready()
      del pending
    ns = time.perf_counter_ns() - t0
    elapsed_ns += ns
    samples.append(ns / count / 1000)
  return elapsed_ns, samples


def measure(submit, args):
  modes = {"sync": 1, "grouped": args.depth}
  rounds = {name: [] for name in modes}
  for depth in modes.values():
    time_round(submit, args.warmup, depth)
  for r in range(args.rounds):
    for name in (reversed(modes) if r % 2 else modes):
      rounds[name].append(time_round(submit, args.iters, modes[name]))
  summary = {}
  for name, depth in modes.items():
    times = [ns for ns, _ in rounds[name]]
    samples = sorted(t for _, group in rounds[name] for t in group)
    per_call = [ns / 1000 / args.iters / args.calls for ns in times]
    summary[name] = dict(
        depth=depth, sample_count=len(samples), median_us=statistics.median(samples),
        p95_us=samples[math.ceil(.95 * len(samples)) - 1],
        invocations_per_second=1e9 * args.iters * args.rounds / sum(times),
        round_us_per_call=per_call, median_round_us_per_call=statistics.median(per_call))
  return summary


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("module", type=Path)
  parser.add_argument("--iters", type=int, default=100, help="invocations per mode per round")
  parser.add_argument("--warmup", type=int, default=10)
  parser.add_argument("--depth", type=int, default=8, help="maximum outstanding invocations per group")
  parser.add_argument("--rounds", type=int, default=5)
  parser.add_argument("--calls", type=int, default=1, help="chained attention kernels in one invocation")
  parser.add_argument("--input-pattern", choices=PATTERNS, default="walk",
                      help="deterministic BF16 inputs, see host_inputs")
  args = parser.parse_args()
  if min(args.iters, args.depth, args.rounds, args.calls) < 1 or args.warmup < 0:
    parser.error("iters, depth, rounds and calls must be positive; warmup must be nonnegative")

  import jax
  import jaxlib
  from jax._src import compiler, xla_bridge
  from jax._src.interpreters import mlir as jmlir
  from jax._src.lib import _jax as xc
  from jax._src.lib.mlir import ir

  source = args.module.read_bytes()
  with jmlir.make_ir_context():
    module = ir.Module.parse(source)
    shape = graph_shape(module, args.calls)
    backend = xla_bridge.get_backend()
    if backend.platform != "tpu":
      parser.error("run on a TPU host with the TPU backend selected (JAX_PLATFORMS=tpu)")
    dev = jax.local_devices()[0]
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    t0 = time.perf_counter_ns()
    exe = compiler.backend_compile_and_load(backend, module, xc.DeviceList((dev,)), opts, [])
    compile_ms = (time.perf_counter_ns() - t0) / 1e6

  host = host_inputs(shape, args.input_pattern)
  inputs = jax.block_until_ready(jax.device_put(host, dev))

  def submit():
    return exe.execute_sharded(inputs).disassemble_into_single_device_arrays()[0][0]

  checked = validate(host, submit().block_until_ready(), args.calls)
  if args.input_pattern == "walk":
    if not checked["counts_calls"]:
      raise ValueError(f"the reference cannot tell {args.calls} calls from fewer: {checked}")
    if args.calls == 1:
      # The walk picks one row almost exclusively. Check a soft softmax too.
      soft = host_inputs(shape, "mixed")
      out = exe.execute_sharded(jax.block_until_ready(jax.device_put(soft, dev)))
      out = out.disassemble_into_single_device_arrays()[0][0].block_until_ready()
      checked["mixed_rel_l2"] = validate(soft, out, 1)["rel_l2"]
  stats = measure(submit, args)
  print(json.dumps(dict(
      runner="jax", jax=jax.__version__, jaxlib=jaxlib.__version__, device=dev.device_kind,
      platform_version=backend.platform_version, module_sha256=hashlib.sha256(source).hexdigest(),
      input_pattern=args.input_pattern, dtype="bf16",
      shape=shape, calls=args.calls, iters=args.iters, warmup=args.warmup, rounds=args.rounds,
      compile_ms=compile_ms, sample_unit="group wall us / invocations in group", **checked, **stats),
      allow_nan=False))


if __name__ == "__main__":
  main()
