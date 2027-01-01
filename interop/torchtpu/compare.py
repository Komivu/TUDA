"""Time two builds of the same kernels against each other and the stock operators.

  python interop/torchtpu/validate.py build /tmp/generic --bench
  python interop/torchtpu/validate.py build /tmp/tuned --bench --tune-db v6e
  python interop/torchtpu/compare.py /tmp/generic /tmp/tuned --backend jax

Everything runs in one process on the same inputs, in rotating order, through
torch.compile. A sample of attention is 20 dependent calls, one of FF2 a single
synchronized call. The FF2 baseline in XLA needs --backend jax.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import torch
import torch_tpu  # noqa: F401

import convrot
import tuda_torch


def report(**fields):
  print(json.dumps(fields, allow_nan=False), flush=True)


def error(actual, ref):
  return ((actual.double() - ref.double()).norm() / ref.double().norm()).item()


def same_bytes(a, b):
  return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def compiled(fn):
  return torch.compile(lambda *xs: fn(*xs), backend="tpu", fullgraph=True, dynamic=False)


def compare(case, inputs, ops, ref, *, calls, rounds, tolerance):
  """ref holds the first rows of the expected output."""
  xs = [x.to("tpu") for x in inputs]
  fns, outputs = {}, {}
  for name, op in ops.items():
    eager = op(*xs).cpu()
    fns[name] = compiled(op)
    outputs[name] = fns[name](*xs).cpu()
    if name in ("first", "second") and not same_bytes(eager, outputs[name]):
      raise AssertionError(f"{case}/{name}: compiled and eager outputs differ")
    rel = error(outputs[name][..., :ref.shape[-2], :], ref)
    report(case=case, op=name, relative_l2=rel)
    if not rel < tolerance:
      raise AssertionError((case, name, rel))
  report(case=case, second_vs_first_l2=error(outputs["second"], outputs["first"]))

  def measure(fn):
    x, *rest = xs
    start = time.perf_counter()
    for _ in range(calls):
      x = fn(x, *rest)
    torch.accelerator.synchronize()
    return (time.perf_counter() - start) * 1e3 / calls

  torch.accelerator.synchronize()
  for fn in fns.values():
    for _ in range(3):
      measure(fn)
  order, samples = list(fns), {name: [] for name in fns}
  for i in range(rounds):
    k = i % len(order)
    for name in order[k:] + order[:k]:
      samples[name].append(measure(fns[name]))
  for name, ms in samples.items():
    report(case=case, op=name, calls=calls, median_ms=statistics.median(ms),
           p95_ms=sorted(ms)[math.ceil(0.95 * rounds) - 1], samples_ms=ms)


@torch.no_grad()
def main():
  parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  parser.add_argument("first", type=Path)
  parser.add_argument("second", type=Path)
  parser.add_argument("--backend", choices=["jax", "stablehlo"], default="jax")
  args = parser.parse_args()
  report(device=torch.tpu.get_device_properties().name, backend=args.backend)

  def ops(stem):
    return {name: tuda_torch.torch_op(directory / f"{stem}.mlir", backend=args.backend)
            for name, directory in (("first", args.first), ("second", args.second))}

  torch.manual_seed(123)
  sdpa = torch.nn.functional.scaled_dot_product_attention
  q, k, v = [torch.randn(1, 24, 4096, 128).bfloat16() for _ in range(3)]
  compare("attention", (q, k, v), {**ops("flash_attention_dit"), "SDPA": sdpa},
          sdpa(q[:, :, :32].double(), k.double(), v.double()), calls=20, rounds=33, tolerance=0.01)

  torch.manual_seed(123)
  rotation = torch.ones(1, 1)
  for _ in range(8):
    rotation = torch.kron(rotation, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
  rotation = (rotation / 16).bfloat16()
  x = torch.randn(4096, 12288).bfloat16()
  x[0].zero_()
  x[1::16, 0] = 32  # outliers
  w = torch.randint(-127, 128, (3072, 12288), dtype=torch.int8)
  scale = (torch.rand(1, 3072) + 0.5) / (32 * math.sqrt(12288))
  fns = ops("ff2")
  if args.backend == "jax":
    fns["XLA"] = convrot.xla_op()
  compare("ff2", (x, w, scale, rotation), fns, convrot.reference(x[:32], w, scale, rotation),
          calls=1, rounds=66, tolerance=0.002)


if __name__ == "__main__":
  main()
