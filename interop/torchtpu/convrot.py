"""An inference-only FF2 with a shape fallback and an optional W8A8 baseline.

See README.md for the tuda-cc command. The weights are already rotated and
quantized. Both implementations rotate x and dynamically quantize each row.
"""
import argparse
import importlib.metadata
import json
import math
import statistics
import sys
import time

import torch
import torch_tpu  # noqa: F401

import tuda_torch


def fallback(x, wq, scale, rotation):
  # bf16 inputs, float32 accumulator. Do not round the rotated rows to bf16.
  r = torch.mm(x.reshape(-1, 256), rotation, out_dtype=torch.float32).view_as(x)
  amax = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
  xq = (r * (127.0 / amax)).round().to(torch.int8)
  # The 0.3.0 wheel does not implement aten::_int_mm. All int8 values
  # fit in bf16, and 1024 * 128**2 <= 2**24: each chunk's partial sums
  # are exact in float32. Accumulate chunks as int32, not float32.
  acc = sum(torch.mm(a.bfloat16(), b.t().bfloat16(), out_dtype=torch.float32).int()
            for a, b in zip(xq.split(1024, 1), wq.split(1024, 1)))
  return (acc.float() * (amax * (1.0 / 127.0)) * scale).bfloat16()


def xla_op():
  """Same rotation, int8 dot and int32 accumulator, without a custom kernel."""
  import jax
  import jax.numpy as jnp

  def ff2(x: jax.Array, wq: jax.Array, scale: jax.Array, rotation: jax.Array) -> jax.Array:
    r = jnp.matmul(x.reshape(-1, 256), rotation, preferred_element_type=jnp.float32).reshape(x.shape)
    amax = jnp.maximum(jnp.abs(r).max(axis=1, keepdims=True), 1e-12)
    xq = jnp.round(r * (127.0 / amax)).astype(jnp.int8)
    acc = jnp.matmul(xq, wq.T, preferred_element_type=jnp.int32)
    return (acc.astype(jnp.float32) * (amax * (1.0 / 127.0)) * scale).astype(jnp.bfloat16)

  return torch.tpu.pallas.jax_op("tuda_check::xla_ff2", ff2)


class ConvRotFF2(torch.nn.Module):
  """Use the fixed kernel for its bucket, TorchTPU ops for other row counts."""
  def __init__(self, op, rows, wq, scale, rotation):
    super().__init__()
    self.op, self.rows = op, rows
    self.register_buffer("wq", wq)
    self.register_buffer("scale", scale)
    self.register_buffer("rotation", rotation)

  def forward(self, x):
    fn = self.op if x.shape[0] == self.rows else fallback
    return fn(x, self.wq, self.scale, self.rotation)


def reference(x, wq, scale, rotation):
  # One group per rotation. Float64 represents every integer product and
  # partial sum of this int8 dot exactly.
  r = (x.reshape(-1, 256).float() @ rotation.float()).view_as(x)
  amax = r.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
  xq = (r * (127.0 / amax)).round().double()
  return ((xq @ wq.double().t()).float() * (amax * (1.0 / 127.0)) * scale).bfloat16()


@torch.no_grad()
def benchmark(args):
  torch.manual_seed(123)
  kernel = tuda_torch.load(args.path)
  op = tuda_torch.torch_op(kernel, backend=args.backend)
  m, k = kernel.operands[0][0]
  n, _ = kernel.operands[1][0]
  rotation = torch.ones(1, 1)
  for _ in range(8):
    rotation = torch.kron(rotation, torch.tensor([[1., 1.], [1., -1.]]))
  rotation = (rotation / 16).bfloat16()
  # Synthetic post-packing operands. Include a zero row and activation spikes.
  x = torch.randn(m, k).bfloat16()
  x[0].zero_()
  x[1::16, 0] = 32
  wq = torch.randint(-127, 128, (n, k), dtype=torch.int8)
  scale = (torch.rand(1, n) + 0.5) / (32 * math.sqrt(k))
  ref = reference(x[:32], wq, scale, rotation)
  device_x = x.to("tpu")
  params = [v.to("tpu") for v in (wq, scale, rotation)]
  model = ConvRotFF2(op, m, *params)
  methods = {"TUDA": model, "TUDA.compile": torch.compile(model, backend="tpu", fullgraph=True, dynamic=False)}
  if args.xla:
    baseline = ConvRotFF2(xla_op(), m, *params)
    methods.update({"XLA": baseline,
                    "XLA.compile": torch.compile(baseline, backend="tpu", fullgraph=True, dynamic=False)})
  print(json.dumps(dict(device=torch.tpu.get_device_properties().name, backend=args.backend,
                        torch=torch.__version__, torch_tpu=importlib.metadata.version("torch_tpu"),
                        libtpu=importlib.metadata.version("libtpu"), m=m, k=k, n=n)), flush=True)

  def timed(fn):
    start = time.perf_counter()
    y = fn(device_x)
    torch.accelerator.synchronize()
    return y, (time.perf_counter() - start) * 1000

  def check(y):
    if y.dtype != torch.bfloat16 or y.shape != (32, n):
      raise AssertionError((y.dtype, y.shape))
    err = ((y.cpu().float() - ref.float()).norm() / ref.float().norm()).item()
    if not err < 0.002:
      raise AssertionError(err)
    return err

  torch.accelerator.synchronize()
  stats = {}
  outputs = {}
  for name, fn in methods.items():
    out, first = timed(fn)
    outputs[name] = out.cpu()
    err = check(outputs[name][:32])
    del out
    for _ in range(3):
      timed(fn)
    torch.accelerator.reset_peak_memory_stats()
    allocated = torch.accelerator.memory_allocated()
    timed(fn)
    peak = torch.accelerator.max_memory_allocated() - allocated
    stats[name] = dict(first_ms=first, rel_l2_32=err, peak_delta_bytes=peak, samples_ms=[])

  for i in range(args.rounds):
    order = list(methods)
    for name in order[i % len(order):] + order[:i % len(order)]:
      stats[name]["samples_ms"].append(timed(methods[name])[1])

  for name, stat in stats.items():
    ts = stat["samples_ms"]
    err = ((outputs[name].float() - outputs["TUDA"].float()).norm() / outputs["TUDA"].float().norm()).item()
    if not err < 0.002:
      raise AssertionError((name, err))
    print(json.dumps(dict(op=name, median_ms=statistics.median(ts), p95_ms=sorted(ts)[math.ceil(.95*len(ts))-1],
                          rel_l2_full_vs_tuda=err, **stat), allow_nan=False), flush=True)
  print(json.dumps(dict(fallback_rows=32, rel_l2=check(model(device_x[:32])),
                        compiled_rel_l2=check(methods["TUDA.compile"](device_x[:32])),
                        jax_loaded="jax" in sys.modules)), flush=True)


if __name__ == "__main__":
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("path")
  p.add_argument("--backend", choices=["jax", "stablehlo"], default="jax")
  p.add_argument("--rounds", type=int, default=41)
  p.add_argument("--xla", action="store_true", help="compare with the same math in JAX through jax_op")
  args = p.parse_args()
  if args.rounds < 1:
    p.error("rounds must be positive")
  benchmark(args)
