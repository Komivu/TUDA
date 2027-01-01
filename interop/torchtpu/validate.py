"""Build on Linux; run the same artifacts with either TorchTPU adapter.

  python interop/torchtpu/validate.py build /tmp/kernels --bench
  python interop/torchtpu/validate.py check /tmp/kernels --backend jax
  python interop/torchtpu/validate.py run /tmp/kernels --backend stablehlo --bench
"""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import tuda_torch

ROOT = Path(__file__).resolve().parents[2]


def report(**fields):
  print(json.dumps(fields, allow_nan=False), flush=True)


def build(args):
  args.directory.mkdir(parents=True, exist_ok=True)

  def compile_one(src, kernel, operands, results, *, flags=(), level=2, stem=None, tuned=False):
    path = args.directory / f"{stem or kernel}.mlir"
    config = args.directory / f"{stem or kernel}.json"
    cmd = [args.cc, ROOT / src, "-k", kernel, "--kernel-opt", str(level), *flags, "-o", path]
    if tuned:
      cmd += ["--write-config", config]
    for kind, specs in (("--operand", operands), ("--result", results)):
      for spec in specs:
        cmd.extend([kind, spec])
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    elapsed = time.perf_counter() - start
    tuda_torch.load(path)
    if tuned and json.loads(config.read_text())["kernels"][0]["tune_source"] != "tune_db":
      raise ValueError(f"{args.tune_db} has no entry for {kernel}")
    report(artifact=path.name, build_ms=1000 * elapsed, size=path.stat().st_size)

  vec = "f32[32,128]"
  compile_one("examples/vector_add/vector_add_kernel.cpp", "vector_add", [vec] * 2, [vec])
  src = "examples/flash_attention/flash_attention_bwd_kernel.cpp"
  q, kv = "f32[2,2,256,128]", "f32[2,2,512,128]"
  inputs = [q, kv, kv]
  compile_one(src, "_flash_attention_kernel", inputs, [q] * 3)
  compile_one(src, "_flash_attention_dkv_kernel", inputs + [q] * 4, [kv] * 2)
  compile_one(src, "_flash_attention_dq_kernel", inputs + [q] * 4, [q])
  if args.bench:
    gate = "f32[32768,512]"
    for level in (0, 2):
      compile_one("test/tpu/optimizer/naive.cpp", "stream_gate__naive", [gate] * 2, [gate],
                  level=level, stem=f"gate{level}")
    vmem = ["-Xpack", "--vmem-limit-bytes", "-Xpack", "104857600"]
    if args.tune_db:
      attn_tiles = ["-DFA_B=1", "-DFA_H=24", "-DFA_S=4096", "--tune-db", args.tune_db]
      ff2_tiles = ["-DGM_M=4096", "-DGM_N=3072", "--tune-db", args.tune_db]
    else:
      attn_tiles = ["-DFA_BQ=2048", "-DFA_NQ=2", "-DTUDA_MAX_BLOCK_BYTES=104857600"]
      ff2_tiles = ["-DGM_KC=12288", "-DGM_NBUF=2"]
    attn = "bf16[1,24,4096,128]"
    compile_one("engine/flash_attention_dit_kernel.cpp", "flash_attention_dit", [attn] * 3, [attn],
                flags=attn_tiles + vmem, tuned=bool(args.tune_db))
    # Separate benchmark in convrot.py: FF2 has a different output shape
    # and cannot be timed in the dependent chains below.
    compile_one("engine/w8a8_convrot_gemm_kernel.cpp", "w8a8_convrot_gemm",
                ["bf16[4096,12288]", "s8[3072,12288]", "f32[1,3072]", "bf16[256,256]"],
                ["bf16[4096,3072]"], stem="ff2",
                flags=["-DGM_K=12288", "-DTUDA_MAX_BLOCK_BYTES=104857600", *ff2_tiles, *vmem],
                tuned=bool(args.tune_db))


def check(args):
  """Check real TorchTPU registration and tensor contracts without a device."""
  import torch
  import torch_tpu  # noqa: F401

  paths = sorted(args.directory.glob("*.mlir"))
  if not paths:
    raise ValueError(f"no modules in {args.directory}")
  for path in paths:
    kernel = tuda_torch.load(path)
    name = kernel.versioned_name(f"tuda_check::{path.stem}", backend=args.backend)
    op = tuda_torch.torch_op(kernel, name, backend=args.backend)
    xs = tuple(torch.empty(shape, dtype=getattr(torch, dt), device="meta") for shape, dt in kernel.operands)
    output = op(*xs)
    outputs = output if isinstance(output, tuple) else (output,)
    if (len(outputs) != len(kernel.results) or
        any(t.shape != s or t.dtype != getattr(torch, d) for t, (s, d) in zip(outputs, kernel.results))):
      raise AssertionError((outputs, kernel.results))

    class Wrapped(torch.nn.Module):
      def forward(self, *inputs):
        return op(*inputs)

    graph = torch.export.export(Wrapped(), xs, strict=True).graph
    target = getattr(torch.ops.tuda_check, name.split("::")[1]).default
    if sum(node.target == target for node in graph.nodes) != 1:
      raise AssertionError(graph)
    if args.backend == "jax":
      verifier = torch.tpu.pallas.verifier
      result = verifier.verify(op, xs, mode=verifier.VerificationMode.STATIC)
      result.raise_for_errors()
      report(artifact=path.name, verification=result.summary())
    else:
      report(artifact=path.name, export="passed")
  report(passed=True, jax_loaded="jax" in sys.modules)


def run(args):
  import torch
  import torch_tpu  # noqa: F401

  torch.manual_seed(123)
  torch.set_num_threads(min(8, os.cpu_count() or 1))
  props = torch.tpu.get_device_properties()
  report(device=props.name, adapter=args.backend, torch=torch.__version__,
         torch_tpu=importlib.metadata.version("torch_tpu"), libtpu=importlib.metadata.version("libtpu"))

  def op(stem):
    kernel = tuda_torch.load(args.directory / f"{stem}.mlir")
    name = kernel.versioned_name(f"tuda_check::{stem}", backend=args.backend)
    return tuda_torch.torch_op(kernel, name, backend=args.backend)

  def compiled(fn):
    return torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)

  def error(actual, ref):
    got = actual.detach().cpu()
    if got.shape != ref.shape:
      raise AssertionError((got.shape, ref.shape))
    return ((got.double() - ref).norm() / ref.norm().clamp_min(1e-12)).item()

  # Repeat the first pair after different data to catch stale output buffers.
  add = op("vector_add")
  x, y = [torch.randint(-50, 51, (32, 128)).float() for _ in range(2)]
  for fn in (add, compiled(lambda a, b: add(a, b))):
    for a, b in [(x, y), (x, -y), (x, y)]:
      torch.testing.assert_close(fn(a.to("tpu"), b.to("tpu")).cpu(), a + b, rtol=0, atol=0)
  report(vector_add="exact", modes=["eager", "fullgraph"], calls=6)

  # The forward op returns softmax statistics as private residuals. Only
  # its first output participates in the loss. See flash_attention_bwd_kernel.cpp.
  forward = op("_flash_attention_kernel")
  dq, dkv = op("_flash_attention_dq_kernel"), op("_flash_attention_dkv_kernel")

  def backward(inputs, outputs, grads):
    o, l, m = outputs
    do = grads[0].contiguous()
    di = (o * do).sum(-1, keepdim=True).expand_as(o).contiguous()
    xs = (*inputs, l, m, do, di)
    return dq(*xs), *dkv(*xs)

  tuda_torch.register_backward(forward, backward)
  q, k, v = [torch.randn(2, 2, rows, 128) * 0.25 for rows in (256, 512, 512)]
  grad = torch.randn_like(q)
  inputs = [x.double().requires_grad_() for x in (q, k, v)]
  ref = torch.nn.functional.scaled_dot_product_attention(*inputs, is_causal=True, scale=1.0)
  refs = [ref.detach(), *torch.autograd.grad(ref, inputs, grad.double())]
  for mode, fn in [("eager", forward), ("fullgraph", compiled(lambda q, k, v: forward(q, k, v)))]:
    xs = [x.to("tpu").requires_grad_() for x in (q, k, v)]
    out = fn(*xs)[0]
    got = [out, *torch.autograd.grad(out, xs, grad.to("tpu"))]
    errors = {n: error(a, b) for n, a, b in zip(("out", "dq", "dk", "dv"), got, refs)}
    report(causal=mode, relative_l2=errors)
    if not all(e < 0.005 for e in errors.values()):
      raise AssertionError(errors)

  if args.bench:
    benchmark(args, torch, op, compiled, error)
  report(passed=True, jax_loaded="jax" in sys.modules)


def benchmark(args, torch, op, compiled, error):
  # Wall time, including dispatch. One sync per chain. No data transfer
  # in the timed region. Interleave after one first call and two warm-ups.
  def measure(label, functions, xs, reference, rows, tolerance):
    inputs = [x.to("tpu") for x in xs]
    torch.accelerator.synchronize()
    outputs = {}
    times = {name: [] for name in functions}

    def chain(fn, count):
      x, *rest = inputs
      start = time.perf_counter()
      for _ in range(count):
        x = fn(x, *rest)
      torch.accelerator.synchronize()
      return x, (time.perf_counter() - start) * 1e3 / count

    for name, fn in functions.items():
      result, first = chain(fn, 1)
      outputs[name] = result.cpu()
      torch.testing.assert_close(result.shape, xs[0].shape)
      if result.dtype != xs[0].dtype:
        raise AssertionError(result.dtype)
      rel = error(outputs[name][..., :rows, :], reference)
      report(case=label, op=name, first_ms=first, relative_l2=rel)
      if not rel < tolerance:
        raise AssertionError((name, rel))
      chain(fn, 2)
    if "TUDA.compile" in outputs:
      if not torch.equal(outputs["TUDA"].view(torch.uint8), outputs["TUDA.compile"].view(torch.uint8)):
        raise AssertionError("compiled TUDA differs from eager; check operator identity and graph cache")
    if "level0" in outputs:
      if not torch.equal(outputs["level0"].view(torch.uint8), outputs["level2"].view(torch.uint8)):
        raise AssertionError("optimization changed the output bytes")
    for i in range(args.rounds):
      names = list(functions)
      for name in names[i % len(names):] + names[:i % len(names)]:
        _, ms = chain(functions[name], args.calls)
        times[name].append(ms)
    for name, ts in times.items():
      report(case=label, op=name, calls=args.calls, median_ms=statistics.median(ts),
             p95_ms=sorted(ts)[math.ceil(0.95 * len(ts)) - 1], rounds_ms=ts)

  def gate(x, y):
    return torch.nn.functional.silu(x) * y + x

  x, y = [torch.randn(32768, 512) * 0.25 for _ in range(2)]
  measure("gate", {"level0": op("gate0"), "level2": op("gate2"), "torch.compile": compiled(gate)},
          (x, y), gate(x.double(), y.double()), 32768, 1e-5)

  def sdpa(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)

  q, k, v = [torch.randn(1, 24, 4096, 128).bfloat16() for _ in range(3)]
  attn = op("flash_attention_dit")
  measure("attention", {"TUDA": attn, "SDPA": sdpa, "TUDA.compile": compiled(lambda q, k, v: attn(q, k, v)),
                        "SDPA.compile": compiled(sdpa)}, (q, k, v),
          sdpa(q[:, :, :32].double(), k.double(), v.double()), 32, 0.01)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("action", choices=["build", "check", "run"])
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cc", default=os.environ.get("TUDA_CC", ROOT / "build/compiler/tuda-cc/tuda-cc"))
  parser.add_argument("--backend", choices=["jax", "stablehlo"], default="jax")
  parser.add_argument("--bench", action="store_true")
  parser.add_argument("--tune-db", help="build: take the attention and FF2 tiles from v5e, v6e or a DB file")
  parser.add_argument("--rounds", type=int, default=21)
  parser.add_argument("--calls", type=int, default=20)
  options = parser.parse_args()
  if min(options.calls, options.rounds) < 1:
    parser.error("--calls and --rounds must be positive")
  {"build": build, "check": check, "run": run}[options.action](options)
