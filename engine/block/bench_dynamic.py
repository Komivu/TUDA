# One DiT block at changing token counts on one TPU chip: one program per
# bucket with the count given at run time (dit_block_graph built against
# build_block.sh DB_DYN=1), against one static program per count.
#
#   python3 bench_dynamic.py OUT.jsonl dyn:4096:DIR [dyn:2048:DIR] static:4096:DIR ...
#
# Each DIR holds build_block.sh's kernels and dit_block_graph's program
# (dit_block_dyn.stablehlo.mlir or dit_block.stablehlo.mlir). Every result is
# one JSON line appended to OUT as soon as it is measured; a rerun skips the
# lines already there (the TPU may go away mid-run).
#
# Records:
#   compile.<kind>.<S>   XLA compile of that program, seconds (the kernels'
#                        tuda-cc build is separate, on the host)
#   dyn.<S>.n<n>         the bucket-S program at token count n: first call
#                        after the compile or after another n (first_ms), the
#                        steady time (ms), and err, the relative L2 error of
#                        its first n rows against reference.py's TUDA block on
#                        n tokens
#   static.<S>           the static program on exactly S tokens: first call,
#                        steady time and the same err
import json
import os
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as R  # noqa: E402

OUT = sys.argv[1]
PROGS = [a.split(":", 2) for a in sys.argv[2:]]
NS = [int(x) for x in os.environ.get(
    "BENCH_N", "512,1000,1024,1536,2048,2500,3072,3600,4096").split(",")]
L, H, F = 512, 24, 12288
C = H * R.D
SMAX = max(int(s) for _, s, _ in PROGS)
dev = jax.devices()[0]
done = set()
if os.path.exists(OUT):
  for line in open(OUT):
    try:
      done.add(json.loads(line)["name"])
    except Exception:
      pass


def emit(rec):
  print(json.dumps(rec), flush=True)
  with open(OUT, "a") as f:
    f.write(json.dumps(rec) + "\n")
    f.flush()
    os.fsync(f.fileno())
  done.add(rec["name"])


def run(name, body):
  if name in done:
    return
  try:
    rec = dict(name=name, device=dev.device_kind, **body())
  except Exception as e:
    traceback.print_exc()
    rec = dict(name=name, error=str(e)[-800:])
  emit(rec)


def compile_text(path):
  backend = xla_bridge.get_backend()
  with jmlir.make_ir_context():
    module = ir.Module.parse(open(path).read())
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    return compiler.backend_compile_and_load(backend, module, xc.DeviceList((dev,)), opts, [])


def call(exe, xs):
  return exe.execute_sharded(list(xs)).disassemble_into_single_device_arrays()[0][0]


def timed(exe, xs, n=10, reps=3):
  t0 = time.perf_counter()
  out = jax.block_until_ready(call(exe, xs))
  first = (time.perf_counter() - t0) * 1e3
  best = 1e9
  for _ in range(reps):
    t0 = time.perf_counter()
    for _ in range(n):
      r = call(exe, xs)
    jax.block_until_ready(r)
    best = min(best, (time.perf_counter() - t0) / n)
  return first, best * 1e3, out


def rel(a, b):
  a = jnp.asarray(a, jnp.float32)
  b = jnp.asarray(b, jnp.float32)
  return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


# ------------------------------------------------------------------ inputs
print("device:", dev.device_kind, flush=True)
p = R.make_params(0, C, F)
q = jax.jit(R.quantize)(p)
x_all, ctx, temb = R.make_inputs(0, SMAX, L, C)
kv = jax.jit(R.text_kv)(p, ctx)
freqs_all = R.rope_freqs_1d(SMAX)


def inputs(n, rows):
  """The graph's arguments for the first n tokens in arrays of `rows` rows
  (rows past n zero)."""
  x = x_all[:, :n]
  f = freqs_all[:, :, :n]
  args = R.graph_inputs(p, q, x, kv, temb, f)
  if rows > n:
    pad = lambda a: jnp.pad(a, ((0, rows - n), (0, 0)))
    for i, name in enumerate(R.INPUT_NAMES):
      if name in ("x", "cos", "sin"):
        args[i] = pad(args[i])
  return [jax.device_put(a, dev) for a in args]


_ref = {}


def reference(n):
  if n not in _ref:
    args = inputs(n, n)
    _ref[n] = jax.block_until_ready(jax.jit(lambda *a: R.tuda_block(*a, H=H))(*args))
  return _ref[n]


# -------------------------------------------------------------- the runs
for kind, s, d in PROGS:
  s = int(s)
  path = os.path.join(d, "dit_block_dyn.stablehlo.mlir" if kind == "dyn"
                      else "dit_block.stablehlo.mlir")
  names = ([f"dyn.{s}.n{n}" for n in NS if n <= s] if kind == "dyn" else [f"static.{s}"])
  if f"compile.{kind}.{s}" in done and all(nm in done for nm in names):
    continue
  t0 = time.perf_counter()
  exe = compile_text(path)
  compile_s = time.perf_counter() - t0
  run(f"compile.{kind}.{s}", lambda: dict(compile_s=compile_s))
  if kind == "dyn":
    for n in NS:
      if n > s:
        continue

      def body(n=n):
        xs = [jax.device_put(jnp.asarray(n, jnp.int32), dev)] + inputs(n, s)
        first, ms, out = timed(exe, xs)
        return dict(n=n, bucket=s, first_ms=first, ms=ms,
                    finite=bool(jnp.isfinite(out[:n]).all()),
                    err=rel(out[:n], reference(n)))
      run(f"dyn.{s}.n{n}", body)
  else:
    def body():
      first, ms, out = timed(exe, inputs(s, s))
      return dict(n=s, first_ms=first, ms=ms, err=rel(out, reference(s)))
    run(f"static.{s}", body)
  del exe
print("done", flush=True)
