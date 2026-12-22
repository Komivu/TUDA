# One DiT block on one TPU chip: the TUDA graph (dit_block_graph, 13 kernels
# in one program) against maxdiffusion's WanTransformerBlock, bf16 and qwix
# int8, at 24 heads x 128, MLP 12288, 4096 tokens, 512 cached text tokens.
#
#   PYTHONPATH=<maxdiffusion>/src python3 bench_block.py BLOCK_DIR OUT.jsonl
#
# BLOCK_DIR holds build_block.sh's kernels and dit_block_graph's
# dit_block.stablehlo.mlir. Every result is one JSON line appended to OUT as
# soon as it is measured; a rerun skips the lines already there (the TPU may
# go away mid-run). BENCH_ONLY=name,... runs only those records.
#
# Records:
#   tuda_graph               the whole block, one program
#   tuda_kernel.<i>.<name>   each call alone, on the inputs the graph gives it
#   md_bf16.<blocks>         maxdiffusion, bf16, flash attention with those
#                            flash block sizes (q x kv x kv_compute)
#   md_bf16.part.<branch>    its self-attention / cross-attention / MLP alone
#   md_int8                  maxdiffusion with qwix int8 (as its Wan pipeline
#                            quantizes with quantization=int8)
#   xla_bf16                 reference.wan_block in plain XLA (dot-product
#                            attention), for scale
# Errors: `upd_err` is the relative L2 error of the block's update (out - x)
# against maxdiffusion bf16 with flash attention; `err` of a kernel is against
# reference.py's version of that kernel on the same inputs.
import json
import os
import sys
import time
import traceback

import numpy as np
import jax
import jax.numpy as jnp
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as R  # noqa: E402

BLOCK_DIR, OUT = sys.argv[1:3]
ONLY = [x for x in os.environ.get("BENCH_ONLY", "").split(",") if x]
S, L, H, F = (int(os.environ.get(k, d)) for k, d in
              (("DB_S", 4096), ("DB_L", 512), ("DB_H", 24), ("DB_F", 12288)))
C = H * R.D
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


def want(name):
  return name not in done and (not ONLY or any(name.startswith(o) for o in ONLY))


def timeit(fn, n=20, reps=3):
  jax.block_until_ready(fn())
  best = 1e9
  for _ in range(reps):
    t0 = time.perf_counter()
    for _ in range(n):
      r = fn()
    jax.block_until_ready(r)
    best = min(best, (time.perf_counter() - t0) / n)
  return best * 1e3, r


def rel(a, b):
  a = jnp.asarray(a, jnp.float32)
  b = jnp.asarray(b, jnp.float32)
  return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def tuda_exe(path):
  backend = xla_bridge.get_backend()
  with jmlir.make_ir_context():
    module = ir.Module.parse(open(path).read())
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    return compiler.backend_compile_and_load(backend, module, xc.DeviceList((dev,)), opts, [])


def tuda_call(exe, *xs):
  res = exe.execute_sharded(list(xs)).disassemble_into_single_device_arrays()
  return [r[0] for r in res]


def run(name, body):
  if not want(name):
    return
  try:
    rec = dict(name=name, **body())
  except Exception as e:
    traceback.print_exc()
    rec = dict(name=name, error=str(e)[-800:])
  emit(rec)


# ------------------------------------------------------------------ inputs
print("device:", dev.device_kind, flush=True)
p = R.make_params(0, C, F)
x, ctx, temb = R.make_inputs(0, S, L, C)
freqs = R.rope_freqs_1d(S)
kv = jax.jit(R.text_kv)(p, ctx)
q = jax.jit(R.quantize)(p)
args = [jax.device_put(a, dev) for a in R.graph_inputs(p, q, x, kv, temb, freqs)]
names = []


def _steps(*a):
  st = R.tuda_steps(*a, H=H)
  names[:] = [n for n, _, _ in st]
  return [(xs, out) for _, xs, out in st]


_arrays = jax.jit(_steps)(*args)
steps = [(n, xs, out) for n, (xs, out) in zip(names, _arrays)]
tuda_ref = steps[-1][2]


def update_err(out, base):
  x0 = x.reshape(S, C).astype(jnp.float32)
  return rel(jnp.asarray(out).reshape(S, C).astype(jnp.float32) - x0,
             jnp.asarray(base).reshape(S, C).astype(jnp.float32) - x0)


# ------------------------------------------------------------- maxdiffusion
md_base = None  # maxdiffusion bf16 flash output, the error baseline
try:
  from flax import nnx
  import check_maxdiffusion as CM

  def md_fn(block, ctxf):
    gd, st = nnx.split(block)

    def kv_fn(st, e):
      m, rules = ctxf()
      with m, rules:
        return nnx.merge(gd, st).compute_kv(e)
    cached = jax.jit(kv_fn)(st, ctx)

    def call(st, x, e, t, f, cached):
      m, rules = ctxf()
      with m, rules:
        return nnx.merge(gd, st)(x, e, t, f, cached_kv=cached)
    fn = jax.jit(call)
    return lambda: fn(st, x, ctx, temb, freqs, cached), (gd, st, cached, ctxf)

  def md_block(blocks=None, int8=False):
    over = []
    if blocks:
      bq, bkv, bkc = blocks
      over.append("flash_block_sizes=" + json.dumps(dict(
          block_q=bq, block_kv=bkv, block_kv_compute=bkc, block_q_dkv=bq, block_kv_dkv=bkv,
          block_kv_dkv_compute=bkc, block_q_dq=bq, block_kv_dq=bkv, use_fused_bwd_kernel=False)))
    block, ctxf = CM.maxdiffusion_block(C, F, H, attention="flash", overrides=over)
    CM.load(block, p)
    if int8:
      import qwix
      rules_q = [qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8,
                             op_names=("dot_general", "einsum", "conv_general_dilated"))]
      mm, rr = ctxf()
      with mm, rr:
        block = qwix.quantize_model(block, qwix.QtProvider(rules_q), x, ctx, temb, freqs)
    return md_fn(block, ctxf)

  best = None
  for blocks in [(512, 512, 512), (1024, 1024, 512), (2048, 1024, 512), (2048, 2048, 1024)]:
    name = "md_bf16.%dx%dx%d" % blocks
    if name in done:
      r = [json.loads(l) for l in open(OUT) if json.loads(l)["name"] == name][-1]
      if "ms" in r and (best is None or r["ms"] < best[0]):
        best = (r["ms"], blocks)
      continue

    def body(blocks=blocks):
      fn, _ = md_block(blocks)
      ms, out = timeit(fn)
      return dict(ms=ms, blocks=list(blocks))
    run(name, body)
    r = [json.loads(l) for l in open(OUT) if json.loads(l)["name"] == name][-1]
    if "ms" in r and (best is None or r["ms"] < best[0]):
      best = (r["ms"], blocks)
  best_blocks = best[1] if best else None
  print("maxdiffusion best flash blocks:", best_blocks, flush=True)
  base_fn, (gd, st, cached, ctxf) = md_block(best_blocks)
  md_base = jax.block_until_ready(base_fn())

  # The three branches alone, with the block's own submodules.
  def branch(which):
    def f(st, x, e, t, fr, cached):
      m, rules = ctxf()
      with m, rules:
        b = nnx.merge(gd, st)
        sh1, sc1, g1, sh3, sc3, g3 = jnp.split(b.adaln_scale_shift_table + t.astype(jnp.float32), 6, axis=1)
        if which == "self_attn":
          n = (b.norm1(x.astype(jnp.float32)) * (1 + sc1) + sh1).astype(x.dtype)
          return (x.astype(jnp.float32) + b.attn1(hidden_states=n, rotary_emb=fr) * g1).astype(x.dtype)
        if which == "cross_attn":
          n = b.norm2(x.astype(jnp.float32)).astype(x.dtype)
          return x + b.attn2(hidden_states=n, encoder_hidden_states=e, cached_kv=cached)
        n = (b.norm3(x.astype(jnp.float32)) * (1 + sc3) + sh3).astype(x.dtype)
        return (x.astype(jnp.float32) + b.ffn(n).astype(jnp.float32) * g3).astype(x.dtype)
    fn = jax.jit(f)
    return lambda: fn(st, x, ctx, temb, freqs, cached)

  for which in ("self_attn", "cross_attn", "mlp"):
    run("md_bf16.part." + which, lambda which=which: dict(ms=timeit(branch(which))[0]))

  def int8_body():
    fn, _ = md_block(best_blocks, int8=True)
    ms, out = timeit(fn)
    return dict(ms=ms, blocks=list(best_blocks), upd_err=update_err(out, md_base))
  run("md_int8", int8_body)
except ImportError as e:
  print("maxdiffusion not importable, skipping it:", e, flush=True)


# ------------------------------------------------------------------- TUDA
def graph_body():
  t0 = time.perf_counter()
  exe = tuda_exe(os.path.join(BLOCK_DIR, "dit_block.stablehlo.mlir"))
  compile_s = time.perf_counter() - t0
  ms, out = timeit(lambda: tuda_call(exe, *args)[0])
  rec = dict(ms=ms, compile_s=compile_s, err_vs_reference=rel(out, tuda_ref))
  if md_base is not None:
    rec["upd_err"] = update_err(out, md_base)
  return rec
run("tuda_graph", graph_body)

for i, (kname, kargs, kout) in enumerate(steps):
  def kernel_body(kname=kname, kargs=kargs, kout=kout):
    exe = tuda_exe(os.path.join(BLOCK_DIR, kname + ".stablehlo.mlir"))
    ms, outs = timeit(lambda: tuda_call(exe, *kargs))
    want_ = kout if isinstance(kout, tuple) else (kout,)
    return dict(ms=ms, err=max(rel(o, w) for o, w in zip(outs, want_)))
  run("tuda_kernel.%02d.%s" % (i, kname), kernel_body)


def xla_body():
  fn = jax.jit(lambda p, x, kv, t, f: R.wan_block(p, x, kv, t, f, H))
  ms, out = timeit(lambda: fn(p, x, kv, temb, freqs))
  rec = dict(ms=ms)
  if md_base is not None:
    rec["upd_err"] = update_err(out, md_base)
  return rec
run("xla_bf16", xla_body)
print("done", flush=True)
