# One denoising step of the whole Wan2.2 TI2V-5B transformer on one TPU chip:
# the TUDA graph (wan_model_graph, 30 blocks of 13 kernels plus the patch
# embedding and the head, 392 kernel calls in one program) against
# maxdiffusion's WanModel, bf16 and qwix int8. Latent 48 x 4 x 64 x 64
# (4096 tokens), 512 cached text tokens, random weights.
#
#   PYTHONPATH=<maxdiffusion>/src python3 bench_model.py MODEL_DIR OUT.jsonl
#
# MODEL_DIR holds build_model.sh's kernels and wan_model_graph's
# wan_model.stablehlo.mlir. Every result is one JSON line appended to OUT as
# soon as it is measured; a rerun skips the lines already there (the TPU may
# go away mid-run), and maxdiffusion's bf16 output is kept next to OUT
# (OUT.md_base.npy) as the error baseline. BENCH_ONLY=name,... runs only
# those records; BENCH_CFG=small runs the small sizes (CPU dry run: the TUDA
# records then fail, the rest runs).
#
# Records:
#   md_bf16.<blocks>     maxdiffusion WanModel, one step, bf16, flash
#                        attention with those flash block sizes
#   md_bf16.nonblock     the same with the 30 blocks skipped (skip_blocks with
#                        their cached residual): patch embedding, time
#                        embedding, head
#   md_kv                compute_kv_cache (once per prompt, not per step)
#   md_int8              maxdiffusion with qwix int8 (as its Wan pipeline
#                        quantizes with quantization=int8)
#   tuda_cond            what TUDA computes outside its graph per step: the
#                        time embedding and every block's adaLN vectors
#   tuda_graph           the TUDA graph alone, one program
#   tuda_step            latent in, velocity out, as maxdiffusion's step:
#                        patchify + cond + graph + unpatchify
#   tuda_reference       reference_model.tuda_model's math (XLA), block by block:
#                        how far W8A8 ConvRot itself is from maxdiffusion
#   tuda_kernel.*        each kernel alone on the inputs the graph gives it:
#                        the patch embedding, block 0's 13 calls, the head
# Errors: `err` is the relative L2 error of the velocity against maxdiffusion
# bf16; `err_vs_reference` against reference_model.tuda_model's math.
import gc
import json
import os
import sys
import time
import traceback

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference_model as RM  # noqa: E402
R = RM.R

MODEL_DIR, OUT = sys.argv[1:3]
ONLY = [x for x in os.environ.get("BENCH_ONLY", "").split(",") if x]
SMALL = os.environ.get("BENCH_CFG") == "small"
cfg = RM.SMALL if SMALL else RM.TI2V_5B
T, HH, WW, LT = (2, 16, 16, 64) if SMALL else (4, 64, 64, 512)
NL = cfg["layers"]
BLOCKS = [(2048, 1024, 512), (1024, 1024, 512)] if not SMALL else [(128, 128, 128)]
dev = jax.devices()[0]
BASE = OUT + ".md_base.npy"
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


def record(name):
  return [json.loads(l) for l in open(OUT) if json.loads(l)["name"] == name][-1]


def timeit(fn, n=5, reps=3):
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
  a = np.asarray(a, np.float32)
  b = np.asarray(b, np.float32)
  return float(np.linalg.norm(a - b) / np.linalg.norm(b))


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


def mem():
  try:
    s = dev.memory_stats()
    return "%.2f GiB in use, peak %.2f" % (s["bytes_in_use"] / 2**30, s["peak_bytes_in_use"] / 2**30)
  except Exception:
    return "?"


# ------------------------------------------------------------------ inputs
def make_params_lowmem(key):
  """RM.make_params, one stacked parameter at a time (lax.map over the
  layers), so no [L, ...] f32 intermediate is ever live: the bf16 weights
  are 9.8 GB of the chip's 16."""
  sh = jax.jit(lambda: RM.make_params(key, dict(cfg, layers=1))["shared"])()
  names = list(jax.eval_shape(lambda: RM.layer_params(key, 0, cfg)).keys())
  layers = {}
  for n in names:
    layers[n] = jax.jit(lambda n=n: lax.map(lambda l: RM.layer_params(key, l, cfg)[n],
                                            jnp.arange(NL)))()
  return {"shared": sh, "layers": layers}


print("device:", dev.device_kind, flush=True)
key = jax.random.PRNGKey(0)
p = make_params_lowmem(key)
lat, ctx, t = (jax.device_put(a, dev) for a in RM.make_inputs(key, cfg, T, HH, WW, text_len=LT))
freqs = RM.rope_freqs_3d(T, HH // 2, WW // 2)
print("weights made:", mem(), flush=True)


# ------------------------------------------------------------- maxdiffusion
def md_phase():
  """Every maxdiffusion record; returns its bf16 output (the baseline)."""
  from flax import nnx
  import check_maxdiffusion_model as CMM

  def model(blocks, abstract=True):
    over = []
    if blocks:
      bq, bkv, bkc = blocks
      over.append("flash_block_sizes=" + json.dumps(dict(
          block_q=bq, block_kv=bkv, block_kv_compute=bkc, block_q_dkv=bq, block_kv_dkv=bkv,
          block_kv_dkv_compute=bkc, block_q_dq=bq, block_kv_dq=bkv, use_fused_bwd_kernel=False)))
    # Built abstractly and given p's arrays: no second copy of the weights.
    m, ctxf = CMM.maxdiffusion_model(cfg, attention="dot_product" if SMALL else "flash",
                                     overrides=over, init=not abstract)
    CMM.load(m, p)
    left = [k for k, v in jax.tree_util.tree_leaves_with_path(nnx.state(m))
            if isinstance(v, jax.ShapeDtypeStruct)]
    assert not left, ("parameters left unset", left[:5])
    return m, ctxf

  def step_fn(m, ctxf, **kw):
    gd, st = nnx.split(m)

    def step(st, lat, t, e, kv, *extra):
      mm, rules = ctxf()
      with mm, rules:
        f = nnx.merge(gd, st)
        if extra:
          return f(lat, t, e, kv_cache=kv, skip_blocks=True, cached_residual=extra[0])
        return f(lat, t, e, kv_cache=kv, **kw)
    return st, jax.jit(step)

  def kv_of(m, ctxf):
    gd, st = nnx.split(m)

    def kv_fn(st, e):
      mm, rules = ctxf()
      with mm, rules:
        return nnx.merge(gd, st).compute_kv_cache(e)[0]
    fn = jax.jit(kv_fn)
    return fn, st

  best = None
  for blocks in BLOCKS:
    name = "md_bf16.%dx%dx%d" % blocks

    def body(blocks=blocks):
      m, ctxf = model(blocks)
      kvf, st = kv_of(m, ctxf)
      kv = kvf(st, ctx)
      st, step = step_fn(m, ctxf)
      t0 = time.perf_counter()
      jax.block_until_ready(step(st, lat, t, ctx, kv))
      compile_s = time.perf_counter() - t0
      ms, out = timeit(lambda: step(st, lat, t, ctx, kv))
      print("md bf16:", mem(), flush=True)
      return dict(ms=ms, compile_s=compile_s, blocks=list(blocks))
    run(name, body)
    r = record(name) if name in done else {}
    if "ms" in r and (best is None or r["ms"] < best[0]):
      best = (r["ms"], blocks)
  blocks = best[1] if best else BLOCKS[0]
  print("maxdiffusion best flash blocks:", blocks, flush=True)

  m, ctxf = model(blocks)
  kvf, st = kv_of(m, ctxf)
  kv = kvf(st, ctx)
  run("md_kv", lambda: dict(ms=timeit(lambda: kvf(st, ctx))[0]))
  if os.path.exists(BASE):
    base = np.load(BASE)
  else:
    st, step_res = step_fn(m, ctxf, return_residual=True)
    out, resid = step_res(st, lat, t, ctx, kv)
    base = np.asarray(out, np.float32)
    np.save(BASE, base)
    del step_res

  def nonblock():
    st2, step_res = step_fn(m, ctxf, return_residual=True)
    _, resid = step_res(st2, lat, t, ctx, kv)
    st2, step = step_fn(m, ctxf)
    ms, out = timeit(lambda: step(st2, lat, t, ctx, kv, resid))
    return dict(ms=ms, blocks=list(blocks), err_skip=rel(out, base))
  run("md_bf16.nonblock", nonblock)

  def int8():
    import qwix
    rules_q = [qwix.QtRule(module_path=".*", weight_qtype=jnp.int8, act_qtype=jnp.int8,
                           op_names=("dot_general", "einsum", "conv_general_dilated"))]
    mm, rr = ctxf()
    with mm, rr:
      qm = qwix.quantize_model(m, qwix.QtProvider(rules_q), lat, t, ctx, kv_cache=kv)
    st2, step = step_fn(qm, ctxf)
    t0 = time.perf_counter()
    jax.block_until_ready(step(st2, lat, t, ctx, kv))
    compile_s = time.perf_counter() - t0
    ms, out = timeit(lambda: step(st2, lat, t, ctx, kv))
    print("md int8:", mem(), flush=True)
    return dict(ms=ms, compile_s=compile_s, blocks=list(blocks), err=rel(out, base))
  run("md_int8", int8)
  return base


md_base = np.load(BASE) if os.path.exists(BASE) else None
if any(want(n) for n in ["md_bf16.%dx%dx%d" % b for b in BLOCKS] +
       ["md_kv", "md_bf16.nonblock", "md_int8"]) or md_base is None:
  try:
    md_base = md_phase()
  except Exception:
    traceback.print_exc()
gc.collect()
print("after maxdiffusion:", mem(), flush=True)


# ------------------------------------------------------------------- TUDA
# Text k / v once per prompt (reference_model's, which matches maxdiffusion's
# compute_kv_cache), the W8A8 weights block by block, then the bf16 weights
# go: the graph's arguments are 4.4 GB.
kv = jax.jit(RM.text_kv_all)(p, ctx)
qs = jax.jit(RM.quantize_shared)(p["shared"])
cond_p = {"shared": {k: p["shared"][k] for k in ("t1.w", "t1.b", "t2.w", "t2.b", "tp.w", "tp.b",
                                                 "sst")},
          "layers": {"table": p["layers"]["table"]}}
n_mod = 6


def cond_flat(cp, t):
  mods, ha, hs = RM.cond(cp, t, cfg["freq_dim"])
  return [mods[l, i] for l in range(NL) for i in range(n_mod)] + [ha, hs]


cond_jit = jax.jit(cond_flat)
cflat = cond_jit(cond_p, t)
patchify = jax.jit(RM.patchify)
unpatchify = jax.jit(lambda x: RM.unpatchify(x, cfg["cin"], T, HH, WW))
tok = patchify(lat)
shared = RM.shared_values(qs, tok, freqs, cflat[-2], cflat[-1])
quant = jax.jit(RM.quantize_layer)
layers = []
for l in range(NL):
  lp = jax.tree.map(lambda a: a[l], p["layers"])
  mods = jnp.stack(cflat[l * n_mod:(l + 1) * n_mod])
  layers.append(RM.layer_values(lp, quant(lp), (kv[0][l], kv[1][l]), mods))
  del lp
del p, kv
gc.collect()
args = shared + [a for lv in layers for a in lv]
print("graph arguments:", len(args), mem(), flush=True)

# Where the per-step values sit in the argument list.
ns, nl = len(RM.SHARED_NAMES), len(RM.LAYER_NAMES)
i_lat = RM.SHARED_NAMES.index("latent")
i_ha, i_hs = RM.SHARED_NAMES.index("head_a"), RM.SHARED_NAMES.index("head_shift")
mod_pos = [ns + l * nl + RM.LAYER_NAMES.index(n) for l in range(NL)
           for n in ("shift1", "a1", "gate1", "shift3", "a3", "gate3")]

# The TUDA math, block by block (the whole model in one jit would hold every
# block's intermediates).
H = cfg["H"]
patch_ref = jax.jit(RM.tuda_patch)
block_ref = jax.jit(lambda *a: R.tuda_block(*a, H=H))
head_ref = jax.jit(RM.tuda_head)


_ref = []


def tuda_reference():
  if not _ref:
    x = patch_ref(shared)
    for l in range(NL):
      x = block_ref(*RM.layer_block_args(shared, layers[l], x))
    _ref.append(head_ref(shared, x))
  return _ref[0]


def reference_body():
  ms, out = timeit(tuda_reference, n=1, reps=1)
  return dict(err=rel(unpatchify(out), md_base)) if md_base is not None else {}
run("tuda_reference", reference_body)


exe = None


def graph_body():
  global exe
  t0 = time.perf_counter()
  exe = tuda_exe(os.path.join(MODEL_DIR, "wan_model.stablehlo.mlir"))
  compile_s = time.perf_counter() - t0
  ms, out = timeit(lambda: tuda_call(exe, *args)[0])
  print("tuda graph:", mem(), flush=True)
  ref = tuda_reference()
  rec = dict(ms=ms, compile_s=compile_s, err_vs_reference=rel(out, ref))
  if md_base is not None:
    rec["err"] = rel(unpatchify(out), md_base)
  return rec
run("tuda_graph", graph_body)

run("tuda_cond", lambda: dict(ms=timeit(lambda: cond_jit(cond_p, t))[0]))


def step_body():
  global exe
  if exe is None:
    exe = tuda_exe(os.path.join(MODEL_DIR, "wan_model.stablehlo.mlir"))

  def step():
    a = list(args)
    c = cond_jit(cond_p, t)
    a[i_lat] = patchify(lat)
    a[i_ha], a[i_hs] = c[-2], c[-1]
    for pos, v in zip(mod_pos, c[:-2]):
      a[pos] = v
    return unpatchify(tuda_call(exe, *a)[0])
  ms, out = timeit(step)
  rec = dict(ms=ms)
  if md_base is not None:
    rec["err"] = rel(out, md_base)
  return rec
run("tuda_step", step_body)
exe = None
gc.collect()


def kernel_body(kname, kargs, kout):
  e = tuda_exe(os.path.join(MODEL_DIR, kname + ".stablehlo.mlir"))
  ms, outs = timeit(lambda: tuda_call(e, *kargs), n=20)
  want_ = kout if isinstance(kout, tuple) else (kout,)
  return dict(ms=ms, err=max(rel(o, w) for o, w in zip(outs, want_)))


s = dict(zip(RM.SHARED_NAMES, shared))
x0 = patch_ref(shared)
run("tuda_kernel.patch.gemm_patch",
    lambda: kernel_body("gemm_patch", (s["latent"], s["wp"], s["sp"], s["had"], s["bp"]), x0))
names = []


def _steps(*a):
  st = R.tuda_steps(*a, H=H)
  names[:] = [n for n, _, _ in st]
  return [(xs, out) for _, xs, out in st]


if want("tuda_kernel.block0") or want("tuda_kernel.head.gemm_head"):
  arrays = jax.jit(_steps)(*RM.layer_block_args(shared, layers[0], x0))
  for i, (kname, (kargs, kout)) in enumerate(zip(names, arrays)):
    run("tuda_kernel.block0.%02d.%s" % (i, kname),
        lambda kname=kname, kargs=kargs, kout=kout: kernel_body(kname, kargs, kout))
  del arrays
  xl = x0
  for l in range(NL):
    xl = block_ref(*RM.layer_block_args(shared, layers[l], xl))
  m = R.k_ln_mod(xl, s["head_a"], s["head_shift"])
  run("tuda_kernel.head.ln_mod",
      lambda: kernel_body("ln_mod", (xl, s["head_a"], s["head_shift"]), m))
  run("tuda_kernel.head.gemm_head",
      lambda: kernel_body("gemm_head", (m, s["wh"], s["sh"], s["had"], s["bh"]),
                          head_ref(shared, xl)))
print("done", flush=True)
