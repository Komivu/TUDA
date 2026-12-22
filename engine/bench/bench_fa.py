# DiT flash attention on one TPU chip: TUDA kernels vs jax Pallas flash
# attention, jax splash attention, maxdiffusion's custom splash kernel,
# sglang-jax's multimodal flash attention, tokamax and plain XLA.
#   python3 bench_fa.py TUDA_DIR REF_DIR OUT.json
import importlib.util, json, math, os, sys, time, traceback, types
import numpy as np
import jax, jax.numpy as jnp
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir

# jax at the pinned commit asks Mosaic for serialization version 22 on libtpu
# 0.0.55, which jaxlib 0.12.1 can't write, so Pallas kernels fail to lower;
# 0.0.55 reads version 20 as well.
import jaxlib
from jax._src import tpu_custom_call
if jaxlib.__version__ == "0.12.1":
  tpu_custom_call.ir_version_override = lambda: 20

TUDA_DIR, REF, OUT = sys.argv[1:4]
dev = jax.devices()[0]
results = []


def timeit(fn, n=30, reps=3):
  fn().block_until_ready() if hasattr(fn(), "block_until_ready") else None
  best = 1e9
  for _ in range(reps):
    t0 = time.perf_counter()
    for _ in range(n):
      r = fn()
    jax.block_until_ready(r)
    best = min(best, (time.perf_counter() - t0) / n)
  return best, r


def ref_attn(q, k, v):
  s = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32))
  p = jax.nn.softmax(s / math.sqrt(q.shape[-1]), axis=-1)
  return jnp.einsum("bhqk,bhkd->bhqd", p, v.astype(jnp.float32))


ONLY = [x for x in os.environ.get("BENCH_ONLY", "").split(",") if x]


def record(name, shape, cfg, fn, want, post=None):
  if ONLY and name not in ONLY:
    return
  B, H, S, D = shape
  flops = 4 * B * H * S * S * D
  try:
    t, out = timeit(fn)
    if post: out = post(out)
    out = jnp.asarray(out).reshape(want.shape).astype(jnp.float32)
    err = float(jnp.max(jnp.abs(out - want)))
    rec = dict(impl=name, shape=shape, cfg=cfg, ms=t * 1e3,
               tflops=flops / t / 1e12, max_abs_err=err)
  except Exception as e:
    rec = dict(impl=name, shape=shape, cfg=cfg, error=str(e)[:400])
  print(json.dumps(rec), flush=True)
  results.append(rec)


def load_module(name, path, pkg_stubs=()):
  for p in pkg_stubs:
    sys.modules.setdefault(p, types.ModuleType(p))
  spec = importlib.util.spec_from_file_location(name, path)
  m = importlib.util.module_from_spec(spec)
  sys.modules[name] = m
  spec.loader.exec_module(m)
  return m


def tuda_exe(path):
  backend = xla_bridge.get_backend()
  with jmlir.make_ir_context():
    module = ir.Module.parse(open(path).read())
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    return compiler.backend_compile_and_load(backend, module,
                                             xc.DeviceList((dev,)), opts, [])


def tuda_call(exe, *xs):
  res = exe.execute_sharded(list(xs))
  return res.disassemble_into_single_device_arrays()[0][0]


# Extra block sizes that divide 4608 (= 36 * 128), so every implementation
# gets a fair sweep at that length; the S % block filters drop them at 4096.
EXTRA = [(768, 1536, 768), (1152, 1536, 768), (1536, 1536, 768),
         (1152, 2304, 1152), (1536, 2304, 1152), (2304, 1536, 768),
         (2304, 2304, 1152)]
for S in (4096, 4608):
  B, H, D = 1, 24, 128
  shape = [B, H, S, D]
  ks = jax.random.split(jax.random.PRNGKey(0), 3)
  q, k, v = [jax.random.normal(kk, shape, jnp.bfloat16) for kk in ks]
  want = jax.jit(ref_attn)(q, k, v)
  scale = 1 / math.sqrt(D)

  # Plain XLA (what jax.nn.dot_product_attention lowers to here).
  f = jax.jit(lambda q, k, v: jax.nn.dot_product_attention(
      q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3),
      v.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3))
  record("xla", shape, {}, lambda: f(q, k, v), want)

  # TUDA, one StableHLO file per block config: TUDA_DIR/fa_S{S}_{bq}x{bk}.stablehlo.mlir
  import glob, os
  for path in sorted(glob.glob(f"{TUDA_DIR}/fa_S{S}_*.stablehlo.mlir")) if not ONLY or "tuda" in ONLY else []:
    cfg = os.path.basename(path).split("_")[2].split(".")[0]
    try:
      exe = tuda_exe(path)
    except Exception as e:
      results.append(dict(impl="tuda", shape=shape, cfg=cfg, error=str(e)[:400]))
      print(results[-1]); continue
    record("tuda", shape, cfg, lambda: tuda_call(exe, q, k, v), want)

  # jax Pallas flash attention (examples/flash_attention mirrors it).
  from jax.experimental.pallas.ops.tpu import flash_attention as pfa
  for bq, bkm, bk in [(128, 128, 128), (512, 1024, 512), (1024, 1024, 512),
                      (512, 512, 512), (1024, 2048, 1024)] + EXTRA:
    if S % bq or S % bkm: continue
    bs = pfa.BlockSizes(block_q=bq, block_k_major=bkm, block_k=bk, block_b=1,
                        block_q_major_dkv=bq, block_k_major_dkv=bkm,
                        block_k_dkv=bk, block_q_dkv=bq,
                        block_k_major_dq=bkm, block_k_dq=bk, block_q_dq=bq)
    f = jax.jit(lambda q, k, v, bs=bs: pfa.flash_attention(
        q, k, v, sm_scale=scale, block_sizes=bs))
    record("pallas_flash", shape, f"{bq}x{bkm}x{bk}", lambda f=f: f(q, k, v), want)

  # jax splash attention (maxdiffusion's default "flash" path).
  from jax.experimental.pallas.ops.tpu.splash_attention import (
      splash_attention_kernel as sk, splash_attention_mask as sm)
  for bq, bkv, bkvc in [(512, 512, 512), (512, 1024, 512), (1024, 1024, 512),
                        (1536, 1536, 1536), (1024, 2048, 1024), (2048, 1024, 512)] + EXTRA:
    if S % bq or S % bkv: continue
    try:
      mask = sm.MultiHeadMask([sm.FullMask((S, S)) for _ in range(H)])
      bs = sk.BlockSizes(block_q=bq, block_kv=bkv, block_kv_compute=bkvc,
                         block_q_dkv=bq, block_kv_dkv=bkv,
                         block_kv_dkv_compute=bkvc, block_q_dq=bq, block_kv_dq=bkv)
      kern = sk.make_splash_mha(mask=mask, head_shards=1, q_seq_shards=1,
                                block_sizes=bs)
      f = jax.jit(lambda q, k, v, kern=kern: jax.vmap(kern)(q * scale, k, v))
      record("jax_splash", shape, f"{bq}x{bkv}x{bkvc}", lambda f=f: f(q, k, v), want)
    except Exception as e:
      results.append(dict(impl="jax_splash", shape=shape, cfg=f"{bq}x{bkv}x{bkvc}", error=str(e)[:400])); print(results[-1])

  # maxdiffusion custom splash kernel (dense, base-2 exp). Its default output
  # is head_dim-major (h, D, S) and maxdiffusion transposes it afterwards;
  # transpose_out=True writes (h, S, D) like the others.
  try:
    cs = load_module("md_custom_splash",
                     f"{REF}/maxdiffusion/src/maxdiffusion/kernels/custom_splash_attention.py")
    for tout in (True, False):
      name = "maxdiffusion_custom_splash" + ("" if tout else "_DxS")
      for bq, bkv, bkvc in [(512, 512, 512), (1024, 1024, 512), (1536, 1536, 1536),
                            (2048, 1024, 512), (1024, 2048, 1024), (2048, 2048, 1024)] + EXTRA:
        if S % bq or S % bkv: continue
        try:
          bs = cs._BlockSizes(block_q=bq, block_kv=bkv, block_kv_compute=bkvc)
          kern = cs.make_splash_mha(block_sizes=bs, orig_q_seq_len=S,
                                    orig_kv_seq_len=S, use_base2_exp=True,
                                    transpose_out=tout)
          # use_base2_exp wants q pre-scaled by log2(e) too (attention_flax.py).
          qs = scale * math.log2(math.e)
          f = jax.jit(lambda q, k, v, kern=kern: jax.vmap(kern)(q * qs, k, v))
          # The D x S variant is timed alone; it is transposed only for the check.
          record(name, shape, f"{bq}x{bkv}x{bkvc}", lambda f=f: f(q, k, v), want,
                 None if tout else (lambda o: jnp.swapaxes(o, -1, -2)))
        except Exception as e:
          results.append(dict(impl=name, shape=shape, cfg=f"{bq}x{bkv}x{bkvc}", error=traceback.format_exc()[-400:])); print(results[-1])
  except Exception:
    print("maxdiffusion import failed", traceback.format_exc()[-600:])

  # sglang-jax multimodal flash attention.
  try:
    base = f"{REF}/sglang-jax/python/sgl_jax/srt/multimodal/kernels"
    stubs = ["sgl_jax", "sgl_jax.srt", "sgl_jax.srt.multimodal",
             "sgl_jax.srt.multimodal.kernels", "sgl_jax.srt.utils"]
    load_module("sgl_jax.srt.utils.jax_utils",
                f"{REF}/sglang-jax/python/sgl_jax/srt/utils/jax_utils.py", stubs)
    load_module("sgl_jax.srt.multimodal.kernels.tuned_block_sizes",
                f"{base}/tuned_block_sizes.py", stubs)
    sg = load_module("sgl_jax.srt.multimodal.kernels.flash_attention",
                     f"{base}/flash_attention.py", stubs)
    f = jax.jit(lambda q, k, v: sg.flash_attention(q, k, v, sm_scale=scale))
    record("sglang_jax_flash", shape, "tuned", lambda: f(q, k, v), want)
  except Exception:
    results.append(dict(impl="sglang_jax_flash", shape=shape, error=traceback.format_exc()[-600:])); print(results[-1])

  # tokamax attention: its Mosaic TPU path is tokamax's own splash attention
  # kernel. The kernel files are loaded directly, with stub packages, because
  # the tokamax package pulls in qwix, einshape, jaxtyping ... at import time.
  try:
    tk = f"{REF}/tokamax/tokamax/_src/ops/splash_attention"
    pk = "tokamax._src.ops.splash_attention"
    stubs = ["tokamax", "tokamax._src", "tokamax._src.ops", pk]
    try:
      import jaxtyping  # noqa: F401
    except ImportError:
      class _AnyT:
        def __getattr__(self, n): return self
        def __getitem__(self, k): return self
        def __call__(self, *a, **k): return a[0] if a and callable(a[0]) else self
        def __or__(self, o): return self
        __ror__ = __or__
      class _Jt(types.ModuleType):
        def __getattr__(self, n):
          if n.startswith("__"): raise AttributeError(n)
          return _AnyT()
      sys.modules["jaxtyping"] = _Jt("jaxtyping")
    import jax.extend, jax.extend.core  # tokamax imports these lazily
    tmods = {}
    for n in ("splash_attention_mask", "splash_attention_mask_info", "reference"):
      tmods[n] = load_module(f"{pk}.{n}", f"{tk}/{n}.py", stubs)
      setattr(sys.modules[pk], n, tmods[n])
    sys.modules[f"{pk}.base"] = tmods["reference"]  # base re-exports these
    setattr(sys.modules[pk], "base", tmods["reference"])
    tsk = load_module(f"{pk}.splash_attention_kernel", f"{tk}/splash_attention_kernel.py", stubs)
    for bq, bkv, bkvc in [(512, 1024, 512), (1024, 1024, 512), (1536, 1536, 1536),
                          (2048, 1024, 512), (1024, 2048, 1024), (2048, 2048, 1024)] + EXTRA:
      if S % bq or S % bkv: continue
      cfg = f"{bq}x{bkv}x{bkvc}"
      try:
        conf = tsk.SplashConfig(block_q=bq, block_kv=bkv, block_kv_compute=bkvc,
                                sm_scale=scale)
        kern = tsk.make_splash_mha(tmods["splash_attention_mask"].FullMask((S, S)),
                                   config=conf, q_seq_shards=1)
        f = jax.jit(lambda q, k, v, kern=kern: jax.vmap(kern)(q, k, v))
        record("tokamax_splash", shape, cfg, lambda f=f: f(q, k, v), want)
      except Exception:
        results.append(dict(impl="tokamax_splash", shape=shape, cfg=cfg, error=traceback.format_exc()[-600:])); print(results[-1])
  except Exception:
    results.append(dict(impl="tokamax_splash", shape=shape, error=traceback.format_exc()[-600:])); print(results[-1])

json.dump(results, open(OUT, "w"), indent=1)
