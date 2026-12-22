# W8A8 ConvRot GEMM (DiT linear layers) on one TPU chip: the TUDA kernel vs
# the same algorithm in Pallas, in plain XLA, sglang-jax's Pallas W8A8 kernel
# (after an XLA rotation) and a plain bf16 matmul.
#   python3 bench_gemm.py TUDA_DIR REF_DIR OUT.json
import functools, glob, importlib.util, json, math, os, sys, time, traceback, types
import numpy as np
import jax, jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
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
ONLY = [x for x in os.environ.get("BENCH_ONLY", "").split(",") if x]
dev = jax.devices()[0]
results = []
G = 256
VMEM = 100 * 1024 * 1024


def timeit(fn, n=30, reps=3):
  jax.block_until_ready(fn())
  best = 1e9
  for _ in range(reps):
    t0 = time.perf_counter()
    for _ in range(n):
      r = fn()
    jax.block_until_ready(r)
    best = min(best, (time.perf_counter() - t0) / n)
  return best, r


def record(name, shape, cfg, fn, ref, q_ref=None):
  if ONLY and name not in ONLY:
    return
  M, K, N = shape
  try:
    t, out = timeit(fn)
    out = jnp.asarray(out).astype(jnp.float32)
    rec = dict(impl=name, shape=shape, cfg=cfg, ms=t * 1e3,
               tops=2 * M * N * K / t / 1e12,
               rel_err=float(jnp.max(jnp.abs(out - ref)) / jnp.max(jnp.abs(ref))))
    if q_ref is not None:  # vs the XLA ConvRot W8A8 result (same quantisation)
      rec["rel_err_vs_xla_w8a8"] = float(jnp.max(jnp.abs(out - q_ref)) /
                                         jnp.max(jnp.abs(ref)))
  except Exception as e:
    rec = dict(impl=name, shape=shape, cfg=cfg, error=str(e)[-600:])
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


def hadamard(n):
  h = np.ones((1, 1), np.float32)
  while h.shape[0] < n:
    h = np.block([[h, h], [h, -h]])
  return h / math.sqrt(n)  # entries +-1/16: exact in bf16


def rotate(x, H):  # x (R, K): each 256-wide group times H
  R, K = x.shape
  return jnp.einsum("rgk,kl->rgl", x.reshape(R, K // G, G), H,
                    preferred_element_type=jnp.float32).reshape(R, K)


def quant_rows(xf):  # per-row symmetric int8
  amax = jnp.maximum(jnp.max(jnp.abs(xf), axis=1, keepdims=True), 1e-12)
  return jnp.round(xf * (127.0 / amax)).astype(jnp.int8), amax / 127.0


def xla_w8a8(x, wq, ws, H, rot=True):
  xf = rotate(x, H) if rot else x.astype(jnp.float32)
  xq, sx = quant_rows(xf)
  acc = lax.dot_general(xq, wq, (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.int32)
  return (acc.astype(jnp.float32) * sx * ws).astype(jnp.bfloat16)


def pallas_w8a8_convrot(x, wq, ws, H, bm, bn):
  M, K = x.shape
  N = wq.shape[0]
  KG = K // G

  def kern(x_ref, w_ref, ws_ref, h_ref, o_ref, xq_ref, xr_ref, sx_ref):
    @pl.when(pl.program_id(1) == 0)
    def _():
      hm = h_ref[...]

      def rot(g, amax):
        s = pl.ds(pl.multiple_of(g * G, G), G)
        r = jnp.dot(x_ref[:, s], hm, preferred_element_type=jnp.float32)
        xr_ref[:, s] = r
        return jnp.maximum(amax, jnp.max(jnp.abs(r), axis=1, keepdims=True))

      amax = lax.fori_loop(0, KG, rot, jnp.zeros((bm, 1), jnp.float32))
      amax = jnp.maximum(amax, 1e-12)
      sx_ref[...] = jnp.broadcast_to(amax / 127.0, (bm, 128))
      inv = 127.0 / amax

      def qnt(g, c):
        s = pl.ds(pl.multiple_of(g * G, G), G)
        xq_ref[:, s] = jnp.round(xr_ref[:, s] * inv).astype(jnp.int32).astype(jnp.int8)
        return c

      lax.fori_loop(0, KG, qnt, 0)

    acc = lax.dot_general(xq_ref[...], w_ref[...], (((1,), (1,)), ((), ())),
                          preferred_element_type=jnp.int32)
    o_ref[...] = (acc.astype(jnp.float32) * sx_ref[:, :1] * ws_ref[...]).astype(o_ref.dtype)

  return pl.pallas_call(
      kern,
      grid=(M // bm, N // bn),
      in_specs=[pl.BlockSpec((bm, K), lambda i, j: (i, 0)),
                pl.BlockSpec((bn, K), lambda i, j: (j, 0)),
                pl.BlockSpec((1, bn), lambda i, j: (0, j)),
                pl.BlockSpec((G, G), lambda i, j: (0, 0))],
      out_specs=pl.BlockSpec((bm, bn), lambda i, j: (i, j)),
      out_shape=jax.ShapeDtypeStruct((M, N), jnp.bfloat16),
      scratch_shapes=[pltpu.VMEM((bm, K), jnp.int8),
                      pltpu.VMEM((bm, K), jnp.float32),
                      pltpu.VMEM((bm, 128), jnp.float32)],
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "arbitrary"),
          vmem_limit_bytes=VMEM),
  )(x, wq, ws, H)


def vmem_need(K, bm, bn):  # x, w, out double-buffered + scratch
  return 2 * (bm * K * 2 + bn * K + bm * bn * 2) + bm * K * 5 + bm * 512


# sglang-jax's Pallas W8A8 kernel (per-token dynamic int8 activations,
# per-channel int8 weights), fed the XLA-rotated activations.
sg = None
try:
  base = f"{REF}/sglang-jax/python/sgl_jax/srt"
  stubs = ["sgl_jax", "sgl_jax.srt", "sgl_jax.srt.kernels",
           "sgl_jax.srt.kernels.quantized_matmul", "sgl_jax.srt.utils"]
  load_module("sgl_jax.srt.utils.jax_utils", f"{base}/utils/jax_utils.py", stubs)
  pk = "sgl_jax.srt.kernels.quantized_matmul.quantized_matmul_kernels"
  d = f"{base}/kernels/quantized_matmul/quantized_matmul_kernels"
  sys.modules.setdefault(pk, types.ModuleType(pk)).__path__ = [d]
  for n in ("util", "tuned_block_sizes", "kernel", "blockwise_kernel"):
    try:
      load_module(f"{pk}.{n}", f"{d}/{n}.py", stubs)
    except Exception:
      print("sglang", n, traceback.format_exc()[-300:])
  sg = sys.modules[f"{pk}.kernel"]
except Exception:
  print("sglang-jax import failed", traceback.format_exc()[-800:])

SHAPES = [(4096, 3072, 3072), (4096, 3072, 12288), (4096, 12288, 3072)]
CFGS = [(256, 1024), (512, 512), (512, 1024), (1024, 512), (1024, 1024), (512, 2048)]
H = jnp.asarray(hadamard(G), jnp.bfloat16)

for M, K, N in SHAPES:
  shape = [M, K, N]
  kx, kw, ko = jax.random.split(jax.random.PRNGKey(0), 3)
  x = jax.random.normal(kx, (M, K), jnp.float32)
  # A few outlier channels, as DiT activations have.
  cols = jax.random.choice(ko, K, (K // 256,), replace=False)
  x = x.at[:, cols].multiply(30.0).astype(jnp.bfloat16)
  w = (jax.random.normal(kw, (N, K), jnp.float32) * 0.02).astype(jnp.bfloat16)
  ref = jnp.dot(x.astype(jnp.float32), w.astype(jnp.float32).T,
                precision=lax.Precision.HIGHEST)
  # Offline weight side: rotate, per-output-channel int8.
  wq, wsc = quant_rows(rotate(w, H))
  ws = wsc.reshape(1, N)
  wq0, wsc0 = quant_rows(w.astype(jnp.float32))  # no rotation
  q_ref = jax.jit(xla_w8a8)(x, wq, ws, H)  # arguments, not constants

  # Arrays go in as arguments: a closure would make them XLA constants, which
  # XLA folds at compile time.
  fb = jax.jit(lambda x, w: jnp.dot(x, w.T))
  record("xla_bf16", shape, "-", lambda: fb(x, w), ref)
  f0 = jax.jit(functools.partial(xla_w8a8, rot=False))
  ws0 = wsc0.reshape(1, N)
  record("xla_w8a8_no_rotation", shape, "-", lambda: f0(x, wq0, ws0, H), ref)
  f1 = jax.jit(xla_w8a8)
  record("xla_w8a8_convrot", shape, "-", lambda: f1(x, wq, ws, H), ref, q_ref)

  for path in sorted(glob.glob(f"{TUDA_DIR}/gm_{M}_{K}_{N}_*.stablehlo.mlir")) if not ONLY or "tuda" in ONLY else []:
    cfg = os.path.basename(path).split("_")[4].split(".")[0]
    try:
      exe = tuda_exe(path)
    except Exception as e:
      results.append(dict(impl="tuda", shape=shape, cfg=cfg, error=str(e)[-600:]))
      print(results[-1]); continue
    record("tuda", shape, cfg, lambda exe=exe: tuda_call(exe, x, wq, ws, H), ref, q_ref)

  for bm, bn in CFGS:
    if M % bm or N % bn or vmem_need(K, bm, bn) > VMEM: continue
    f = jax.jit(functools.partial(pallas_w8a8_convrot, bm=bm, bn=bn))
    record("pallas_w8a8_convrot", shape, f"{bm}x{bn}",
           lambda f=f: f(x, wq, ws, H), ref, q_ref)

  if sg is not None:
    # The kernel's tuning table has no v5e entries (it falls back to
    # 128 x 128 x 128), so sweep the block sizes (batch, out, in) here.
    tv = sys.modules[sg.__name__.rsplit(".", 1)[0] + ".tuned_block_sizes"].TunedValue
    wsn = wsc.reshape(N)
    xr = jax.jit(lambda x, H: rotate(x, H).astype(jnp.bfloat16))(x, H)
    for bb, bo, bi in [(512, 512, 1024), (512, 1024, 1024), (1024, 1024, 1024),
                       (512, 1024, 3072), (1024, 1024, 3072), (1024, 2048, 1536),
                       (2048, 1024, 1536)]:
      if M % bb or N % bo or K % bi: continue
      cfg = f"{bb}x{bo}x{bi}"
      try:
        f = jax.jit(lambda x, wq, wsn, H, t=tv(bb, bo, bi): sg.quantized_matmul_kernel(
            rotate(x, H).astype(jnp.bfloat16), wq, wsn, x_q_dtype=jnp.int8,
            tuned_value=t))
        record("sglang_jax_w8a8_plus_xla_rotation", shape, cfg,
               lambda f=f: f(x, wq, wsn, H), ref, q_ref)
        f2 = jax.jit(lambda xr, wq, wsn, t=tv(bb, bo, bi): sg.quantized_matmul_kernel(
            xr, wq, wsn, x_q_dtype=jnp.int8, tuned_value=t))
        record("sglang_jax_w8a8_kernel_only", shape, cfg,
               lambda f2=f2: f2(xr, wq, wsn), ref, q_ref)
      except Exception:
        results.append(dict(impl="sglang_jax_w8a8", shape=shape, cfg=cfg, error=traceback.format_exc()[-800:])); print(results[-1])

json.dump(results, open(OUT, "w"), indent=1)
