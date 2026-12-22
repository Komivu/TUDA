# Fused DiT element-wise kernels on one TPU chip (memory bound, so GB/s):
#   qk_rmsnorm_rope: TUDA vs maxdiffusion's fused_rmsnorm_rope_pallas and XLA
#   residual_adaln:  TUDA vs the same kernel in Pallas and XLA
#   python3 bench_fused.py TUDA_DIR REF_DIR OUT.json
import functools, glob, importlib.util, json, math, os, sys, time, traceback, types
import numpy as np
import jax, jax.numpy as jnp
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
S, H, D = 4096, 24, 128
C = H * D
EPS = 1e-6
f32, bf16 = jnp.float32, jnp.bfloat16


def timeit(fn, n=50, reps=3):
  jax.block_until_ready(fn())
  best = 1e9
  for _ in range(reps):
    t0 = time.perf_counter()
    for _ in range(n):
      r = fn()
    jax.block_until_ready(r)
    best = min(best, (time.perf_counter() - t0) / n)
  return best, r


def record(op, name, cfg, fn, refs, nbytes):
  if ONLY and name not in ONLY:
    return
  try:
    t, outs = timeit(fn)
    outs = outs if isinstance(outs, (tuple, list)) else (outs,)
    err = max(float(jnp.max(jnp.abs(jnp.asarray(o).astype(f32).reshape(r.shape) -
                                    r.astype(f32)))) for o, r in zip(outs, refs))
    rec = dict(op=op, impl=name, cfg=cfg, us=t * 1e6, gbps=nbytes / t / 1e9,
               max_abs_err=err)
  except Exception as e:
    rec = dict(op=op, impl=name, cfg=cfg, error=str(e)[-600:])
  print(json.dumps(rec), flush=True)
  results.append(rec)


def load_module(name, path):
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
  outs = res.disassemble_into_single_device_arrays()
  return tuple(o[0] for o in outs) if len(outs) > 1 else outs[0][0]


def tuda_files(kernel):
  if ONLY and "tuda" not in ONLY:
    return []
  return sorted(glob.glob(f"{TUDA_DIR}/fo_{kernel}_*.stablehlo.mlir"))


k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(0), 4)

# ---------------- qk RMSNorm + RoPE + head transpose ----------------
xq = (jax.random.normal(k1, (S, C), f32) * 3).astype(bf16)
xk = (jax.random.normal(k2, (S, C), f32) * 3).astype(bf16)
nscale = (1 + 0.1 * jax.random.normal(k3, (C,), f32))
pos = np.arange(S, dtype=np.float64)[:, None]
inv_freq = 10000.0 ** (-np.arange(0, D, 2, dtype=np.float64) / D)
ang = pos * inv_freq[None, :]
freqs_cis = jnp.asarray(np.exp(1j * ang)[None, None], jnp.complex64)  # [1,1,S,D/2]
cos_h = jnp.asarray(np.cos(ang), bf16)
sin_h = jnp.asarray(np.sin(ang), bf16)
cos_full = jnp.repeat(cos_h, 2, axis=-1)
sin_signed = jnp.repeat(sin_h, 2, axis=-1) * jnp.tile(jnp.array([-1.0, 1.0], bf16), D // 2)


def qk_ref1(x, scale, cos_full, sin_signed):
  xf = x.astype(f32)
  var = jnp.mean(xf * xf, axis=-1, keepdims=True)
  n = (xf * (jax.lax.rsqrt(var + EPS) * scale)).astype(bf16)
  n = n.reshape(S, H, D).transpose(1, 0, 2).astype(f32)
  sw = n.reshape(H, S, D // 2, 2)[..., ::-1].reshape(H, S, D)
  return (n * cos_full.astype(f32) + sw * sin_signed.astype(f32)).astype(bf16)


qk_xla = jax.jit(lambda a, b, s, c, n: (qk_ref1(a, s, c, n), qk_ref1(b, s, c, n)))
want_q, want_k = qk_xla(xq, xk, nscale, cos_full, sin_signed)
QK_BYTES = 2 * (S * C * 2 + H * S * D * 2) + 2 * S * D * 2  # q and k
record("qk_rmsnorm_rope", "xla", "-", lambda: qk_xla(xq, xk, nscale, cos_full, sin_signed),
       (want_q, want_k), QK_BYTES)

sc2 = nscale.reshape(1, C)
for path in tuda_files("qk_rmsnorm_rope"):
  cfg = os.path.basename(path).split("_")[-1].split(".")[0]
  try:
    exe = tuda_exe(path)
    record("qk_rmsnorm_rope", "tuda", cfg,
           lambda exe=exe: (tuda_call(exe, xq, sc2, cos_full, sin_signed),
                            tuda_call(exe, xk, sc2, cos_full, sin_signed)),
           (want_q, want_k), QK_BYTES)
  except Exception as e:
    results.append(dict(op="qk_rmsnorm_rope", impl="tuda", cfg=cfg, error=str(e)[-600:])); print(results[-1])

try:
  md = load_module("md_fused_rope",
                   f"{REF}/maxdiffusion/src/maxdiffusion/kernels/fused_rmsnorm_rope_pallas.py")
  for mode in ("fused", "exact"):
    for bs in (None, 256, 512):
      cfg = f"{mode},block_s={bs}"
      try:
        f = jax.jit(lambda a, b, s, fc, mode=mode, bs=bs: md.fused_rmsnorm_rope_pallas(
            a[None], b[None], s, s, fc, q_heads=H, dim_head=D, eps=EPS,
            norm_mode=mode, rope_accum="f32", block_s=bs))
        record("qk_rmsnorm_rope", "maxdiffusion_fused_rmsnorm_rope", cfg,
               lambda f=f: f(xq, xk, nscale, freqs_cis), (want_q, want_k), QK_BYTES)
      except Exception:
        results.append(dict(op="qk_rmsnorm_rope", impl="maxdiffusion_fused_rmsnorm_rope", cfg=cfg, error=traceback.format_exc()[-600:])); print(results[-1])
except Exception:
  results.append(dict(op="qk_rmsnorm_rope", impl="maxdiffusion_fused_rmsnorm_rope", error=traceback.format_exc()[-600:])); print(results[-1])

# ---------------- gated residual + adaLN modulate ----------------
x = jax.random.normal(k1, (S, C), f32).astype(bf16)
y = jax.random.normal(k2, (S, C), f32).astype(bf16)
gate, shift, scale = [jax.random.normal(k, (1, C), f32) * 0.5
                      for k in jax.random.split(k4, 3)]


def adaln_ref(x, y, gate, shift, scale):
  h = (x.astype(f32) + gate * y.astype(f32)).astype(bf16)
  hf = h.astype(f32)
  mean = jnp.mean(hf, axis=-1, keepdims=True)
  d = hf - mean
  var = jnp.mean(d * d, axis=-1, keepdims=True)
  return h, (d * jax.lax.rsqrt(var + EPS) * (1 + scale) + shift).astype(bf16)


adaln_xla = jax.jit(adaln_ref)
want_h, want_m = adaln_xla(x, y, gate, shift, scale)
AD_BYTES = 4 * S * C * 2 + 3 * C * 4
record("residual_adaln", "xla", "-", lambda: adaln_xla(x, y, gate, shift, scale),
       (want_h, want_m), AD_BYTES)

for path in tuda_files("residual_adaln"):
  cfg = os.path.basename(path).split("_")[-1].split(".")[0]
  try:
    exe = tuda_exe(path)
    record("residual_adaln", "tuda", cfg,
           lambda exe=exe: tuda_call(exe, x, y, gate, shift, scale),
           (want_h, want_m), AD_BYTES)
  except Exception as e:
    results.append(dict(op="residual_adaln", impl="tuda", cfg=cfg, error=str(e)[-600:])); print(results[-1])


def pallas_adaln(x, y, gate, shift, scale, bs):
  def kern(x_ref, y_ref, g_ref, sh_ref, sc_ref, h_ref, m_ref):
    h = (x_ref[...].astype(f32) + g_ref[...] * y_ref[...].astype(f32)).astype(bf16)
    h_ref[...] = h
    hf = h.astype(f32)
    d = hf - jnp.mean(hf, axis=-1, keepdims=True)
    var = jnp.mean(d * d, axis=-1, keepdims=True)
    m_ref[...] = (d * jax.lax.rsqrt(var + EPS) * (1 + sc_ref[...]) + sh_ref[...]).astype(bf16)
  row = pl.BlockSpec((bs, C), lambda i: (i, 0))
  vec = pl.BlockSpec((1, C), lambda i: (0, 0))
  return pl.pallas_call(
      kern, grid=(S // bs,), in_specs=[row, row, vec, vec, vec],
      out_specs=[row, row],
      out_shape=[jax.ShapeDtypeStruct((S, C), bf16)] * 2,
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",),
                                           vmem_limit_bytes=100 * 2**20),
  )(x, y, gate, shift, scale)


for bs in (128, 256, 512):
  f = jax.jit(functools.partial(pallas_adaln, bs=bs))
  record("residual_adaln", "pallas", str(bs), lambda f=f: f(x, y, gate, shift, scale),
         (want_h, want_m), AD_BYTES)

json.dump(results, open(OUT, "w"), indent=1)
