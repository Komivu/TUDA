"""One small Pallas kernel per jax primitive (forward only), for the per-primitive
difftest. examples/prims/prims_kernel.cpp has the matching TUDA kernel
`p_<name>` for each entry `prim_<name>` here.

Every kernel has no grid: each operand is one whole VMEM block, loaded in
order (`x_ref[...]`), then the body runs and each result is stored in order.
The C++ side loads its operands in the same order.

Pallas lowers in forward-compatible mode here (no TPU backend; Mosaic version
15), so primitives with a newer op and a forward-compatible fallback (e.g.
logistic: tpu.logistic vs negf/exp/addf/divf) are compared in the fallback
form, which is what TUDA emits at its default version 15.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

f32 = jnp.float32
bf16 = jnp.bfloat16
i32 = jnp.int32
u32 = jnp.uint32
i8 = jnp.int8

F = ((8, 128), f32)
F2 = ((16, 128), f32)
I = ((8, 128), i32)
U = ((8, 128), u32)
H = ((16, 128), bf16)


def _call(name, body, ins, outs, scratch_shapes=(), mesh=False):
  """pallas_call with no grid: load every input, run body, store results."""
  n_in = len(ins)

  def kernel(*refs):
    vals = [r[...] for r in refs[:n_in]]
    res = body(*vals)
    if not isinstance(res, (tuple, list)):
      res = (res,)
    for o, v in zip(refs[n_in:n_in + len(outs)], res):
      o[...] = v

  out_shape = [jax.ShapeDtypeStruct(s, d) for s, d in outs]

  def fn(*args):
    r = pl.pallas_call(
        kernel, name=name,
        out_shape=out_shape if len(outs) > 1 else out_shape[0],
        scratch_shapes=list(scratch_shapes))(*args)
    return r

  return fn, list(ins)


# Entries whose Pallas lowering asks for the TPU generation (lowered under a
# one-device TPU v5 lite abstract mesh, as pallas_kernels.NEEDS_TPU_MESH).
MESH = {"sign", "sign_int", "vmem_shared", "empty_ref", "has_memory_space",
        "bad:has_memory_space_vmem",
        "bad:empty_ref_scale", "core_map1", "emit_pipeline_b2",
        "emit_pipeline_b3", "bad:emit_pipeline_b3_as_b2",
        "bad:emit_pipeline_b2_body"}
# Lowered under an abstract mesh of another TPU kind: name -> (device_kind,
# num_cores). core_map over two TensorCores needs a two-core chip.
MESH_KIND = {"core_map": ("TPU v4", 2), "bad:core_map_reversed": ("TPU v4", 2)}

# name -> (body, inputs, outputs). Kernel name p_<name>, Pallas entry
# prim_<name>.
PRIMS = {}


def prim(name, ins, outs):
  def deco(body):
    PRIMS[name] = (body, ins, outs)
    return body
  return deco


def _bc(v, like):
  return jnp.full(like.shape, v, like.dtype)


# Outputs keep TUDA block rules (last dim a multiple of 128), so (M, 1)
# results are broadcast to (M, 128) before the store, as kernels do.

# --- batch 1: commonly used -------------------------------------------------
prim("reciprocal", [F], [F])(lambda x: pltpu.reciprocal(x, approx=False))
prim("reciprocal_approx", [F], [F])(lambda x: pltpu.reciprocal(x, approx=True))
prim("rsqrt", [F], [F])(lambda x: lax.rsqrt(x))
prim("logistic", [F], [F])(lambda x: jax.nn.sigmoid(x))
prim("erf", [F], [F])(lambda x: lax.erf(x))
prim("exp2", [F], [F])(lambda x: jnp.exp2(x))
prim("log1p", [F], [F])(lambda x: jnp.log1p(x))
prim("roll", [F], [F])(lambda x: pltpu.roll(x, shift=3, axis=1))
prim("roll_sublane", [F], [F])(lambda x: pltpu.roll(x, shift=2, axis=0))
prim("slice", [((8, 256), f32)], [F])(lambda x: x[:, 64:192])
prim("slice_rows", [F2], [F])(lambda x: x[8:, :])
prim("concatenate", [F, F], [((8, 256), f32)])(
    lambda a, b: jnp.concatenate([a, b], axis=1))
prim("concatenate_rows", [F, F], [F2])(
    lambda a, b: jnp.concatenate([a, b], axis=0))
prim("argmax", [F], [I])(
    lambda x: jnp.broadcast_to(
        jnp.argmax(x, axis=1, keepdims=True).astype(i32), (8, 128)))
prim("argmin", [F], [((1, 128), i32)])(
    lambda x: jnp.argmin(x, axis=0, keepdims=True).astype(i32))
prim("reduce_sum_rows", [F], [((1, 128), f32)])(
    lambda x: jnp.sum(x, axis=0, keepdims=True))
prim("reduce_max_rows", [F], [((1, 128), f32)])(
    lambda x: jnp.max(x, axis=0, keepdims=True))
prim("reduce_min", [F], [F])(
    lambda x: jnp.broadcast_to(jnp.min(x, axis=1, keepdims=True), (8, 128)))
prim("reduce_min_int", [I], [I])(
    lambda x: jnp.broadcast_to(jnp.min(x, axis=1, keepdims=True), (8, 128)))
prim("reduce_sum_all", [F], [((1, 128), f32)])(
    lambda x: jnp.full((1, 128), jnp.sum(x), f32))



# --- batch 2: the rest of elementwise math, bit ops and comparisons ---------
for _n, _f in [("abs", jnp.abs), ("ceil", jnp.ceil), ("floor", jnp.floor),
               ("sin", jnp.sin), ("cos", jnp.cos), ("tan", jnp.tan),
               ("sqrt", jnp.sqrt), ("tanh", jnp.tanh), ("neg", lax.neg),
               ("square", lax.square), ("log2", jnp.log2),
               ("sign", jnp.sign), ("erf_inv", lax.erf_inv),
               ("one_minus_square", lax.one_minus_square),
               ("round", lax.round), ("round_even", jnp.round),
               ("integer_pow", lambda x: x ** 3),
               ("integer_pow_neg", lambda x: lax.integer_pow(x, -2)),
               ("polynomial", lambda x: lax.polynomial(x, [1.5, -2.0, 0.5]))]:
  prim(_n, [F], [F])(_f)
prim("is_finite", [F], [I])(lambda x: jnp.isfinite(x).astype(i32))
prim("atan2", [F, F], [F])(lambda a, b: jnp.arctan2(a, b))
prim("pow", [F, F], [F])(lambda a, b: lax.pow(a, b))
prim("nextafter", [F, F], [F])(lambda a, b: lax.nextafter(a, b))
prim("fmuladd", [F, F, F], [F])(lambda a, b, c: lax.fmuladd(a, b, c))
prim("clamp", [F], [F])(lambda x: lax.clamp(-1.0, x, 2.0))
for _n, _f in [("abs_int", jnp.abs), ("neg_int", lax.neg),
               ("square_int", lax.square), ("sign_int", jnp.sign),
               ("not", lambda x: ~x),
               ("shift_right_arithmetic",
                lambda x: lax.shift_right_arithmetic(x, jnp.full_like(x, 3))),
               ("clz", lax.clz), ("population_count", lax.population_count),
               ("clamp_int", lambda x: lax.clamp(-5, x, 7))]:
  prim(_n, [I], [I])(_f)
prim("mulhi", [I, I], [I])(lambda a, b: lax.mulhi(a, b))
prim("mulhi_u", [U, U], [U])(lambda a, b: lax.mulhi(a, b))


# Deliberately wrong variants for the negative difftests: each is lowered
# under the name of the TUDA kernel it is compared with, and must differ.

# --- batch 3: shape operations ------------------------------------------
B16 = ((16, 128), bf16)
prim("pad", [F], [((8, 256), f32)])(lambda x: jnp.pad(x, ((0, 0), (0, 128))))
prim("pad_rows", [F], [F2])(
    lambda x: jnp.pad(x, ((8, 0), (0, 0)), constant_values=1.0))
prim("pad_both", [F], [((32, 512), f32)])(
    lambda x: jnp.pad(x, ((8, 16), (128, 256)), constant_values=-1.0))
prim("stack", [F, F], [F2])(lambda a, b: jnp.stack([a, b]).reshape(16, 128))
prim("split", [((8, 256), f32)], [F, F])(
    lambda x: tuple(jnp.split(x, 2, axis=1)))
prim("tile", [F], [((8, 256), f32)])(lambda x: jnp.tile(x, (1, 2)))
prim("tile_rows", [((1, 128), f32)], [F])(lambda x: jnp.tile(x, (8, 1)))
prim("take_along", [F, I], [F])(
    lambda x, i: jnp.take_along_axis(x, i, axis=1))
prim("dynamic_slice", [((8, 256), f32), ((1, 128), i32)], [F])(
    lambda x, i: lax.dynamic_slice(x, (0, i[0, 0]), (8, 128)))
prim("transpose", [((128, 256), f32)], [((256, 128), f32)])(lambda x: x.T)
prim("broadcast_row", [((1, 128), f32)], [F])(
    lambda x: jnp.broadcast_to(x, (8, 128)))
prim("reshape", [F2], [((8, 256), f32)])(lambda x: x.reshape(8, 256))
prim("squeeze_expand", [F], [F])(
    lambda x: jnp.expand_dims(jnp.sum(x, axis=1), 1) * x)
prim("reduce_max_rows_keep", [F], [F])(
    lambda x: jnp.broadcast_to(jnp.max(x, axis=0, keepdims=True), (8, 128)))
prim("reduce_and", [I], [I])(
    lambda x: jnp.broadcast_to(
        jnp.all(x > 0, axis=1, keepdims=True).astype(i32), (8, 128)))
prim("reduce_or", [I], [I])(
    lambda x: jnp.broadcast_to(
        jnp.any(x > 0, axis=1, keepdims=True).astype(i32), (8, 128)))
prim("select_n", [I, F, F], [F])(lambda p, a, b: lax.select_n(p > 0, a, b))
prim("where_scalar", [F], [F])(lambda x: jnp.where(x > 0, x, 0.0))
prim("add_scalar", [F], [F])(lambda x: x + jnp.float32(2))
prim("convert_f32_s32", [F], [I])(lambda x: x.astype(i32))
prim("convert_s32_f32", [I], [F])(lambda x: x.astype(f32))
prim("convert_f32_bf16", [F2], [B16])(lambda x: x.astype(bf16))
prim("convert_bf16_f32", [B16], [F2])(lambda x: x.astype(f32))
prim("bitcast_convert", [F], [I])(lambda x: lax.bitcast_convert_type(x, i32))
prim("iota_lanes", [], [I])(lambda: lax.broadcasted_iota(i32, (8, 128), 1))
prim("dot_bf16", [B16, ((128, 128), bf16)], [F2])(
    lambda a, b: jnp.dot(a, b, preferred_element_type=f32))
prim("dot_int8", [((32, 128), i8), ((128, 128), i8)], [((32, 128), i32)])(
    lambda a, b: jnp.dot(a, b, preferred_element_type=i32))
prim("dot_tn", [((128, 128), f32), ((128, 128), f32)], [((128, 128), f32)])(
    lambda a, b: lax.dot_general(a, b, (((0,), (0,)), ((), ())),
                                 preferred_element_type=f32))
prim("dot_highest", [F, ((128, 128), f32)], [F])(
    lambda a, b: jnp.dot(a, b, precision=lax.Precision.HIGHEST,
                         preferred_element_type=f32))
prim("transpose_bf16", [((128, 256), bf16)], [((256, 128), bf16)])(
    lambda x: x.T)
prim("convert_bf16_s32", [B16], [((16, 128), i32)])(lambda x: x.astype(i32))
prim("convert_s8_s32", [((32, 128), i8)], [((32, 128), i32)])(
    lambda x: x.astype(i32))
prim("convert_s32_s8", [((32, 128), i32)], [((32, 128), i8)])(
    lambda x: x.astype(i8))
prim("convert_u32_f32", [U], [F])(lambda x: x.astype(f32))
prim("convert_f32_u32", [F], [U])(lambda x: x.astype(u32))
prim("convert_bool_f32", [F], [F])(lambda x: (x > 0).astype(f32))


# --- batch 4: rounding, packing, PRNG, MXU fifo, conv, top_k, hints ---------
prim("reduce_precision", [F], [F])(
    lambda x: lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7))
prim("stochastic_round", [F, U], [H])(
    lambda x, b: jnp.concatenate(
        [pltpu.stochastic_round(x, b, target_dtype=bf16)] * 2))
prim("pack_elementwise", [F, F], [U])(
    lambda a, b: pltpu.pack_elementwise([a, b], packed_dtype=bf16))
prim("unpack_elementwise", [U], [F])(
    lambda x: pltpu.unpack_elementwise(x, index=1, packed_dtype=bf16,
                                       unpacked_dtype=f32))
prim("delay", [F], [F])(lambda x: (pl.delay(100), x)[1])
prim("multiple_of", [F, ((1, 128), i32)], [F])(
    lambda x, i: x + pl.multiple_of(i[0, 0], 8).astype(f32))
prim("trace_value", [F], [F])(
    lambda x: (pltpu.trace_value("v", x[0, 0]), x)[1])
prim("debug_print", [F], [F])(
    lambda x: (pl.debug_print("v={}", x[0, 0]), x)[1])
prim("debug_print2", [F, I], [F])(
    lambda x, i: (pl.debug_print("x={} i={}", x[0, 0], i[0, 0]), x)[1])
prim("debug_check", [F], [F])(
    lambda x: (pl.debug_check(x[0, 0] > 0, "neg"), x)[1])
prim("unstack", [F2], [F])(lambda x: sum(jnp.unstack(x.reshape(2, 8, 128))))
prim("conv", [F, ((128, 128), f32)], [F])(
    lambda x, w: pltpu.conv(x, w, dimension_numbers=("NC", "IO", "NC"),
                            preferred_element_type=f32))
prim("conv1d", [F, ((4, 128, 128), f32)], [F])(
    lambda x, w: lax.conv_general_dilated(
        x[None], w, (1,), "SAME", dimension_numbers=("NWC", "WIO", "NWC"),
        preferred_element_type=f32)[0])


def _tile_k(v):
  return jnp.tile(v, (1, 128 // v.shape[1]))


prim("top_k4", [F], [F, I])(
    lambda x: tuple(_tile_k(v) for v in lax.top_k(x, 4, is_stable=False)))
prim("approx_top_k4", [F], [F, I])(
    lambda x: tuple(_tile_k(v) for v in lax.approx_max_k(x, 4)))
prim("top_k1", [F], [F, I])(
    lambda x: tuple(jnp.broadcast_to(v, (8, 128))
                    for v in lax.top_k(x, 1, is_stable=False)))

# Kernels that are not "load every input, then the body": name ->
# (kernel, inputs, outputs, scratch_shapes).
RAW = {}


# --- 3-D values ----------------------------------------------------------
_BDN = (((2,), (1,)), ((0,), (0,)))
prim("matmul_batched", [((2, 8, 128), f32), ((2, 128, 128), f32)],
     [((2, 8, 128), f32)])(
    lambda a, b: lax.dot_general(a, b, _BDN, preferred_element_type=f32))
prim("transpose3", [((8, 16, 128), f32)], [((16, 8, 128), f32)])(
    lambda x: jnp.transpose(x, (1, 0, 2)))
prim("transpose3_minor", [((2, 128, 256), f32)], [((2, 256, 128), f32)])(
    lambda x: jnp.transpose(x, (0, 2, 1)))
prim("broadcast3", [F], [((2, 8, 128), f32)])(
    lambda x: jnp.broadcast_to(x[None], (2, 8, 128)))


def raw(name, ins, outs, scratch=(), in_specs=None, out_specs=None):
  def deco(kernel):
    RAW[name] = (kernel, ins, outs, scratch, in_specs, out_specs)
    return kernel
  return deco


@raw("prng", [], [I])
def _prng(o_ref):
  pltpu.prng_seed(7)
  o_ref[...] = pltpu.prng_random_bits((8, 128))


@raw("semaphore_read", [F], [F], [pltpu.SemaphoreType.REGULAR])
def _sem_read(x_ref, o_ref, sem):
  v = pl.semaphore_read(sem)
  o_ref[...] = x_ref[...] + v.astype(f32)


@raw("touch", [F], [F])
def _touch(x_ref, o_ref):
  pltpu.touch(x_ref)
  o_ref[...] = x_ref[...]


@raw("mxu_fifo", [F, ((128, 128), f32)], [F])
def _mxu_fifo(a_ref, b_ref, o_ref):
  pltpu.matmul_push_rhs(b_ref[...], staging_register=0, mxu_index=0)
  pltpu.matmul_lhs_fifo(a_ref[...], mxu_index=0, load_staged_rhs=0)
  o_ref[...] = pltpu.matmul_pop_fifo((8, 128), f32, mxu_index=0)


@raw("mxu_fifo_reuse", [F, F, ((128, 128), f32)], [F, F])
def _mxu_fifo_reuse(a_ref, c_ref, b_ref, o_ref, p_ref):
  pltpu.matmul_push_rhs(b_ref[...], staging_register=1, mxu_index=1)
  pltpu.matmul_lhs_fifo(a_ref[...], mxu_index=1, load_staged_rhs=1)
  o_ref[...] = pltpu.matmul_pop_fifo((8, 128), f32, mxu_index=1)
  pltpu.matmul_lhs_fifo(c_ref[...], mxu_index=1)
  p_ref[...] = pltpu.matmul_pop_fifo((8, 128), f32, mxu_index=1)



# Narrow element types: f16, fp8 (e4m3fn, e5m2) and int4, one native tile.
for _n, _t, _m in [("f16", jnp.float16, 16), ("e4m3", jnp.float8_e4m3fn, 32),
                   ("e5m2", jnp.float8_e5m2, 32), ("i4", jnp.int4, 64),
                   ("e2m1", jnp.float4_e2m1fn, 64)]:
  prim("copy_" + _n, [((_m, 128), _t)], [((_m, 128), _t)])(lambda x: x)
  prim("cvt_%s_f32" % _n, [((_m, 128), _t)], [((_m, 128), f32)])(
      lambda x: x.astype(f32))
  prim("cvt_f32_" + _n, [((_m, 128), f32)], [((_m, 128), _t)])(
      functools.partial(lambda t, x: x.astype(t), _t))

_ANY = pl.BlockSpec(memory_space=pl.ANY)


@raw("sem_array", [F], [F], [pltpu.SemaphoreType.REGULAR((4,))])
def _sem_array(x_ref, o_ref, sems):
  pl.semaphore_signal(sems.at[1], 2)
  pl.semaphore_wait(sems.at[1], 2)
  o_ref[...] = x_ref[...]


@raw("dma_sem_2d", [F], [F],
     [pltpu.VMEM((8, 128), f32), pltpu.SemaphoreType.DMA((2, 3))],
     in_specs=[_ANY])
def _dma_sem_2d(x_hbm, o_ref, buf, sems):
  copy = pltpu.make_async_copy(x_hbm, buf, sems.at[1, 0])
  copy.start()
  copy.wait()
  o_ref[...] = buf[...]


@raw("vmem_shared", [F], [F], [pltpu.VMEM_SHARED((8, 128), f32)],
     in_specs=[_ANY], out_specs=_ANY)
def _vmem_shared(x_hbm, o_hbm, sh):
  pltpu.sync_copy(x_hbm, sh)
  pltpu.sync_copy(sh, o_hbm)


@raw("strided_store", [F], [F2])
def _strided_store(x_ref, o_ref):
  v = x_ref[...]
  o_ref[pl.ds(0, 8, stride=2), :] = v
  o_ref[pl.ds(1, 8, stride=2), :] = v * 2.0


@raw("empty_ref", [F], [F])
def _empty_ref(x_ref, o_ref):
  buf = jax.empty_ref(jax.ShapeDtypeStruct((8, 128), f32),
                      memory_space=pltpu.VMEM)
  buf[...] = x_ref[...] * 2.0
  o_ref[...] = buf[...] + 1.0


def _has_memory_space(space, add):
  """Copy x (an ANY ref) to o, then add `add` when x sits in `space`."""
  from jax._src.pallas.mosaic import primitives as tpu_prims

  def kernel(x_any, o_ref):
    pltpu.sync_copy(x_any, o_ref)

    @pl.when(tpu_prims.has_memory_space(x_any, space))
    def _():
      o_ref[...] = o_ref[...] + add
  return kernel


raw("has_memory_space", [F], [F], in_specs=[_ANY])(
    _has_memory_space(pltpu.HBM, 1.0))


def _core_map(name, n, reverse=False):
  """pl.kernel over a TensorCoreMesh of n cores: core c copies rows
  [8c, 8c + 8) from HBM to HBM (to the mirrored rows with reverse)."""
  def fn(x):
    mesh = pltpu.TensorCoreMesh(axis_name="core", num_cores=n)

    def body(x_ref, o_ref):
      c = lax.axis_index("core")
      d = (n - 1 - c) * 8 if reverse else c * 8
      pltpu.sync_copy(x_ref.at[pl.ds(c * 8, 8)], o_ref.at[pl.ds(d, 8)])

    return pl.kernel(body, out_type=jax.ShapeDtypeStruct((8 * n, 128), f32),
                     mesh=mesh, name=name)(x)
  return fn, [((8 * n, 128), f32)]


def _emit_pipeline(name, nbuf, add=1.0):
  """pltpu.emit_pipeline over 8-row blocks of a (32, 128) HBM array, with
  nbuf input buffers: o = x + add."""
  def kernel(x_hbm, o_hbm):
    def inner(x_ref, o_ref):
      o_ref[...] = x_ref[...] + add

    pltpu.emit_pipeline(
        inner, grid=(4,),
        in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0),
                               pipeline_mode=pl.Buffered(nbuf))],
        out_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))])(x_hbm, o_hbm)

  def fn(x):  # _raw_call is defined further down
    return _raw_call(name, kernel, [((32, 128), f32)], [((32, 128), f32)], (),
                     in_specs=[_ANY], out_specs=_ANY)[0](x)

  return fn, [((32, 128), f32)]


CALLS = {"core_map": _core_map("p_core_map", 2),
         "emit_pipeline_b2": _emit_pipeline("p_emit_pipeline_b2", 2),
         "emit_pipeline_b3": _emit_pipeline("p_emit_pipeline_b3", 3),
         "core_map1": _core_map("p_core_map1", 1)}
BAD_CALLS = {"core_map_reversed": _core_map("p_core_map", 2, reverse=True),
             "emit_pipeline_b3_as_b2": _emit_pipeline("p_emit_pipeline_b3", 2),
             "emit_pipeline_b2_body": _emit_pipeline("p_emit_pipeline_b2", 2,
                                                     add=2.0)}

def _raw_call(name, kernel, ins, outs, scratch, in_specs=None, out_specs=None):
  out_shape = [jax.ShapeDtypeStruct(s, d) for s, d in outs]
  kw = {}
  if in_specs is not None:
    kw["in_specs"] = in_specs
  if out_specs is not None:
    kw["out_specs"] = out_specs

  def fn(*args):
    return pl.pallas_call(
        kernel, name=name,
        out_shape=out_shape if len(outs) > 1 else out_shape[0],
        scratch_shapes=list(scratch), **kw)(*args)

  return fn, list(ins)

BAD = {}


def bad(name, target, ins, outs):
  def deco(body):
    BAD[name] = (target, body, ins, outs)
    return body
  return deco


bad("reciprocal_approx", "reciprocal", [F], [F])(
    lambda x: pltpu.reciprocal(x, approx=True))
bad("roll_shift", "roll", [F], [F])(lambda x: pltpu.roll(x, shift=4, axis=1))
bad("slice_offset", "slice", [((8, 256), f32)], [F])(lambda x: x[:, 0:128])
bad("concatenate_swapped", "concatenate", [F, F], [((8, 256), f32)])(
    lambda a, b: jnp.concatenate([b, a], axis=1))
bad("argmax_is_argmin", "argmax", [F], [I])(
    lambda x: jnp.broadcast_to(
        jnp.argmin(x, axis=1, keepdims=True).astype(i32), (8, 128)))
bad("reduce_min_is_max", "reduce_min_int", [I], [I])(
    lambda x: jnp.broadcast_to(jnp.max(x, axis=1, keepdims=True), (8, 128)))
bad("round_is_round_even", "round", [F], [F])(lambda x: jnp.round(x))
bad("nextafter_swapped", "nextafter", [F, F], [F])(
    lambda a, b: lax.nextafter(b, a))
bad("clamp_int_bound", "clamp_int", [I], [I])(lambda x: lax.clamp(-5, x, 6))
bad("mulhi_unsigned", "mulhi", [U, U], [U])(lambda a, b: lax.mulhi(a, b))
bad("pad_rows_value", "pad_rows", [F], [F2])(
    lambda x: jnp.pad(x, ((8, 0), (0, 0)), constant_values=0.0))
bad("take_along_axis0", "take_along", [F, I], [F])(
    lambda x, i: jnp.take_along_axis(x, i, axis=0))
bad("reduce_and_is_or", "reduce_and", [I], [I])(
    lambda x: jnp.broadcast_to(
        jnp.any(x > 0, axis=1, keepdims=True).astype(i32), (8, 128)))
bad("stack_swapped", "stack", [F, F], [F2])(
    lambda a, b: jnp.stack([b, a]).reshape(16, 128))
bad("reduce_precision_bits", "reduce_precision", [F], [F])(
    lambda x: lax.reduce_precision(x, exponent_bits=8, mantissa_bits=10))
bad("unpack_index0", "unpack_elementwise", [U], [F])(
    lambda x: pltpu.unpack_elementwise(x, index=0, packed_dtype=bf16,
                                       unpacked_dtype=f32))
bad("conv1d_padding", "conv1d", [F, ((4, 128, 128), f32)], [F])(
    lambda x, w: lax.conv_general_dilated(
        x[None], w, (1,), [(2, 1)], dimension_numbers=("NWC", "WIO", "NWC"),
        preferred_element_type=f32)[0])
bad("top_k_k2", "top_k4", [F], [F, I])(
    lambda x: tuple(_tile_k(v) for v in lax.top_k(x, 2, is_stable=False)))
bad("debug_print_format", "debug_print", [F], [F])(
    lambda x: (pl.debug_print("w={}", x[0, 0]), x)[1])
bad("cvt_e2m1_via_bf16", "cvt_e2m1_f32", [((64, 128), jnp.float4_e2m1fn)],
    [((64, 128), f32)])(lambda x: x.astype(bf16).astype(f32))
bad("cvt_e4m3_via_bf16", "cvt_e4m3_f32", [((32, 128), jnp.float8_e4m3fn)],
    [((32, 128), f32)])(lambda x: x.astype(bf16).astype(f32))

# Negatives that need a raw kernel: name -> (target, kernel, ins, outs,
# scratch, in_specs, out_specs).
RAWBAD = {}


bad("matmul_batched_highest", "matmul_batched",
    [((2, 8, 128), f32), ((2, 128, 128), f32)], [((2, 8, 128), f32)])(
    lambda a, b: lax.dot_general(a, b, _BDN, precision=lax.Precision.HIGHEST,
                                 preferred_element_type=f32))
bad("transpose3_plus", "transpose3", [((8, 16, 128), f32)],
    [((16, 8, 128), f32)])(lambda x: jnp.transpose(x, (1, 0, 2)) + 1.0)
bad("broadcast3_scale", "broadcast3", [F], [((2, 8, 128), f32)])(
    lambda x: jnp.broadcast_to(x[None] * 2.0, (2, 8, 128)))


def bad_raw(name, target, ins, outs, scratch=(), in_specs=None,
            out_specs=None):
  def deco(kernel):
    RAWBAD[name] = (target, kernel, ins, outs, scratch, in_specs, out_specs)
    return kernel
  return deco


@bad_raw("sem_array_index", "sem_array", [F], [F],
         [pltpu.SemaphoreType.REGULAR((4,))])
def _sem_array_index(x_ref, o_ref, sems):
  pl.semaphore_signal(sems.at[2], 2)
  pl.semaphore_wait(sems.at[2], 2)
  o_ref[...] = x_ref[...]


@bad_raw("strided_store_swapped", "strided_store", [F], [F2])
def _strided_store_swapped(x_ref, o_ref):
  v = x_ref[...]
  o_ref[pl.ds(1, 8, stride=2), :] = v
  o_ref[pl.ds(0, 8, stride=2), :] = v * 2.0


@bad_raw("empty_ref_scale", "empty_ref", [F], [F])
def _empty_ref_scale(x_ref, o_ref):
  buf = jax.empty_ref(jax.ShapeDtypeStruct((8, 128), f32),
                      memory_space=pltpu.VMEM)
  buf[...] = x_ref[...] * 3.0
  o_ref[...] = buf[...] + 1.0


bad_raw("has_memory_space_vmem", "has_memory_space", [F], [F],
        in_specs=[_ANY])(_has_memory_space(pltpu.VMEM, 1.0))


@bad_raw("dma_sem_2d_transposed", "dma_sem_2d", [F], [F],
         [pltpu.VMEM((8, 128), f32), pltpu.SemaphoreType.DMA((3, 2))],
         in_specs=[_ANY])
def _dma_sem_2d_transposed(x_hbm, o_ref, buf, sems):
  copy = pltpu.make_async_copy(x_hbm, buf, sems.at[1, 0])
  copy.start()
  copy.wait()
  o_ref[...] = buf[...]


def kernels():
  out = {}
  for name, (body, ins, outs) in PRIMS.items():
    out["prim_" + name] = _call("p_" + name, body, ins, outs)
  for name, (kernel, ins, outs, *rest) in RAW.items():
    out["prim_" + name] = _raw_call("p_" + name, kernel, ins, outs, *rest)
  for name, call in CALLS.items():
    out["prim_" + name] = call
  for name, (target, body, ins, outs) in BAD.items():
    out["primbad_" + name] = _call("p_" + target, body, ins, outs)
  for name, call in BAD_CALLS.items():
    out["primbad_" + name] = call
  for name, (target, kernel, ins, outs, *rest) in RAWBAD.items():
    out["primbad_" + name] = _raw_call("p_" + target, kernel, ins, outs, *rest)
  return out
