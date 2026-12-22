#!/usr/bin/env python3
"""Pallas equivalents of the TUDA examples, lowered to TPU StableHLO on any host.

Each kernel here must mean exactly what the matching C++ kernel in
examples/ means: same grid, block shapes, index maps, dimension
semantics, dtypes and body. Lowering uses jax.export with platforms=["tpu"], so
no TPU (and no libtpu) is needed. Without a TPU backend jax lowers in
forward-compatible mode and serializes the Mosaic body at version 15, the
same version tpu-opt uses by default.

  python3 pallas_kernels.py --out DIR [kernel ...]
writes DIR/<kernel>.pallas.stablehlo.mlir for each kernel (default: all).
"""
import argparse
import os
import sys

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


# --- vector_add: examples/vector_add/vector_add_kernel.cpp ------------------
# TUDA_KERNEL("grid=4", "semantics=parallel", "index_map=i,0;i,0;i,0")
# void vector_add(VmemRef<float,8,128> x, y, z) { store(z, load(x) + load(y)); }
def vector_add_kernel(x_ref, y_ref, z_ref):
  z_ref[...] = x_ref[...] + y_ref[...]


def vector_add(x, y):
  block = pl.BlockSpec((8, 128), lambda i: (i, 0))
  return pl.pallas_call(
      vector_add_kernel,
      name="vector_add",
      grid=(4,),
      in_specs=[block, block],
      out_specs=block,
      out_shape=jax.ShapeDtypeStruct((32, 128), jnp.float32),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
  )(x, y)


# --- accumulate: examples/graph/accumulate_kernel.cpp ----------------------
# TUDA_KERNEL("grid=2x2", "semantics=parallel,parallel", "alias=0:0")
# void accumulate(Tile acc, Tile x, Tile out) { store(out, load(acc) + load(x)); }
def accumulate_kernel(acc_ref, x_ref, o_ref):
  o_ref[...] = acc_ref[...] + x_ref[...]


def accumulate(acc, x):
  block = pl.BlockSpec((128, 128), lambda i, j: (i, j))
  return pl.pallas_call(
      accumulate_kernel,
      name="accumulate",
      grid=(2, 2),
      in_specs=[block, block],
      out_specs=block,
      out_shape=jax.ShapeDtypeStruct((256, 256), jnp.float32),
      input_output_aliases={0: 0},
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel")),
  )(acc, x)


# --- matmul_bf16: examples/vector_add/matmul_kernel.cpp ---------------------
# TUDA_KERNEL("grid=2x2", "semantics=parallel,parallel", "index_map=i,0;0,j;i,j")
# acc = full<float,128,128>(0); acc = matmul(load(a), load(b), acc); store(c, acc)
TM, TK, TN = 128, 512, 128


# Pallas' dot lowering itself starts from a zero f32 accumulator and emits
# tpu.matmul(a, b, zeros), which is what TUDA's full(0) + matmul(a, b, acc)
# means. Writing `zeros + dot(...)` here would add an extra arith.addf.
def matmul_bf16_kernel(a_ref, b_ref, c_ref):
  c_ref[...] = jnp.dot(a_ref[...], b_ref[...],
                       preferred_element_type=jnp.float32)


def matmul_bf16(a, b):
  return pl.pallas_call(
      matmul_bf16_kernel,
      name="matmul_bf16",
      grid=(2, 2),
      in_specs=[pl.BlockSpec((TM, TK), lambda i, j: (i, 0)),
                pl.BlockSpec((TK, TN), lambda i, j: (0, j))],
      out_specs=pl.BlockSpec((TM, TN), lambda i, j: (i, j)),
      out_shape=jax.ShapeDtypeStruct((256, 256), jnp.float32),
      compiler_params=pltpu.CompilerParams(
          dimension_semantics=("parallel", "parallel")),
  )(a, b)


# --- matmul_acc: examples/scratch/matmul_acc_kernel.cpp ---------------------
# TUDA_KERNEL("grid=2x2x4", "semantics=parallel,parallel,arbitrary",
#             "index_map=i,k;k,j;i,j", "scratch=1")
# The C++ kernel's last parameter `acc` is the scratch buffer below.
BM, BK, BN = 128, 128, 128


def matmul_acc_kernel(x_ref, y_ref, o_ref, acc_ref, *unused_scratch):
  @pl.when(pl.program_id(2) == 0)
  def _():
    acc_ref[...] = jnp.zeros_like(acc_ref)

  acc_ref[...] += jnp.dot(x_ref[...], y_ref[...],
                          preferred_element_type=jnp.float32)

  @pl.when(pl.program_id(2) == pl.num_programs(2) - 1)
  def _():
    o_ref[...] = acc_ref[...]


def _matmul_acc(scratch_shapes):
  def fn(x, y):
    return pl.pallas_call(
        matmul_acc_kernel,
        name="matmul_acc",
        grid=(2, 2, 4),
        in_specs=[pl.BlockSpec((BM, BK), lambda i, j, k: (i, k)),
                  pl.BlockSpec((BK, BN), lambda i, j, k: (k, j))],
        out_specs=pl.BlockSpec((BM, BN), lambda i, j, k: (i, j)),
        out_shape=jax.ShapeDtypeStruct((256, 256), jnp.float32),
        scratch_shapes=scratch_shapes,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
    )(x, y)
  return fn


matmul_acc = _matmul_acc([pltpu.VMEM((BM, BN), jnp.float32)])


# --- scoped, scoped_ret: examples/scratch/scoped_kernel.cpp -----------------
# TUDA_KERNEL("grid=4", "semantics=parallel", "index_map=i,0;i,0")
# run_scoped<VmemRef<float,8,128>>([&](tmp) { ... }) -> pl.run_scoped.
def scoped_kernel(x_ref, o_ref):
  def body(tmp_ref):
    tmp_ref[...] = x_ref[...] * 2.0
    o_ref[...] = tmp_ref[...] + x_ref[...]
  pl.run_scoped(body, pltpu.VMEM((8, 128), jnp.float32))


def scoped_ret_kernel(x_ref, o_ref):
  def body(tmp_ref):
    tmp_ref[...] = x_ref[...] * 2.0
    return tmp_ref[...] + x_ref[...]
  o_ref[...] = pl.run_scoped(body, pltpu.VMEM((8, 128), jnp.float32))


def _scoped(kernel, name):
  def fn(x):
    block = pl.BlockSpec((8, 128), lambda i: (i, 0))
    return pl.pallas_call(
        kernel, name=name, grid=(4,), in_specs=[block], out_specs=block,
        out_shape=jax.ShapeDtypeStruct((32, 128), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
    )(x)
  return fn


# --- dma_copy, dma_sync, dma_double_buffer: examples/dma/dma_kernel.cpp ----
# AnyRef<...> = BlockSpec(memory_space=pl.ANY); DmaSem / DmaSemArray<N> =
# pltpu.SemaphoreType.DMA / .DMA((N,)); slice<8,128>(x, r, 0) = x.at[pl.ds(r,
# 8)]; at(ref, s) = ref.at[s]; dma_start / dma_wait = make_async_copy(...)
# .start() / .wait(); sync_copy = pltpu.sync_copy.
F32 = jnp.float32


def dma_copy_kernel(x_hbm, o_ref, buf, sem):
  copy = pltpu.make_async_copy(x_hbm.at[pl.ds(pl.program_id(0) * 8, 8)], buf,
                               sem)
  copy.start()
  copy.wait()
  o_ref[...] = buf[...] * 2.0


def dma_copy(x):
  return pl.pallas_call(
      dma_copy_kernel, name="dma_copy", grid=(4,),
      in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((32, 128), F32),
      scratch_shapes=[pltpu.VMEM((8, 128), F32), pltpu.SemaphoreType.DMA],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
  )(x)


def dma_sync_kernel(x_hbm, o_hbm, buf, sem):
  pltpu.sync_copy(x_hbm, buf)
  copy = pltpu.make_async_copy(buf, o_hbm, sem.at[1])
  copy.start()
  copy.wait()


def dma_sync(x):
  return pl.pallas_call(
      dma_sync_kernel, name="dma_sync", grid=(1,),
      in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=pl.BlockSpec(memory_space=pl.ANY),
      out_shape=jax.ShapeDtypeStruct((8, 128), F32),
      scratch_shapes=[pltpu.VMEM((8, 128), F32),
                      pltpu.SemaphoreType.DMA((2,))],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
  )(x)


# C++ `i % 2` is a truncating remainder (arith.remsi); jnp's `%` is a floor
# modulo (a select chain), so the reference uses lax.rem.
def dma_double_buffer_kernel(x_hbm, o_ref, buf, sem):
  i = pl.program_id(0)
  n = pl.num_programs(0)
  slot = jax.lax.rem(i, 2)

  def copy(chunk, s):
    return pltpu.make_async_copy(x_hbm.at[pl.ds(chunk * 8, 8)], buf.at[s],
                                 sem.at[s])

  @pl.when(i == 0)
  def _():
    copy(i, slot).start()

  @pl.when(i + 1 < n)
  def _():
    copy(i + 1, 1 - slot).start()

  copy(i, slot).wait()
  o_ref[...] = buf[slot] + 1.0


def dma_double_buffer(x):
  return pl.pallas_call(
      dma_double_buffer_kernel, name="dma_double_buffer", grid=(4,),
      in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((32, 128), F32),
      scratch_shapes=[pltpu.VMEM((2, 8, 128), F32),
                      pltpu.SemaphoreType.DMA((2,))],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
  )(x)


# --- prefetch_gather, smem_scale: examples/smem/smem_kernel.cpp ------------
# SmemRef = SMEM; "prefetch=1" = PrefetchScalarGridSpec(num_scalar_prefetch=1);
# index_map atom p0[i] = idx[i]; sload / sstore = smem_ref[i] / smem_ref[i] = v.
def prefetch_gather_kernel(idx_ref, x_ref, o_ref, cnt_ref):
  s = idx_ref[pl.program_id(0)]
  cnt_ref[0] = s + 1
  o_ref[...] = x_ref[...] * cnt_ref[0].astype(F32)


def _prefetch_gather(x_index_map):
  def fn(idx, x):
    return pl.pallas_call(
        prefetch_gather_kernel, name="prefetch_gather",
        out_shape=jax.ShapeDtypeStruct((32, 128), F32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(4,),
            in_specs=[pl.BlockSpec((8, 128), x_index_map)],
            out_specs=pl.BlockSpec((8, 128), lambda i, idx: (i, 0)),
            scratch_shapes=[pltpu.SMEM((1,), jnp.int32)]),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",)),
    )(idx, x)
  return fn


prefetch_gather = _prefetch_gather(lambda i, idx: (idx[i], 0))


def smem_scale_kernel(a_ref, x_ref, o_ref):
  o_ref[...] = x_ref[...] * a_ref[1]


def smem_scale(a, x):
  return pl.pallas_call(
      smem_scale_kernel, name="smem_scale", grid=(1,),
      in_specs=[pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec((8, 128), lambda i: (0, 0))],
      out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
      out_shape=jax.ShapeDtypeStruct((8, 128), F32),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
  )(a, x)


# --- dyn_slice, nd_block: examples/dynamic/dynamic_kernel.cpp ---------------
# load<M,N>(ref, r, c) = ref[pl.ds(r, M), pl.ds(c, N)]; store_masked =
# pltpu.store(ref.at[...], v, mask=m); iota<M,N,D> = lax.broadcasted_iota.
def _dyn_slice_kernel(mask_lanes):
  def kernel(x_ref, o_ref):
    v = x_ref[pl.ds(pl.program_id(0) * 8, 8), :]
    o_ref[pl.ds(0, 8), :] = v
    lane = jax.lax.broadcasted_iota(jnp.int32, (8, 128), 1)
    pltpu.store(o_ref.at[pl.ds(8, 8), :], v + 1.0, mask=lane < mask_lanes)
    o_ref[pl.ds(16, 8), :] = jnp.where(lane < 32, v, 0.0)
  return kernel


def _dyn_slice(mask_lanes):
  def fn(x):
    return pl.pallas_call(
        _dyn_slice_kernel(mask_lanes), name="dyn_slice", grid=(2,),
        in_specs=[pl.BlockSpec((32, 128), lambda i: (0, 0))],
        out_specs=pl.BlockSpec((24, 128), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((48, 128), F32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",)),
    )(x)
  return fn


dyn_slice = _dyn_slice(64)


def nd_block_kernel(x_ref, o_ref):
  o_ref[0, 0] = x_ref[0, 0] * 2.0
  o_ref[0, 1, pl.ds(8, 8), :] = x_ref[0, 1, pl.ds(0, 8), :]


def nd_block(x):
  block = pl.BlockSpec((1, 2, 16, 128), lambda i: (i, 0, 0, 0))
  return pl.pallas_call(
      nd_block_kernel, name="nd_block", grid=(2,), in_specs=[block],
      out_specs=block, out_shape=jax.ShapeDtypeStruct((2, 2, 16, 128), F32),
      compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
  )(x)


def _loop_call(kernel, name):
  def fn(x):
    block = pl.BlockSpec((8, 128), lambda i: (i, 0))
    return pl.pallas_call(
        kernel, name=name, grid=(2,), in_specs=[block], out_specs=block,
        out_shape=jax.ShapeDtypeStruct((16, 128), F32))(x)
  return fn


def while_acc_kernel(x_ref, o_ref):
  n = pl.program_id(0) + 2

  def body(c):
    k, acc = c
    return k + 1, acc + x_ref[...]

  _, acc = jax.lax.while_loop(lambda c: c[0] < n, body,
                              (0, jnp.zeros((8, 128), F32)))
  o_ref[...] = jax.lax.fori_loop(0, n, lambda j, a: a * 2.0, acc)


# Pallas has no break: the state carries a "broke" flag that the condition
# checks, which is what TUDA lowers a C++ break to.
def _while_break_kernel(with_break):
  def kernel(x_ref, o_ref):
    n = pl.program_id(0) + 2

    def cond(c):
      k, _, brk = c
      return (k < 8) & jnp.logical_not(brk) if with_break else k < 8

    def body(c):
      k, acc, brk = c
      acc = acc + x_ref[...]
      k = k + 1
      return k, acc, jnp.where(k == n, True, brk)

    _, acc, _ = jax.lax.while_loop(
        cond, body, (0, jnp.zeros((8, 128), F32), False))
    o_ref[...] = acc
  return kernel


def for_continue_kernel(x_ref, o_ref):
  def body(j, a):
    return jax.lax.cond(j != 2, lambda: a + a, lambda: a)

  o_ref[...] = jax.lax.fori_loop(0, 4, body, x_ref[...])


while_acc = _loop_call(while_acc_kernel, "while_acc")
while_break = _loop_call(_while_break_kernel(True), "while_break")
for_continue = _loop_call(for_continue_kernel, "for_continue")


# switch, goto and early return (examples/jumps). Pallas has none of them:
# the same control flow is written with lax.cond and flags carried through
# lax.while_loop, which is what TUDA lowers them to. Each kernel takes a
# parameter that the negative tests use to break it in one place.
def _jumps_call(kernel, name):
  def fn(x):
    block = pl.BlockSpec((8, 128), lambda i: (i, 0))
    return pl.pallas_call(
        kernel, name=name, grid=(4,), in_specs=[block], out_specs=block,
        out_shape=jax.ShapeDtypeStruct((32, 128), F32),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",)),
    )(x)
  return fn


def _switch_chain_kernel(grouped):
  def kernel(x_ref, o_ref):
    a = x_ref[...]
    g = pl.program_id(0)
    # Each label's test is made where the previous one failed, inside its
    # else branch.
    second = lambda: ((g == 1) | (g == 2)) if grouped else g == 1
    o_ref[...] = jax.lax.cond(
        g == 0, lambda: a * 2.0,
        lambda: jax.lax.cond(second(), lambda: a + 1.0, lambda: a - 1.0))
  return kernel


def _switch_fall_kernel(falls):
  def kernel(x_ref, o_ref):
    r = x_ref[...]
    g = pl.program_id(0)
    c0 = g == 0
    r = jax.lax.cond(c0, lambda: r * 2.0, lambda: r)
    c1 = g == 1
    # case 1 runs when case 0 fell into it, or on its own label.
    run1 = (c0 | c1) if falls else c1
    fall = jnp.where(run1, True, c0)
    r = jax.lax.cond(run1, lambda: r + 1.0, lambda: r)
    done = run1
    run_default = (fall | jnp.logical_not(c0 | c1)) & jnp.logical_not(done)
    o_ref[...] = jax.lax.cond(run_default, lambda: r - 1.0, lambda: r)
  return kernel


def _goto_out_kernel(skips):
  def kernel(x_ref, o_ref):
    n = pl.program_id(0) + 1

    def cond(c):
      jumped, _, j = c
      return (j < 3) & jnp.logical_not(jumped)

    def body(c):
      jumped, a, j = c
      jumped = jnp.where(j == n, True, jumped)
      a, j = jax.lax.cond(jumped, lambda: (a, j), lambda: (a + a, j + 1))
      return jumped, a, j

    jumped, a, _ = jax.lax.while_loop(cond, body, (False, x_ref[...], 0))
    if skips:
      a = jax.lax.cond(jumped, lambda: a, lambda: a * 3.0)
    else:
      a = a * 3.0
    o_ref[...] = a
  return kernel


def _early_return_kernel(exits):
  def kernel(x_ref, o_ref):
    a = x_ref[...]
    g = pl.program_id(0)

    @pl.when(g == 0)
    def _():
      o_ref[...] = a

    @pl.when(g != 0)
    def _():
      n = g + 2

      def cond(c):
        ret, _, _, j = c
        return (j < 4) & jnp.logical_not(ret) if exits else j < 4

      def body(c):
        ret, val, b, j = c
        hit = j == n
        ret = jnp.where(hit, True, ret)
        val = jnp.where(hit, b, val)
        b, j = jax.lax.cond(ret, lambda: (b, j), lambda: (b + b, j + 1))
        return ret, val, b, j

      ret, val, b, _ = jax.lax.while_loop(
          cond, body, (False, jnp.zeros((8, 128), F32), a, 0))
      o_ref[...] = jax.lax.cond(ret, lambda: val, lambda: b * 3.0)
  return kernel


switch_chain = _jumps_call(_switch_chain_kernel(True), "switch_chain")
switch_fall = _jumps_call(_switch_fall_kernel(True), "switch_fall")
goto_out = _jumps_call(_goto_out_kernel(True), "goto_out")
early_return = _jumps_call(_early_return_kernel(True), "early_return")


# --- deliberately wrong variants (negative tests) ---------------------------
# Each differs from TUDA's vector_add in one way that changes the kernel; the
# difftest must report it as a semantic difference (test/difftest/CMakeLists).
def _vector_add_variant(body=None, index_map=lambda i: (i, 0),
                        semantics=("parallel",)):
  def kernel(x_ref, y_ref, z_ref):
    z_ref[...] = (body or (lambda a, b: a + b))(x_ref[...], y_ref[...])

  def fn(x, y):
    block = pl.BlockSpec((8, 128), index_map)
    return pl.pallas_call(
        kernel, name="vector_add", grid=(4,), in_specs=[block, block],
        out_specs=block,
        out_shape=jax.ShapeDtypeStruct((32, 128), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=semantics),
    )(x, y)
  return fn


def _scoped_no_region_kernel(x_ref, o_ref):
  o_ref[...] = x_ref[...] * 2.0 + x_ref[...]


# Pallas lowers run_scoped only with a TPU in view (it asks the TPU generation
# for the scoped-allocation rules); on a CPU host that means an abstract TPU
# mesh. Under it Pallas also adds an identity vector.shape_cast before each
# store, which canonicalize removes (mosaic_diff counts that as cosmetic).
# The output does not depend on the device kind (checked for TPU v4, v5 lite
# and v6 lite at the pinned jax).
def _dma_copy_no_wait_kernel(x_hbm, o_ref, buf, sem):
  pltpu.make_async_copy(x_hbm.at[pl.ds(pl.program_id(0) * 8, 8)], buf,
                        sem).start()
  o_ref[...] = buf[...] * 2.0


def _dma_copy_variant(kernel, in_space=pl.ANY):
  def fn(x):
    return pl.pallas_call(
        kernel, name="dma_copy", grid=(4,),
        in_specs=[pl.BlockSpec(memory_space=in_space)],
        out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((32, 128), F32),
        scratch_shapes=[pltpu.VMEM((8, 128), F32), pltpu.SemaphoreType.DMA],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("arbitrary",)),
    )(x)
  return fn


# The second copy into the slot being computed on (a double-buffer race).
def _dma_double_buffer_same_slot_kernel(x_hbm, o_ref, buf, sem):
  i = pl.program_id(0)
  n = pl.num_programs(0)
  slot = jax.lax.rem(i, 2)

  def copy(chunk, s):
    return pltpu.make_async_copy(x_hbm.at[pl.ds(chunk * 8, 8)], buf.at[s],
                                 sem.at[s])

  @pl.when(i == 0)
  def _():
    copy(i, slot).start()

  @pl.when(i + 1 < n)
  def _():
    copy(i + 1, slot).start()

  copy(i, slot).wait()
  o_ref[...] = buf[slot] + 1.0


def _dma_double_buffer_same_slot(x):
  return pl.pallas_call(
      _dma_double_buffer_same_slot_kernel, name="dma_double_buffer",
      grid=(4,), in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((32, 128), F32),
      scratch_shapes=[pltpu.VMEM((2, 8, 128), F32),
                      pltpu.SemaphoreType.DMA((2,))],
      compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
  )(x)


# --- flash attention: examples/flash_attention/flash_attention_kernel.cpp ----
# The Pallas TPU op itself (jax.experimental.pallas.ops.tpu.flash_attention),
# not a copy: non-causal, sm_scale 1.0, default block sizes (block_b 1,
# block_q = block_k_major = block_k = 128), grid (2, 2, 2, 4).
def flash_attention(q, k, v):
  from jax.experimental.pallas.ops.tpu import flash_attention as fa
  return fa.flash_attention(q, k, v, causal=False, sm_scale=1.0)


# The same op on bf16 q, k, v (examples/flash_attention/flash_attention_bf16_kernel.cpp).
flash_attention_bf16 = flash_attention


# causal=True (examples/flash_attention/flash_attention_causal_kernel.cpp):
# the kv index map selects block 0 above the diagonal, the kernel skips those
# blocks and masks the diagonal ones.
def flash_attention_causal(q, k, v):
  from jax.experimental.pallas.ops.tpu import flash_attention as fa
  return fa.flash_attention(q, k, v, causal=True, sm_scale=1.0)


# jax.vjp of the causal op (examples/flash_attention/flash_attention_bwd_kernel.cpp):
# the residual forward, dkv and dq kernels (three tpu_custom_calls; mosaic_diff
# compares the one named like the TUDA kernel).
def flash_attention_bwd(q, k, v):
  from jax.experimental.pallas.ops.tpu import flash_attention as fa
  f = lambda q, k, v: fa.flash_attention(q, k, v, causal=True, sm_scale=1.0)
  o, vjp = jax.vjp(f, q, k, v)
  return vjp(o)


def flash_attention_bwd_scaled(q, k, v):
  # Negative test: the same backward pass with sm_scale 0.125.
  from jax.experimental.pallas.ops.tpu import flash_attention as fa
  f = lambda q, k, v: fa.flash_attention(q, k, v, causal=True, sm_scale=0.125)
  o, vjp = jax.vjp(f, q, k, v)
  return vjp(o)


# The op's optional inputs (examples/flash_attention/flash_attention_ab_kernel.cpp
# and flash_attention_segment_ids_kernel.cpp): an f32 attention bias, and
# segment ids (the op broadcasts them to (2, 256, 128) and (2, 8, 512) before
# the kernel).
def flash_attention_ab(q, k, v, ab):
  from jax.experimental.pallas.ops.tpu import flash_attention as fa
  return fa.flash_attention(q, k, v, ab=ab, sm_scale=1.0)


def flash_attention_segment_ids(q, k, v, q_ids, kv_ids):
  from jax.experimental.pallas.ops.tpu import flash_attention as fa
  return fa.flash_attention(q, k, v, sm_scale=1.0,
                            segment_ids=fa.SegmentIds(q_ids, kv_ids))


def _flash_attention_scaled(q, k, v):
  from jax.experimental.pallas.ops.tpu import flash_attention as fa
  return fa.flash_attention(q, k, v, causal=False, sm_scale=0.125)


# --- jax's own Pallas TPU ops (examples/jax_ops/) ---------------------------
# Each entry calls the op in jax.experimental.pallas.ops.tpu itself, not a copy.
def jax_double(x):
  from jax.experimental.pallas.ops.tpu import example_kernel
  return example_kernel.double(x)


def jax_matmul(x, y):
  from jax.experimental.pallas.ops.tpu import matmul
  return matmul.matmul(x, y, block_shape=(128, 128))


jax_matmul_bf16 = jax_matmul


def jax_gmm(lhs, rhs, group_sizes):
  # megablox: the package re-exports gmm, hiding the module of the same name.
  import importlib
  gmm = importlib.import_module(
      "jax.experimental.pallas.ops.tpu.megablox.gmm")
  return gmm.gmm(lhs, rhs, group_sizes, preferred_element_type=jnp.float32)


def jax_tgmm(lhs, rhs, group_sizes):
  import importlib
  gmm = importlib.import_module(
      "jax.experimental.pallas.ops.tpu.megablox.gmm")
  return gmm.tgmm(lhs, rhs, group_sizes, preferred_element_type=jnp.float32)


def jax_philox(key):
  from jax.experimental.pallas.ops.tpu.random import philox
  return philox.philox_random_bits(key, 32, (16, 256))


def jax_threefry(key):
  from jax.experimental.pallas.ops.tpu.random import threefry
  return threefry.plthreefry_random_bits(key, 32, (16, 256))


def jax_splash(q, k, v):
  from jax.experimental.pallas.ops.tpu import splash_attention as sp
  mask = sp.MultiHeadMask([sp.CausalMask((512, 512))] * 2)
  kernel = sp.make_splash_mha_single_device(mask, head_shards=1,
                                            q_seq_shards=1)
  return kernel(q, k, v)


def jax_splash_bwd(q, k, v):
  # jax.vjp of the op: the residual forward, dkv and dq kernels (three
  # tpu_custom_calls; mosaic_diff compares the one named like the TUDA kernel).
  from jax.experimental.pallas.ops.tpu import splash_attention as sp
  mask = sp.MultiHeadMask([sp.CausalMask((512, 512))] * 2)
  kernel = sp.make_splash_mha_single_device(mask, head_shards=1,
                                            q_seq_shards=1)
  o, vjp = jax.vjp(kernel, q, k, v)
  return vjp(o)


def jax_splash_bwd_full_mask(q, k, v):
  # Negative test: the same backward pass with no causal mask.
  from jax.experimental.pallas.ops.tpu import splash_attention as sp
  mask = sp.MultiHeadMask([sp.FullMask((512, 512))] * 2)
  kernel = sp.make_splash_mha_single_device(mask, head_shards=1,
                                            q_seq_shards=1)
  o, vjp = jax.vjp(kernel, q, k, v)
  return vjp(o)


def jax_paged_attention(q, k_pages, v_pages, lengths, page_indices):
  from jax.experimental.pallas.ops.tpu.paged_attention import (
      paged_attention_kernel as pa)
  return pa.paged_attention(q, k_pages, v_pages, lengths, page_indices,
                            pages_per_compute_block=4)



def jax_paged_attention_soft_cap(q, k_pages, v_pages, lengths, page_indices):
  # Negative test: the same op with the attention logits soft-capped at 30.
  from jax.experimental.pallas.ops.tpu.paged_attention import (
      paged_attention_kernel as pa)
  return pa.paged_attention(q, k_pages, v_pages, lengths, page_indices,
                            attn_logits_soft_cap=30.0,
                            pages_per_compute_block=4)


def jax_ragged_paged_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens,
                               num_seqs):
  from jax.experimental.pallas.ops.tpu.ragged_paged_attention import (
      kernel as rpa)
  return rpa.ragged_paged_attention(q, kv_pages, kv_lens, page_indices,
                                    cu_q_lens, num_seqs, sm_scale=1.0,
                                    num_kv_pages_per_block=4,
                                    num_queries_per_block=16)


def jax_ragged_paged_attention_sliding_window(q, kv_pages, kv_lens,
                                              page_indices, cu_q_lens,
                                              num_seqs):
  # Negative test: the same op with a sliding window of 32 kv tokens.
  from jax.experimental.pallas.ops.tpu.ragged_paged_attention import (
      kernel as rpa)
  return rpa.ragged_paged_attention(q, kv_pages, kv_lens, page_indices,
                                    cu_q_lens, num_seqs, sm_scale=1.0,
                                    sliding_window=32,
                                    num_kv_pages_per_block=4,
                                    num_queries_per_block=16)


# all_gather runs under shard_map on a 4-device ring; lower() gives these
# kernels a 4-device abstract TPU mesh and shards their operands by rows.
SHARDED_4 = {"jax_all_gather", "jax_all_gather_any"}
_MESH_4 = None


def jax_all_gather(x):
  from jax.experimental.pallas.ops.tpu import all_gather as ag
  return ag.all_gather(x, mesh=_MESH_4, axis_name="x")


def jax_all_gather_any(x):
  # Negative test: the same op with its operands left in HBM
  # (memory_space=pltpu.HBM) instead of VMEM.
  from jax.experimental.pallas.ops.tpu import all_gather as ag
  return ag.all_gather(x, mesh=_MESH_4, axis_name="x",
                       memory_space=ag.pltpu.HBM)

def jax_gmm_whole_k(lhs, rhs, group_sizes):
  # Negative test: the same op with one k tile of 256 instead of two of 128.
  import importlib
  gmm = importlib.import_module(
      "jax.experimental.pallas.ops.tpu.megablox.gmm")
  return gmm.gmm(lhs, rhs, group_sizes, preferred_element_type=jnp.float32,
                 tiling=(128, 256, 128))


# Lowered under an abstract TPU mesh: kernels that ask for the TPU version
# (ragged paged attention picks its vmem limit and dtype packing from it).
NEEDS_TPU_MESH = {"scoped", "scoped_ret", "scoped_no_region", "dma_sync",
                  "jax_ragged_paged_attention",
                  "jax_ragged_paged_attention_sliding_window"}

KERNELS = {
    "flash_attention_ab": (flash_attention_ab,
                           [((2, 2, 256, 128), jnp.float32),
                            ((2, 2, 512, 128), jnp.float32),
                            ((2, 2, 512, 128), jnp.float32),
                            ((2, 2, 256, 512), jnp.float32)]),
    "flash_attention_segment_ids": (flash_attention_segment_ids,
                                    [((2, 2, 256, 128), jnp.float32),
                                     ((2, 2, 512, 128), jnp.float32),
                                     ((2, 2, 512, 128), jnp.float32),
                                     ((2, 256), jnp.int32),
                                     ((2, 512), jnp.int32)]),
    "jax_double": (jax_double, [((8, 128), jnp.float32)]),
    "jax_matmul": (jax_matmul, [((512, 512), jnp.float32)] * 2),
    "jax_matmul_bf16": (jax_matmul_bf16, [((512, 512), jnp.bfloat16)] * 2),
    "jax_gmm": (jax_gmm, [((512, 256), jnp.bfloat16),
                          ((4, 256, 256), jnp.bfloat16), ((4,), jnp.int32)]),
    "jax_tgmm": (jax_tgmm, [((256, 512), jnp.bfloat16),
                            ((512, 256), jnp.bfloat16), ((4,), jnp.int32)]),
    "jax_philox": (jax_philox, [((2,), jnp.uint32)]),
    "jax_threefry": (jax_threefry, [((2,), jnp.uint32)]),
    "jax_splash": (jax_splash, [((2, 512, 128), jnp.float32)] * 3),
    "jax_splash_bwd": (jax_splash_bwd, [((2, 512, 128), jnp.float32)] * 3),
    "jax_splash_bwd_full_mask": (jax_splash_bwd_full_mask,
                                 [((2, 512, 128), jnp.float32)] * 3),
    "jax_paged_attention": (jax_paged_attention,
                            [((4, 8, 128), jnp.float32),
                             ((2, 64, 16, 128), jnp.float32),
                             ((2, 64, 16, 128), jnp.float32),
                             ((4,), jnp.int32), ((4, 16), jnp.int32)]),
    "jax_paged_attention_soft_cap": (jax_paged_attention_soft_cap,
                                     [((4, 8, 128), jnp.float32),
                                      ((2, 64, 16, 128), jnp.float32),
                                      ((2, 64, 16, 128), jnp.float32),
                                      ((4,), jnp.int32), ((4, 16), jnp.int32)]),
    "jax_ragged_paged_attention": (jax_ragged_paged_attention,
                                   [((64, 8, 128), jnp.bfloat16),
                                    ((128, 16, 4, 128), jnp.bfloat16),
                                    ((4,), jnp.int32), ((4, 16), jnp.int32),
                                    ((5,), jnp.int32), ((1,), jnp.int32)]),
    "jax_ragged_paged_attention_sliding_window": (
        jax_ragged_paged_attention_sliding_window,
        [((64, 8, 128), jnp.bfloat16), ((128, 16, 4, 128), jnp.bfloat16),
         ((4,), jnp.int32), ((4, 16), jnp.int32), ((5,), jnp.int32),
         ((1,), jnp.int32)]),
    "jax_all_gather": (jax_all_gather, [((128, 128), jnp.float32)]),
    "jax_all_gather_any": (jax_all_gather_any,
                                      [((128, 128), jnp.float32)]),
    "jax_gmm_whole_k": (jax_gmm_whole_k,
                        [((512, 256), jnp.bfloat16),
                         ((4, 256, 256), jnp.bfloat16), ((4,), jnp.int32)]),
    "vector_add": (vector_add, [((32, 128), jnp.float32)] * 2),
    "accumulate": (accumulate, [((256, 256), jnp.float32)] * 2),
    "matmul_bf16": (matmul_bf16, [((256, 512), jnp.bfloat16),
                                  ((512, 256), jnp.bfloat16)]),
    "matmul_acc": (matmul_acc, [((256, 512), jnp.bfloat16),
                                ((512, 256), jnp.bfloat16)]),
    "scoped": (_scoped(scoped_kernel, "scoped"), [((32, 128), jnp.float32)]),
    "scoped_ret": (_scoped(scoped_ret_kernel, "scoped_ret"),
                   [((32, 128), jnp.float32)]),
    "dma_copy": (dma_copy, [((32, 128), jnp.float32)]),
    "dma_sync": (dma_sync, [((8, 128), jnp.float32)]),
    "dma_double_buffer": (dma_double_buffer, [((32, 128), jnp.float32)]),
    "prefetch_gather": (prefetch_gather, [((4,), jnp.int32),
                                          ((32, 128), jnp.float32)]),
    "smem_scale": (smem_scale, [((4,), jnp.float32), ((8, 128), jnp.float32)]),
    "dyn_slice": (dyn_slice, [((32, 128), jnp.float32)]),
    "nd_block": (nd_block, [((2, 2, 16, 128), jnp.float32)]),
    "while_acc": (while_acc, [((16, 128), jnp.float32)]),
    "while_break": (while_break, [((16, 128), jnp.float32)]),
    "for_continue": (for_continue, [((16, 128), jnp.float32)]),
    "switch_chain": (switch_chain, [((32, 128), jnp.float32)]),
    "switch_fall": (switch_fall, [((32, 128), jnp.float32)]),
    "goto_out": (goto_out, [((32, 128), jnp.float32)]),
    "early_return": (early_return, [((32, 128), jnp.float32)]),
    "flash_attention": (flash_attention, [((2, 2, 256, 128), jnp.float32),
                                          ((2, 2, 512, 128), jnp.float32),
                                          ((2, 2, 512, 128), jnp.float32)]),
    "flash_attention_bwd": (flash_attention_bwd,
                            [((2, 2, 256, 128), jnp.float32),
                             ((2, 2, 512, 128), jnp.float32),
                             ((2, 2, 512, 128), jnp.float32)]),
    "flash_attention_bwd_scaled": (flash_attention_bwd_scaled,
                                   [((2, 2, 256, 128), jnp.float32),
                                    ((2, 2, 512, 128), jnp.float32),
                                    ((2, 2, 512, 128), jnp.float32)]),
    "flash_attention_causal": (flash_attention_causal,
                               [((2, 2, 256, 128), jnp.float32),
                                ((2, 2, 512, 128), jnp.float32),
                                ((2, 2, 512, 128), jnp.float32)]),
    "flash_attention_bf16": (flash_attention_bf16,
                             [((2, 2, 256, 128), jnp.bfloat16),
                              ((2, 2, 512, 128), jnp.bfloat16),
                              ((2, 2, 512, 128), jnp.bfloat16)]),
    # Negative tests: each is compared against the TUDA kernel named in
    # test/difftest/CMakeLists.txt and must fail.
    # matmul_acc with a second (unused) scratch buffer.
    "matmul_acc_extra_scratch": (
        _matmul_acc([pltpu.VMEM((BM, BN), jnp.float32),
                     pltpu.VMEM((BM, BN), jnp.float32)]),
        [((256, 512), jnp.bfloat16), ((512, 256), jnp.bfloat16)]),
    # The same arithmetic as scoped, without the run_scoped region.
    "scoped_no_region": (_scoped(_scoped_no_region_kernel, "scoped"),
                         [((32, 128), jnp.float32)]),
    "dma_copy_no_wait": (_dma_copy_variant(_dma_copy_no_wait_kernel),
                         [((32, 128), jnp.float32)]),
    # x in HBM instead of pl.ANY: a different operand memory space.
    "dma_copy_hbm": (_dma_copy_variant(dma_copy_kernel, pltpu.HBM),
                     [((32, 128), jnp.float32)]),
    "dma_double_buffer_same_slot": (_dma_double_buffer_same_slot,
                                    [((32, 128), jnp.float32)]),
    # Block index i instead of idx[i] (the prefetch read dropped).
    "prefetch_gather_no_gather": (_prefetch_gather(lambda i, idx: (i, 0)),
                                  [((4,), jnp.int32), ((32, 128), jnp.float32)]),
    # Mask lanes < 96 instead of < 64.
    "dyn_slice_bad_mask": (_dyn_slice(96), [((32, 128), jnp.float32)]),
    # The loop runs on to k == 8: the broke flag is never checked.
    "while_break_ignored": (_loop_call(_while_break_kernel(False),
                                       "while_break"),
                            [((16, 128), jnp.float32)]),
    # case 2 sent to default instead of sharing case 1's body.
    "switch_chain_ungrouped": (
        _jumps_call(_switch_chain_kernel(False), "switch_chain"),
        [((32, 128), jnp.float32)]),
    # case 0 stops instead of falling into case 1.
    "switch_fall_no_fallthrough": (
        _jumps_call(_switch_fall_kernel(False), "switch_fall"),
        [((32, 128), jnp.float32)]),
    # The goto leaves the loop but the code it jumps over still runs.
    "goto_out_no_skip": (_jumps_call(_goto_out_kernel(False), "goto_out"),
                         [((32, 128), jnp.float32)]),
    # The return inside the loop does not end the loop.
    "early_return_no_exit": (
        _jumps_call(_early_return_kernel(False), "early_return"),
        [((32, 128), jnp.float32)]),
    # One extra multiply (s *= sm_scale) in a 69-op body.
    "flash_attention_scaled": (_flash_attention_scaled,
                               [((2, 2, 256, 128), jnp.float32),
                                ((2, 2, 512, 128), jnp.float32),
                                ((2, 2, 512, 128), jnp.float32)]),
    # The op with causal=False against the causal TUDA kernel: the kv index
    # maps and the kernel body (no skip, no mask) differ.
    "flash_attention_not_causal": (flash_attention,
                                   [((2, 2, 256, 128), jnp.float32),
                                    ((2, 2, 512, 128), jnp.float32),
                                    ((2, 2, 512, 128), jnp.float32)]),
    "vector_add_bad_op": (_vector_add_variant(body=lambda a, b: a - b),
                          [((32, 128), jnp.float32)] * 2),
    "vector_add_bad_index_map": (
        _vector_add_variant(index_map=lambda i: (3 - i, 0)),
        [((32, 128), jnp.float32)] * 2),
    "vector_add_bad_semantics": (
        _vector_add_variant(semantics=("arbitrary",)),
        [((32, 128), jnp.float32)] * 2),
}


# One kernel per jax primitive (pallas_prims.py), loaded by path: this script
# runs with python -I, which leaves its own directory off sys.path.
def _load_prims():
  import importlib.util
  path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "pallas_prims.py")
  spec = importlib.util.spec_from_file_location("pallas_prims", path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


_PRIMS = _load_prims()
KERNELS.update(_PRIMS.kernels())
NEEDS_TPU_MESH |= {"primbad_" + n[4:] if n.startswith("bad:") else "prim_" + n
                   for n in _PRIMS.MESH}
# name -> (device_kind, num_cores) of the abstract one-device mesh.
# ("bad:<name>" keys are primbad_ negatives.)
MESH_KIND = {("primbad_" + n[4:] if n.startswith("bad:") else "prim_" + n): k
             for n, k in _PRIMS.MESH_KIND.items()}
NEEDS_TPU_MESH |= set(MESH_KIND)


def lower(name):
  fn, args = KERNELS[name]
  specs = [jax.ShapeDtypeStruct(s, d) for s, d in args]
  export = lambda: jax.export.export(jax.jit(fn), platforms=["tpu"])(*specs)
  from jax._src import mesh as mesh_lib
  if name in SHARDED_4:
    global _MESH_4
    _MESH_4 = jax.sharding.AbstractMesh(
        (4,), ("x",),
        abstract_device=mesh_lib.AbstractDevice(
            device_kind="TPU v5 lite", num_cores=1, platform="tpu"))
    rows = jax.sharding.NamedSharding(_MESH_4, jax.sharding.PartitionSpec("x"))
    specs = [jax.ShapeDtypeStruct(s, d, sharding=rows) for s, d in args]
    with jax.sharding.use_abstract_mesh(_MESH_4):
      return jax.export.export(jax.jit(fn), platforms=["tpu"])(
          *specs).mlir_module()
  if name not in NEEDS_TPU_MESH:
    return export().mlir_module()
  kind, cores = MESH_KIND.get(name, ("TPU v5 lite", 1))
  mesh = jax.sharding.AbstractMesh(
      (1,), ("x",),
      abstract_device=mesh_lib.AbstractDevice(
          device_kind=kind, num_cores=cores, platform="tpu"))
  with jax.sharding.use_abstract_mesh(mesh):
    return export().mlir_module()


def main(argv):
  p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  p.add_argument("--out", required=True)
  p.add_argument("kernels", nargs="*", default=list(KERNELS))
  a = p.parse_args(argv)
  os.makedirs(a.out, exist_ok=True)
  for name in a.kernels:
    path = os.path.join(a.out, f"{name}.pallas.stablehlo.mlir")
    with open(path, "w") as f:
      f.write(lower(name))
    print(f"wrote {path} (jax {jax.__version__})")


if __name__ == "__main__":
  main(sys.argv[1:])
