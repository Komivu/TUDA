"""Neural-network kernels: the functions in jax.numpy and Pallas kernels with
the grid, blocks and algorithm of the C++ files. See bench.py for the format.

The Pallas kernels are the plain form too: whole blocks, and no loops (neither
Python nor lax) in any kernel body.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def pallas(kernel, grid, semantics, ins, out, like, scratch=()):
  """pallas_call with block (shape, index map) pairs; `like` gives the results."""
  spec = lambda b: pl.BlockSpec(*b)
  shape = lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype)
  many = isinstance(like, tuple)
  return pl.pallas_call(
      kernel, grid=grid, in_specs=[spec(b) for b in ins],
      out_specs=tuple(map(spec, out)) if many else spec(out),
      out_shape=tuple(map(shape, like)) if many else shape(like),
      scratch_shapes=list(scratch),
      compiler_params=pltpu.CompilerParams(dimension_semantics=semantics))


def rows(bm, n):
  """Blocks of bm rows of an (m, n) array; grid index i picks the block."""
  return (bm, n), lambda i: (i, 0)


def normal(rng, shape, scale=1.0, dtype=np.float32):
  return jnp.asarray(rng.standard_normal(shape, np.float32) * np.float32(scale), dtype)


# --- softmax ---------------------------------------------------------------


def softmax_pallas(x):
  def kernel(x_ref, o_ref):
    v = x_ref[...]
    e = jnp.exp(v - jnp.max(v, axis=-1, keepdims=True))
    o_ref[...] = e / jnp.sum(e, axis=-1, keepdims=True)

  b = rows(256, 1024)
  return pallas(kernel, (128,), ("parallel",), [b], b, x)(x)


# --- rmsnorm ---------------------------------------------------------------


def rmsnorm(x, scale):
  return x * scale / jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def rmsnorm_pallas(x, scale):
  def kernel(x_ref, s_ref, o_ref):
    v = x_ref[...]
    mean_sq = jnp.sum(v * v, axis=-1, keepdims=True) / 1024
    o_ref[...] = v * s_ref[...] / jnp.sqrt(mean_sq + 1e-6)

  b = rows(256, 1024)
  return pallas(kernel, (128,), ("parallel",), [b, ((1, 1024), lambda i: (0, 0))], b, x)(x, scale)


# --- swiglu ----------------------------------------------------------------


def swiglu(x, w1, w2, w3):
  return (jax.nn.silu(x @ w1) * (x @ w2)) @ w3


def swiglu_pallas(x, w1, w2, w3):
  dot = lambda a, b: jnp.dot(a, b, preferred_element_type=jnp.float32)

  def kernel(x_ref, w1_ref, w2_ref, w3_ref, o_ref, acc_ref):
    j = pl.program_id(1)

    @pl.when(j == 0)
    def _():
      acc_ref[...] = jnp.zeros_like(acc_ref)

    v = x_ref[...]
    gate = dot(v, w1_ref[...])
    up = dot(v, w2_ref[...])
    h = (jax.nn.silu(gate) * up).astype(jnp.bfloat16)
    acc_ref[...] += dot(h, w3_ref[...])

    @pl.when(j == pl.num_programs(1) - 1)
    def _():
      o_ref[...] = acc_ref[...].astype(jnp.bfloat16)

  x_rows = ((512, 1024), lambda i, j: (i, 0))
  w_cols = ((1024, 512), lambda i, j: (0, j))
  w_rows = ((512, 1024), lambda i, j: (j, 0))
  return pallas(kernel, (8, 8), ("parallel", "arbitrary"), [x_rows, w_cols, w_cols, w_rows], x_rows,
                x, scratch=[pltpu.VMEM((512, 1024), jnp.float32)])(x, w1, w2, w3)


def swiglu_inputs(rng):
  bf16 = jnp.bfloat16
  return [normal(rng, (4096, 1024), dtype=bf16),
          normal(rng, (1024, 4096), 1024**-0.5, bf16),
          normal(rng, (1024, 4096), 1024**-0.5, bf16),
          normal(rng, (4096, 1024), 4096**-0.5, bf16)]


# --- adam ------------------------------------------------------------------

LR, B1, B2, EPS, STEP = 1e-3, 0.9, 0.999, 1e-8, 10


def adam(p, g, m, v):
  m = B1 * m + (1 - B1) * g
  v = B2 * v + (1 - B2) * g * g
  m_hat = m / (1 - B1**STEP)
  v_hat = v / (1 - B2**STEP)
  return p - LR * m_hat / (jnp.sqrt(v_hat) + EPS), m, v


def adam_pallas(p, g, m, v):
  def kernel(p_ref, g_ref, m_ref, v_ref, new_p_ref, new_m_ref, new_v_ref):
    new_p_ref[...], new_m_ref[...], new_v_ref[...] = adam(p_ref[...], g_ref[...], m_ref[...], v_ref[...])

  b = rows(128, 1024)
  return pallas(kernel, (128,), ("parallel",), [b] * 4, (b,) * 3, (p, m, v))(p, g, m, v)


def adam_inputs(rng):
  """Weights of 0.02, gradients of 1e-3 and moments that fit them."""
  s = (16384, 1024)
  v = (rng.uniform(0.2, 2.0, s) * 1e-6 * (1 - B2**(STEP - 1))).astype(np.float32)
  return [normal(rng, s, 0.02), normal(rng, s, 1e-3), normal(rng, s, 3e-4), v]


# --- attention -------------------------------------------------------------


def attention(q, k, v):
  f32 = jnp.float32
  s = jnp.einsum("hqd,hkd->hqk", q, k, preferred_element_type=f32) / math.sqrt(128)
  p = jax.nn.softmax(s, axis=-1).astype(v.dtype)
  return jnp.einsum("hqk,hkd->hqd", p, v, preferred_element_type=f32).astype(v.dtype)


def attention_pallas(q, k, v):
  def kernel(q_ref, k_ref, v_ref, o_ref):
    s = jnp.dot(q_ref[0], k_ref[0].T, preferred_element_type=jnp.float32) / math.sqrt(128)
    e = jnp.exp(s - jnp.max(s, axis=-1, keepdims=True))
    p = e / jnp.sum(e, axis=-1, keepdims=True)
    o = jnp.dot(p.astype(jnp.bfloat16), v_ref[0], preferred_element_type=jnp.float32)
    o_ref[0] = o.astype(jnp.bfloat16)

  q_block = ((1, 256, 128), lambda h, i: (h, i, 0))
  kv_block = ((1, 2048, 128), lambda h, i: (h, 0, 0))
  return pallas(kernel, (8, 8), ("parallel", "parallel"), [q_block, kv_block, kv_block], q_block, q)(q, k, v)


# --- cross_entropy ---------------------------------------------------------


def cross_entropy(logits, labels):
  return (jax.nn.logsumexp(logits, axis=-1, keepdims=True)
          - jnp.take_along_axis(logits, labels, axis=-1))


def cross_entropy_pallas(logits, labels):
  # One-column blocks, which Pallas allows when the array is one column wide;
  # the C++ blocks of labels and loss are 128 wide and use column 0.
  def kernel(x_ref, y_ref, o_ref):
    x = x_ref[...]
    m = jnp.max(x, axis=-1, keepdims=True)
    lse = m + jnp.log(jnp.sum(jnp.exp(x - m), axis=-1, keepdims=True))
    cols = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
    picked = jnp.sum(jnp.where(cols == y_ref[...], x, 0.0), axis=-1, keepdims=True)
    o_ref[...] = lse - picked

  out = jax.ShapeDtypeStruct(labels.shape, logits.dtype)
  return pallas(kernel, (128,), ("parallel",), [rows(64, 8192), rows(64, 1)], rows(64, 1), out)(logits, labels)


# --- rope ------------------------------------------------------------------


def rope(x, cos, sin):
  x1, x2 = x[..., :64], x[..., 64:]
  return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def rope_pallas(x, cos, sin):
  # (512, 64) blocks for the tables; the C++ ones are 128 wide, half used.
  def kernel(x_ref, c_ref, s_ref, o_ref):
    o_ref[0] = rope(x_ref[0], c_ref[...], s_ref[...])

  x_block = ((1, 512, 128), lambda h, i: (h, i, 0))
  table = ((512, 64), lambda h, i: (i, 0))
  return pallas(kernel, (16, 8), ("parallel", "parallel"), [x_block, table, table], x_block, x)(x, cos, sin)


def rope_inputs(rng):
  angle = np.arange(4096)[:, None] * 10000.0 ** (-np.arange(64) / 64)
  return [normal(rng, (16, 4096, 128)), np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)]


KERNELS = {
    "softmax": dict(
        inputs=lambda rng: [normal(rng, (32768, 1024), 2.0)],
        jax=lambda x: jax.nn.softmax(x, axis=-1),
        pallas=softmax_pallas,
        rtol=1e-5),
    "rmsnorm": dict(
        inputs=lambda rng: [normal(rng, (32768, 1024)), rng.uniform(0.5, 1.5, (1, 1024)).astype(np.float32)],
        jax=rmsnorm,
        pallas=rmsnorm_pallas,
        rtol=1e-5),
    "swiglu": dict(
        inputs=swiglu_inputs,
        jax=swiglu,
        pallas=swiglu_pallas,
        rtol=1e-2),  # bf16; the JAX function also rounds x @ w1, silu and x @ w2 to bf16
    "adam": dict(inputs=adam_inputs, jax=adam, pallas=adam_pallas, rtol=1e-5),
    "attention": dict(
        inputs=lambda rng: [normal(rng, (8, 2048, 128), dtype=jnp.bfloat16) for _ in range(3)],
        jax=attention,
        pallas=attention_pallas,
        rtol=1e-2),  # bf16 result (an ulp is up to 2^-7) of bf16 probabilities
    "cross_entropy": dict(
        inputs=lambda rng: [normal(rng, (8192, 8192), 2.0), rng.integers(0, 8192, (8192, 1), np.int32)],
        jax=cross_entropy,
        pallas=cross_entropy_pallas,
        rtol=1e-5),
    "rope": dict(inputs=rope_inputs, jax=rope, pallas=rope_pallas, rtol=1e-5),
}
