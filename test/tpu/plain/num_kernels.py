"""Seven numerical kernels, each written straight from its definition.

Every *_pallas function has the grid, the blocks and the algorithm of NAME.cpp.
See the docstring of bench.py for the fields of KERNELS.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

F32 = np.float32


def like(x, dtype=None):
  return jax.ShapeDtypeStruct(x.shape, dtype or x.dtype)


# --- black_scholes ----------------------------------------------------------
RATE, SIGMA = 0.02, 0.3


def black_scholes_inputs(rng):
  shape = (16384, 1024)
  spot = rng.uniform(50, 150, shape).astype(F32)
  strike = rng.uniform(50, 150, shape).astype(F32)
  expiry = rng.uniform(0.1, 2, shape).astype(F32)  # years
  return [spot, strike, expiry]


def black_scholes(s, k, t):
  cdf = jax.scipy.stats.norm.cdf
  vol = SIGMA * jnp.sqrt(t)
  d1 = (jnp.log(s / k) + (RATE + 0.5 * SIGMA**2) * t) / vol
  d2 = d1 - vol
  return s * cdf(d1) - k * jnp.exp(-RATE * t) * cdf(d2)


def black_scholes_pallas(s, k, t):
  def norm_cdf(x):
    return 0.5 * (1.0 + lax.erf(x / math.sqrt(2)))

  def kernel(s_ref, k_ref, t_ref, price_ref):
    s, k, t = s_ref[...], k_ref[...], t_ref[...]
    vol = SIGMA * jnp.sqrt(t)
    d1 = (jnp.log(s / k) + (RATE + 0.5 * SIGMA**2) * t) / vol
    d2 = d1 - vol
    price_ref[...] = s * norm_cdf(d1) - k * jnp.exp(-RATE * t) * norm_cdf(d2)

  block = pl.BlockSpec((256, 1024), lambda i: (i, 0))
  return pl.pallas_call(kernel, grid=(64,), in_specs=[block] * 3, out_specs=block,
                        out_shape=like(s))(s, k, t)


# --- mandelbrot -------------------------------------------------------------
MAX_ITER = 64


def mandelbrot_inputs(rng):
  shape = (2048, 1024)
  return [rng.uniform(-2, 0.5, shape).astype(F32), rng.uniform(-1.25, 1.25, shape).astype(F32)]


def mandelbrot(cr, ci):
  """Also the body of the Pallas kernel; the iterations are a lax.fori_loop."""
  def body(_, state):
    zr, zi, count = state
    zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
    return zr, zi, count + (zr * zr + zi * zi <= 4.0).astype(jnp.int32)

  init = jnp.zeros_like(cr), jnp.zeros_like(ci), jnp.zeros(cr.shape, jnp.int32)
  return lax.fori_loop(0, MAX_ITER, body, init)[2]


def mandelbrot_pallas(cr, ci):
  def kernel(cr_ref, ci_ref, count_ref):
    count_ref[...] = mandelbrot(cr_ref[...], ci_ref[...])

  block = pl.BlockSpec((256, 1024), lambda i: (i, 0))
  return pl.pallas_call(kernel, grid=(8,), in_specs=[block] * 2, out_specs=block,
                        out_shape=like(cr, jnp.int32))(cr, ci)


# --- jacobi -----------------------------------------------------------------
SWEEPS = 8


def jacobi_inputs(rng):
  return [rng.uniform(0, 100, (8192, 1024)).astype(F32)]


def jacobi(u):
  def sweep(_, u):
    average = 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])
    return u.at[1:-1, 1:-1].set(average)

  return lax.fori_loop(0, SWEEPS, sweep, u)


def jacobi_pallas(u):
  """The sweeps are a lax.fori_loop."""
  rows, cols = u.shape
  bm = 256
  buf_rows = bm + 2 * SWEEPS

  def kernel(u_ref, out_ref, buf_ref):
    first = pl.program_id(0) * bm  # first row of the block
    start = jnp.clip(first - SWEEPS, 0, rows - buf_rows)  # first row of buf
    pltpu.sync_copy(u_ref.at[pl.ds(start, buf_rows)], buf_ref)

    row = start + lax.broadcasted_iota(jnp.int32, buf_ref.shape, 0)
    col = lax.broadcasted_iota(jnp.int32, buf_ref.shape, 1)
    edge = (row == 0) | (row == rows - 1) | (col == 0) | (col == cols - 1)

    def sweep(_, x):
      up = pltpu.roll(x, 1, axis=0)
      down = pltpu.roll(x, buf_rows - 1, axis=0)
      left = pltpu.roll(x, 1, axis=1)
      right = pltpu.roll(x, cols - 1, axis=1)
      return jnp.where(edge, x, 0.25 * (up + down + left + right))

    buf_ref[...] = lax.fori_loop(0, SWEEPS, sweep, buf_ref[...])
    out_ref[...] = buf_ref[pl.ds(first - start, bm), :]

  return pl.pallas_call(
      kernel, grid=(rows // bm,), in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
      out_specs=pl.BlockSpec((bm, cols), lambda i: (i, 0)), out_shape=like(u),
      scratch_shapes=[pltpu.VMEM((buf_rows, cols), jnp.float32)])(u)


# --- nbody ------------------------------------------------------------------
EPS2 = 1e-3


def nbody_inputs(rng):
  n = 8192
  position = rng.uniform(-1, 1, (3, n))
  mass = rng.uniform(0.5, 1.5, (1, n)) / n
  return [np.concatenate([position, mass]).astype(F32)]


def nbody(p):
  position, mass = p[:3], p[3]
  d = position[:, None, :] - position[:, :, None]  # d[:, i, j] = r_j - r_i
  w = mass / (jnp.sum(d * d, axis=0) + EPS2) ** 1.5
  return jnp.concatenate([jnp.sum(w * d, axis=-1), jnp.zeros((1, p.shape[1]), p.dtype)])


def nbody_pallas(p):
  """The source blocks are a lax.fori_loop."""
  n = p.shape[1]
  bi, bj = 256, 256

  def kernel(p_ref, a_ref):
    i0 = pl.program_id(0) * bi

    def target(row):
      return p_ref[row, pl.ds(i0, bi)][:, None]

    xi, yi, zi = target(0), target(1), target(2)

    def body(b, acc):
      def source(row):
        return p_ref[row, pl.ds(b * bj, bj)][None, :]

      ax, ay, az = acc
      dx, dy, dz = source(0) - xi, source(1) - yi, source(2) - zi
      r2 = dx * dx + dy * dy + dz * dz + EPS2
      w = source(3) / (r2 * jnp.sqrt(r2))
      return (ax + jnp.sum(w * dx, axis=1), ay + jnp.sum(w * dy, axis=1),
              az + jnp.sum(w * dz, axis=1))

    zero = jnp.zeros(bi, jnp.float32)
    ax, ay, az = lax.fori_loop(0, n // bj, body, (zero, zero, zero))
    a_ref[0], a_ref[1], a_ref[2], a_ref[3] = ax, ay, az, zero

  # NAME.cpp has blocks of 8 rows, 4 of them padding: tuda::VmemRef has no block of 4.
  return pl.pallas_call(
      kernel, grid=(n // bi,), in_specs=[pl.BlockSpec((4, n), lambda i: (0, 0))],
      out_specs=pl.BlockSpec((4, bi), lambda i: (0, i)), out_shape=like(p))(p)


# --- kmeans -----------------------------------------------------------------
def kmeans_inputs(rng):
  # Points scattered around the centroids, as in the last steps of k-means.
  c = rng.normal(size=(256, 128)).astype(F32)
  noise = 0.5 * rng.normal(size=(65536, 128)).astype(F32)
  return [c[rng.integers(0, 256, 65536)] + noise, c]


def kmeans(x, c):
  dist = jnp.sum(x * x, axis=1, keepdims=True) - 2 * (x @ c.T) + jnp.sum(c * c, axis=1)
  return jnp.argmin(dist, axis=1, keepdims=True).astype(jnp.int32)


def kmeans_pallas(x, c):
  def kernel(x_ref, c_ref, label_ref):
    label_ref[...] = kmeans(x_ref[...], c_ref[...])

  # NAME.cpp has label blocks of 128 columns, 127 of them padding.
  bm = 512
  return pl.pallas_call(
      kernel, grid=(x.shape[0] // bm,),
      in_specs=[pl.BlockSpec((bm, 128), lambda i: (i, 0)), pl.BlockSpec((256, 128), lambda i: (0, 0))],
      out_specs=pl.BlockSpec((bm, 1), lambda i: (i, 0)),
      out_shape=jax.ShapeDtypeStruct((x.shape[0], 1), jnp.int32))(x, c)


# --- cumsum -----------------------------------------------------------------
def cumsum_inputs(rng):
  return [rng.normal(size=(16384, 1024)).astype(F32)]


def cumsum(x):
  return jnp.cumsum(x, axis=0)


def cumsum_pallas(x):
  """The rows of a block are a lax.fori_loop."""
  bm, n = 256, x.shape[1]

  def kernel(x_ref, y_ref, carry_ref):
    @pl.when(pl.program_id(0) == 0)
    def _():
      carry_ref[...] = jnp.zeros((1, n), jnp.float32)

    def body(r, total):
      total += x_ref[pl.ds(r, 1), :]
      y_ref[pl.ds(r, 1), :] = total
      return total

    carry_ref[...] = lax.fori_loop(0, bm, body, carry_ref[...])

  block = pl.BlockSpec((bm, n), lambda i: (i, 0))
  return pl.pallas_call(kernel, grid=(x.shape[0] // bm,), in_specs=[block], out_specs=block,
                        out_shape=like(x), scratch_shapes=[pltpu.VMEM((1, n), jnp.float32)])(x)


# --- fir --------------------------------------------------------------------
TAPS = 16


def fir_inputs(rng):
  h = np.hamming(TAPS).astype(F32)[None]  # a low-pass filter
  return [rng.normal(size=(8192, 4096)).astype(F32), h / h.sum()]


def fir(x, h):
  n = x.shape[1]
  return sum(h[0, k] * jnp.pad(x, ((0, 0), (k, 0)))[:, :n] for k in range(TAPS))


def fir_pallas(x, h):
  """The taps are a Python loop."""
  bm, n = 64, x.shape[1]

  def kernel(x_ref, h_ref, y_ref):
    x = x_ref[...]
    col = lax.broadcasted_iota(jnp.int32, x.shape, 1)
    y = jnp.zeros_like(x)
    for k in range(TAPS):
      delayed = jnp.where(col >= k, pltpu.roll(x, k, axis=1), 0.0)  # x[i, j - k]
      y += h_ref[0, k] * delayed
    y_ref[...] = y

  block = pl.BlockSpec((bm, n), lambda i: (i, 0))
  return pl.pallas_call(
      kernel, grid=(x.shape[0] // bm,),
      in_specs=[block, pl.BlockSpec((1, TAPS), lambda i: (0, 0), memory_space=pltpu.SMEM)],
      out_specs=block, out_shape=like(x))(x, h)


KERNELS = {
    "black_scholes": dict(inputs=black_scholes_inputs, jax=black_scholes,
                          pallas=black_scholes_pallas, rtol=1e-5),
    "mandelbrot": dict(inputs=mandelbrot_inputs, jax=mandelbrot, pallas=mandelbrot_pallas, rtol=0),
    "jacobi": dict(inputs=jacobi_inputs, jax=jacobi, pallas=jacobi_pallas, rtol=1e-5),
    "nbody": dict(inputs=nbody_inputs, jax=nbody, pallas=nbody_pallas, rtol=1e-5),
    "kmeans": dict(inputs=kmeans_inputs, jax=kmeans, pallas=kmeans_pallas, rtol=0),
    "cumsum": dict(inputs=cumsum_inputs, jax=cumsum, pallas=cumsum_pallas, rtol=1e-5),
    "fir": dict(inputs=fir_inputs, jax=fir, pallas=fir_pallas, rtol=1e-5),
}
