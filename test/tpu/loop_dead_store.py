"""A libtpu bug, in plain Pallas: a loop reads rows of a scratch buffer that the
iteration before wrote, and nothing reads the buffer after the loop. libtpu
0.0.55 (v5e) then drops the store, and later iterations read old values, without
an error. tuda-cc works around it, see "Scratch buffers in loops" in
docs/conventions.md.

  JAX_PLATFORMS=tpu python3 test/tpu/loop_dead_store.py

prints how many elements are wrong. Expected with 0.0.55: only the first line is
not 0. If it is 0 too, the bug is fixed.
"""
import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

if jaxlib.__version__ == "0.12.1":  # it cannot write version 22, see tpu_validate.py
  from jax._src import tpu_custom_call
  tpu_custom_call.ir_version_override = lambda: 20

ROWS, COLS = 40, 128


def kernel(read_after, unrolled):
  def body(x_ref, o_ref, last_ref, state, out):
    state[...] = x_ref[...]
    out[...] = x_ref[...]

    def step(i, carry):
      r = i * 8
      s = state[pl.ds(r, 8), :]
      state[pl.ds(r + 8, 8), :] = s + out[pl.ds(r, 8), :]  # read by step i + 1
      out[pl.ds(r, 8), :] = s
      return carry

    if unrolled:
      for i in range(1, 4):
        step(i, 0)
    else:
      lax.fori_loop(1, 4, step, 0)
    o_ref[...] = out[...]
    last_ref[...] = state[...] if read_after else x_ref[...]
  return body


def expected(x):
  state, out = x.copy(), x.copy()
  for r in (8, 16, 24):
    s = state[r:r + 8].copy()
    state[r + 8:r + 16] = s + out[r:r + 8]
    out[r:r + 8] = s
  return out


def main():
  x = np.random.default_rng(0).integers(-1000, 1000, (ROWS, COLS)).astype(np.int32)
  spec = pl.BlockSpec((ROWS, COLS), lambda i: (0, 0))
  shape = jax.ShapeDtypeStruct(x.shape, jnp.int32)
  for name, read_after, unrolled in (("loop", False, False),
                                     ("loop, buffer read after it", True, False),
                                     ("unrolled", False, True)):
    out, _ = jax.jit(pl.pallas_call(
        kernel(read_after, unrolled), grid=(1,), in_specs=[spec], out_specs=[spec, spec],
        out_shape=[shape, shape],
        scratch_shapes=[pltpu.VMEM((ROWS, COLS), jnp.int32)] * 2))(x)
    print(f"{name}: {int((np.asarray(out) != expected(x)).sum())} wrong", flush=True)


if __name__ == "__main__":
  main()
