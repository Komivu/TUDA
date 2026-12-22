"""Execute the real H3 routing graph on CPU or TPU, poisoning dead rows, not live ones."""
import argparse
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("emitter")
  parser.add_argument("--platform", choices=("cpu", "tpu"), default="cpu")
  args = parser.parse_args()
  device = jax.devices(args.platform)[0]
  with jmlir.make_ir_context():
    mod = ir.Module.parse(subprocess.check_output([args.emitter], text=True))
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    exe = compiler.backend_compile_and_load(
        xla_bridge.get_backend(args.platform), mod, xc.DeviceList((device,)), opts, [])
  qkv = np.random.default_rng(123).normal(size=(3, 1, 4096, 128)).astype(jnp.bfloat16)

  def run(n, pad):
    prot = np.zeros(16, np.int32)
    prot[(n - 1) // 256] = 1
    padded = qkv.copy()
    padded[:, :, n:] = pad
    args = [jax.device_put(x, device) for x in (*padded, np.int32(n), prot, np.float32(.33))]
    outputs = exe.execute_sharded(args).disassemble_into_single_device_arrays()
    return [np.asarray(x[0]) for x in outputs]

  for n in (3025, 3072):
    reference = run(n, 0)
    assert 0 < reference[0][0, 0] < (n + 255) // 256  # actually use proxies
    for pad in (np.nan, 1000):
      for got, expected in zip(run(n, pad), reference):
        assert np.isfinite(got).all()
        np.testing.assert_array_equal(got, expected)
  print(f"PASS: engine.h3.routing_{args.platform} on {device}")


if __name__ == "__main__":
  main()
