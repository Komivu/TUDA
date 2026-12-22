"""Run a TUDA per-primitive kernel on a real TPU without a Pallas counterpart.

For primitives whose Pallas kernel this chip (or this libtpu) can't compile
(e.g. f16 vectors or fp4 conversion on v5e), tpu_validate.py has nothing to
compare against. This compiles TUDA's StableHLO module directly through the
PJRT client, runs it, and compares against the primitive's body run as plain
XLA on the host CPU. For conv/conv1d the primary comparison uses plain XLA
on the TPU (same default matmul precision); report CPU f32 error separately
when that backend is enabled. No Pallas kernel is used as a reference.

  python test/tpu/tuda_only.py --tuda build/test/difftest --json out.json \
      prim_copy_f16 prim_cvt_f32_f16 ...
"""
import argparse
import json
import os
import sys
import traceback

import jax
import jax.numpy as jnp
from jax._src import compiler
from jax._src import xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tpu_validate as tv  # noqa: E402

PP = tv._load("pallas_prims", os.path.join(tv.DIFFTEST, "pallas_prims.py"))


def run_tuda(path, inputs):
  dev = jax.devices()[0]
  backend = xla_bridge.get_backend()
  with jmlir.make_ir_context():
    module = ir.Module.parse(open(path).read())
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    exe = compiler.backend_compile_and_load(
        backend, module, xc.DeviceList((dev,)), opts, [])
  bufs = [jax.device_put(x, dev) for x in inputs]
  res = exe.execute_sharded(bufs)
  return [o[0] for o in res.disassemble_into_single_device_arrays()]


def run_one(variant, tuda_dir):
  name = variant[len("prim_"):]
  body, ins, outs = PP.PRIMS[name]
  kernel = "p_" + name
  rec = {"variant": variant, "kernel": kernel}
  try:
    path = tv.find_tuda_file(tuda_dir, variant, kernel)
    inputs = tv.make_inputs(variant, ins)
    try:
      got = run_tuda(path, inputs)
      rec["accepted"] = True
    except Exception as e:  # noqa: BLE001
      rec["accepted"] = False
      rec["error"] = str(e)[-2000:]
      return rec
    if name in ("conv", "conv1d"):
      # pltpu.conv cannot run as a plain CPU function. Use XLA's actual
      # convolution with the same dimension numbers, not a Pallas primitive.
      if name == "conv":
        def body(x, w):
          return jax.lax.conv_general_dilated(
              x, w, (), "VALID", dimension_numbers=("NC", "IO", "NC"),
              preferred_element_type=jnp.float32)
      ref = jax.jit(body)(*inputs)
      rec["reference"] = "xla-device-default-precision"
      if not jax.config.jax_platforms or "cpu" in jax.config.jax_platforms.split(","):
        cpu = jax.devices("cpu")[0]
        cpu_ref = jax.jit(body)(*[jax.device_put(x, cpu) for x in inputs])
        rec["cpu_f32"] = tv.output_metrics(got, [cpu_ref])
    else:
      cpu = jax.devices("cpu")[0]
      ref = jax.jit(body)(*[jax.device_put(x, cpu) for x in inputs])
      rec["reference"] = "xla-cpu"
    if not isinstance(ref, (tuple, list)):
      ref = (ref,)
    rec.update(tv.output_metrics(got, ref))
  except Exception:  # noqa: BLE001
    rec["harness_error"] = traceback.format_exc()[-2000:]
  return rec


def main(argv):
  ap = argparse.ArgumentParser()
  ap.add_argument("--tuda", required=True)
  ap.add_argument("--json")
  ap.add_argument("variants", nargs="+")
  a = ap.parse_args(argv)
  recs = []
  for v in a.variants:
    r = run_one(v, a.tuda)
    print(json.dumps(r), flush=True)
    recs.append(r)
  if a.json:
    json.dump(recs, open(a.json, "w"), indent=1)


if __name__ == "__main__":
  main(sys.argv[1:])
