#!/usr/bin/env python3
"""Runs what cxx_subset.py --stablehlo wrote on the TPU and compares the
outputs with the host reference, byte for byte.

  run_tpu.py DIR [--part K/N] [NAME...]     (jax with a TPU backend)

--part runs every Nth kernel, starting with the Kth (from 0). Prints one line
per kernel that Mosaic rejects or that differs (as cxx_subset.py compares),
then a count.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import jax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cxx_subset import differ  # noqa: E402
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir


def run(path, xs):
  dev = jax.devices()[0]
  with jmlir.make_ir_context():
    module = ir.Module.parse(open(path).read())
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    exe = compiler.backend_compile_and_load(
        xla_bridge.get_backend(), module, xc.DeviceList((dev,)), opts, [])
  res = exe.execute_sharded([jax.device_put(x, dev) for x in xs])
  return [np.asarray(o[0]) for o in res.disassemble_into_single_device_arrays()]


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("dir")
  ap.add_argument("--part", default="0/1", help="K/N")
  ap.add_argument("names", nargs="*")
  a = ap.parse_args()
  root, only = a.dir, a.names
  part, parts = (int(v) for v in a.part.split("/"))
  jax.devices()  # without a TPU, fail here and not once per kernel
  recs = {r["name"]: r for r in json.load(open(os.path.join(root, "results.json")))}
  same = total = 0
  for name, r in list(recs.items())[part::parts]:
    d = os.path.join(root, name)
    path = os.path.join(d, "stablehlo.mlir")
    if (only and name not in only) or not os.path.exists(path):
      continue
    if r["status"] in ("rejected", "accepted", "wrong_message", "host_error",
                       "pack_error"):
      continue
    total += 1
    xs = [np.load(f) for f in sorted(glob.glob(os.path.join(d, "x*.npy")))]
    want = np.load(os.path.join(d, "want.npy"))
    try:
      got = run(path, xs)[0]
    except Exception as e:  # what libtpu says about the module
      text = re.sub(r"\s+", " ", str(e))
      print(f"{name}: rejected by libtpu: {text[:400]}", flush=True)
      continue
    bad = differ(got, want, r.get("approx", False))
    if not bad.any():
      same += 1
      continue
    at = tuple(np.argwhere(bad)[0])
    err = float(np.max(np.abs(got.astype(np.float64) - want.astype(np.float64))))
    print(f"{name}: {int(bad.sum())} elements differ (max {err:g}), first at "
          f"{list(map(int, at))}: {got[at]} != {want[at]}", flush=True)
  print(f"{'PASS' if same == total else 'FAIL'}: {same} of {total} kernels "
        "equal to the host reference")
  sys.exit(same != total)


if __name__ == "__main__":
  main()
