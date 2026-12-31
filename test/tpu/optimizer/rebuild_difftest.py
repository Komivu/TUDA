#!/usr/bin/env python3
"""rebuild_difftest.py BUILD_DIR OUT_DIR LEVEL: the kernels of the Pallas
difftest, compiled again at --kernel-opt LEVEL into the same directory layout,
so that test/tpu/tpu_validate.py --tuda OUT_DIR compares optimized kernels
with Pallas on the TPU. Prints which kernels the optimizer changed."""
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys

build, out, level = sys.argv[1], sys.argv[2], sys.argv[3]
tests = json.loads(subprocess.run(["ctest", "--test-dir", build, "--show-only=json-v1"],
                                  check=True, capture_output=True, text=True).stdout)["tests"]


def one(t):
  a = dict(re.match(r"-D(\w+)=(.*)", x, re.S).groups() for x in t["command"] if x.startswith("-D"))
  src = a.get("SHARED_CIR", os.path.join(a["WORK_DIR"], a["NAME"] + ".cir"))
  if not os.path.exists(src):
    src = a["CIR"]
  d = os.path.join(out, os.path.basename(a["WORK_DIR"]))
  os.makedirs(d, exist_ok=True)
  base = os.path.join(d, a["NAME"] + ".tuda")
  subprocess.run([a["TPU_OPT"], src, f"--tuda-to-mosaic=kernel={a['NAME']} opt-level={level}",
                  "-o", base + ".mosaic.mlir", f"--emit-mosaic-bytecode={base}.mosaic.bc",
                  "--mosaic-version=15"], check=True, capture_output=True, text=True)
  cmd = [a["TUDA_PACK"], "--kernel-name", a["NAME"], "--body", base + ".mosaic.bc", "--mosaic-version", "15"]
  for k, f in (("OPERANDS", "--operand"), ("RESULTS", "--result")):
    for x in filter(None, a.get(k, "").split("|")):
      cmd += [f, x]
  cmd += [x for x in a.get("PACK_ARGS", "").split("|") if x]
  subprocess.run(cmd + ["-o", base + ".stablehlo.mlir"], check=True, capture_output=True, text=True)
  ref = subprocess.run([a["TPU_OPT"], src, f"--tuda-to-mosaic=kernel={a['NAME']}"],
                       check=True, capture_output=True, text=True).stdout
  return ref != open(base + ".mosaic.mlir").read()


todo = [t for t in tests if t["name"].startswith("difftest.pallas.")]
with cf.ThreadPoolExecutor(12) as ex:
  futures = {t["name"]: ex.submit(one, t) for t in todo}
changed, failed = [], []
for name, f in futures.items():
  try:
    if f.result():
      changed.append(name)
  except subprocess.CalledProcessError as e:
    failed.append(name)
    print(name, (e.stderr or "")[:600])
print(f"{len(todo)} kernels, {len(changed)} changed, {len(failed)} failed")
print("changed:", *[c[len("difftest.pallas."):] for c in changed])
sys.exit(bool(failed))
