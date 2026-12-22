#!/usr/bin/env python3
"""Shrinks a fuzz case that gives wrong numbers on the TPU.

  tpu_reduce.py CASE_DIR

CASE_DIR is one case written by fuzz_gen.py (kernel.cpp, x*.npy). Each round
builds every candidate that deletes one statement or one { ... } block of the
kernel body (and still compiles, for TUDA and for the host reference), sends
them as one batch to tpu_runner.py and keeps the smallest candidate that still
mismatches. Writes CASE_DIR/kernel.min.cpp after every round, and starts from it
when it is already there.

The batch goes up with an HTTP PUT to $TUDA_RED_PUT (a presigned URL for
<inbox>/red.tgz) and the result comes back from $TUDA_RED_GET (the URL of
<results>/red.json).
"""
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fuzz_gen  # noqa: E402

TUDA_CC = os.path.join(os.path.dirname(os.path.dirname(HERE)),
                       "build/compiler/tuda-cc/tuda-cc")


def parse(case):
  # Resume from the last round's result when an earlier run was cut off.
  name = "kernel.min.cpp"
  if not os.path.exists(os.path.join(case, name)):
    name = "kernel.cpp"
  src = open(os.path.join(case, name)).read()
  m, n = map(int, re.search(r"VmemRef<float, (\d+), (\d+)>", src).groups())
  grid = int(re.search(r'"grid=(\d+)"', src).group(1))
  nin = len(re.findall(r"Rows x\d+", src.split("void fuzz(")[1].split(")")[0]))
  body = src.split("void fuzz(")[1].split(") {\n", 1)[1]
  body = body[:body.rstrip().rfind("}")]
  return m, n, grid, nin, body.splitlines()


def block_end(lines, i):
  depth = 0
  for j in range(i, len(lines)):
    depth += lines[j].count("{") - lines[j].count("}")
    if depth <= 0:
      return j
  return i


def build(args):
  d, m, n, grid, nin, lines, inputs = args
  os.makedirs(d, exist_ok=True)
  body = "\n".join(lines) + "\n"
  open(os.path.join(d, "kernel.cpp"), "w").write(
      fuzz_gen.tuda_source(m, n, grid, nin, body))
  open(os.path.join(d, "ref.cpp"), "w").write(
      fuzz_gen.ref_source(m, n, grid, nin, body))
  r = fuzz_gen.run(["g++", "-std=c++17", "-O1", "-ffp-contract=off", "-w",
                    "-o", os.path.join(d, "ref"), os.path.join(d, "ref.cpp")])
  if r.returncode:
    return None
  ty = f"f32[{grid * m},{n}]"
  cmd = [TUDA_CC, os.path.join(d, "kernel.cpp"), "-k", "fuzz", "-o",
         os.path.join(d, "stablehlo.mlir")]
  cmd += ["--operand", ty] * nin + ["--result", ty]
  if fuzz_gen.run(cmd).returncode:
    return None
  files = []
  for k, x in enumerate(inputs):
    np.save(os.path.join(d, f"x{k}.npy"), x)
    x.tofile(os.path.join(d, f"x{k}.bin"))
    files.append(os.path.join(d, f"x{k}.bin"))
  try:
    r = fuzz_gen.run([os.path.join(d, "ref")] + files +
                     [os.path.join(d, "o.bin")], timeout=30)
  except subprocess.TimeoutExpired:
    return None
  if r.returncode:
    return None
  o = np.fromfile(os.path.join(d, "o.bin"), np.float32).reshape(grid * m, n)
  np.save(os.path.join(d, "o.npy"), o)
  return d


def run_on_tpu(work, names, nin):
  kernels = []
  tgz = os.path.join(work, "red.tgz")
  with tarfile.open(tgz, "w:gz") as t:
    for nm in names:
      ins = [f"{nm}/x{k}.npy" for k in range(nin)]
      for f in ins + [f"{nm}/o.npy", f"{nm}/stablehlo.mlir"]:
        t.add(os.path.join(work, f), arcname=f)
      kernels.append(dict(name=nm, stablehlo=f"{nm}/stablehlo.mlir",
                          inputs=ins, outputs=[f"{nm}/o.npy"], rtol=1e-3))
    man = os.path.join(work, "manifest.json")
    json.dump(dict(kernels=kernels), open(man, "w"))
    t.add(man, arcname="manifest.json")
  req = urllib.request.Request(os.environ["TUDA_RED_PUT"],
                               data=open(tgz, "rb").read(), method="PUT")
  urllib.request.urlopen(req).read()
  want = set(names)
  for _ in range(360):  # the TPU may be busy with something else
    time.sleep(10)
    try:
      # The store can serve an older copy of the file without no-cache.
      get = urllib.request.Request(os.environ["TUDA_RED_GET"], headers={
          "Cache-Control": "no-cache", "Pragma": "no-cache"})
      res = json.load(urllib.request.urlopen(get))
    except Exception:
      continue
    got = {r["name"]: r for r in res["results"]}
    if want <= set(got):
      time.sleep(8)  # let the runner clear its inbox entry
      return got
  raise SystemExit("no result from the TPU")


def main(argv):
  case = argv[0]
  m, n, grid, nin, lines = parse(case)
  inputs = [np.load(os.path.join(case, f"x{k}.npy")) for k in range(nin)]
  work = os.path.join(case, "reduce")
  shutil.rmtree(work, ignore_errors=True)
  os.makedirs(work)
  # Candidate names are unique per run: the results file still holds the
  # previous run's answers under the old names.
  run = f"u{int(time.time()) % 1000000}"
  for rnd in range(100):
    cands, seen = [], set()
    # Keep the declarations and the first store of o: without it a case that
    # returns early leaves o unwritten, which "mismatches" for no reason.
    start = lines.index("  ST(o, v0);") + 1
    for i in range(start, len(lines)):
      for e in sorted({i, block_end(lines, i)}, reverse=True):
        c = tuple(lines[:i] + lines[e + 1:])
        if c not in seen:
          seen.add(c)
          cands.append(list(c))
    jobs = [(os.path.join(work, f"{run}r{rnd}c{j}"), m, n, grid, nin, c, inputs)
            for j, c in enumerate(cands)]
    with cf.ThreadPoolExecutor(16) as ex:
      built = list(ex.map(build, jobs))
    ok = [(j, os.path.basename(d)) for j, d in enumerate(built) if d]
    print(f"round {rnd}: {len(lines)} lines, {len(ok)} candidates", flush=True)
    if not ok:
      break
    res = run_on_tpu(work, [nm for _, nm in ok], nin)
    bad = [j for j, nm in ok
           if res[nm].get("accepted") and not res[nm].get("match")
           and "error" not in res[nm]]  # a hang is not the wrong numbers
    if not bad:
      break
    lines = min((cands[j] for j in bad), key=len)
    save(case, m, n, grid, nin, lines)
  print(save(case, m, n, grid, nin, lines))


def save(case, m, n, grid, nin, lines):
  out = os.path.join(case, "kernel.min.cpp")
  open(out, "w").write(fuzz_gen.tuda_source(m, n, grid, nin,
                                            "\n".join(lines) + "\n"))
  return out


if __name__ == "__main__":
  main(sys.argv[1:])
