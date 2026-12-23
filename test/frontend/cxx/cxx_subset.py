#!/usr/bin/env python3
"""The C++ subset corpus: every kernel here must compile and compute what the
host compiler computes.

  cxx_subset.py --tuda-cc PATH [--tpu-opt PATH] [--cxx clang++] [--out DIR]
                [--opt N] [--jobs N] [--only NAME]... [--split] [--stablehlo]
                [--table] [--random SEED:COUNT] [FILE.cpp]...

Each *.cpp file holds kernels separated by "//@ name" lines, one C++ feature
each; "//@ name approx" compares with a relative tolerance (exp, pow, a
division that is not exact: the TPU rounds them differently), and "//@ name
rejects REGEX" expects a compile error with that message and a source location. A kernel is built twice from the same text: by tuda-cc (its Mosaic
module runs in compiler/tuda-evolve/mosaic_sim.py) and, with -DPROBE_HOST, by
a host Clang (probe.h then defines the intrinsics). The outputs must be equal
byte for byte. Without --cxx only the compile is checked.

--split compiles every kernel as its own file, so that one the compiler
rejects does not hide the others. --stablehlo also writes the module,
inputs and reference of each kernel for test/frontend/cxx/run_tpu.py.
"""
import argparse
import concurrent.futures
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "compiler", "tuda-evolve"))
sys.path.insert(0, HERE)
import gen_locals  # noqa: E402
import mosaic_sim as ms  # noqa: E402

GRID, ROWS, COLS = 4, 8, 128


HOST_MAIN = """
#include <cstdio>
#include <vector>
int main(int, char **argv) {
  constexpr int size = 8 * 128;
  std::vector<std::vector<%(ctype)s>> bufs;
  int k = 1;
%(read)s
  std::vector<%(octype)s> out(4 * size);
  for (probe_pid = 0; probe_pid < 4; ++probe_pid)
    %(call)s;
  FILE *f = std::fopen(argv[k], "wb");
  std::fwrite(out.data(), 4, out.size(), f);
  std::fclose(f);
}
"""


class Probe:
  def __init__(self, path, prelude, name, tag, body):
    self.file, self.prelude, self.name, self.body = path, prelude, name, body
    self.approx = tag == "approx"
    self.rejects = tag[len("rejects "):] if tag.startswith("rejects ") else None
    if tag and not self.approx and not self.rejects:
      raise SystemExit(f"{path}: //@ {name}: unknown tag '{tag}'")
    sig = re.search(r"KERNEL void %s\(([^)]*)\)" % name, body)
    self.params = [p.split() for p in sig.group(1).split(",")] if sig else []
    if not sig:
      raise SystemExit(f"{path}: no 'KERNEL void {name}(' after //@ {name}")

  def source(self):
    return (self.prelude + f'#line {self.line} "{self.file}"\n' + self.body)


def load(paths):
  probes = []
  for path in paths:
    text = open(path).read()
    parts = re.split(r"^//@ (\w+) ?(.*)\n", text, flags=re.M)
    line = parts[0].count("\n") + 2
    for name, tag, body in zip(parts[1::3], parts[2::3], parts[3::3]):
      p = Probe(path, parts[0], name, tag, body)
      p.line = line
      line += body.count("\n") + 1
      probes.append(p)
  return probes


def run(cmd, timeout=120):
  try:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
  except subprocess.TimeoutExpired:
    return subprocess.CompletedProcess(cmd, 124, "", f"error: no end after {timeout} s")


def first_error(text):
  for l in text.splitlines():
    if "error:" in l:
      return l.strip()
  return (text.strip().splitlines() or ["no output"])[-1]


def inputs_of(p, rng):
  res = []
  for ty, _ in p.params[:-1]:
    shape = (GRID * ROWS, COLS)
    if ty == "IB":
      res.append(rng.integers(-1000, 1000, shape).astype(np.int32))
    else:
      # Multiples of 1/8: the arithmetic of the kernels stays exact.
      res.append((rng.integers(-32, 32, shape) / 8).astype(np.float32))
  return res


def check(p, a):
  d = os.path.join(a.out, p.name)
  os.makedirs(d, exist_ok=True)
  rec = {"name": p.name, "file": os.path.basename(p.file)}
  src = os.path.join(d, "kernel.cpp")
  with open(src, "w") as f:
    f.write(p.source())
  mlir = os.path.join(d, "kernel.mlir")
  if os.path.exists(mlir):
    os.remove(mlir)
  cc = [a.tuda_cc, src if a.split else p.file, "-k", p.name, "-I", HERE,
        "--kernel-opt", str(a.opt)]
  r = run(cc + ["--emit", "mosaic", "-o", mlir])
  if p.rejects:
    line = first_error(r.stderr + r.stdout) if r.returncode else ""
    good = re.match(r"\S+:\d+:\d+: error: .*(" + p.rejects + ")", line)
    rec["status"] = "ok" if good else "wrong_message" if line else "accepted"
    rec["error"] = "" if good else line
    return rec
  if r.returncode:
    rec["status"] = "rejected"
    rec["error"] = first_error(r.stderr + r.stdout)
    rec["log"] = (r.stderr + r.stdout)[-4000:]
    return rec
  if not a.cxx:
    rec["status"] = "compiled"
    return rec
  xs = inputs_of(p, np.random.default_rng(len(p.name)))
  want = reference(p, a, d, src, xs, rec)
  if want is None:
    return rec
  odt = "i32" if p.params[-1][0] == "IB" else "f32"
  if a.stablehlo:
    ty = {"IB": f"s32[{GRID * ROWS},{COLS}]", "FB": f"f32[{GRID * ROWS},{COLS}]"}
    cmd = cc + ["-o", os.path.join(d, "stablehlo.mlir")]
    for t, _ in p.params[:-1]:
      cmd += ["--operand", ty[t]]
    r = run(cmd + ["--result", ty[p.params[-1][0]]])
    if r.returncode:
      rec["status"], rec["error"] = "pack_error", first_error(r.stderr + r.stdout)
      return rec
  try:
    got = ms.simulate(mlir, xs, [(odt, want.shape)])[0]
  except Exception as e:  # an op or type the simulator does not know
    rec["status"], rec["error"] = "sim_error", f"{type(e).__name__}: {e}"
    return rec
  rec["approx"] = p.approx
  bad = differ(got, want, p.approx)
  if not bad.any():
    rec["status"] = "ok"
  else:
    at = tuple(np.argwhere(bad)[0])
    rec["status"] = "wrong"
    rec["error"] = (f"{int(bad.sum())} elements differ, first at {list(map(int, at))}: "
                    f"{got[at]} != {want[at]}; grid steps "
                    f"{sorted(set((np.argwhere(bad)[:, 0] // ROWS).tolist()))}")
  return rec


def differ(got, want, approx):
  """Where the bits differ, or the values by more than 5e-5 relative."""
  if approx:
    with np.errstate(all="ignore"):
      close = np.isclose(got, want, rtol=5e-5, atol=1e-6, equal_nan=True)
    return ~close
  same_nan = (got != got) & (want != want)
  return (got.view(np.uint32) != want.view(np.uint32)) & ~same_nan


def reference(p, a, d, src, xs, rec):
  ct = {"FB": "float", "IB": "std::int32_t"}
  itypes = {t for t, _ in p.params[:-1]}
  if len(itypes) > 1:  # mixed inputs: read everything as 32-bit words
    ctype = "std::int32_t"
  else:
    ctype = ct[itypes.pop()] if itypes else "float"
  read, call = "", []
  for k, (t, _) in enumerate(p.params[:-1]):
    read += (f"  {{ bufs.emplace_back(4 * size); FILE *f = std::fopen(argv[k++], \"rb\"); "
             f"if (std::fread(bufs.back().data(), 4, 4 * size, f) != 4 * size) return 2; "
             f"std::fclose(f); }}\n")
    call.append(f"{t}{{({ct[t]} *)bufs[{k}].data() + probe_pid * size}}")
  call.append(f"{p.params[-1][0]}{{out.data() + probe_pid * size}}")
  host = os.path.join(d, "host.cpp")
  with open(host, "w") as f:
    f.write("#define PROBE_HOST\n" + p.source() + HOST_MAIN % dict(
        ctype=ctype, octype=ct[p.params[-1][0]], read=read,
        call=f"{p.name}({', '.join(call)})"))
  exe = os.path.join(d, "host")
  r = run([a.cxx, "-std=c++17", "-O1", "-ffp-contract=off", "-fwrapv", "-w", "-I", HERE,
           "-I", os.path.join(ROOT, "include"), host, "-o", exe])
  if r.returncode:
    rec["status"], rec["error"] = "host_error", first_error(r.stderr)
    return None
  files = []
  for k, x in enumerate(xs):
    files.append(os.path.join(d, f"x{k}.bin"))
    x.tofile(files[-1])
    np.save(os.path.join(d, f"x{k}.npy"), x)
  o = os.path.join(d, "want.bin")
  r = run([exe] + files + [o], timeout=60)
  if r.returncode:
    rec["status"], rec["error"] = "host_error", f"exit {r.returncode}"
    return None
  want = np.fromfile(o, np.int32 if p.params[-1][0] == "IB" else np.float32)
  want = want.reshape(GRID * ROWS, COLS)
  np.save(os.path.join(d, "want.npy"), want)
  return want


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("--tuda-cc", required=True)
  ap.add_argument("--tpu-opt")
  ap.add_argument("--cxx", help="host Clang for the reference")
  ap.add_argument("--out", default="cxx_subset_out")
  ap.add_argument("--opt", type=int, default=0, help="tuda-cc --kernel-opt")
  ap.add_argument("--jobs", type=int, default=os.cpu_count())
  ap.add_argument("--only", action="append", default=[])
  ap.add_argument("--split", action="store_true")
  ap.add_argument("--stablehlo", action="store_true")
  ap.add_argument("--table", action="store_true", help="print every kernel")
  ap.add_argument("--random", metavar="SEED:COUNT",
                  help="kernels from gen_locals.py instead of the files")
  ap.add_argument("files", nargs="*")
  a = ap.parse_args()
  if a.tpu_opt:
    ms.TPU_OPT = a.tpu_opt
  a.out = os.path.abspath(a.out)
  files = a.files or sorted(glob.glob(os.path.join(HERE, "*.cpp")))
  if a.random:
    seed, count = (int(v) for v in a.random.split(":"))
    os.makedirs(a.out, exist_ok=True)
    files = [os.path.join(a.out, "random.cpp")]
    with open(files[0], "w") as f:
      f.write(gen_locals.source(seed, count))
  probes = [p for p in load([os.path.abspath(f) for f in files])
            if not a.only or p.name in a.only]
  with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
    recs = list(ex.map(lambda p: check(p, a), probes))
  json.dump(recs, open(os.path.join(a.out, "results.json"), "w"), indent=1)
  good = ("ok", "compiled")
  for r in recs:
    if a.table or r["status"] not in good:
      print(f"{r['file']}: {r['name']}: {r['status']}  {r.get('error', '')}")
  bad = sum(r["status"] not in good for r in recs)
  print(f"{'FAIL' if bad else 'PASS'}: cxx_subset: {len(recs) - bad} of "
        f"{len(recs)} kernels")
  sys.exit(1 if bad else 0)


if __name__ == "__main__":
  main()
