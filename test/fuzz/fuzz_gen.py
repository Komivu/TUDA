#!/usr/bin/env python3
"""Random TUDA kernels with a host C++ oracle, for runs on a real TPU.

Each case is one kernel body written once and compiled twice:

  * as a TUDA kernel (tuda-cc -> StableHLO tpu_custom_call), and
  * as plain host C++ where a Tile is a struct of M*N floats (ref_prelude),
    run once per grid step on the CPU.

Both builds share the control flow text (if / else, for and while loops with
break / continue, switch, goto forward, backward, into a nested block and out
of a loop or a run_scoped block, early return), so the host compiler is the
oracle for what the kernel must compute. The math is elementwise f32 (add,
sub, mul, max, min, abs, floor, tanh, sin, cos, selects), kept bounded so the
only differences expected are a few ULPs from tanh / sin / cos.

  fuzz_gen.py --out DIR --count N --seed S [--tuda-cc PATH] [--cxx g++]
              [--tuda-cc-arg ARG]...

writes DIR/<case>/{kernel.cpp, ref.cpp, *.npy, stablehlo.mlir}, DIR/manifest
and DIR/batch.tgz (manifest.json + files for test/fuzz/tpu_runner.py). A case
whose kernel tuda-cc rejects is reported (and kept) as a compile failure.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import tarfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

SHAPES = [(8, 128), (16, 128), (8, 256), (32, 128)]


class Gen:
  """Generates one kernel body (statement text shared by both builds)."""

  def __init__(self, rng):
    self.r = rng
    self.ntile = 3
    self.nint = 2
    self.counters = 0   # goto counters c0..
    self.whiles = 0     # while counters w0..
    self.labels = []    # label names that may be targets
    self.gotos = 0      # placeholder count
    self.loopvars = 0

  # --- expressions --------------------------------------------------------
  def tile(self):
    return f"v{self.r.randrange(self.ntile)}"

  def const(self):
    return self.r.choice(["0.5f", "-0.75f", "1.25f", "0.125f", "2.0f",
                          "-1.0f", "0.3f"])

  def texpr(self, d=0):
    r = self.r
    if d >= 2 or r.random() < 0.3:
      return self.tile() if r.random() < 0.8 else f"K({self.const()})"
    k = r.randrange(9)
    a = self.texpr(d + 1)
    if k == 0:
      return f"({a} + {self.texpr(d + 1)})"
    if k == 1:
      return f"({a} - {self.texpr(d + 1)})"
    if k == 2:
      return f"({a} * K({self.const()}))"
    if k == 3:
      return f"({a} * tanh({self.texpr(d + 1)}))"
    if k == 4:
      return f"{r.choice(['maximum', 'minimum'])}({a}, {self.texpr(d + 1)})"
    if k == 5:
      return f"{r.choice(['tanh', 'sin', 'cos', 'abs', 'floor'])}({a})"
    if k == 6:
      return (f"sel_gt({a}, {self.texpr(d + 1)}, {self.texpr(d + 1)}, "
              f"{self.texpr(d + 1)})")
    if k == 7:
      return f"({a} + K((float)({self.iexpr()})))"
    return f"tanh({a})"

  def iexpr(self):
    r = self.r
    k = r.randrange(5)
    if k == 0:
      return "PID"
    if k == 1:
      return f"n{r.randrange(self.nint)}"
    if k == 2:
      return str(r.randrange(-2, 5))
    if k == 3:
      return f"(n{r.randrange(self.nint)} + {r.randrange(1, 4)})"
    return f"(PID * {r.randrange(1, 3)} - n{r.randrange(self.nint)})"

  def cond(self):
    op = self.r.choice(["<", "<=", "==", "!=", ">", ">="])
    return f"{self.iexpr()} {op} {self.iexpr()}"

  # --- statements ---------------------------------------------------------
  def block(self, depth, ctx, indent):
    """A statement list. ctx: dict(loop=bool, breakable=bool, labels_ok)."""
    out = []
    n = self.r.randint(1, 4 if depth else 6)
    for _ in range(n):
      out += self.stmt(depth, ctx, indent)
    return out

  def stmt(self, depth, ctx, ind):
    r = self.r
    p = " " * ind
    choices = ["assign"] * 6 + ["iassign"] * 2 + ["store"]
    if depth < 3:
      choices += ["if"] * 3 + ["for", "while", "switch", "scoped"]
    choices += ["goto"] * 3 + ["label"] * 3 + ["return"]
    if ctx["loop"]:
      choices += ["break", "continue"]
    elif ctx["breakable"]:
      choices += ["break"]
    k = r.choice(choices)
    if k == "assign":
      return [f"{p}{self.tile()} = {self.texpr()};"]
    if k == "iassign":
      return [f"{p}n{r.randrange(self.nint)} = {self.iexpr()};"]
    if k == "store":
      return [f"{p}ST(o, {self.tile()});"]
    if k == "label":
      if not ctx["labels_ok"]:
        return []
      name = f"L{len(self.labels)}"
      self.labels.append(name)
      return [f"{p}{name}:;"]
    if k == "goto":
      c = self.counters
      self.counters += 1
      g = self.gotos
      self.gotos += 1
      lim = r.randint(1, 3)
      return [f"{p}if (c{c} < {lim} && {self.cond()}) {{ ++c{c}; GOTO{g} }}"]
    if k == "return":
      return [f"{p}if ({self.cond()}) return;"]
    if k in ("break", "continue"):
      return [f"{p}if ({self.cond()}) {k};"]
    if k == "if":
      lines = [f"{p}if ({self.cond()}) {{"]
      lines += self.block(depth + 1, ctx, ind + 2)
      if r.random() < 0.5:
        lines += [f"{p}}} else {{"]
        lines += self.block(depth + 1, ctx, ind + 2)
      return lines + [f"{p}}}"]
    if k == "for":
      j = f"j{self.loopvars}"
      self.loopvars += 1
      inner = dict(loop=True, breakable=True, labels_ok=False)
      lines = [f"{p}for (int {j} = 0; {j} < {r.randint(1, 3)}; ++{j}) {{"]
      lines += [f"{p}  n{r.randrange(self.nint)} = n{r.randrange(self.nint)}"
                f" + {j};"]
      lines += self.block(depth + 1, inner, ind + 2)
      return lines + [f"{p}}}"]
    if k == "while":
      w = f"w{self.whiles}"
      self.whiles += 1
      inner = dict(loop=True, breakable=True, labels_ok=ctx["labels_ok"])
      lines = [f"{p}{w} = 0;", f"{p}while ({w} < {r.randint(1, 3)}) {{",
               f"{p}  ++{w};"]
      lines += self.block(depth + 1, inner, ind + 2)
      return lines + [f"{p}}}"]
    if k == "switch":
      inner = dict(loop=ctx["loop"], breakable=True, labels_ok=False)
      lines = [f"{p}switch ({self.iexpr()}) {{"]
      for case in sorted(r.sample(range(-1, 4), r.randint(1, 3))):
        lines += [f"{p}case {case}: {{"]
        lines += self.block(depth + 1, inner, ind + 2)
        lines += [f"{p}}}"] + ([f"{p}  break;"] if r.random() < 0.7 else [])
      if r.random() < 0.5:
        lines += [f"{p}default:;"] + self.block(depth + 1, inner, ind + 2)
      return lines + [f"{p}}}"]
    if k == "scoped":
      inner = dict(loop=ctx["loop"], breakable=ctx["breakable"],
                   labels_ok=False)
      t = self.tile()
      lines = [f"{p}{{", f"{p}  SCOPED(tmp);",
               f"{p}  ST(tmp, {self.texpr()});"]
      lines += self.block(depth + 1, inner, ind + 2)
      lines += [f"{p}  {t} = {t} + TL(tmp);", f"{p}}}"]
      return lines
    raise AssertionError(k)

  def body(self, nin):
    lines = []
    ctx = dict(loop=False, breakable=False, labels_ok=True)
    for _ in range(3):
      lines += self.block(0, ctx, 2)
    # Resolve gotos: any label (C++ allows jumps into if / while bodies; the
    # generator puts no labels in for / switch / scoped blocks, which a jump
    # must not enter past an initialization).
    text = "\n".join(lines)
    for g in range(self.gotos):
      if self.labels:
        tgt = self.r.choice(self.labels)
        text = text.replace(f"GOTO{g} ", f"goto {tgt}; ", 1)
      else:
        text = text.replace(f"GOTO{g} ", "", 1)
    head = [f"  T v{i} = TL(x{i % nin});" for i in range(self.ntile)]
    head += ["  int n0 = PID, n1 = 1;"]
    head += [f"  int c{i} = 0;" for i in range(self.counters)]
    head += [f"  int w{i} = 0;" for i in range(self.whiles)]
    head += ["  ST(o, v0);"]
    tail = ["  ST(o, v0 + v1 * K(0.5f) + v2 * K(0.25f));"]
    return "\n".join(head) + "\n" + text + "\n" + "\n".join(tail) + "\n"


def tuda_source(m, n, grid, nin, body):
  params = ", ".join([f"Rows x{i}" for i in range(nin)] + ["Rows o"])
  return f"""#include <tuda/tuda.h>
using namespace tuda;
using Block = VmemRef<float, {m}, {n}>;
using Rows = Window<Block, i, 0>;
using T = Tile<float, {m}, {n}>;
#define K(c) full<float, {m}, {n}>(c)
#define PID program_id<0>()
#define TL(r) load(r)
#define ST(r, v) store(r, v)
#define SCOPED(t) Block t = intrin::scoped_alloc<Block>()
template <class V> V sel_gt(V a, V b, V c, V d) {{ return a > b ? c : d; }}

TUDA_KERNEL("grid={grid}", "semantics=arbitrary")
void fuzz({params}) {{
{body}}}
"""


REF_PRELUDE = r"""#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
constexpr int M = %(m)d, N = %(n)d, G = %(grid)d, NIN = %(nin)d;
struct T { float a[M * N]; };
using Rows = float *;
static int g_pid;
static T K(float c) { T t; for (float &x : t.a) x = c; return t; }
#define MAP2(NAME, EXPR) \
  static T NAME(T x, T y) { T t; for (int i = 0; i < M * N; ++i) { float a = x.a[i], b = y.a[i]; t.a[i] = EXPR; } return t; }
#define MAP1(NAME, EXPR) \
  static T NAME(T x) { T t; for (int i = 0; i < M * N; ++i) { float a = x.a[i]; t.a[i] = EXPR; } return t; }
MAP2(operator+, a + b)
MAP2(operator-, a - b)
MAP2(operator*, a * b)
MAP2(maximum, a > b ? a : (b > a ? b : a))
MAP2(minimum, a < b ? a : (b < a ? b : a))
MAP1(tanh, std::tanh(a))
MAP1(sin, std::sin(a))
MAP1(cos, std::cos(a))
MAP1(abs, std::fabs(a))
MAP1(floor, std::floor(a))
static T sel_gt(T a, T b, T c, T d) {
  T t; for (int i = 0; i < M * N; ++i) t.a[i] = a.a[i] > b.a[i] ? c.a[i] : d.a[i]; return t; }
static T TL(const float *r) { T t; for (int i = 0; i < M * N; ++i) t.a[i] = r[i]; return t; }
static void ST(float *r, T v) { for (int i = 0; i < M * N; ++i) r[i] = v.a[i]; }
#define PID g_pid
#define SCOPED(t) float t[M * N]
"""

REF_MAIN = r"""
int main(int argc, char **argv) {
  std::vector<std::vector<float>> in(NIN, std::vector<float>(G * M * N));
  for (int k = 0; k < NIN; ++k) {
    FILE *f = std::fopen(argv[1 + k], "rb");
    if (!f || std::fread(in[k].data(), 4, in[k].size(), f) != in[k].size()) return 2;
    std::fclose(f);
  }
  std::vector<float> out(G * M * N, 0.0f);
  for (g_pid = 0; g_pid < G; ++g_pid) {
    float *x[NIN];
    for (int k = 0; k < NIN; ++k) x[k] = in[k].data() + g_pid * M * N;
    fuzz(%(args)s out.data() + g_pid * M * N);
  }
  FILE *f = std::fopen(argv[1 + NIN], "wb");
  std::fwrite(out.data(), 4, out.size(), f);
  std::fclose(f);
  return 0;
}
"""


def ref_source(m, n, grid, nin, body):
  params = ", ".join([f"Rows x{i}" for i in range(nin)] + ["Rows o"])
  args = "".join(f"x[{i}], " for i in range(nin))
  d = dict(m=m, n=n, grid=grid, nin=nin, args=args)
  return (REF_PRELUDE % d + f"static void fuzz({params}) {{\n{body}}}\n" +
          REF_MAIN % d)


def run(cmd, **kw):
  return subprocess.run(cmd, capture_output=True, text=True, **kw)


def make_case(seed, out_dir, tuda_cc, cxx, cpu=False, rtol=1e-3, cc_args=()):
  rng = random.Random(seed)
  m, n = rng.choice(SHAPES)
  grid = rng.randint(1, 4)
  nin = rng.randint(1, 3)
  body = Gen(rng).body(nin)
  name = f"f{seed}"
  d = os.path.join(out_dir, name)
  os.makedirs(d, exist_ok=True)
  open(os.path.join(d, "kernel.cpp"), "w").write(tuda_source(m, n, grid, nin,
                                                             body))
  open(os.path.join(d, "ref.cpp"), "w").write(ref_source(m, n, grid, nin,
                                                         body))
  rec = dict(name=name, seed=seed, shape=[grid * m, n], grid=grid, nin=nin)
  r = run([cxx, "-std=c++17", "-O1", "-ffp-contract=off", "-w", "-o",
           os.path.join(d, "ref"), os.path.join(d, "ref.cpp")])
  if r.returncode:
    rec["status"] = "ref_compile_error"
    rec["error"] = r.stderr[-2000:]
    return rec
  ty = f"f32[{grid * m},{n}]"
  cmd = [tuda_cc, os.path.join(d, "kernel.cpp"), "-k", "fuzz",
         "-o", os.path.join(d, "stablehlo.mlir")] + list(cc_args)
  for _ in range(nin):
    cmd += ["--operand", ty]
  cmd += ["--result", ty]
  r = run(cmd)
  if r.returncode:
    rec["status"] = "tuda_compile_error"
    rec["error"] = (r.stderr or r.stdout)[-3000:]
    return rec
  nr = np.random.default_rng(seed)
  files = []
  for k in range(nin):
    x = nr.uniform(-2, 2, size=(grid * m, n)).astype(np.float32)
    np.save(os.path.join(d, f"x{k}.npy"), x)
    x.tofile(os.path.join(d, f"x{k}.bin"))
    files.append(os.path.join(d, f"x{k}.bin"))
  r = run([os.path.join(d, "ref")] + files + [os.path.join(d, "o.bin")],
          timeout=60)
  if r.returncode:
    rec["status"] = "ref_run_error"
    rec["error"] = r.stderr[-1000:]
    return rec
  o = np.fromfile(os.path.join(d, "o.bin"), np.float32).reshape(grid * m, n)
  np.save(os.path.join(d, "o.npy"), o)
  rec["status"] = "ok"
  if cpu:
    # Run the Mosaic module through the CPU interpreter as well: a mismatch
    # there is a bug in TUDA's lowering, found without a TPU.
    import mosaic_interp
    mlir = os.path.join(d, "kernel.mosaic.mlir")
    shlo = os.path.join(d, "stablehlo.mlir")
    r = run([mlir if c == shlo else c for c in cmd] + ["--emit", "mosaic"])
    if r.returncode:
      rec["status"] = "tuda_compile_error"
      rec["error"] = (r.stderr or r.stdout)[-3000:]
      return rec
    text = run([mosaic_interp.TPU_OPT, mlir, "--mlir-print-op-generic"]).stdout
    xs = [np.load(os.path.join(d, f"x{k}.npy")) for k in range(nin)]
    got = mosaic_interp.run(text, xs, o.shape)
    tol = rtol * np.maximum(1.0, np.abs(o))
    bad = ~(np.abs(got - o) <= tol) & ~(np.isnan(got) & np.isnan(o))
    if bad.any():
      np.save(os.path.join(d, "cpu.npy"), got)
      rec["status"] = "cpu_mismatch"
      rec["error"] = f"{int(bad.sum())} elements differ on the CPU interpreter"
  return rec


def main(argv):
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  ap.add_argument("--count", type=int, default=20)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--tuda-cc",
                  default=os.path.join(ROOT, "build/compiler/tuda-cc/tuda-cc"))
  ap.add_argument("--cxx", default="g++")
  ap.add_argument("--tuda-cc-arg", action="append", default=[],
                  help="extra tuda-cc argument, e.g. --tuda-cc-arg=--i1-as-i32 "
                       "for a TPU with libtpu < 0.0.54")
  ap.add_argument("--rtol", type=float, default=1e-3)
  ap.add_argument("--cpu", action="store_true",
                  help="also run each case through mosaic_interp.py and fail "
                       "on a mismatch (no TPU needed)")
  a = ap.parse_args(argv)
  os.makedirs(a.out, exist_ok=True)
  recs = []
  for s in range(a.seed, a.seed + a.count):
    rec = make_case(s, a.out, a.tuda_cc, a.cxx, a.cpu, a.rtol, a.tuda_cc_arg)
    recs.append(rec)
    if rec["status"] != "ok":
      print(f"{rec['name']}: {rec['status']}", file=sys.stderr)
  json.dump(recs, open(os.path.join(a.out, "local.json"), "w"), indent=1)
  kernels = []
  with tarfile.open(os.path.join(a.out, "batch.tgz"), "w:gz") as t:
    for rec in recs:
      if rec["status"] not in ("ok", "cpu_mismatch"):
        continue
      nm = rec["name"]
      d = os.path.join(a.out, nm)
      ins = [f"{nm}/x{k}.npy" for k in range(rec["nin"])]
      for f in ins + [f"{nm}/o.npy", f"{nm}/stablehlo.mlir"]:
        t.add(os.path.join(a.out, f), arcname=f)
      kernels.append(dict(name=nm, stablehlo=f"{nm}/stablehlo.mlir",
                          inputs=ins, outputs=[f"{nm}/o.npy"], rtol=a.rtol))
    man = os.path.join(a.out, "manifest.json")
    json.dump(dict(kernels=kernels), open(man, "w"), indent=1)
    t.add(man, arcname="manifest.json")
  bad = [r for r in recs if r["status"] != "ok"]
  print(f"{len(recs) - len(bad)} ok, {len(bad)} failed locally")
  if any(r["status"] == "cpu_mismatch" for r in recs):
    sys.exit(1)


if __name__ == "__main__":
  main(sys.argv[1:])
