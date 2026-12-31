#!/usr/bin/env python3
"""Fuzzes the device-code optimizer (tuda-cc --kernel-opt).

  opt_fuzz.py gen --out DIR --count N --seed S [--level 2]
  opt_fuzz.py tpu DIR [--compile-only]

Each case is a random kernel made of what the optimizer rewrites, and of the
look-alikes it must leave alone: loops over row chunks (gaps, overlaps, offsets
that wrap around, views of one buffer, masked and strided accesses), counted
loops with conditions on the loop variable, loop invariants, tiles carried
through loops (also from constants that make x + 0 or x * 1), buffers filled
with constants, blocking copies in loops (reordered, overlapping, in place,
conditional, nested, with offsets of every kind). 'gen' compiles it at level 0
and at --level. When the two Mosaic modules differ, both run in the CPU simulator
(compiler/tuda-evolve/mosaic_sim.py in tpu mode, which also checks DMA use) and
must give the same bytes. 'tpu' runs those pairs on the TPU and compares bytes
again; with --time it also reports kernels that got slower. --compile-only
checks for new libtpu rejections on a v5e target without a TPU; it does not
execute any kernel or compare results.
Level 0 is the reference, so this finds bugs of the optimizer only; fuzz_gen.py
checks the lowering itself against the host compiler.
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import random
import resource
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "compiler/tuda-evolve"))

ELEM = {"f32": ("float", 8), "bf16": ("bf16", 16), "s32": ("int32_t", 8),
        "s16": ("int16_t", 16), "s8": ("int8_t", 32)}
INTS = ("s32", "s16", "s8")
CONSTS = {"f32": [0.5, 1.0, 2.0, 3.0, -1.5, 4.0, 0.1, 0.25, -8.0],
          "bf16": [0.5, 1.0, 2.0, 3.0, -1.5, 4.0, 0.25], "s32": [1, 2, 3, -5, 7, 64]}
CONSTS["s16"] = CONSTS["s8"] = CONSTS["s32"]
# Where tiles and buffers start: what makes x + c, x * c or max(x, c) an x.
STARTS = ["0.0f", "0.0f", "-0.0f", "1.0f", "-__builtin_inff()", "__builtin_inff()", "1e-20f", "0.3f"]

PRELUDE = """#include <tuda/tuda.h>
using namespace tuda;
using E = %(cpp)s;
constexpr int N = %(n)d;
#define K(C, c) full<E, C, N>(E(c))
#define WIDE(v) astype<int32_t>(v)
template <class V> V sel_gt(V a, V b, V c, V d) { return a > b ? c : d; }
// a * 2^N by doubling: 0 for N = 32, but every step uses its value twice
template <int N> unsigned grow(unsigned a) {
  if constexpr (N == 0) return a; else return grow<N - 1>(a + a);
}
"""


class Gen:

  def __init__(self, seed):
    self.seed, self.r = seed, random.Random(seed)
    self.dt = self.r.choices(["f32", "bf16", "s32", "s16", "s8"], [12, 5, 4, 1, 1])[0]
    self.cpp, self.sub = ELEM[self.dt]
    self.n = self.r.choice([128, 128, 256, 384])
    self.names = 0
    self.wide = self.dt in ("s16", "s8")   # computes in int32
    self.views = False                     # kernels with v3, flat3 and bits

  def p(self, x):
    return self.r.random() < x

  def name(self, prefix="t"):
    self.names += 1
    return f"{prefix}{self.names}"

  def start(self):
    """A constant that a tile or a buffer starts with."""
    return str(self.r.choice([0, 1, -1])) if self.dt in INTS else self.r.choice(STARTS)

  def expr(self, vs, rows, depth=2, heavy=0.15):
    """An elementwise expression over the tiles 'vs', all of shape (rows, N)."""
    r = self.r
    if self.wide:
      self.wide = False
      e = self.expr([f"WIDE({v})" for v in vs], rows, depth, heavy)
      self.wide = True
      return f"astype<E>({e})".replace(f"K({rows}, ", f"full<int32_t, {rows}, N>(")
    if depth == 0 or self.p(0.2):
      if self.p(0.2):
        return f"K({rows}, {r.choice(CONSTS[self.dt])})"
      return r.choice(vs)
    e = lambda: self.expr(vs, rows, depth - 1, heavy)
    if self.dt in INTS:
      op = r.choice(["+", "-", "*", "&", "^", "max", "min", "sel"])
    elif self.p(heavy):
      op = r.choice(["exp", "tanh", "sqrt", "/", "/c", "/c"])
    else:
      op = r.choice(["+", "+", "-", "*", "*", "max", "min", "sel", "abs", "/c"])
    if op in ("+", "-", "*", "&", "^", "/"):
      return f"({e()} {op} {e()})"
    if op == "/c":
      return f"({e()} / K({rows}, {r.choice(CONSTS[self.dt])}))"
    if op == "max":
      return f"tuda::max({e()}, {e()})" if self.dt in INTS else f"maximum({e()}, {e()})"
    if op == "min":
      return f"tuda::min({e()}, {e()})" if self.dt in INTS else f"minimum({e()}, {e()})"
    if op == "sel":
      return f"sel_gt({e()}, {e()}, {e()}, {e()})"
    if op == "sqrt":
      return f"sqrt(abs({e()}))"
    return f"{op}({e()})"

  def cond(self, iv, lo, hi, step=1):
    """A condition on the loop variable, or one the splitter must not touch."""
    r = self.r
    last = lo + max(0, (hi - 1 - lo) // step) * step
    mid = r.randint(lo, max(lo, hi))
    return r.choice([
        f"{iv} == {lo}", f"{iv} == {last}", f"{iv} != {lo}", f"{iv} < {mid}",
        f"{iv} >= {mid}", f"{iv} == {mid}", f"{iv} == {lo} && pid == 0",
        f"pid == 1 || {iv} == {last}", f"({iv} & 1) == 0", f"{iv} % 3 == 1",
        "pid == 0", f"{iv} == pid"] + [
        f"({iv} ^ 3) < 2", f"{iv} / 2 == 1", f"({iv} & 5) == 4", f"{iv} % 4 == -1",
        f"unsigned({iv}) > {max(mid, 0)}u", f"unsigned({iv} - {mid}) < 2u",
        f"unsigned({iv}) % 7u == 3u", f"int({iv} * 700000000u) < 0",
        f"{iv} > {lo} && ({iv} < {mid} || pid == 1)"][:r.choice([0, 9])])

  # ---- accesses

  def offset(self, iv, step):
    """iv * step, maybe with arithmetic that wraps around."""
    k = self.r.random()
    if k < 0.03 and step & (step - 1) == 0:
      return f"int((unsigned({iv}) + {2**32 // step}u) * {step}u)"
    if k < 0.05:
      return f"int(unsigned({iv}) * 3u * {0xaaaaaaab}u * {step}u)"
    if k < 0.06:
      return f"{iv} * {step} + int(grow<32>(unsigned({iv})))"
    return iv if step == 1 else f"{iv} * {step}"

  def ld(self, buf, c, off):
    if buf == "v3":
      return f"load<{self.sub}, N>(v3, ({off}) / {self.sub}, 0, 0)" if c == self.sub else f"load<{c}, N>(flat3, {off}, 0)"
    k = self.r.random()
    if k < 0.06:
      return f"load<{c}, N>(slice<{c}, N>({buf}, {off}, 0), 0, 0)"
    if k < 0.1 and self.views and self.dt == "f32" and buf in ("s0", "s1"):
      return f"bitcast<float, {c}, N>(load<{c}, N>(ref_bitcast<int32_t>({buf}), {off}, 0))"
    return f"load<{c}, N>({buf}, {off}, 0)"

  def st(self, buf, c, val, off, vs):
    if buf == "v3":
      if c == self.sub:
        return f"store<{c}, N>(v3, {val}, ({off}) / {self.sub}, 0, 0);"
      buf = "flat3"
    k = self.r.random()
    if k < 0.06:
      return f"store<{c}, N>(slice<{c}, N>({buf}, {off}, 0), {val}, 0, 0);"
    if k < 0.12 and self.dt in ("f32", "s32"):
      m = self.r.choice([f"{self.r.choice(vs)} > {self.expr(vs, c)}",
                         f"iota<{c}, N, 0>() < full<int32_t, {c}, N>(3)",
                         f"iota<{c}, N, 1>() >= full<int32_t, {c}, N>(70)"])
      return f"store_masked<{c}, N>({buf}, {val}, {m}, {off}, 0);"
    return f"store<{c}, N>({buf}, {val}, {off}, 0);"

  def tile(self, bufs, vs, c):
    """A tile of c rows that is not simply this chunk of a buffer."""
    r, b = self.r, self.r.choice([b for b in bufs if b != "v3"])
    k = r.randint(0, 5)
    if k == 0:
      return f"broadcast<{c}, N, 1, N>(load<1, N>({b}, {r.randint(0, 3)}, 0))"
    if k == 1:
      return f"broadcast<{c}, N, {c}, 1>(extract<0, {r.randint(0, 127)}, {c}, 1, {c}, N>({r.choice(vs)}))"
    if k == 2 or self.wide:
      return f"astype<E>(iota<{c}, N, {r.randint(0, 1)}>())"
    if k == 3:
      return f"broadcast<{c}, N, 1, N>(reduce_max<0, {c}, N>({r.choice(vs)}))"
    if k == 4:
      return f"broadcast<{c}, N, {c}, 1>(reduce_max<1, {c}, N>({r.choice(vs)}))"
    return f"roll<{r.randint(0, 1)}>({r.choice(vs)}, {r.randint(0, 3)})"

  # ---- windowed kernels

  def row_loop(self, bufs, outs, rows, ind):
    """A loop over chunks of rows of VMEM buffers of 'rows' rows."""
    r, s = self.r, "  " * ind
    c = self.sub * r.choice([1, 1, 1, 2, 2, 4])
    if c > rows:
      c = self.sub
    step = c if self.p(0.8) else r.choice([2 * c, max(self.sub, c // 2)])
    shift = r.choice([0, 0, 0, 0, c, -c, self.sub, -self.sub])
    lo, hi = max(0, -shift), rows - c - max(0, shift) + 1
    if self.p(0.15):
      lo += c
    if self.p(0.15):
      hi -= c
    iv = self.name("r")
    if self.p(0.3) and lo % step == 0:   # block index times the chunk
      head = f"for (int {iv} = {lo // step}; {iv} < {max(lo // step, -(-hi // step))}; ++{iv}) {{"
      off = self.offset(iv, step)
      ivlo, ivhi, ivst = lo // step, -(-hi // step), 1
    else:
      head = f"for (int {iv} = {lo}; {iv} < {hi}; {iv} += {step}) {{"
      if self.p(0.08) and hi > lo:   # downwards; this form runs at least once
        head = f"for (int {iv} = {lo} + {max(0, -(-(hi - lo) // step) - 1) * step}; {iv} >= {lo}; {iv} -= {step}) {{"
      off, ivlo, ivhi, ivst = self.offset(iv, 1), lo, hi, step
    out, vs = [s + head], []
    carried = self.p(0.15)
    if carried:
      acc = self.name("acc")
      out.insert(0, f"{s}auto {acc} = K({c}, {self.start() if self.p(0.6) else r.choice(CONSTS[self.dt])});")
      vs.append(acc)
    for _ in range(r.randint(1, 3)):
      t, b = self.name(), r.choice(bufs)
      o = off if self.p(0.75) else r.choice([f"{off} + {shift}", "0"])
      out.append(f"{s}  auto {t} = {self.ld(b, c, o)};")
      vs.append(t)
    if self.p(0.12):
      t = self.name()
      out.append(f"{s}  auto {t} = full<E, {c}, N>(E({iv}));")
      vs.append(t)
    if self.p(0.12):
      t = self.name()
      out.append(f"{s}  auto {t} = {self.tile(bufs, vs, c)};")
      vs.append(t)
    if self.p(0.25):
      t = self.name()
      out.append(f"{s}  auto {t} = {self.expr(vs, c)};")
      out.append(f"{s}  if ({self.cond(iv, ivlo, ivhi, ivst)}) {t} = {self.expr(vs, c)};")
      vs.append(t)
    for _ in range(r.choice([1, 1, 2])):
      o = off if self.p(0.85) else f"{off} + {shift}"
      val = f"K({c}, {self.start()})" if self.p(0.08) else self.expr(vs, c, 3)
      out.append(f"{s}  " + self.st(r.choice(outs), c, val, o, vs))
    if carried:
      out.append(f"{s}  {acc} = {self.expr(vs, c)};")
    out.append(s + "}")
    if carried:
      out.append(f"{s}store<{c}, N>({r.choice(outs).replace('v3', 'flat3')}, {acc}, 0, 0);")
    return out

  def count_loop(self, tiles, bufs, rows, ind, depth=0, fixed=("x_", "y_")):
    """A counted loop that carries whole tiles."""
    r, s = self.r, "  " * ind
    fixed = list(fixed)
    iv, trip = self.name("k"), r.choice([0, 1, 2, 3, 4, 5, 8, 8, 13, 16, 17, 32])
    lo = r.choice([0, 0, 0, 1, 2])
    step = r.choice([1, 1, 1, 2, 3])
    if self.p(0.1):
      lo = r.choice([-7, -3])
    body, vs = [], list(tiles)
    if self.p(0.5):   # an invariant
      t = self.name()
      body.append(f"auto {t} = {self.expr([tiles[-1]] + fixed, rows, 2, 0.6)};")
      vs.append(t)
    if self.p(0.3) and bufs:
      t = self.name()
      body.append(f"auto {t} = load({r.choice(bufs)});")
      vs.append(t)
    if self.p(0.1):
      t = self.name()
      body.append(f"auto {t} = K({rows}, {iv});")
      vs.append(t)
    if self.p(0.12) and not self.wide:   # by an amount that only the loop knows
      t = self.name()
      body.append(f"auto {t} = roll<{r.randint(0, 1)}>({r.choice(vs)}, {r.choice([f'({iv} & 7)', f'({iv} * 3 & 15)'])});")
      vs.append(t)
    acc = None
    if depth == 0 and not self.wide and self.p(0.3):   # a sum, product or maximum from a constant
      acc = self.name("a")
      op = r.choice(["{0} + {1}", "{0} + {1}", "{1} + {0}", "{0} - {1}", "{0} * {1}"] +
                    ([] if self.dt in INTS else ["maximum({0}, {1})", "minimum({1}, {0})"]))
      e = r.choice(vs) if self.p(0.5) else self.expr(vs, rows)
      body.append(f"{acc} = {op.format(acc, e)};")
    if self.p(0.1):   # reads its operand or the constant it starts from
      t = r.choice(tiles)
      op = r.choice(["{} + {}", "{} - {}", "{} * {}", "{} / {}", "maximum({}, {})", "minimum({}, {})"])
      if self.dt not in INTS:
        body.append(f"{t} = " + op.format(*r.sample([t, r.choice(fixed)], 2)) + ";")
    for t in r.sample(tiles, r.randint(1, len(tiles))):
      if self.p(0.45):
        body.append(f"if ({self.cond(iv, lo, lo + trip * step, step)}) {t} = {self.expr(vs, rows)};")
        if self.p(0.6):
          body.append(f"else {t} = {self.expr(vs, rows)};")
      else:
        body.append(f"{t} = {self.expr(vs, rows)};")
    if self.p(0.3) and bufs:
      body.append(f"store({r.choice(bufs)}, {self.expr(vs, rows)});")
    if self.p(0.05) and bufs:
      t, q = r.choice(tiles), self.name("q")
      body.append(f"{t} = run_scoped<VmemRef<E, {rows}, N>>([&](VmemRef<E, {rows}, N> {q}) -> Tile<E, {rows}, N> {{ "
                  f"store({q}, {self.expr(vs, rows)}); return load({q}); }});")
    if self.p(0.03):
      body.append(f'TUDA_DEBUG_PRINT("{iv}={{}}", {iv});')
    if self.n == rows and "m_" in fixed and self.p(0.4):
      body.append(f"m_ = matmul<{rows}, N, N>({r.choice(vs)}, y_, m_);")
    if depth < 2 and self.p(0.3 if depth == 0 else 0.15):
      body += [x.strip("\n") for x in self.count_loop(tiles, bufs, rows, 0, depth + 1, fixed)]
    if self.p(0.2) and bufs:
      body += self.row_loop(bufs, bufs, rows, 0)
    if self.p(0.12):
      body.append(f"if ({self.cond(iv, lo, lo + trip * step, step)}) {r.choice(['break', 'continue'])};")
    pre = [f"{s}auto {acc} = K({rows}, {self.start()});"] if acc else []
    post = [f"{s}{tiles[0]} = {tiles[0]} - {acc};"] if acc else []
    if self.p(0.12):
      return pre + [f"{s}int {iv} = {lo};", f"{s}while ({iv} < {lo + trip * step}) {{",
                    f"{s}  {iv} += {step};"] + [f"{s}  {b}" for b in body] + [s + "}"] + post
    hi = lo + trip * step
    head = f"for (int {iv} = {lo}; {iv} < {hi}; {iv} += {step}) {{"
    if self.p(0.12):   # a bound that only the TPU knows
      head = f"for (int {iv} = {lo}; {iv} < {r.choice([f'pid * {hi}', f'{hi} - pid', f'{lo} - pid'])}; {iv} += {step}) {{"
    elif self.p(0.08):
      head = f"for (int {iv} = {hi - step}; {iv} >= {lo}; {iv} -= {step}) {{"
    elif self.p(0.08) and lo >= 0:
      head = f"for (unsigned {iv} = {lo}; {iv} < {hi}u; {iv} += {step}) {{"
    return pre + [s + head] + [f"{s}  {b}" for b in body] + [s + "}"] + post

  def unaligned(self, rows, ind):
    """A loop that carries rows which start in the middle of a register."""
    r, s, c = self.r, "  " * ind, rows - 8
    w, z = self.name("w"), self.name("z")
    a, b = r.choice([(4, 0), (0, 4), (4, 4), (8, 0), (3, 8)])
    return ([f"{s}auto {w} = load<{c}, N>(s0, {a}, 0), {z} = load<{c}, N>(y, 0, 0);"] +
            self.count_loop([w], [], c, ind, 2, [z]) + [f"{s}store<{c}, N>(s1, {w}, {b}, 0);"])

  def crowd(self, rows, ind):
    """More invariant tiles than there is VMEM to keep them in."""
    s, n = "  " * ind, self.r.choice([12, 16])
    inv = " ".join(f"T c{k} = {self.r.choice(['exp', 'tanh'])}(y_ * K({rows}, {k + 1}));" for k in range(n))
    return [f"{s}for (int k = 0; k < 5 + pid; ++k) {{ {inv} v0 = v0 * K({rows}, 0.5) + "
            + " + ".join(f"c{k}" for k in range(n)) + f"; v0 = v0 + broadcast<{rows}, N, 1, N>(reduce_max<0, {rows}, N>(v0)); }}"]

  def windowed(self):
    r = self.r
    rows = self.sub * r.choice([1, 2, 3, 4, 5, 8, 16, 32])
    if self.p(0.2):
      rows = self.n if self.n != 384 else 128
    crowd = self.dt == "f32" and self.p(0.015)
    if crowd:
      rows = self.n = 512
    self.views = not self.wide and self.p(0.2)
    grid = 2
    start = lambda v: f"K({rows}, {self.start()})" if self.p(0.15) else v
    b = ["  int pid = program_id<0>();", "  T x_ = load(x), y_ = load(y);",
         f"  store(s0, {start('x_')});", f"  store(s1, {start('y_')});", "  store(o, x_);",
         f"  T v0 = {start('x_')}, v1 = {start('y_')};"]
    if self.p(0.06):   # scratch lives on from one grid step to the next
      b[2] = "  if (pid == 0) store(s0, x_);"
    v3 = []
    if self.views:
      b.append(f"  auto flat3 = ref_reshape<{rows}, N>(v3); store(flat3, {start('y_')});")
      v3 = ["v3"]
    fixed = ["x_", "y_"]
    mm = self.n == rows and self.dt not in INTS and not crowd
    if mm:
      b.append(f"  auto m_ = full<float, {rows}, N>(0.0f);")
      fixed.append("m_") if self.dt == "f32" else None
    if crowd:
      b += self.crowd(rows, 1)
    for _ in range(r.randint(1, 3)):
      k = r.random()
      if k < 0.5:
        b += self.row_loop(["x", "y", "s0", "s1"] + v3, ["s0", "s1", "s1", "o"] + v3, rows, 1)
      elif k < 0.85:
        b += self.count_loop(["v0", "v1"], ["s0", "s1"], rows, 1, 0, fixed)
      elif k < 0.9 and rows >= 24 and self.dt in ("f32", "s32"):
        b += self.unaligned(rows, 1)
      else:
        b.append(f"  store(s0, {self.expr(['v0', 'v1', 'load(s0)', 'load(s1)'], rows)});")
    if self.p(0.4):   # leave o as the row loops wrote it, results in s0
      b += self.row_loop(["s0", "s1"] + v3, ["o"], rows, 1)
    elif self.p(0.3):   # no arithmetic that would hide a lost denormal
      b.append(f"  store(o, {r.choice(['v0', 'v1', 'load(s0)', 'load(s1)'] + (['load(flat3)'] if v3 else []))});")
    elif self.wide:
      b.append("  store(o, astype<E>((WIDE(v0) ^ WIDE(v1)) + WIDE(load(s0)) - WIDE(load(s1))));")
    else:
      e = "v0 + v1 + load(s0) - load(s1)" + (" + load(flat3)" if v3 else "")
      b.append(f"  store(o, {e});" if self.dt != "s32" else "  store(o, (v0 ^ v1) + load(s0) - load(s1));")
    if mm:
      b.append(f"  store(om, m_);")
    src = PRELUDE % dict(cpp=self.cpp, n=self.n)
    src += (f"using B = VmemRef<E, {rows}, N>;\nusing W = Window<B, i, 0>;\n"
            f"using T = Tile<E, {rows}, N>;\n")
    omp = f", Window<VmemRef<float, {rows}, N>, i, 0> om" if mm else ""
    v3p = f", VmemRef<E, {rows // self.sub}, {self.sub}, N> v3" if v3 else ""
    src += (f'TUDA_KERNEL("grid={grid}", "semantics=arbitrary", "scratch={3 if v3 else 2}")\n'
            f"void fuzz(W x, W y, W o{omp}, B s0, B s1{v3p}) {{\n" + "\n".join(b) + "\n}\n")
    ty = (self.dt, (grid * rows, self.n))
    return src, [ty, ty], [ty] + ([("f32", ty[1])] if mm else [])

  def kernel(self, kind=None):
    if kind == "grid":
      return GridGen(self.seed).kernel()
    if kind == "large":
      return LargeGen(self.seed).kernel()
    if self.p(0.35) and kind != "window" or kind == "dma":
      return DmaGen(self.seed).kernel()
    src, ins, outs = self.windowed()
    return dict(src=src, ins=ins, outs=outs, alias=False, same=False, kind="window")


class GridGen(Gen):
  """Kernels with a grid of one to three dimensions and index maps of every
  kind, compiled with --merge-steps: maps that allow it and that do not, sums
  over an inner dimension, scratch that lives on from step to step."""

  def index_map(self, g, dims, free):
    """Coefficients of the grid indices for each index of a block of rank 2 or 3,
    using all of 'dims'; 'free': any function that is not negative."""
    r, rank = self.r, self.r.choice([2, 2, 3])
    at = [[[0] * len(g), 0] for _ in range(rank)]
    size = [1] * rank
    for d in reversed(dims) if self.p(0.75) else r.sample(dims, len(dims)):
      k = r.choice([rank - 2, rank - 2, rank - 2, 0, rank - 1])
      at[k][0][d] = size[k]
      size[k] *= g[d]
    if free:
      k = r.randrange(rank)
      if self.p(0.15):
        at[k][0] = [2 * c for c in at[k][0]]
      if self.p(0.3):
        at[k][1] = r.choice([1, 2, 4])
      if self.p(0.1):
        at[k][0][r.randrange(len(g))] += 1
    return at

  def window(self, name, at, g, rows):
    """(parameter, its index map function, array shape)."""
    atoms, code = [], []
    for c, k in at:
      code.append(" + ".join([f"{'ijk'[d]} * {v}" if v > 1 else "ijk"[d] for d, v in enumerate(c) if v] +
                             ([str(k)] if k or not any(c) else [])))
      atoms.append(sum(map(bool, c)) + bool(k) <= 1 and max(c) <= 1)
    fn = ""
    if not all(atoms) or self.p(0.3):
      args = ", ".join(f"int {'ijk'[d]}" for d in range(len(g)))
      fn = f"TUDA_INDEX_MAP BlockIndex<{len(at)}> {name}_at({args}) {{ return BlockIndex<{len(at)}>{{{', '.join(code)}}}; }}\n"
      code = [f"&{name}_at"]
    lead = "1, " if len(at) == 3 else ""
    size = [sum(v * (e - 1) for v, e in zip(c, g)) + k + 1 for c, k in at]
    shape = tuple(s * b for s, b in zip(size, ([1] if lead else []) + [rows, self.n]))
    return f"Window<VmemRef<E, {lead}{rows}, N>, {', '.join(code)}> {name}", fn, shape

  def kernel(self):
    r = self.r
    while True:
      g = [r.choice([1, 2, 3, 4, 4, 6, 8]) for _ in range(r.choice([1, 2, 2, 3]))]
      if 2 <= np.prod(g) <= 32:
        break
    par = [self.p(0.5) for _ in g]
    rows = self.sub * r.choice([1, 1, 2, 4])
    # Results are sums over the trailing dimensions that their map leaves out.
    inner = len(g)
    while inner > 0 and not par[inner - 1] and self.p(0.5):
      inner -= 1
    outs = ["o"] + ["o2"] * self.p(0.3)
    ins = ["x", "y"]
    win = {}
    for o in outs:
      win[o] = self.window(o, self.index_map(g, list(range(inner)), False), g, rows)
    for x in ins:
      dims = [d for d in range(len(g)) if self.p(0.7)]
      win[x] = self.window(x, self.index_map(g, dims, True), g, rows)
    if self.p(0.4):   # read what is written, block by block
      win["x"] = (win["o"][0][:-1] + "x", win["o"][1], win["o"][2])
    hbm = self.p(0.3)
    steps = int(np.prod(g))
    pid = "0"
    for d, e in enumerate(g):
      pid = f"({pid} * {e} + program_id<{d}>())"
    keep = not any(par) and self.p(0.4)   # s0 lives on
    first = " && ".join(f"program_id<{d}>() == 0" for d in range(inner, len(g))) or "true"
    b = [f"  int pid = {pid};", "  T x_ = load(x), y_ = load(y);",
         f"  T v0 = x_, v1 = {'K(%d, pid)' % rows if self.p(0.5) else 'y_'};",
         f"  {'if (pid == 0) ' if keep else ''}store(s0, y_);", "  store(s1, x_);"]
    if hbm:
      b.append(f"  sync_copy(slice<{rows}, N>(z, pid * {rows}{r.choice(['', '', f' + {self.sub}'])}, 0), s1);")
    for _ in range(r.randint(0, 2)):
      if self.p(0.5):
        b += self.count_loop(["v0", "v1"], ["s0", "s1"], rows, 1, 1, ["x_", "y_"])
      else:
        b.append(f"  store(s{r.randint(0, 1)}, {self.expr(['v0', 'v1', 'load(s0)', 'load(s1)', 'x_'], rows)});")
    for o in outs:
      e = self.expr(["v0", "v1", "x_", "y_", "load(s0)", "load(s1)"], rows, 3)
      if inner < len(g):
        b.append(f"  if ({first}) store({o}, K({rows}, {self.start()}));")
        e = f"load({o}) + {e}" if not self.wide else f"astype<E>(WIDE(load({o})) + WIDE({e}))"
      b.append(f"  store({o}, {e});")
    order = ins + ["z"] * hbm + outs
    decl = [f"AnyRef<E, {(steps + 1) * rows}, N> z" if w == "z" else win[w][0] for w in order]
    src = PRELUDE % dict(cpp=self.cpp, n=self.n) + f"using B = VmemRef<E, {rows}, N>;\nusing T = Tile<E, {rows}, N>;\n"
    src += "".join(dict.fromkeys(win[w][1] for w in ins + outs))
    src += (f'TUDA_KERNEL("grid={"x".join(map(str, g))}", '
            f'"semantics={",".join("parallel" if p else "arbitrary" for p in par)}", "scratch=2")\n'
            f"void fuzz({', '.join(decl + ['B s0', 'B s1'])}) {{\n" + "\n".join(b) + "\n}\n")
    shapes = [((steps + 1) * rows, self.n) if w == "z" else win[w][2] for w in order]
    k = len(ins) + hbm
    return dict(src=src, ins=[(self.dt, s) for s in shapes[:k]], outs=[(self.dt, s) for s in shapes[k:]],
                alias=False, same=False, kind="grid",
                args=["--merge-steps", str(r.choice([2, 2, 3, 4, 6, 8, 16, 64]))])


class LargeGen(Gen):
  """Kernels with the blocks, grids and operand counts of real ones: the
  optimizer chooses how many steps to merge, close to what fits in VMEM. They
  are full of tiles that libtpu keeps whole (rotations, unaligned pieces)."""

  def kernel(self):
    r = self.r
    if self.wide:
      self.dt, self.wide = "f32", False
      self.cpp, self.sub = ELEM[self.dt]
    self.n = n = r.choice([256, 512, 512, 1024, 1024, 2048, 4096])
    rows = r.choice([k for k in (16, 32, 64, 128, 256) if k * n <= 1 << 18])
    grid = (1 << r.choice([22, 23, 24])) // (rows * n)
    ins = [f"x{k}" for k in range(r.choice([1, 1, 2, 2, 3, 5]))]
    x = lambda: r.choice(ins) + "_"
    b = [f"  T {v}_ = load({v});" for v in ins] + ["  T v = x0_;"]
    c = lambda: f"K({rows}, {r.choice(CONSTS[self.dt])})"
    scratch = self.p(0.3)
    for _ in range(r.randint(1, 3)):
      k, t, y = r.random(), r.choice([4, 7, 8, 12, 16, 24]), x()
      if k < 0.3:     # a filter
        zero = self.p(0.5) and self.dt != "bf16"
        tap = f"(iota<{rows}, N, 1>() >= t ? roll<1>({y}, t) : K({rows}, 0))" if zero else f"roll<1>({y}, t)"
        b.append(f"  for (int t = 1; t < {t}; ++t) v = v + {tap} * {c()};")
      elif k < 0.4:   # products with later elements
        b.append(f"  for (int t = 1; t < {t}; ++t) v = v + {y} * roll<{r.randint(0, 1)}>({y}, t);")
      elif k < 0.55:  # neighbours, once or in sweeps that carry the tile
        s = f"(roll<0>(v, 1) + roll<0>(v, {rows - 1}) + roll<1>(v, 1) + roll<1>(v, N - 1)) * {c()}"
        b.append(f"  v = {s};" if self.p(0.5) else f"  for (int t = 0; t < {r.choice([2, 4, 8])}; ++t) v = {s} + {y};")
      elif k < 0.65:  # a shift by one lane, made of two pieces
        b.append(f"  v = v + concatenate<1, {rows}, N>(extract<0, 1, {rows}, N - 1>({y}), extract<0, 0, {rows}, 1>({y}));")
      elif k < 0.75:  # rows one register at a time
        b.append(f"  store(s0, v);\n  for (int q = 0; q < {rows}; q += {self.sub}) store<{self.sub}, N>(s0, "
                 f"load<{self.sub}, N>(s0, q, 0) + roll<1>(load<{self.sub}, N>({y[:-1]}, q, 0), {r.randint(1, 9)}), q, 0);\n  v = load(s0);")
        scratch = True
      elif k < 0.85:
        b.append(f"  v = v * broadcast<{rows}, N, {rows}, 1>(reduce_max<1, {rows}, N>({y}));")
      else:
        b.append(f"  v = {self.expr(['v', x(), x()], rows, 3)};")
    outs = ["o"] + ["o2"] * self.p(0.25)
    b += ["  store(o, v);"] + [f"  store(o2, v - {x()});"] * (len(outs) - 1)
    src = PRELUDE % dict(cpp=self.cpp, n=n) + f"using B = VmemRef<E, {rows}, N>;\nusing W = Window<B, i, 0>;\nusing T = Tile<E, {rows}, N>;\n"
    src += (f'TUDA_KERNEL("grid={grid}", "semantics=parallel"{", " + chr(34) + "scratch=1" + chr(34) if scratch else ""})\n'
            f"void fuzz({', '.join(['W ' + v for v in ins + outs] + ['B s0'] * scratch)}) {{\n" + "\n".join(b) + "\n}\n")
    ty = (self.dt, (grid * rows, n))
    return dict(src=src, ins=[ty] * len(ins), outs=[ty] * len(outs), alias=False, same=False, kind="large")


class DmaGen(Gen):
  """Kernels that copy for themselves (AnyRef operands, tuda::sync_copy).

  Offsets stay inside the arrays, only rows that were written are read, and no
  hand-written DMA races with a copy, so the two levels must agree on every
  byte.
  """

  def __init__(self, seed):
    super().__init__(seed)
    r = self.r
    self.big = self.p(0.02)          # blocks of 1 to 5 MB: VMEM runs short
    if self.big:
      self.dt, self.n = "f32", 1024
    elif self.wide:
      self.dt = "s32"
    self.wide = False
    self.cpp, self.sub = ELEM[self.dt]
    self.bm = 256 * r.randint(1, 5) if self.big else self.sub * r.choice([1, 2, 2, 4, 4, 8, 16])
    self.g = r.choice([2, 3]) if self.big else r.choice([2, 3, 4, 5, 8, 8, 16])
    self.grid = 0 if self.p(0.45) else r.choice([1, 2, 3])
    self.prefetch = bool(self.grid) and self.p(0.5)
    self.alias = self.p(0.3)
    self.same = self.p(0.15)         # one array for x and y
    self.d3 = not self.big and self.p(0.15)
    self.cols = 2 if not self.big and self.p(0.15) else 1
    # libtpu wants proof that a row offset is a multiple of 8 in such arrays.
    self.tiled = self.cols * self.n > 128
    self.scratch = bool(self.grid) and self.p(0.4)
    self.windows = bool(self.grid) and not self.d3 and self.p(0.25)
    self.two = self.p(0.4)           # a second result
    self.bufs = [f"b{k}" for k in range(3 if self.big else r.randint(2, 5))]
    self.own = list(self.bufs)
    self.full = {b: set() for b in self.bufs}   # halves that hold data
    self.locals = []                 # tiles
    self.loops = []                  # (variable, least, largest)
    self.counters = []               # (variable, holds rows)
    self.runs = 1                    # iterations around this point
    self.lines, self.depth = [], 1

  def emit(self, *lines):
    self.lines += ["  " * self.depth + x for x in lines]

  # ---- offsets

  def number(self):
    """Any int that is known in this iteration."""
    r = self.r
    vs = [v for v, _, _ in self.loops] + ["pid"]
    a, b = r.choice(vs[-2:]), r.choice(vs)
    if self.p(0.06):   # every value used twice
      h = self.name("h")
      self.emit(f"int {h} = {a};", " ".join(
          [f"{h} = {h} {r.choice(['+ (' + h + ' << 1)', '* (' + h + ' ^ 5)'])} + {r.randint(1, 9)};"] *
          r.choice([3, 30, 40])))
      return h
    if self.prefetch and self.p(0.3):
      return f"sload(p, ({a} + {r.randint(0, 7)}) & 7)"
    return r.choice([f"{a} * {r.choice([3, 5, 7])} + {b}", f"({a} ^ {r.randint(1, 3)})",
                     f"tuda::max({a}, {b}) + {r.randint(0, 3)}", f"{a} / 2", f"{a} * {b}", a])

  def block(self, span=1):
    """A block index that leaves room for 'span' blocks."""
    r, top = self.r, self.g - span
    if top <= 0:
      return "0"
    if self.loops and self.p(0.65):
      v, lo, hi = self.loops[-1] if self.p(0.8) else r.choice(self.loops)
      c = r.choice([1, 1, 1, 1, 1, -1, 2, 0])
      a, b = min(c * lo, c * hi), max(c * lo, c * hi)
      if b - a <= top:
        at = r.randint(-a, top - b) if self.p(0.5) else min(max(-a, 0), top - b)
        return f"({v} + {at})" if c == 1 else f"({at} + {c} * {v})"
    if self.p(0.7):
      if self.p(0.5):
        return f"(({self.number()}) & {2 ** ((top + 1).bit_length() - 1) - 1})"
      if self.p(0.5):
        return f"((({self.number()}) & 1023) % {top + 1})"
      return f"tuda::min(({self.number()}) & 63, {top})"
    return str(r.randint(0, top))

  def hbm(self, ref, rows):
    """A view of 'rows' rows of an operand."""
    r = self.r
    col = r.choice(["0", "N"] + ([f"({self.loops[-1][0]} & 1) * N"] if self.loops else [])) if self.cols == 2 else "0"
    if self.d3:
      return f"slice<1, {rows}, N>({ref}, {self.block()}, {r.choice([0, self.bm - rows])}, {col})"
    counters = [v for v, is_rows in self.counters if is_rows]
    if counters and self.p(0.5):
      return f"slice<{rows}, N>({ref}, {r.choice(counters)}, {col})"
    at = [v for v, is_rows in self.counters if not is_rows]
    if self.p(0.12):   # overlaps its neighbours
      by = r.randrange(0, self.bm, 4 if self.dt != "bf16" and not self.tiled else self.sub)
      return f"slice<{rows}, N>({ref}, {self.block(2)} * {self.bm} + {by if self.g > 1 else 0}, {col})"
    b = r.choice(at) if at and self.p(0.5) else self.block()
    shift = f" + {self.bm - rows}" if rows < self.bm and self.p(0.5) else ""
    return f"slice<{rows}, N>({ref}, {b} * {self.bm}{shift}, {col})"

  # ---- buffers

  def part(self, b, half):
    h = self.bm // 2
    return f"slice<1, {h}, N>({b}, 0, {half * h}, 0)" if self.d3 else f"slice<{h}, N>({b}, {half * h}, 0)"

  def load(self, b, rows=None, at=0):
    if rows is None:
      return f"load({b})"
    return f"load<{rows}, N>({b}, {'0, ' if self.d3 else ''}{at}, 0)"

  def store(self, b, v, rows=None, at=0):
    if rows is None:
      return f"store({b}, {v});"
    return f"store<{rows}, N>({b}, {v}, {'0, ' if self.d3 else ''}{at}, 0);"

  def ready(self, halves=(0, 1)):
    return [b for b in self.full if set(halves) <= self.full[b]]

  def halves(self):
    return self.bm // 2 % self.sub == 0

  def copy(self, src, dst):
    """A blocking copy, in one of its spellings."""
    pair = lambda s: f"dma_start({src}, {dst}, {s}); dma_wait({src}, {dst}, {s});"
    k = self.r.random()
    if k < 0.55:
      self.emit(f"sync_copy({src}, {dst});")
    elif k < 0.72:
      self.emit(pair("sem"))
    elif k < 0.8:
      self.emit(pair(f"at(sems, {self.r.randint(0, 1)})"))
    elif k < 0.9:
      self.emit(f"run_scoped<DmaSem>([&](DmaSem s) {{ {pair('s')} }});")
    else:
      self.emit(f"run_scoped<DmaSemArray<2>>([&](DmaSemArray<2> s) {{ {pair('at(s, 1)')} }});")

  def fetch(self, b=None):
    r = self.r
    b = b or r.choice(self.bufs)
    src = lambda: r.choice(["x"] * 4 + ["y"] * 4 + ["o"] + ["o2"] * self.two)
    if self.halves() and self.p(0.2):
      for h in r.sample([0, 1], r.choice([1, 2, 2])):
        self.copy(self.hbm(src(), self.bm // 2), self.part(b, h))
        self.full[b].add(h)
      return b
    self.copy(self.hbm(src(), self.bm), b)
    self.full[b] = {0, 1}
    return b

  def flush(self, b=None):
    r, dst = self.r, self.r.choice(["o", "o"] + ["o2"] * self.two)
    if self.halves() and self.p(0.15):
      h = r.randint(0, 1)
      if self.ready([h]):
        self.copy(self.part(r.choice(self.ready([h])), h), self.hbm(dst, self.bm // 2))
      return
    if b or self.ready():
      self.copy(b or r.choice(self.ready()), self.hbm(dst, self.bm))

  def compute(self, inputs=(), b=None):
    r = self.r
    b = b or r.choice(self.bufs)
    k = r.random()
    if k < 0.7 or not self.ready():
      vs = [self.load(v) for v in inputs or r.sample(self.ready(), min(len(self.ready()), 3))] + self.locals
      if self.p(0.2):
        t = self.name()
        self.emit(f"T {t} = {self.expr(vs or [f'K({self.bm}, 3)'], self.bm)};")
        self.emit(f"for (int q = 0; q < {r.choice([2, 5, 40])}; ++q) {t} = {self.expr(vs + [t], self.bm, 1)};")
        vs.append(t)
      self.emit(self.store(b, self.expr(vs or [f"K({self.bm}, 2)"], self.bm, 3)))
      self.full[b] = {0, 1}
    elif k < 0.9 or not self.halves():
      c = r.choice([self.sub, self.bm])
      vs = [self.load(v, c, "q") for v in r.sample(self.ready(), min(len(self.ready()), 2))]
      self.emit(f"for (int q = 0; q < {self.bm}; q += {c}) {self.store(b, self.expr(vs, c), c, 'q')}")
      self.full[b] = {0, 1}
    else:
      h, c = r.randint(0, 1), self.bm // 2
      vs = [self.load(v, c, h * c) for v in r.sample(self.ready([h]), 1)]
      self.emit(self.store(b, self.expr(vs, c), c, h * c))
      self.full[b].add(h)

  # ---- control flow

  def branch(self):
    before = {b: set(s) for b, s in self.full.items()}
    v, lo, hi = self.loops[-1] if self.loops else ("pid", 0, max(self.grid, 1) - 1)
    after = []
    self.emit(f"if ({self.cond(v, lo, hi + 1)}) {{")
    for k in range(2):
      self.depth += 1
      self.statement(simple=True)
      if self.p(0.4):
        self.statement(simple=True)
      self.depth -= 1
      after.append(self.full)
      self.full = {b: set(s) for b, s in before.items()}
      if k or self.p(0.6):
        after.append(self.full)
        break
      self.emit("} else {")
    self.emit("}")
    self.full = {b: after[0][b] & after[1][b] for b in before}

  def loop(self):
    r, iv = self.r, self.name("i")
    room = max(1, 200 // self.runs)
    trips = min(r.choice([0, 1, 2, 3, 3, 4, 5, 8, 8, self.g, self.g]), room)
    lo, step = r.choice([0, 0, 0, 0, 1, 5]), r.choice([1, 1, 1, 1, 2, 3])
    end, known, most = str(lo + trips * step), trips > 0, trips
    if self.grid and self.p(0.3):   # known only at run time
      extra, top = ("pid", self.grid - 1) if not self.prefetch or self.p(0.3) else \
          (f"sload(p, {r.randint(0, 7)})", 3)
      end, most = f"{lo + trips * step} + {extra} * {step}", trips + top
    head = f"for (int {iv} = {lo}; {iv} < {end}; {iv} += {step}) {{"
    if known and self.p(0.06):
      head = f"for (int {iv} = {lo + (trips - 1) * step}; {iv} >= {lo}; {iv} -= {step}) {{"
    saved = []
    if most and self.p(0.25) and not self.d3 and not self.tiled:   # an offset that is carried
      d = r.choice([1, 1, -1, 2])
      if (most - 1) * abs(d) < self.g:
        v = self.name("r")
        self.emit(f"int {v} = {0 if d > 0 else (most - 1) * -d * self.bm};")
        saved.append(((v, True), f"{v} += {d * self.bm};"))
    if self.p(0.1):
      v = self.name("z")
      self.emit(f"int {v} = {r.randint(0, 1)};")
      saved.append(((v, False), f"{v} = ({v} * 3 + {r.randint(1, 4)}) & {2 ** (self.g.bit_length() - 1) - 1};"))
    rows = None
    if most and lo + (most - 1) * step < self.g and self.p(0.2) and not self.d3:   # counts rows
      rows, by = self.name("r"), self.bm
      head = f"for (int {rows} = {lo * by}; {rows} < ({end}) * {by}; {rows} += {step * by}) {{ int {iv} = {rows} / {by};"
    acc = self.name("acc") if self.p(0.15) else None
    if acc:
      self.emit(f"T {acc} = K({self.bm}, {r.choice(CONSTS[self.dt])});")
      self.locals.append(acc)
    before = {b: set(s) for b, s in self.full.items()}
    self.emit(head)
    self.depth += 1
    self.loops.append((iv, lo, lo + max(0, most - 1) * step))
    outer = list(self.counters)
    self.counters += [c for c, _ in saved] + [(rows, True)] * bool(rows)
    self.runs *= max(1, most)
    n = len(self.locals)
    leaves = self.body()
    self.emit(*[u for _, u in saved])
    if acc:
      self.emit(f"{acc} = {self.expr(self.locals + [self.load(b) for b in self.ready()[:1]], self.bm)};")
    del self.locals[n:]
    self.loops.pop()
    self.counters = outer
    self.runs //= max(1, most)
    self.depth -= 1
    self.emit("}")
    if not known or leaves:
      self.full = {b: s & before[b] for b, s in self.full.items()}
    if acc and self.p(0.5):
      self.locals.remove(acc)

  def body(self):
    """The statements of a loop. True if it may skip some of them."""
    r = self.r
    if self.p(0.45):   # read, compute, write
      ins = [self.fetch(b) for b in r.sample(self.bufs, r.choice([1, 1, 2]))]
      ins = [b for b in ins if b in self.ready()]
      if self.p(0.15) and self.runs <= 40 and len(self.loops) < 3:
        self.loop()
      b = r.choice(self.bufs)
      self.compute(ins, b)
      self.flush(b if b in self.ready() else None)
      if self.p(0.15):
        self.statement()
      return False
    if self.p(0.04):   # many copies
      for _ in range(r.randint(8, 20)):
        r.choice([self.fetch, self.flush])()
      return False
    leaves = False
    for _ in range(r.randint(2, 6)):
      self.statement()
      if self.p(0.03):
        self.emit(f"if ({self.cond(*self.loops[-1])}) {r.choice(['break', 'continue'])};")
        leaves = True
    return leaves

  def statement(self, simple=False):
    r, k = self.r, self.r.random()
    if k < 0.33:
      self.fetch()
    elif k < 0.58:
      self.compute()
    elif k < 0.8:
      self.flush()
    elif k < 0.85 and self.ready():   # inside VMEM
      a, b = r.choice(self.ready()), r.choice(self.bufs)
      if a != b:
        self.copy(a, b)
        self.full[b] = {0, 1}
    elif k < 0.92 and not simple:
      self.branch()
    elif not simple and len(self.loops) < 3 and self.runs <= 40:
      self.loop()

  def by_hand(self):
    """Double buffering that somebody already wrote: not ours to touch."""
    r, g, bm = self.r, self.g, self.bm
    if self.cols == 1 and not self.d3 and self.p(0.4):
      self.emit(f"emit_pipeline<{g}, {bm}, {r.randint(2, min(g + 1, 4))}>(y, o, "
                f"[&](auto v) {{ return {self.expr(['v'], bm)}; }});")
      return
    at = lambda k: f"slice<1, {bm}, N>(y, {k}, 0, 0)" if self.d3 else f"slice<{bm}, N>(y, ({k}) * {bm}, 0)"
    b, c = r.sample(self.bufs, 2)
    self.emit(f"run_scoped<VmemRef<E, 2, {bm}, N>, DmaSemArray<2>>([&](VmemRef<E, 2, {bm}, N> d, DmaSemArray<2> s) {{")
    to = (lambda k: f"slice<1, {bm}, N>(d, ({k}) & 1, 0, 0)") if self.d3 else (lambda k: f"at(d, ({k}) & 1)")
    self.emit(f"  dma_start({at('0')}, {to('0')}, at(s, 0));", f"  for (int i = 0; i < {g}; ++i) {{",
              f"    if (i < {g - 1}) dma_start({at('i + 1')}, {to('i + 1')}, at(s, (i + 1) & 1));")
    self.depth += 2
    self.loops.append(("i", 0, g - 1))
    if self.p(0.7):
      self.copy(self.hbm("x", bm), b)
      self.full[b] = {0, 1}
    self.emit(f"dma_wait({at('i')}, {to('i')}, at(s, i & 1));",
              f"store({c}, {self.expr([f'load<{bm}, N>(d, i & 1, 0, 0)'] + [self.load(v) for v in self.ready()[:2]], bm)});")
    self.full[c] = {0, 1}
    self.flush(c)
    self.loops.pop()
    self.depth -= 2
    self.emit("  }", "});")

  def kernel(self):
    r, g, bm = self.r, self.g, self.bm
    if self.windows:
      self.full.update(w={0, 1}, ow={0, 1})
      if self.p(0.4):
        self.bufs.append("ow")
    lead = "1, " if self.d3 else ""
    at = lambda ref, c: (f"slice<1, {bm}, N>({ref}, a, 0, {c})" if self.d3 else f"slice<{bm}, N>({ref}, a * {bm}, {c})")
    for _ in range(r.randint(1, 3)):
      k = r.random()
      if k < 0.75:
        self.loop()
      elif k < 0.8 and not self.big:
        self.by_hand()
      else:
        self.statement()
    if self.p(0.4):
      self.flush()
    body, self.lines = self.lines, []
    # A scratch buffer still holds what the grid step before left in it.
    kept = [b for b in self.own if self.full[b] == {0, 1}]
    if self.scratch and kept and self.p(0.3):
      b, c = r.choice(kept), r.choice(self.bufs)
      self.emit(f"if (pid != 0) {{ store({c}, load({b}) + load({b})); sync_copy({c}, {self.hbm('o', bm)}); }}")
    # Every row of the results gets a value.
    init = ["  if (pid == 0) {"] if self.grid else ["  {"]
    for ref, src in [("o", "x")][self.alias:] + [("o2", "y")] * self.two:
      for c in ["0", "N"][:self.cols]:
        init.append(f"    for (int a = 0; a < {g}; ++a) {{ sync_copy({at(src, c)}, b0); sync_copy(b0, {at(ref, c)}); }}")
    init.append("  }")
    if self.windows:
      init += ["  store(ow, load(w));"]
    kinds = ["B"] * len(self.own) + ["DmaSem", "DmaSemArray<2>"]
    params = list(zip(kinds, self.own + ["sem", "sems"]))
    r.shuffle(params)
    decl = ", ".join(f"{t} {v}" for t, v in params)
    code = init + self.lines + body
    if not self.scratch:
      code = ([f"  run_scoped<{', '.join(t for t, _ in params)}>([&]({decl}) {{"] +
              ["  " + x for x in code] + ["  });"])
    dims = f"{g}, {bm}, {self.cols} * N" if self.d3 else f"{g * bm}, {self.cols} * N"
    src = ("// large\n#define TUDA_MAX_BLOCK_BYTES 16777216\n" if self.big else "") + PRELUDE % dict(cpp=self.cpp, n=self.n)
    src += ("#include <tuda/pipeline.h>\n"
            f"using A = AnyRef<E, {dims}>;\nusing B = VmemRef<E, {lead}{bm}, N>;\nusing T = Tile<E, {bm}, N>;\n")
    attrs = [f'"grid={self.grid or "none"}"'] + ['"semantics=arbitrary"'] * bool(self.grid)
    ops = ["SmemRef<int32_t, 8> p"] * self.prefetch + ["A x", "A y"] + ["Window<B, i, 0> w"] * self.windows
    ops += ["A o"] + ["A o2"] * self.two + ["Window<B, i, 0> ow"] * self.windows
    if self.prefetch:
      attrs.append('"prefetch=1"')
    if self.scratch:
      attrs.append(f'"scratch={len(params)}"')
      ops += decl.split(", ")
    if self.alias:
      attrs.append(f'"alias={int(self.prefetch)}:0"')
    src += (f"TUDA_KERNEL({', '.join(attrs)})\nvoid fuzz({', '.join(ops)}) {{\n"
            f"  int pid = {'program_id<0>()' if self.grid else '0'};\n" + "\n".join(code) + "\n}\n")
    ty = (self.dt, (g, bm, self.cols * self.n) if self.d3 else (g * bm, self.cols * self.n))
    win = [(self.dt, (max(self.grid, 1) * bm, self.n))] * self.windows
    ins = [("s32", (8,))] * self.prefetch + [ty, ty] + win
    return dict(src=src, ins=ins, outs=[ty] * (1 + self.two) + win, alias=self.alias, same=self.same,
                kind="dma")


def make_inputs(seed, specs):
  """Ordinary values, with none, some or many special ones, or random bits
  (every exponent, NaN payloads). bf16 comes as f32."""
  nr = np.random.default_rng(seed)
  out = []
  special_share = [0, 0.04, 0.04, 0.3, None][seed % 5]
  for dt, shape in specs:
    if len(shape) == 1:   # the prefetched operand
      x = nr.integers(0, 4, shape).astype(np.int32)
    elif dt in INTS:
      ty = {"s32": np.int32, "s16": np.int16, "s8": np.int8}[dt]
      top = np.iinfo(ty).max
      x = nr.integers(-min(1000, top), min(1000, top), shape).astype(ty)
      x[nr.random(shape) < 0.02] = top
    elif special_share is None:
      x = nr.integers(0, 2**32, shape, dtype=np.uint32).view(np.float32)
      if dt == "bf16":
        x = (x.view(np.uint32) & 0xffff0000).view(np.float32)
    else:
      x = nr.uniform(-2, 2, shape).astype(np.float32)
      special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-39, -1e-40, 3e38, 1e-30, -1e30],
                         np.float32)
      m = nr.random(shape) < special_share
      x[m] = special[nr.integers(0, len(special), int(m.sum()))]
      if dt == "bf16":
        x = (x.view(np.uint32) & 0xffff0000).view(np.float32)
    out.append(x)
  return out


def first_array(rec):
  return int(len(rec["ins"][0][1]) == 1)   # after the prefetched operand


def operands(rec):
  xs = make_inputs(rec["seed"], rec["ins"])
  if rec["same"]:   # x and y are one array
    xs[first_array(rec) + 1] = xs[first_array(rec)]
  return xs


def sim_specs(specs):
  return [(dt.replace("s", "i"), shape) for dt, shape in specs]


def spec(t):
  return f"{t[0]}[{','.join(map(str, t[1]))}]"


COMPILE_SECONDS = 60


def limit_memory():
  resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))


def compile_level(cc, d, level, ins, outs, extra):
  tmp = os.path.join(d, f"l{level}")
  os.makedirs(tmp, exist_ok=True)
  cmd = [cc, os.path.join(d, "kernel.cpp"), "-k", "fuzz", "-o", os.path.join(d, f"l{level}.stablehlo.mlir"),
         "--keep-temps", tmp, "--kernel-opt", str(level)] + extra
  for t in ins:
    cmd += ["--operand", spec(t)]
  for t in outs:
    cmd += ["--result", spec(t)]
  try:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=COMPILE_SECONDS, preexec_fn=limit_memory)
  except subprocess.TimeoutExpired:
    return None, f"no result in {COMPILE_SECONDS} s"
  if r.returncode:
    msg = r.stderr or r.stdout
    return None, msg[max(msg.find("error:"), 0):][:1500] or f"exit code {r.returncode}"
  return os.path.join(tmp, "kernel.mosaic.mlir"), None


def same(a, b):
  return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def fingerprints(outputs):
  return [hashlib.sha256(x.tobytes()).hexdigest() for x in outputs]


def one(seed, out, cc, level, extra, sim, run_all, kind=None, common=()):
  import mosaic_sim
  d = os.path.join(out, f"o{seed}")
  os.makedirs(d, exist_ok=True)
  rec = dict(Gen(seed).kernel(kind), seed=seed)
  open(os.path.join(d, "kernel.cpp"), "w").write(rec.pop("src"))
  ins, outs = rec["ins"], rec["outs"]
  base, err = compile_level(cc, d, 0, ins, outs, list(common))
  if err:
    return dict(rec, status="level0_error", error=err)
  opt, err = compile_level(cc, d, level, ins, outs, list(common) + rec.get("args", []) + extra)
  if err:
    return dict(rec, status="compile_error", error=err)
  if open(base).read() == open(opt).read() and not run_all:
    return dict(rec, status="unchanged")
  if not sim:
    return dict(rec, status="changed", sim="skipped")
  xs = operands(rec)
  res = []
  for m in (base, opt):
    try:
      with np.errstate(all="ignore"):
        res.append(mosaic_sim.simulate(m, xs, sim_specs(outs), seed=1, tpu=True,
                                       alias={0: 0} if rec["alias"] else None))
    except mosaic_sim.Unsupported as e:
      return dict(rec, status="changed", sim=f"unsupported: {e}"[:200])
    except mosaic_sim.SimError as e:
      if m is base:
        return dict(rec, status="changed", sim=f"level 0: {e}"[:200])
      return dict(rec, status="sim_error", error=str(e))
  bad = [i for i, (a, b) in enumerate(zip(*res)) if not same(a, b)]
  if bad:
    n = sum(int((a != b).sum()) for a, b in zip(*res))
    return dict(rec, status="sim_mismatch", error=f"results {bad}, {n} elements differ")
  # A shared miscompile can make both TPU builds agree on the wrong answer.
  # Integer-only cases have no host/device floating point rounding differences.
  if all(dt in INTS for dt, _ in ins + outs):
    rec["sim_sha256"] = fingerprints(res[0])
  return dict(rec, status="changed", sim="equal")


# Short hardware regression suite. The generator family is part of the
# reproducer: e.g. a mixed seed need not produce the same kernel as --kind dma.
REGRESSIONS = [
    (71928, None), (72141, None), (202104, None),  # loop-carried scratch stores
    (202590, None),                             # 15 MiB of VMEM buffers
    (230204, "dma"),                            # NaN payloads and subnormals
    (300485, "window"),                         # scalar select after folding
    (302309, "window"),                         # product reassociation
    (401014, None), (401095, None),             # wrapped i32 tile offsets
    (610110, "window"), (610177, "window"),     # descending while loop alignment
]


def gen(a):
  os.makedirs(a.out, exist_ok=True)
  recs = []
  cases = REGRESSIONS if a.regressions else [(s, a.kind) for s in range(a.seed, a.seed + a.count)]
  common = [] if a.vmem_limit_bytes is None else [
      "-Xpack", "--vmem-limit-bytes", "-Xpack", str(a.vmem_limit_bytes)]
  with cf.ProcessPoolExecutor(a.jobs) as ex:
    fs = [ex.submit(one, s, a.out, a.tuda_cc, a.level, a.tuda_cc_arg, not a.no_sim,
                    a.all or a.regressions, kind, common) for s, kind in cases]
    for (s, _), f in zip(cases, fs):
      try:
        recs.append(f.result())
      except Exception as e:  # noqa: BLE001
        recs.append(dict(seed=s, status="harness_error", error=repr(e)[:500]))
  json.dump(recs, open(os.path.join(a.out, "gen.json"), "w"), indent=1)
  print(json.dumps(collections.Counter(r["status"] for r in recs)))
  print(json.dumps(collections.Counter(r["sim"].split(":")[0] for r in recs if r["status"] == "changed")))
  for r in recs:
    if r["status"] not in ("changed", "unchanged"):
      print(f"o{r['seed']}: {r['status']}: {r.get('error', '').strip().splitlines()[0][:220] if r.get('error') else ''}")
  bad = ("compile_error", "sim_error", "sim_mismatch", "harness_error")
  if a.regressions:
    bad += ("level0_error",)
  sys.exit(any(r["status"] in bad for r in recs))


def slower(pairs, bufs, base, opt):
  """Median us per call of both when opt takes clearly longer, else None."""
  for calls, rounds in ((10, 3), (30, 9)):   # look twice before saying so
    ts = [[], []]
    for k in range(rounds):
      for i in (0, 1) if k % 2 else (1, 0):
        ts[i].append(pairs.timed((base, opt)[i], bufs, calls))
    b, o = (float(np.median(t)) for t in ts)
    if o < 1.08 * b or o < b + 8:
      return None
  return [round(b, 1), round(o, 1)]


def v5e_compiler():
  """libtpu offline compilation; no PJRT device allocation or execution."""
  from jax.experimental import topologies
  from jax._src import compiler
  from jax._src.interpreters import mlir
  from jax._src.lib import _jax
  from jax._src.lib.mlir import ir
  devices = topologies.get_topology_desc("v5e=1x1", platform="tpu").devices
  device_list = _jax.DeviceList(tuple(devices))

  def compile_file(path):
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    with mlir.make_ir_context(), open(path) as f:
      devices[0].client.compile(ir.Module.parse(f.read()), device_list, opts)

  return compile_file


def tpu(a):
  if a.compile_only:
    compile_file = v5e_compiler()
  else:
    sys.path.insert(0, os.path.join(ROOT, "test/tpu/optimizer"))
    import jax
    import pairs
    dev = jax.devices()[0]
    if dev.platform != "tpu":
      sys.exit("No TPU selected; use --compile-only for an offline compiler check.")
  recs = [r for r in json.load(open(os.path.join(a.dir, "gen.json")))
          if r["status"] in ("changed", "sim_mismatch", "sim_error") and (not a.seeds or r["seed"] in a.seeds)]
  shard, shards = (int(x) for x in a.shard.split("/"))
  if not 0 <= shard < shards or not recs[shard::shards]:
    sys.exit("No test pairs selected; check the shard, seeds and gen.json.")
  out = []
  for r in recs[shard::shards]:
    d = os.path.join(a.dir, f"o{r['seed']}")
    rec = dict(seed=r["seed"], kind=r["kind"])
    files = [os.path.join(d, f"l{level}.stablehlo.mlir") for level in (0, a.level)]
    if not all(os.path.isfile(p) for p in files):
      sys.exit(f"Missing level 0 or level {a.level} build in {d}")
    if not a.compile_only:
      bufs = [jax.device_put(x.astype(jax.numpy.bfloat16) if t[0] == "bf16" else x, dev)
              for x, t in zip(operands(r), r["ins"])]
      if r["same"]:
        bufs[first_array(r) + 1] = bufs[first_array(r)]
    try:
      if a.compile_only:
        compile_file(files[0])
      else:
        base_exe = pairs.load(files[0])
        base = [np.asarray(o) for o in pairs.run(base_exe, bufs)]
    except Exception as e:  # noqa: BLE001
      out.append(dict(rec, status="level0_rejected", error=str(e)[:300]))
      continue
    try:
      if a.compile_only:
        compile_file(files[1])
        rec.update(status="compiled")
      else:
        opt_exe = pairs.load(files[1])
        got = [np.asarray(o) for o in pairs.run(opt_exe, bufs)]
        if len(base) != len(got) or any(x.shape != y.shape or x.dtype != y.dtype for x, y in zip(base, got)):
          raise ValueError("different output count, shape or dtype")
        diff = [int((x.reshape(-1).view(np.uint8) != y.reshape(-1).view(np.uint8)).sum()) for x, y in zip(base, got)]
        rec.update(status="equal" if not any(diff) else "mismatch", bytes=diff)
        if "sim_sha256" in r:
          rec["matches_sim"] = [fingerprints(xs) == r["sim_sha256"] for xs in (base, got)]
          if not all(rec["matches_sim"]):
            rec["status"] = "mismatch"
        if a.time and rec["status"] == "equal":
          rec["us"] = slower(pairs, bufs, base_exe, opt_exe)
          if rec["us"]:
            rec["status"] = "slower"
    except Exception as e:  # noqa: BLE001
      rec.update(status="rejected", error=str(e)[:300])
    if rec["status"] not in ("equal", "compiled"):
      print(json.dumps(rec), flush=True)
    out.append(rec)
  prefix = "aot" if a.compile_only else "tpu"
  json.dump(out, open(os.path.join(a.dir, f"{prefix}{shard}.json"), "w"), indent=1)
  if out and all(r["status"] == "level0_rejected" for r in out):
    sys.exit(f"All level 0 cases rejected: {out[0]['error']}")
  print(json.dumps(collections.Counter(r["status"] for r in out)))
  sys.exit(any(r["status"] in ("mismatch", "rejected", "slower") or
               (a.strict and r["status"] == "level0_rejected") for r in out))


def main(argv):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  g = sub.add_parser("gen")
  g.add_argument("--out", required=True)
  g.add_argument("--count", type=int, default=100)
  g.add_argument("--seed", type=int, default=0)
  g.add_argument("--level", type=int, default=2)
  g.add_argument("--jobs", type=int, default=os.cpu_count())
  g.add_argument("--kind", choices=["window", "dma", "grid", "large"],
                 help="only such kernels; grid: merged grid steps; large: real block sizes (use --no-sim)")
  g.add_argument("--no-sim", action="store_true")
  g.add_argument("--regressions", action="store_true",
                 help="use the fixed hardware regression suite instead of seed/count/kind; implies --all")
  g.add_argument("--all", action="store_true",
                 help="also simulate and keep cases the optimizer did not change")
  g.add_argument("--tuda-cc", default=os.path.join(ROOT, "build/compiler/tuda-cc/tuda-cc"))
  g.add_argument("--tuda-cc-arg", action="append", default=[])
  g.add_argument("--vmem-limit-bytes", type=int,
                 help="apply the same custom-call VMEM limit to both builds (unlike --tuda-cc-arg)")
  t = sub.add_parser("tpu")
  t.add_argument("dir")
  t.add_argument("--level", type=int, default=2)
  t.add_argument("--strict", action="store_true", help="also fail on individual level 0 rejections")
  t.add_argument("--seeds", type=int, nargs="*")
  t.add_argument("--shard", default="0/1", help="run every N-th kernel, from the K-th: K/N")
  mode = t.add_mutually_exclusive_group()
  mode.add_argument("--compile-only", action="store_true", help="offline v5e compilation with libtpu, no execution")
  mode.add_argument("--time", action="store_true", help="also report kernels that got slower")
  a = ap.parse_args(argv)
  (gen if a.cmd == "gen" else tpu)(a)


if __name__ == "__main__":
  main(sys.argv[1:])
