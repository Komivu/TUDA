#!/usr/bin/env python3
"""Runs a fuzz kernel's Mosaic module on the CPU.

  mosaic_interp.py MODULE.mlir OUT.npy IN0.npy [IN1.npy ...]

MODULE.mlir is what `tuda-cc --emit mosaic` writes for a fuzz kernel
(fuzz_gen.py): one kernel `fuzz` over a 1-D grid, every operand a row block
(index map (i, 0)). The module is printed in generic form by tpu-opt and
interpreted op by op: scf control flow, arith, math and vector ops on numpy
float32 arrays, vector.load and tpu.vector_store on the row block. It covers
only the ops the fuzz generator produces, and says which op it does not know.

This checks TUDA's lowering (C++ -> CIR -> Mosaic) without a TPU: if the
interpreter and the host reference disagree, the bug is in TUDA, not in
Mosaic's compiler or the hardware. fuzz_gen.py --cpu uses it.
"""
import os
import re
import subprocess
import sys

import numpy as np

# The host reference calls the C library's float functions, and a fuzz kernel
# often compares two nearly equal results (tanh(x) > x), so use the same ones:
# numpy's own float32 tanh or sin can differ by an ulp and flip the compare.
def _libm():
  import ctypes, ctypes.util
  lib = ctypes.CDLL(ctypes.util.find_library("m") or "libm.so.6")
  out = {}
  for name in ("tanhf", "sinf", "cosf", "expf", "logf"):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = ctypes.c_float, [ctypes.c_float]
    out[name] = np.vectorize(lambda x, fn=fn: fn(float(x)), otypes=[np.float32])
  return out
LIBM = _libm()

HERE = os.path.dirname(os.path.abspath(__file__))
TPU_OPT = os.path.join(os.path.dirname(os.path.dirname(HERE)),
                       "build/compiler/tpu-opt/tpu-opt")


class Op:
  __slots__ = ("name", "results", "operands", "props", "regions", "line")

  def __init__(self, name, results, operands, props, line):
    self.name, self.results, self.operands = name, results, operands
    self.props, self.regions, self.line = props, [], line


class Region:
  __slots__ = ("args", "ops")

  def __init__(self):
    self.args, self.ops = [], []


OP_RE = re.compile(r'^\s*(?:(%[\w#]+)(?::(\d+))? = )?"([\w.]+)"\((.*?)\)(.*)$')


def parse(text):
  """Returns the list of top-level ops of a generic-form module."""
  top = Region()
  stack = [(None, top)]  # (op owning the region, region)
  for line in text.splitlines():
    s = line.strip()
    if not s or s.startswith("//"):
      continue
    if s.startswith("^bb"):
      args = re.findall(r"(%[\w]+):", s)
      stack[-1][1].args = args
      continue
    if s.startswith("}, {"):
      op = stack.pop()[0]
      r = Region()
      op.regions.append(r)
      stack.append((op, r))
      continue
    if s.startswith("})"):
      stack.pop()
      continue
    m = OP_RE.match(s)
    if not m:
      raise SystemExit(f"cannot parse: {s[:120]}")
    res, n, name, operands, rest = m.groups()
    if res is None:
      results = []
    elif n is None:
      results = [res]
    else:
      results = [f"{res}#{i}" for i in range(int(n))]
    props = rest.split(" : ")[0] if not rest.rstrip().endswith("({") else rest
    op = Op(name, results, re.findall(r"%[\w#]+", operands), props, s)
    stack[-1][1].ops.append(op)
    if s.endswith("({"):
      r = Region()
      op.regions.append(r)
      stack.append((op, r))
  return top.ops


def vec_shape(line):
  m = re.search(r"-> vector<([\dx]+)x(f32|i1|i32)>", line)
  if not m:
    return None
  return tuple(int(d) for d in m.group(1).split("x")), m.group(2)


class Yield(Exception):
  pass


def const(op):
  if re.search(r"value = (true|false)}>", op.line):
    return "value = true" in op.line
  m = re.search(r"value = (.*?) : ([\w<>x\d.]+)}>", op.line)
  if not m:
    raise SystemExit(f"constant: {op.line[:120]}")
  v, ty = m.groups()
  if v.startswith("dense<"):
    x = v[len("dense<"):-1]
    shape = tuple(int(d) for d in re.search(r"vector<([\dx]+)x", ty).group(1).split("x"))
    if "f32" in ty:
      return np.full(shape, np.float32(float(x)), np.float32)
    if "i1" in ty:
      return np.full(shape, x == "true")
    return np.full(shape, np.int32(int(x)))
  if v in ("true", "false"):
    return v == "true"
  if ty == "f32":
    return np.float32(float(v))
  return int(v)


CMPI = {0: lambda a, b: a == b, 1: lambda a, b: a != b, 2: lambda a, b: a < b,
        3: lambda a, b: a <= b, 4: lambda a, b: a > b, 5: lambda a, b: a >= b}
# arith.cmpf: ordered predicates 1..6 (oeq ogt oge olt ole one), 8..13
# unordered (ueq ugt uge ult ule une), 7 ord, 14 uno.
CMPF = {1: np.equal, 2: np.greater, 3: np.greater_equal, 4: np.less,
        5: np.less_equal, 6: np.not_equal}


def wrap32(x):
  return int(np.int32(np.int64(x) & 0xffffffff)) if not isinstance(x, np.ndarray) else x


class Interp:
  def __init__(self, ops, pid, mems):
    self.env = {}
    self.pid, self.mems = pid, mems
    self.ops = ops

  def get(self, n):
    return self.env[n]

  def run_region(self, region, args):
    for a, v in zip(region.args, args):
      self.env[a] = v
    for op in region.ops:
      r = self.step(op)
      if r is not None:
        return r
    return None

  def step(self, op):
    e, g, nm = self.env, self.get, op.name
    o = [g(x) for x in op.operands]
    if nm in ("scf.yield", "scf.condition", "func.return", "tpu.yield"):
      return (nm, o)
    if nm == "scf.if":
      out = self.run_region(op.regions[0] if bool(o[0]) else op.regions[1], [])
      vals = out[1] if out else []
    elif nm == "scf.while":
      args = o
      while True:
        kind, c = self.run_region(op.regions[0], args)
        if not bool(c[0]):
          vals = c[1:]
          break
        _, args = self.run_region(op.regions[1], c[1:])
    elif nm == "scf.for":
      lb, ub, st, *args = o
      i = int(lb)
      while i < int(ub):
        _, args = self.run_region(op.regions[0], [i] + list(args))
        i += int(st)
      vals = args
    elif nm == "arith.constant":
      vals = [const(op)]
    elif nm == "tpu.assume_multiple":
      multiple = int(re.search(r"multiple = (\d+)", op.line).group(1))
      if not multiple or int(o[0]) % multiple:
        raise ValueError(f"invalid alignment: {o[0]} is not a multiple of {multiple}")
      vals = o
    elif nm in ("arith.xori", "arith.andi", "arith.ori"):
      a, b = o
      if isinstance(a, (bool, np.bool_)) or isinstance(a, np.ndarray) and a.dtype == bool:
        f = {"arith.xori": np.logical_xor, "arith.andi": np.logical_and,
             "arith.ori": np.logical_or}[nm]
        r = f(a, b)
        vals = [bool(r) if np.ndim(r) == 0 else r]
      else:
        f = {"arith.xori": lambda x, y: x ^ y, "arith.andi": lambda x, y: x & y,
             "arith.ori": lambda x, y: x | y}[nm]
        vals = [f(a, b)]
    elif nm in ("arith.addi", "arith.subi", "arith.muli"):
      a, b = o
      f = {"arith.addi": lambda x, y: x + y, "arith.subi": lambda x, y: x - y,
           "arith.muli": lambda x, y: x * y}[nm]
      vals = [wrap32(f(a, b))]
    elif nm in ("arith.maxsi", "arith.minsi"):
      vals = [max(o) if nm == "arith.maxsi" else min(o)]
    elif nm in ("arith.divsi", "arith.remsi"):
      a, b = o
      q = int(a / b)  # C truncation
      vals = [q if nm == "arith.divsi" else a - q * b]
    elif nm == "arith.cmpi":
      p = int(re.search(r"predicate = (\d+)", op.line).group(1))
      r = CMPI[p](o[0], o[1])
      vals = [bool(r) if np.ndim(r) == 0 else r]
    elif nm == "arith.cmpf":
      p = int(re.search(r"predicate = (\d+)", op.line).group(1))
      a, b = o
      if p in CMPF:
        r = CMPF[p](a, b)
      elif 8 <= p <= 13:
        r = np.logical_or(CMPF[p - 7](a, b), np.isnan(a) | np.isnan(b))
      elif p == 7:
        r = ~(np.isnan(a) | np.isnan(b))
      elif p == 14:
        r = np.isnan(a) | np.isnan(b)
      else:
        r = np.full(np.shape(a), p == 15)
      vals = [r]
    elif nm == "arith.select":
      c, a, b = o
      if np.ndim(c) == 0:
        vals = [a if bool(c) else b]
      else:
        vals = [np.where(c, a, b)]
    elif nm in ("arith.addf", "arith.subf", "arith.mulf", "arith.divf",
                "arith.maximumf", "arith.minimumf"):
      a, b = o
      with np.errstate(all="ignore"):
        f = {"arith.addf": np.add, "arith.subf": np.subtract,
             "arith.mulf": np.multiply, "arith.divf": np.divide,
             "arith.maximumf": np.maximum, "arith.minimumf": np.minimum}[nm]
        vals = [f(a, b).astype(np.float32)]
    elif nm == "arith.negf":
      vals = [np.negative(o[0])]
    elif nm == "arith.sitofp":
      vals = [np.float32(o[0]) if np.ndim(o[0]) == 0 else o[0].astype(np.float32)]
    elif nm in ("arith.extui", "arith.extsi", "arith.trunci", "arith.index_cast"):
      x = o[0]
      vals = [int(x) if np.ndim(x) == 0 else x]
    elif nm.startswith("math."):
      f = {"math.tanh": LIBM["tanhf"], "math.sin": LIBM["sinf"], "math.cos": LIBM["cosf"],
           "math.absf": np.abs, "math.floor": np.floor, "math.exp": LIBM["expf"],
           "math.sqrt": np.sqrt, "math.log": LIBM["logf"], "math.ceil": np.ceil}.get(nm)
      if f is None:
        raise SystemExit(f"unknown op {nm}")
      with np.errstate(all="ignore"):
        vals = [np.asarray(f(np.asarray(o[0], np.float32)), np.float32)]
    elif nm == "vector.broadcast":
      shape, et = vec_shape(op.line)
      x = o[0]
      dt = {"f32": np.float32, "i1": bool, "i32": np.int32}[et]
      vals = [np.full(shape, x, dt) if np.ndim(x) == 0 else np.broadcast_to(x, shape).astype(dt)]
    elif nm in ("tpu.reinterpret_cast", "tpu.erase_memref_layout"):
      vals = [o[0]]  # Mosaic's own passes; same buffer, new layout
    elif nm in ("vector.load", "tpu.vector_load"):
      mem = o[0]
      i, j = (int(x) for x in o[1:3])
      shape, _ = vec_shape(op.line)
      vals = [mem[i:i + shape[0], j:j + shape[1]].copy()]
    elif nm == "tpu.vector_store":
      v, mem = o[0], o[1]
      i, j = (int(x) for x in o[2:4])
      mem[i:i + v.shape[0], j:j + v.shape[1]] = v
      vals = []
    elif nm in ("memref.alloca", "tpu.sem_alloc"):
      shape = tuple(int(d) for d in re.search(r"memref<([\dx]+)x", op.line).group(1).split("x"))
      vals = [np.zeros(shape, np.float32)]
    elif nm == "tpu.region":
      out = self.run_region(op.regions[0], [])
      vals = out[1] if out else []
    else:
      raise SystemExit(f"unknown op {nm}: {op.line[:120]}")
    for r, v in zip(op.results, vals):
      e[r] = v
    return None


def run(module_text, inputs, out_shape, scratch=()):
  ops = parse(module_text)
  funcs = [op for op in ops[0].regions[0].ops if op.name == "func.func"]
  kern = next(f for f in funcs if 'sym_name = "fuzz"' in f.line)
  body = kern.regions[0]
  m = re.search(r"memref<(\d+)x(\d+)xf32", kern.line)
  bm = int(m.group(1))
  out = np.zeros(out_shape, np.float32)
  grid = out_shape[0] // bm
  scratch = [np.zeros(s, np.float32) for s in scratch]  # kept between grid steps
  for pid in range(grid):
    blocks = [x[pid * bm:(pid + 1) * bm].copy() for x in inputs]
    oblk = out[pid * bm:(pid + 1) * bm]  # a view: stores land in out
    oblk[...] = 0
    interp = Interp(ops, pid, None)
    interp.run_region(body, [pid] + blocks + [oblk] + scratch)
  return out


def main(argv):
  mod, out_path, *ins = argv
  text = subprocess.run([TPU_OPT, mod, "--mlir-print-op-generic"],
                        capture_output=True, text=True, check=True).stdout
  inputs = [np.load(p) for p in ins]
  out = run(text, inputs, inputs[0].shape)
  np.save(out_path, out)


if __name__ == "__main__":
  main(sys.argv[1:])
