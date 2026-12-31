#!/usr/bin/env python3
"""Runs a TUDA kernel's Mosaic module on the CPU, exactly or as a cost count.

  mosaic_sim.py MODULE.mlir --in X.npy ... --out bf16:4096x3072 ... [--cost]

MODULE.mlir is what `tuda-cc --emit mosaic` writes (any form; it is printed in
generic form with tpu-opt). The grid runs in order, the way one TensorCore runs
it, with Pallas's block-spec pipeline modelled for windowed operands: a window
is fetched from HBM when its block index changes and an output window is
written back when its index changes or the grid ends.

Two modes share one interpreter:

  concrete  numpy values. f32 and i32 are exact; bf16 is f32 rounded to bf16
            (round to nearest even) whenever a bf16 value is made or stored;
            int8 x int8 and bf16 x bf16 matmuls are summed in float64, which is
            exact for int8 and at least as accurate as the MXU for bf16.
  cost      shapes only. Scalars (loop bounds, indices) are still computed, so
            control flow is the real one; every vector op adds to counters:
            MXU flops by input type, VPU elements by bit width, transcendentals,
            VMEM loads and stores, HBM bytes from windows and DMAs, grid steps.

The concrete mode is strict on purpose, so that a candidate that only works by
luck fails here before it costs TPU time:
  - scratch, output windows and output arrays start as poison (NaN for floats,
    random bits for integers), so a read of anything not yet written shows up
    in the result;
  - a DMA target is poisoned when the DMA starts and gets its data only at the
    matching wait, so reading it before the wait, or never waiting, shows up;
  - a DMA source that changes between start and wait is reported as a race;
  - a wait with no DMA in flight on its semaphore, a DMA still in flight at the
    end of the kernel, and an out-of-bounds load or store are errors.

With tpu=True, for the optimizer's fuzzer, float arithmetic has the traits of a
v5e that a rewrite can trip over (measured with libtpu 0.0.55):
  - denormals are flushed to zero, a NaN result is 0x7fc00000, and division, exp,
    ... are off by one bit for half of the operands, so not what MLIR folds;
  - an op libtpu simplifies returns its operand as it is, denormals and NaN
    payloads included: x + 0, x - 0, x * 1, x / 1, max(x, -inf), min(x, inf),
    max(x, x), min(x, x). It sees such an operand when it is a literal, also
    through a buffer, but not through a loop.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TPU_OPT = os.environ.get("TUDA_TPU_OPT",
                         os.path.join(ROOT, "build/compiler/tpu-opt/tpu-opt"))


class SimError(Exception):
  """The kernel did something a TPU would not do correctly."""


class Unsupported(Exception):
  """The simulator does not know an op or a form of it."""


# ---------------------------------------------------------------- types

class Ty:
  __slots__ = ("kind", "shape", "dtype", "space")

  def __init__(self, kind, shape=(), dtype=None, space=None):
    self.kind, self.shape, self.dtype, self.space = kind, shape, dtype, space

  def __repr__(self):
    return f"Ty({self.kind},{self.shape},{self.dtype},{self.space})"


def split_top(s, sep=","):
  out, depth, cur = [], 0, []
  for ch in s:
    if ch in "<([{":
      depth += 1
    elif ch in ">)]}":
      depth -= 1
    if ch == sep and depth == 0:
      out.append("".join(cur).strip())
      cur = []
    else:
      cur.append(ch)
  if "".join(cur).strip():
    out.append("".join(cur).strip())
  return out


def parse_type(s):
  s = s.strip()
  m = re.match(r"(vector|memref)<(.*)>$", s)
  if not m:
    return Ty("scalar", (), s)
  kind, body = m.groups()
  parts = split_top(body)
  dims = parts[0].split("x")
  shape, elem = [], None
  for i, d in enumerate(dims):
    if d.isdigit():
      shape.append(int(d))
    else:
      elem = "x".join(dims[i:])
      break
  space = None
  for p in parts[1:]:
    mm = re.search(r"memory_space<(\w+)>", p)
    if mm:
      space = mm.group(1)
  if elem.startswith("!tpu.dma_semaphore") or elem.startswith("!tpu.semaphore"):
    return Ty("memref", tuple(shape), "sem", "semaphore_mem")
  return Ty(kind, tuple(shape), elem, space or ("vmem" if kind == "memref" else None))


def sig_types(line):
  """(operand types, result types) of a one-line generic op, or None."""
  i = line.rfind(" : (")
  if i < 0:
    return None
  sig = line[i + 3:]
  j = sig.find(") -> ")
  ins = [parse_type(t) for t in split_top(sig[1:j])]
  out = sig[j + 5:].strip()
  if out.startswith("(") and out.endswith(")"):
    outs = [parse_type(t) for t in split_top(out[1:-1])]
  else:
    outs = [parse_type(out)]
  return ins, outs


# ---------------------------------------------------------------- parsing

class Op:
  __slots__ = ("name", "results", "operands", "line", "regions", "ins", "outs",
               "attrs")

  def __init__(self, name, results, operands, line):
    self.name, self.results, self.operands, self.line = name, results, operands, line
    self.regions, self.ins, self.outs, self.attrs = [], [], [], ""


class Region:
  __slots__ = ("args", "arg_types", "ops")

  def __init__(self):
    self.args, self.arg_types, self.ops = [], [], []


OP_RE = re.compile(r'^\s*(?:(%[\w#]+)(?::(\d+))? = )?"([\w.]+)"\((.*?)\)(.*)$')


def parse(text):
  top = Region()
  stack = [(None, top)]
  for line in text.splitlines():
    s = line.strip()
    if not s or s.startswith("//"):
      continue
    if s.startswith("^bb"):
      inner = s[s.index("(") + 1:s.rindex(")")]
      r = stack[-1][1]
      for a in split_top(inner):
        name, ty = a.split(":", 1)
        r.args.append(name.strip())
        r.arg_types.append(parse_type(ty))
      continue
    if s.startswith("}, {"):
      op = stack.pop()[0]
      r = Region()
      op.regions.append(r)
      stack.append((op, r))
      continue
    if s.startswith("})"):
      op = stack.pop()[0]
      op.attrs = s
      st = sig_types(s)
      if st:
        op.ins, op.outs = st
      continue
    m = OP_RE.match(s)
    if not m:
      raise Unsupported(f"cannot parse: {s[:120]}")
    res, n, name, operands, rest = m.groups()
    if res is None:
      results = []
    elif n is None:
      results = [res]
    else:
      results = [f"{res}#{i}" for i in range(int(n))]
    op = Op(name, results, re.findall(r"%[\w#]+", operands), s)
    stack[-1][1].ops.append(op)
    if s.endswith("({"):
      r = Region()
      op.regions.append(r)
      stack.append((op, r))
    else:
      st = sig_types(s)
      if st:
        op.ins, op.outs = st
  return top.ops


def to_generic(path):
  with open(path) as f:
    text = f.read()
  if text.lstrip().startswith('"builtin.module"'):
    return text
  if not os.path.exists(TPU_OPT):
    raise SystemExit(f"tpu-opt not found at {TPU_OPT} (set TUDA_TPU_OPT)")
  return subprocess.run([TPU_OPT, path, "--mlir-print-op-generic"], check=True,
                        capture_output=True, text=True).stdout


class Module:
  def __init__(self, text):
    ops = parse(text)
    if len(ops) == 1 and ops[0].name == "builtin.module":
      ops = ops[0].regions[0].ops
    self.funcs = {}
    for op in ops:
      if op.name == "func.func":
        # A module read back from bytecode has the name after the body.
        name = re.search(r'sym_name = "(\w+)"', f"{op.line} {op.attrs}").group(1)
        self.funcs[name] = op
    kernels = [f for f in self.funcs.values() if "window_params" in f.attrs or
               "iteration_bounds" in f.attrs]
    if not kernels:   # grid=none: one invocation, no windows
      kernels = [f for f in self.funcs.values() if "scratch_operands" in f.attrs]
    if len(kernels) != 1:
      raise Unsupported(f"expected one kernel, found {len(kernels)}")
    self.kernel = kernels[0]
    a = self.kernel.attrs
    m = re.search(r"iteration_bounds = array<i64(?::\s*([-\d,\s]*))?>", a)
    self.grid = tuple(int(x) for x in m.group(1).split(",")) if m and m.group(1) else ()
    m = re.search(r"scalar_prefetch = (\d+)", a)
    self.n_prefetch = int(m.group(1)) if m else 0
    m = re.search(r"scratch_operands = (\d+)", a)
    self.n_scratch = int(m.group(1)) if m else 0
    self.dim_sem = re.findall(r"dimension_semantics<(\w+)>", a)
    self.windows = []
    m = re.search(r"window_params = \[(.*)\]", a)
    if m:
      for entry in re.findall(r"\{([^{}]*)\}", m.group(1)):
        t = re.search(r"transform_indices = @(\w+)", entry)
        b = re.search(r"window_bounds = array<i64: ([\d,\s]*)>", entry)
        self.windows.append((t.group(1) if t else None,
                             tuple(int(x) for x in b.group(1).split(",")) if b else None))
    body = self.kernel.regions[0]
    self.arg_names, self.arg_types = body.args, body.arg_types
    if not self.windows and "iteration_bounds" not in a:
      self.windows = [(None, None)] * (len(body.args) - self.n_prefetch - self.n_scratch)


# ---------------------------------------------------------------- values

NP = {"f32": np.float32, "bf16": np.float32, "i32": np.int32, "i8": np.int8,
      "i1": np.bool_, "i16": np.int16, "f16": np.float32, "index": np.int64,
      "i64": np.int64, "sem": np.int64}
BITS = {"f32": 32, "bf16": 16, "i32": 32, "i8": 8, "i1": 32, "i16": 16,
        "f16": 16, "index": 32, "i64": 64, "sem": 32}


def bytes_of(dtype, shape):
  return BITS[dtype] // 8 * int(np.prod(shape)) if shape else BITS[dtype] // 8


def to_bf16(x):
  x = np.asarray(x, np.float32)
  u = x.view(np.uint32).astype(np.uint64)
  r = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype(np.uint32)
  out = r.view(np.float32)
  return np.where(np.isnan(x), np.float32(np.nan), out).astype(np.float32)


def fix(arr, dtype):
  """Makes a numpy result hold what a `dtype` value can hold."""
  if dtype == "bf16":
    return to_bf16(arr)
  if dtype in ("i8", "i16", "i32"):
    a = np.asarray(arr)
    if a.dtype.kind == "f":
      raise Unsupported("float array where an integer was expected")
    bits = BITS[dtype]
    v = a.astype(np.int64) & ((1 << bits) - 1)
    v = np.where(v >= (1 << (bits - 1)), v - (1 << bits), v)
    return v.astype(NP[dtype])
  return np.asarray(arr, NP[dtype])


class Sym:
  """A vector known only by shape and type (cost mode)."""
  __slots__ = ("shape", "dtype")

  def __init__(self, shape, dtype):
    self.shape, self.dtype = tuple(shape), dtype


class Ref:
  """A memref: a view into a root buffer.

  offs and ext are the view's box in the root's coordinates (root rank);
  dims maps each of the view's own dimensions to a root dimension (squeezed
  unit dimensions have none)."""
  __slots__ = ("root", "space", "dtype", "shape", "offs", "ext", "dims", "arr", "ids")

  def __init__(self, root, space, dtype, shape, offs, arr, ext=None, dims=None, ids=None):
    self.root, self.space, self.dtype, self.shape = root, space, dtype, tuple(shape)
    self.offs = tuple(offs)
    self.ext = tuple(ext) if ext is not None else tuple(shape)
    self.dims = tuple(dims) if dims is not None else tuple(range(len(shape)))
    self.arr = arr
    self.ids = ids   # tpu mode: what each element is known to be (Sim.ids)

  def sub(self, idx, shape, arr, ids=None):
    offs, ext = list(self.offs), list(self.ext)
    for d, i, s in zip(self.dims, idx, shape):
      if d is not None:   # else a slice of a reshaped ref: keep the whole box
        offs[d] += i
        ext[d] = s
    return Ref(self.root, self.space, self.dtype, shape, offs, arr, ext, self.dims, ids)


def poison(shape, dtype, rng):
  if dtype in ("f32", "bf16", "f16"):
    return np.full(shape, np.nan, np.float32)
  if dtype == "sem":
    return np.zeros(shape, np.int64)
  info = np.iinfo(NP[dtype]) if dtype != "i1" else None
  if dtype == "i1":
    return rng.integers(0, 2, size=shape).astype(np.bool_)
  return rng.integers(info.min, info.max, size=shape, endpoint=True).astype(NP[dtype])


class Cost:
  KEYS = ("mxu_i8", "mxu_bf16", "mxu_f32", "mxu_rows128", "mxu_rows256", "mxu_calls", "vpu32", "vpu16", "vpu8", "eup",
          "vld", "vst", "hbm_rd", "hbm_wr", "dma_bytes", "steps", "dmas")

  def __init__(self):
    for k in self.KEYS:
      setattr(self, k, 0)
    self.per_step = []
    self.vmem_bytes = 0
    self.peak_vreg_bytes = 0

  def snap(self):
    return {k: getattr(self, k) for k in self.KEYS}

  def as_dict(self):
    d = self.snap()
    d["vmem_bytes"] = self.vmem_bytes
    d["peak_vreg_bytes"] = self.peak_vreg_bytes
    d["per_step"] = self.per_step
    return d


class Yield(Exception):
  def __init__(self, vals):
    self.vals = vals


class Condition(Exception):
  def __init__(self, go, vals):
    self.go, self.vals = go, vals


class Return(Exception):
  pass


CMPI = {0: lambda a, b: a == b, 1: lambda a, b: a != b, 2: lambda a, b: a < b,
        3: lambda a, b: a <= b, 4: lambda a, b: a > b, 5: lambda a, b: a >= b,
        6: lambda a, b: a < b, 7: lambda a, b: a <= b, 8: lambda a, b: a > b,
        9: lambda a, b: a >= b}   # 6 to 9 on unsigned() operands
CMPF = {1: np.equal, 2: np.greater, 3: np.greater_equal, 4: np.less,
        5: np.less_equal, 6: np.not_equal, 8: np.equal, 9: np.greater,
        10: np.greater_equal, 11: np.less, 12: np.less_equal, 13: np.not_equal}

FBIN = {"arith.addf": np.add, "arith.subf": np.subtract, "arith.mulf": np.multiply,
        "arith.divf": np.divide, "arith.maximumf": np.maximum,
        "arith.minimumf": np.minimum, "arith.maxnumf": np.fmax,
        "arith.minnumf": np.fmin, "math.powf": np.power,
        "math.copysign": np.copysign, "arith.remf": np.fmod,
        "math.atan2": np.arctan2}
IBIN = {"arith.addi": lambda a, b: a + b, "arith.subi": lambda a, b: a - b,
        "arith.muli": lambda a, b: a * b,
        "arith.andi": lambda a, b: a & b, "arith.ori": lambda a, b: a | b,
        "arith.xori": lambda a, b: a ^ b,
        "arith.maxsi": np.maximum, "arith.minsi": np.minimum,
        "arith.shli": lambda a, b: a << b, "arith.shrsi": lambda a, b: a >> b}
# The same on operands read as unsigned numbers.
UBIN = {"arith.divui": lambda a, b: a // b, "arith.remui": lambda a, b: a % b,
        "arith.shrui": lambda a, b: a >> b,
        "arith.maxui": np.maximum, "arith.minui": np.minimum}
FUN = {"math.absf": np.abs, "math.roundeven": np.rint, "math.exp": np.exp,
       "math.exp2": np.exp2, "math.log": np.log, "math.tanh": np.tanh,
       "math.sqrt": np.sqrt, "math.rsqrt": lambda x: 1 / np.sqrt(x),
       "math.floor": np.floor, "math.ceil": np.ceil, "arith.negf": np.negative,
       "math.trunc": np.trunc, "math.log2": np.log2, "math.log1p": np.log1p,
       "math.tan": np.tan,
       "math.sin": np.sin, "math.cos": np.cos, "math.erf": None,
       "tpu.reciprocal": lambda x: 1 / x,
       # Halfway cases away from zero, as C's roundf.
       "math.round": lambda x: np.where(np.abs(x - np.trunc(x)) >= 0.5,
                                        np.trunc(x) + np.copysign(1, x),
                                        np.trunc(x)),
       "math.absi": np.abs}
EUP_OPS = {"math.exp", "math.exp2", "math.log", "math.tanh", "math.sqrt",
           "math.rsqrt", "tpu.reciprocal", "arith.divf", "math.sin", "math.cos",
           "math.erf", "math.powf", "math.log2", "math.log1p", "math.tan",
           "math.atan2"}


# An index has 32 bits on the TPU.
WIDTH = {"i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64, "index": 32}


def wrap(v, dtype):
  """The integer v as a scalar of a type: two's complement, i1 as a bool."""
  w = WIDTH[dtype]
  v = int(v) & ((1 << w) - 1)
  if w == 1:
    return bool(v)
  return v - (1 << w) if v >> (w - 1) else v


def unsigned(v, dtype):
  """An integer (or integer array of at most 32 bits) read as unsigned."""
  if isinstance(v, np.ndarray):
    return v.astype(np.int64) & ((1 << WIDTH[dtype]) - 1)
  return int(v) & ((1 << WIDTH[dtype]) - 1)


def signed(v, dtype):
  """An integer array as int64; the i1 value true is -1."""
  v = np.asarray(v).astype(np.int64)
  return -v if dtype == "i1" else v


def div_trunc(a, b):
  q = np.abs(a) // np.abs(b)
  return np.where((a < 0) == (b < 0), q, -q)


def isvec(v):
  return isinstance(v, (np.ndarray, Sym))


# ---------------------------------------------------------------- tpu mode

def flush(x):
  """Denormals to zero, and one NaN: what float arithmetic takes and gives."""
  x = np.asarray(x, np.float32)
  x = np.where(np.abs(x) < np.float32(1.17549435e-38), np.copysign(np.float32(0), x), x)
  return np.where(np.isnan(x), np.float32(np.nan), x).astype(np.float32)


def off_by_one(r, *operands):
  """r with its last bit changed for half of the operands."""
  h = sum(np.asarray(o, np.float32).view(np.uint32).astype(np.uint64) for o in operands)
  odd = ((h * 2654435761) >> 31) & 1
  r = np.asarray(r, np.float32)
  move = (odd == 1) & np.isfinite(r) & (r != np.rint(r)) & (np.abs(r) > 1e-37)
  return (r.view(np.uint32) + move.astype(np.uint32)).view(np.float32)


# Literals by what libtpu makes of them; other values get ids from FIRST_ID on.
POS_ZERO, NEG_ZERO, ONE, NEG_INF, POS_INF, FIRST_ID = 1, 2, 3, 4, 5, 16


def literal_id(x):
  if np.abs(x) < np.float32(1.17549435e-38):
    return NEG_ZERO if np.signbit(x) else POS_ZERO
  return {1.0: ONE, -np.inf: NEG_INF, np.inf: POS_INF}.get(float(x))


# Per op: (literals on the left, on the right) that leave the other operand.
SIMPLE = {"arith.addf": ((POS_ZERO, NEG_ZERO), (POS_ZERO, NEG_ZERO)),
          "arith.subf": ((), (POS_ZERO, NEG_ZERO)), "arith.mulf": ((ONE,), (ONE,)),
          "arith.divf": ((), (ONE,)), "arith.maximumf": ((NEG_INF,), (NEG_INF,)),
          "arith.minimumf": ((POS_INF,), (POS_INF,))}
MOVES = {"vector.shape_cast", "vector.broadcast", "vector.extract_strided_slice",
         "tpu.concatenate", "tpu.transpose", "vector.transpose", "tpu.dynamic_rotate"}


# ---------------------------------------------------------------- interpreter

class Sim:
  def __init__(self, module, cost_mode=False, seed=0, tpu=False):
    self.m = module
    self.cost_mode = cost_mode
    self.tpu = tpu and not cost_mode
    # tpu mode: per vector value, per element, a literal_id or a number that
    # only copies of this element share.
    self.ids = {}
    self.next_id = FIRST_ID
    self.buffers = []
    self.rng = np.random.default_rng(seed)
    self.cost = Cost()
    self.dmas = []          # in-flight: dict(src, tgt, sem, data, size)
    self.scopes = []        # per open tpu.region, the buffers it allocated
    self.problems = []
    self.env = {}
    self.run_grid = module.grid
    self.live_vregs = {}
    self.step_peak_vreg = 0
    self._liveness_cache = {}

  @staticmethod
  def _vreg_bytes(sym):
    b = bytes_of(sym.dtype, sym.shape)
    return ((b + 4095) // 4096) * 4096

  def _update_peak_vreg(self):
    cur = sum(self.live_vregs.values())
    if cur > self.step_peak_vreg:
      self.step_peak_vreg = cur

  @classmethod
  def _collect_uses(cls, op):
    uses = set(op.operands)
    for r in op.regions:
      for sub in r.ops:
        uses.update(cls._collect_uses(sub))
    return uses

  def _region_liveness(self, region):
    key = id(region)
    cached = self._liveness_cache.get(key)
    if cached is not None:
      return cached
    local_defs = set(region.args)
    for op in region.ops:
      local_defs.update(op.results)
    last_idx = {}
    for idx, op in enumerate(region.ops):
      for nm in self._collect_uses(op):
        last_idx[nm] = idx
    by_idx = {}
    for nm, idx in last_idx.items():
      if nm in local_defs:
        by_idx.setdefault(idx, []).append(nm)
    res = (by_idx, local_defs)
    self._liveness_cache[key] = res
    return res

  # ---------- helpers
  def vec(self, shape, dtype, data=None):
    if self.cost_mode:
      return Sym(shape, dtype)
    return data

  def count_vpu(self, ty, n=1):
    if not self.cost_mode or ty is None or ty.kind != "vector":
      return
    elems = int(np.prod(ty.shape)) * n
    b = BITS.get(ty.dtype, 32)
    if b >= 32:
      self.cost.vpu32 += elems
    elif b == 16:
      self.cost.vpu16 += elems
    else:
      self.cost.vpu8 += elems

  def sem_key(self, ref):
    if int(np.prod(ref.shape)) != 1:
      raise SimError(f"DMA semaphore operand is not a single semaphore: {ref.shape}")
    return (ref.root, ref.offs)

  # ---------- tpu mode
  def fresh_ids(self, shape):
    n = int(np.prod(shape))
    self.next_id += n
    return np.arange(self.next_id - n, self.next_id).reshape(shape)

  def ids_of(self, name):
    if name not in self.ids:
      self.ids[name] = self.fresh_ids(np.shape(self.env[name]))
    return self.ids[name]

  def with_ids(self, ref):
    """Tracks what is in a new buffer."""
    if self.tpu and ref.space == "vmem":
      ref.ids = self.fresh_ids(ref.shape)
      self.buffers.append(ref)
    return ref

  def forget(self):
    """The start or the end of a loop iteration or branch."""
    if self.tpu:
      for ref in self.buffers:
        ref.ids[...] = self.fresh_ids(ref.shape)

  def tpu_binary(self, op, a, b):
    n = op.name
    r = FBIN[n](flush(a), flush(b))
    if n in EUP_OPS:
      exact = np.asarray(r, np.float64) * np.asarray(b, np.float64) == np.asarray(a, np.float64)
      r = np.where(exact, r, off_by_one(r, a, b)) if n == "arith.divf" else off_by_one(r, a, b)
    r = flush(r)
    if n not in SIMPLE or not isvec(a):
      return r
    ia, ib = self.ids_of(op.operands[0]), self.ids_of(op.operands[1])
    ids = self.fresh_ids(np.shape(r))
    left, right = SIMPLE[n]
    keep_a, keep_b = np.isin(ib, right), np.isin(ia, left)
    if n in ("arith.maximumf", "arith.minimumf"):
      keep_a |= ia == ib
    if n == "arith.subf":   # -0 - x is -x
      r = np.where(ia == NEG_ZERO, -np.asarray(b), r)
    r = np.where(keep_a, a, np.where(keep_b, b, r))
    self.ids[op.results[0]] = np.where(keep_a, ia, np.where(keep_b, ib, ids))
    return r

  # ---------- regions
  def run_region(self, region, args):
    env = self.env
    if not self.cost_mode:
      for name, v in zip(region.args, args):
        env[name] = v
        self.ids.pop(name, None)
      for op in region.ops:
        for r in op.results:
          self.ids.pop(r, None)
        self.step(op)
        if self.tpu and op.name in MOVES:
          self.ids[op.results[0]] = self.moved(op, [
              self.ids_of(o) if isvec(env[o]) else env[o] if k else self.fresh_ids(())
              for k, o in enumerate(op.operands)])
      return
    by_idx, local_defs = self._region_liveness(region)
    try:
      for name, v in zip(region.args, args):
        env[name] = v
        if isinstance(v, Sym):
          self.live_vregs[name] = self._vreg_bytes(v)
      self._update_peak_vreg()
      for idx, op in enumerate(region.ops):
        self.step(op)
        if op.name not in ("arith.constant", "vector.shape_cast", "tpu.bitcast"):
          for r in op.results:
            v = env.get(r)
            if isinstance(v, Sym):
              self.live_vregs[r] = self._vreg_bytes(v)
        self._update_peak_vreg()
        for nm in by_idx.get(idx, ()):
          self.live_vregs.pop(nm, None)
    finally:
      for nm in local_defs:
        self.live_vregs.pop(nm, None)

  def run_func(self, name, args):
    f = self.m.funcs[name]
    saved = self.env
    self.env = {}
    try:
      try:
        self.run_region(f.regions[0], args)
      except Return as r:
        return r.args[0]
    finally:
      self.env = saved
    return []

  # ---------- one op
  def step(self, op):
    env, n = self.env, op.name
    vals = [env[o] for o in op.operands]
    out = op.outs[0] if op.outs else None

    def put(v):
      env[op.results[0]] = v

    if n == "arith.constant":
      return put(self.const(op))
    if n == "tpu.assume_multiple":
      multiple = int(re.search(r"multiple = (\d+)", op.line).group(1))
      if not multiple or int(vals[0]) % multiple:
        raise SimError(f"invalid alignment: {vals[0]} is not a multiple of {multiple}")
      return put(vals[0])
    if out is not None and out.kind == "scalar" and not any(isvec(v) for v in vals):
      r = self.scalar(op, n, vals, out.dtype)
      if r is not None:
        return put(r)
    if n in ("arith.index_cast", "arith.index_castui"):
      return put(vals[0])

    if n == "scf.for":
      lb, ub, st = (int(v) for v in vals[:3])
      carried = vals[3:]
      body = op.regions[0]
      for i in range(lb, ub, st):
        self.forget()
        try:
          self.run_region(body, [i] + list(carried))
          carried = []
        except Yield as y:
          carried = y.vals
      self.forget()
      for r, v in zip(op.results, carried):
        env[r] = v
      return
    if n == "scf.while":
      carried = vals
      while True:
        self.forget()
        try:
          self.run_region(op.regions[0], list(carried))
          raise SimError("scf.while without scf.condition")
        except Condition as c:
          carried = c.vals
          if not c.go:
            break
        try:
          self.run_region(op.regions[1], list(carried))
          carried = []
        except Yield as y:
          carried = y.vals
      self.forget()
      for r, v in zip(op.results, carried):
        env[r] = v
      return
    if n == "scf.condition":
      raise Condition(bool(vals[0]), vals[1:])
    if n in ("memref.alloca", "tpu.sem_alloc"):
      self.n_alloca = getattr(self, "n_alloca", 0) + 1
      arr = None if self.cost_mode else poison(out.shape, out.dtype, self.rng)
      ref = Ref(f"alloca{self.n_alloca}", out.space, out.dtype, out.shape,
                (0,) * len(out.shape), arr)
      if self.scopes:
        self.scopes[-1].add(ref.root)
      return put(self.with_ids(ref) if arr is not None else ref)
    if n in ("tpu.trace_start", "tpu.trace_stop"):
      return
    if n == "tpu.region":
      self.scopes.append(set())
      res = []
      try:
        self.run_region(op.regions[0], [])
      except Yield as y:
        res = y.vals
      own = self.scopes.pop()
      for d in self.dmas:   # its buffers and semaphores end here
        if own & {d["src"].root, d["tgt"].root, d["sem"][0]}:
          raise SimError(f"DMA still in flight at the end of a tpu.region: {d['line']}")
      for r, v in zip(op.results, res):
        env[r] = v
      return
    if n == "scf.if":
      c = vals[0]
      if isvec(c):
        raise Unsupported("scf.if on a vector")
      region = op.regions[0] if c else (op.regions[1] if len(op.regions) > 1 else None)
      self.forget()
      res = []
      if region is not None and region.ops:
        try:
          self.run_region(region, [])
        except Yield as y:
          res = y.vals
      self.forget()
      for r, v in zip(op.results, res):
        env[r] = v
      return
    if n in ("tpu.log", "tpu.trace_start", "tpu.trace_stop"):
      return
    if n in ("scf.yield", "tpu.yield"):
      raise Yield(vals)
    if n == "func.return":
      raise Return(vals)

    if n == "tpu.memref_slice":
      ref = vals[0]
      idx = [int(v) for v in vals[1:1 + len(ref.shape)]]
      shape = out.shape
      for d, (i, s, full) in enumerate(zip(idx, shape, ref.shape)):
        if i < 0 or i + s > full:
          raise SimError(f"memref_slice out of bounds: {idx} {shape} in {ref.shape}")
      sl = tuple(slice(i, i + s) for i, s in zip(idx, shape))
      return put(ref.sub(idx, shape, None if ref.arr is None else ref.arr[sl],
                         None if ref.ids is None else ref.ids[sl]))
    if n == "tpu.memref_bitcast":
      ref = vals[0]
      if {ref.dtype, out.dtype} - {"f32", "i32"} or tuple(out.shape) != ref.shape:
        raise Unsupported("memref_bitcast")
      arr = None if ref.arr is None else ref.arr.view(NP[out.dtype])
      return put(Ref(ref.root, ref.space, out.dtype, ref.shape, ref.offs, arr,
                     ref.ext, ref.dims, ref.ids))
    if n in ("tpu.memref_squeeze", "tpu.memref_reshape"):
      ref = vals[0]
      shape = out.shape
      arr = ref.arr.reshape(shape) if ref.arr is not None else None
      if arr is not None and not np.shares_memory(arr, ref.arr):
        raise Unsupported("memref reshape that copies")
      ids = None if ref.ids is None else ref.ids.reshape(shape)
      dims = ref.dims
      if n == "tpu.memref_squeeze":
        keep = [i for i, d in enumerate(ref.shape) if d != 1]
        if len(keep) != len(shape):  # squeezes only leading unit dims
          keep = list(range(len(ref.shape) - len(shape), len(ref.shape)))
        dims = tuple(ref.dims[i] for i in keep)
      elif shape != ref.shape:
        dims = (None,) * len(shape)
      return put(Ref(ref.root, ref.space, ref.dtype, shape, ref.offs, arr, ref.ext, dims, ids))

    if n in ("vector.load", "tpu.strided_load"):
      return put(self.load(op, vals))
    if n == "memref.load":
      ref, idx = vals[0], tuple(int(v) for v in vals[1:])
      for i, full in zip(idx, ref.shape):
        if i < 0 or i >= full:
          raise SimError(f"memref.load out of bounds: {idx} in {ref.shape} ({ref.root})")
      if self.cost_mode:
        return put(0.0 if out.dtype in ("f32", "bf16", "f16") else 0)
      return put(self.fixv(ref.arr[idx], out))
    if n == "memref.store":
      val, ref, idx = vals[0], vals[1], tuple(int(v) for v in vals[2:])
      for i, full in zip(idx, ref.shape):
        if i < 0 or i >= full:
          raise SimError(f"memref.store out of bounds: {idx} in {ref.shape} ({ref.root})")
      if self.cost_mode:
        return
      ref.arr[idx] = fix(np.asarray(val), ref.dtype)
      return
    if n == "tpu.iteration_bound":
      dim = int(re.search(r"dim = (\d+)", op.line).group(1))
      return put(int(self.run_grid[dim]))
    if n in ("tpu.vector_store", "vector.store", "tpu.strided_store"):
      return self.store(op, vals)
    if n == "tpu.enqueue_dma":
      return self.enqueue(op, vals)
    if n == "tpu.wait_dma":
      return self.wait(op, vals)

    if n == "tpu.matmul":
      return put(self.matmul(op, vals))

    # ---- vector ops (and float scalar ops)
    if n in FBIN:
      if n in EUP_OPS:
        self.count_eup(out)
      else:
        self.count_vpu(out)
      if self.cost_mode and isvec(vals[0]):
        return put(Sym(out.shape, out.dtype))
      a, b = (v if isvec(v) else np.float32(v) for v in vals)
      with np.errstate(all="ignore"):
        r = self.tpu_binary(op, a, b) if self.tpu else FBIN[n](a, b)
      return put(self.fixv(r, out))
    if n in FUN:
      if FUN[n] is None:
        raise Unsupported(n)
      if n in EUP_OPS:
        self.count_eup(out)
      else:
        self.count_vpu(out)
      if self.cost_mode and isvec(vals[0]):
        return put(Sym(out.shape, out.dtype))
      with np.errstate(all="ignore"):
        if self.tpu and n not in ("arith.negf", "math.absf", "math.absi"):
          r = FUN[n](flush(vals[0]))
          r = flush(off_by_one(r, vals[0]) if n in EUP_OPS else r)
        else:
          r = FUN[n](vals[0])
      return put(self.fixv(r, out))
    if n in IBIN or n in UBIN or n in ("arith.remsi", "arith.divsi"):
      self.count_vpu(out)
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype))
      if n in UBIN:
        a, b = (unsigned(np.asarray(v), out.dtype) for v in vals)
      else:
        a, b = (np.asarray(v).astype(np.int64) for v in vals)
      with np.errstate(all="ignore"):
        if n == "arith.remsi":
          r = a - div_trunc(a, b) * b
        elif n == "arith.divsi":
          r = div_trunc(a, b)
        else:
          r = (UBIN if n in UBIN else IBIN)[n](a, b)
      return put(self.fixv(r, out))
    if n == "arith.cmpi":
      self.count_vpu(op.ins[0])
      if self.cost_mode:
        return put(Sym(out.shape, "i1"))
      p = int(re.search(r"predicate = (\d+)", op.line).group(1))
      a, b = (np.asarray(v) for v in vals)
      if p >= 6:
        a, b = unsigned(a, op.ins[0].dtype), unsigned(b, op.ins[0].dtype)
      return put(CMPI[p](a, b))
    if n in ("math.ctpop", "math.ctlz"):
      self.count_vpu(out)
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype))
      u, w = unsigned(np.asarray(vals[0]), out.dtype), WIDTH[out.dtype]
      if n == "math.ctpop":
        return put(self.fixv(sum((u >> k) & 1 for k in range(w)), out))
      return put(self.fixv(sum((u >> k) == 0 for k in range(w)), out))
    if n == "arith.cmpf":
      self.count_vpu(op.ins[0])
      if self.cost_mode:
        return put(Sym(out.shape, "i1"))
      p = int(re.search(r"predicate = (\d+)", op.line).group(1))
      if p not in CMPF:
        raise Unsupported(f"cmpf predicate {p}")
      if self.tpu:
        vals = [flush(v) for v in vals]
      with np.errstate(all="ignore"):
        r = CMPF[p](vals[0], vals[1])
        if p >= 8:  # the unordered ones; "one" is unordered on the TPU, too
          r = r | np.isnan(vals[0]) | np.isnan(vals[1])
        return put(r if isvec(vals[0]) else bool(r))
    if n == "arith.select":
      self.count_vpu(out)
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype))
      return put(self.fixv(np.where(vals[0], vals[1], vals[2]), out))
    if n in ("arith.sitofp", "arith.uitofp"):
      self.count_vpu(out)
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype))
      v = (signed if n == "arith.sitofp" else unsigned)(np.asarray(vals[0]),
                                                        op.ins[0].dtype)
      return put(self.fixv(v.astype(np.float64), out))
    if n in ("arith.fptosi", "arith.fptoui"):
      self.count_vpu(op.ins[0])
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype))
      x = np.asarray(vals[0], np.float64)
      if np.isnan(x).any():
        raise SimError("fptosi of NaN (a value read before it was written?)")
      bits = BITS[out.dtype]
      x = np.clip(np.trunc(x), -(1 << (bits - 1)), (1 << (bits - 1)) - 1)
      return put(x.astype(NP[out.dtype]))
    if n in ("arith.trunci", "arith.extsi", "arith.extui"):
      self.count_vpu(out)
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype))
      v = (unsigned if n == "arith.extui" else signed)(np.asarray(vals[0]),
                                                       op.ins[0].dtype)
      return put(self.fixv(v & 1 if out.dtype == "i1" else v, out))
    if n in ("arith.truncf", "arith.extf"):
      self.count_vpu(out)
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype))
      return put(self.fixv(np.asarray(vals[0], np.float32), out))
    if n in ("arith.bitcast", "tpu.bitcast"):
      if self.cost_mode and isvec(vals[0]):
        return put(Sym(out.shape, out.dtype))
      src = op.ins[0].dtype
      # bf16 is stored in the high half of a float32. LoopStarts uses these
      # vector bitcasts in pairs; do not round or canonicalize the payload.
      if src == "bf16" and out.dtype == "i16" and out.kind == "vector":
        u = np.asarray(vals[0], np.float32).view(np.uint32)
        r = (u >> 16).astype(np.uint16).view(np.int16)
      elif src == "i16" and out.dtype == "bf16" and out.kind == "vector":
        u = np.asarray(vals[0], np.int16).view(np.uint16)
        r = (u.astype(np.uint32) << 16).view(np.float32)
      elif "bf16" in (src, out.dtype) or "f16" in (src, out.dtype):
        raise Unsupported(f"{n} of a 16-bit float")
      else:
        r = np.asarray(vals[0], NP[src]).view(NP[out.dtype])
      return put(r.reshape(out.shape).copy() if out.kind == "vector" else self.fixv(r, out))
    if n == "vector.extract" and out.kind == "scalar":
      if self.cost_mode:
        return put(np.float32(0) if out.dtype in ("f32", "bf16", "f16") else 0)
      pos = re.search(r"static_position = array<i64: ([\d,\s]*)>", op.line)
      if not pos:
        raise Unsupported("vector.extract at a run-time position")
      v = vals[0][tuple(int(x) for x in pos.group(1).split(","))]
      return put(np.float32(v) if out.dtype in ("f32", "bf16") else v.item())
    if n in MOVES:
      if n not in ("vector.shape_cast", "tpu.concatenate", "vector.extract_strided_slice"):
        self.count_vpu(out)
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype))
      v = vals if isvec(vals[0]) else [np.asarray(vals[0], NP[out.dtype])]
      return put(self.moved(op, v))
    if n == "vector.multi_reduction":
      self.count_vpu(op.ins[0])
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype) if out.kind == "vector" else 0.0)
      kind = re.search(r"#vector.kind<(\w+)>", op.line).group(1)
      dims = tuple(int(d) for d in
                   re.search(r"reduction_dims = array<i64: ([\d,\s]*)>", op.line).group(1).split(","))
      x, acc = vals
      f = {"maximumf": np.max, "minimumf": np.min, "add": np.sum, "maxnumf": np.nanmax,
           "minnumf": np.nanmin, "maxsi": np.max, "minsi": np.min, "mul": np.prod}.get(kind)
      if f is None:
        raise Unsupported(f"reduction {kind}")
      with np.errstate(all="ignore"):
        if kind == "add" and out.dtype in ("f32", "bf16"):
          r = np.sum(np.asarray(x, np.float64), axis=dims)
        else:
          r = f(x, axis=dims)
        comb = {"maximumf": np.maximum, "minimumf": np.minimum, "add": np.add,
                "maxnumf": np.fmax, "minnumf": np.fmin, "maxsi": np.maximum,
                "minsi": np.minimum, "mul": np.multiply}[kind]
        r = comb(r, acc)
      return put(self.fixv(r, out))
    if n == "tpu.iota":
      self.count_vpu(out)
      if self.cost_mode:
        return put(Sym(out.shape, out.dtype))
      d = re.search(r"dimensions? = (?:array<i32: )?(\d+)", op.line)
      dim = int(d.group(1)) if d else 0
      idx = np.indices(out.shape)[dim]
      return put(idx.astype(NP[out.dtype]))
    raise Unsupported(f"op {n}")

  @staticmethod
  def moved(op, vals):
    """The result of an op that only moves elements."""
    n, x = op.name, vals[0]
    ints = lambda pat: [int(x) for x in re.search(pat, op.line).group(1).split(",") if x.strip()]
    if n == "vector.shape_cast":
      return np.asarray(x).reshape(op.outs[0].shape)
    if n == "vector.broadcast":
      return np.broadcast_to(x, op.outs[0].shape).copy()
    if n == "tpu.concatenate":
      m = re.search(r"dimension = (\d+)", op.line)
      return np.concatenate([np.asarray(v) for v in vals], axis=int(m.group(1)) if m else 0)
    if n == "vector.extract_strided_slice":
      offs, sizes = ints(r"offsets = \[([\d,\s]*)\]"), ints(r"sizes = \[([\d,\s]*)\]")
      return np.asarray(x)[tuple(slice(o, o + s) for o, s in zip(offs, sizes))].copy()
    if n == "tpu.dynamic_rotate":
      m = re.search(r"dimension = (-?\d+)", op.line)
      return np.roll(np.asarray(x), int(vals[1]), axis=int(m.group(1)) if m else 0)
    return np.transpose(x, ints(r"permutation = (?:array<i64: )?\[?([\d,\s]*)")).copy()

  def scalar(self, op, n, vals, dt):
    """An integer, conversion or comparison op on scalars; None: another op."""
    src = op.ins[0].dtype if op.ins else dt
    if n == "arith.select":
      return vals[1] if vals[0] else vals[2]
    if n == "arith.cmpi":
      p = int(re.search(r"predicate = (\d+)", op.line).group(1))
      f = unsigned if p >= 6 else wrap
      return bool(CMPI[p](f(vals[0], src), f(vals[1], src)))
    if n in ("arith.sitofp", "arith.uitofp"):
      v = unsigned(vals[0], src) if n == "arith.uitofp" else wrap(vals[0], src)
      return self.fixv(np.float64(-1 if v is True and n == "arith.sitofp" else v),
                       op.outs[0])
    if dt not in WIDTH:
      return None
    if n in ("arith.index_cast", "arith.trunci", "arith.extsi"):
      return wrap(-int(vals[0]) if src == "i1" and n == "arith.extsi" else vals[0], dt)
    if n in ("arith.index_castui", "arith.extui"):
      return wrap(unsigned(vals[0], src), dt)
    if n in ("arith.fptosi", "arith.fptoui"):
      if np.isnan(vals[0]):
        raise SimError(f"{n} of NaN (a value read before it was written?)")
      w = WIDTH[dt]
      lo, hi = (0, (1 << w) - 1) if n == "arith.fptoui" else (-(1 << w - 1), (1 << w - 1) - 1)
      v = float(vals[0])
      return wrap(lo if v <= lo else hi if v >= hi else int(v), dt)
    if n == "math.absi":
      return wrap(abs(int(vals[0])), dt)
    if n == "math.ctlz":
      return WIDTH[dt] - unsigned(vals[0], dt).bit_length()
    if n in ("arith.divsi", "arith.remsi", "arith.divui", "arith.remui",
             "arith.floordivsi", "arith.ceildivsi"):
      a, b = (unsigned(v, dt) if n.endswith("ui") else int(v) for v in vals)
      if b == 0:
        raise SimError(f"{n} by zero")
      if n == "arith.floordivsi":
        return wrap(a // b, dt)
      if n == "arith.ceildivsi":
        return wrap(-(-a // b), dt)
      q = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
      return wrap(q if n.startswith("arith.div") else a - q * b, dt)
    if n in ("arith.shli", "arith.shrsi", "arith.shrui") and int(vals[1]) not in range(WIDTH[dt]):
      raise SimError(f"{n} by {int(vals[1])}")
    if n in IBIN:
      return wrap(IBIN[n](int(vals[0]), int(vals[1])), dt)
    if n in UBIN:
      return wrap(UBIN[n](unsigned(vals[0], dt), unsigned(vals[1], dt)), dt)
    return None

  def count_eup(self, ty):
    if self.cost_mode and ty is not None and ty.kind == "vector":
      self.cost.eup += int(np.prod(ty.shape))

  def fixv(self, r, ty):
    if ty.kind == "vector":
      return fix(np.asarray(r), ty.dtype)
    v = fix(np.asarray(r), ty.dtype)
    return v.item() if ty.dtype not in ("f32", "bf16") else np.float32(v)

  def const(self, op):
    ty = op.outs[0]
    m = re.search(r"value = (.*?) : ([^}]+)}>", op.line)
    if not m:
      if re.search(r"value = (true|false)}>", op.line):
        return "value = true" in op.line
      raise Unsupported(f"constant: {op.line[:120]}")
    v = m.group(1).strip()
    dense = v.startswith("dense<")
    if dense:
      v = v[len("dense<"):-1]
      if v.startswith("[") and self.cost_mode:
        return Sym(ty.shape, ty.dtype)

    def scalar(s, dt):
      if s in ("true", "false"):
        return s == "true"
      if s.startswith("0x"):
        bits = int(s, 16)
        if dt in ("f32",):
          return np.uint32(bits).view(np.float32)
        if dt == "bf16":
          return np.uint32(bits << 16).view(np.float32)
        return int(np.int64(bits))
      if dt in ("f32", "bf16", "f16"):
        return np.float32(float(s))
      return int(s)

    if dense and v.startswith("["):
      flat = [scalar(s.strip(), ty.dtype)
              for s in v.replace("[", "").replace("]", "").split(",")]
      return fix(np.array(flat, NP[ty.dtype]).reshape(ty.shape), ty.dtype)
    if ty.kind == "vector":
      if self.cost_mode:
        return Sym(ty.shape, ty.dtype)
      x = scalar(v, ty.dtype)
      if self.tpu and ty.dtype in ("f32", "bf16") and literal_id(x):
        self.ids[op.results[0]] = np.full(ty.shape, literal_id(x))
      return fix(np.full(ty.shape, x), ty.dtype)
    x = scalar(v, ty.dtype)
    return x

  # ---------- memory
  def check_bounds(self, ref, idx, shape, what):
    for i, s, full in zip(idx, shape, ref.shape):
      if i < 0 or i + s > full:
        raise SimError(f"{what} out of bounds: index {idx} shape {shape} in {ref.shape} ({ref.root})")

  def load(self, op, vals):
    ref, idx = vals[0], [int(v) for v in vals[1:]]
    ty = op.outs[0]
    shape = ty.shape
    rank = len(ref.shape)
    lshape = shape if len(shape) == rank else (1,) * (rank - len(shape)) + tuple(shape)
    step = self.strides(op, len(lshape))
    self.check_bounds(ref, idx, [(s - 1) * k + 1 for s, k in zip(lshape, step)], "vector.load")
    if ref.space != "vmem" and ref.space is not None:
      raise SimError(f"vector.load from {ref.space} memory ({ref.root})")
    if self.cost_mode:
      self.cost.vld += bytes_of(ty.dtype, shape)
      return Sym(shape, ty.dtype)
    sl = tuple(slice(i, i + s * k, k) for i, s, k in zip(idx, lshape, step))
    if ref.ids is not None:
      self.ids[op.results[0]] = ref.ids[sl].reshape(shape).copy()
    return ref.arr[sl].reshape(shape).copy()

  @staticmethod
  def strides(op, rank):
    m = re.search(r"strides = array<i32: ([\d,\s]*)>", op.line)
    return [int(x) for x in m.group(1).split(",")] if m else [1] * rank

  def store(self, op, vals):
    v, ref = vals[0], vals[1]
    rank = len(ref.shape)
    idx = [int(x) for x in vals[2:2 + rank]]
    mask = vals[2 + rank] if len(vals) > 2 + rank else None
    vty = op.ins[0]
    shape = vty.shape
    lshape = shape if len(shape) == rank else (1,) * (rank - len(shape)) + tuple(shape)
    step = self.strides(op, len(lshape))
    self.check_bounds(ref, idx, [(s - 1) * k + 1 for s, k in zip(lshape, step)], "store")
    if ref.space != "vmem" and ref.space is not None:
      raise SimError(f"vector store to {ref.space} memory ({ref.root})")
    add = "add = true" in op.line
    if self.cost_mode:
      self.cost.vst += bytes_of(ref.dtype, shape)
      if add:
        self.cost.vld += bytes_of(ref.dtype, shape)
        self.count_vpu(vty)
      return
    sl = tuple(slice(i, i + s * k, k) for i, s, k in zip(idx, lshape, step))
    if ref.ids is not None:
      plain = mask is None and not add
      ref.ids[sl] = (self.ids_of(op.operands[0]).reshape(lshape) if plain else
                     self.fresh_ids(lshape))
    x = np.asarray(v).reshape(lshape)
    if add:
      x = ref.arr[sl] + x
    x = fix(x, ref.dtype)
    if mask is not None:
      ref.arr[sl] = np.where(np.asarray(mask).reshape(lshape), x, ref.arr[sl])
    else:
      ref.arr[sl] = x

  def dma_operands(self, op, vals):
    seg = [int(x) for x in
           re.search(r"operandSegmentSizes = array<i32: ([\d,\s]*)>", op.line).group(1).split(",")]
    it = iter(vals)
    src = next(it)
    src_sem = next(it) if seg[1] else None
    tgt = next(it)
    tgt_sem = next(it) if seg[3] else None
    if seg[4] or seg[5]:
      raise Unsupported("remote DMA")
    return src, src_sem, tgt, tgt_sem

  def enqueue(self, op, vals):
    src, _, tgt, sem = self.dma_operands(op, vals)
    if src.shape != tgt.shape and int(np.prod(src.shape)) != int(np.prod(tgt.shape)):
      raise SimError(f"DMA shapes differ: {src.shape} -> {tgt.shape}")
    if src.dtype != tgt.dtype:
      raise SimError(f"DMA types differ: {src.dtype} -> {tgt.dtype}")
    nbytes = bytes_of(src.dtype, src.shape)
    self.cost.dmas += 1
    self.cost.dma_bytes += nbytes
    if src.space in ("any", "hbm"):
      self.cost.hbm_rd += nbytes
    if tgt.space in ("any", "hbm"):
      self.cost.hbm_wr += nbytes
    for d in self.dmas:
      if overlaps(d["tgt"], tgt):
        raise SimError(f"DMA into {tgt.root}{tgt.offs} while another DMA into it is in flight")
    data = None
    if not self.cost_mode:
      data = src.arr.copy()
      tgt.arr[...] = poison(tgt.shape, tgt.dtype, self.rng)
      if tgt.ids is not None:
        tgt.ids[...] = self.fresh_ids(tgt.shape)
    self.dmas.append({"src": src, "tgt": tgt, "sem": self.sem_key(sem), "data": data,
                      "line": op.line[:100]})

  def wait(self, op, vals):
    src, _, tgt, sem = self.dma_operands(op, vals)
    key = self.sem_key(sem)
    nbytes = bytes_of(tgt.dtype, tgt.shape)
    for i, d in enumerate(self.dmas):
      if d["sem"] == key and bytes_of(d["tgt"].dtype, d["tgt"].shape) == nbytes:
        break
    else:
      raise SimError(f"wait on semaphore {key} with no matching DMA in flight "
                     f"(the TPU would hang)")
    d = self.dmas.pop(i)
    if not self.cost_mode:
      if not np.array_equal(d["src"].arr, d["data"], equal_nan=True):
        raise SimError(f"DMA source {d['src'].root}{d['src'].offs} changed while the DMA was in flight")
      d["tgt"].arr[...] = d["data"].reshape(d["tgt"].shape)
      if d["tgt"].ids is not None:
        d["tgt"].ids[...] = self.fresh_ids(d["tgt"].shape)

  def matmul(self, op, vals):
    lhs, rhs, acc = vals[:3]
    lt, rt, ot = op.ins[0], op.ins[1], op.outs[0]
    dn = re.search(r"dot_dimension_numbers<\[([\d,\s]*)\], \[([\d,\s]*)\], \[([\d,\s]*)\], \[([\d,\s]*)\], \[([\d,\s]*)\], \[([\d,\s]*)\], \[([\d,\s]*)\]>", op.line)
    tl = "transpose_lhs = true" in op.line
    tr = "transpose_rhs = true" in op.line
    if dn:
      lc, rc = int(dn.group(1)), int(dn.group(2))
      if dn.group(6).strip() or dn.group(7).strip():
        raise Unsupported("batched matmul")
    else:
      lc, rc = 1, 0
    if len(lt.shape) != 2 or len(rt.shape) != 2:
      raise Unsupported("matmul rank != 2")
    if tl:
      lc = 1 - lc
    if tr:
      rc = 1 - rc
    k = lt.shape[lc]
    m = lt.shape[1 - lc]
    nn = rt.shape[1 - rc]
    if rt.shape[rc] != k or tuple(ot.shape) != (m, nn):
      raise SimError(f"matmul shapes {lt.shape} x {rt.shape} -> {ot.shape}")
    flops = 2 * m * nn * k
    key = {"i8": "mxu_i8", "bf16": "mxu_bf16"}.get(lt.dtype, "mxu_f32")
    setattr(self.cost, key, getattr(self.cost, key) + flops)
    # Weight-stationary cost: every 128x128 tile of the right operand is
    # loaded once and the m rows stream through it (m + fill rows).
    passes = 1 if lt.dtype in ("i8", "bf16") else 3
    self.cost.mxu_rows128 += -(-k // 128) * -(-nn // 128) * (m + 128) * passes
    self.cost.mxu_rows256 += -(-k // 256) * -(-nn // 256) * (m + 256) * passes
    self.cost.mxu_calls += 1
    self.count_vpu(ot)  # accumulate / pop
    if self.cost_mode:
      return Sym(ot.shape, ot.dtype)
    a = np.asarray(lhs, np.float64)
    b = np.asarray(rhs, np.float64)
    if tl:
      a = a.T
    if tr:
      b = b.T
    if lc == 0:
      a = a.T
    if rc == 1:
      b = b.T
    r = a @ b
    if ot.dtype == "i32":
      if np.isnan(r).any():
        raise SimError("integer matmul of poison")
      r = np.asarray(acc).astype(np.int64) + np.rint(r).astype(np.int64)
    else:
      r = np.asarray(acc, np.float64) + r
    return self.fixv(r, ot)

  # ---------- the grid
  def run(self, inputs, out_specs, grid=None, alias=None):
    """inputs: [prefetch...] + [regular inputs] (bf16 given as float32);
    out_specs: (dtype, shape); grid: optional explicit extents for dynamic dims;
    alias: {output: regular input} pairs that share one HBM buffer."""
    m = self.m
    types = m.arg_types
    ng = len(m.grid)
    npf = m.n_prefetch
    nops = len(m.windows)
    if len(inputs) + len(out_specs) != npf + nops:
      raise SimError(f"kernel has {npf} prefetch and {nops} window/mem operands, "
                     f"given {len(inputs)} inputs and {len(out_specs)} outputs")
    if grid is not None:
      if len(grid) != ng:
        raise SimError(f"kernel grid rank is {ng}, given grid={grid}")
      run_grid = tuple(int(x) for x in grid)
    else:
      if any(b < 0 for b in m.grid):
        raise Unsupported(f"dynamic iteration_bounds {m.grid} require grid=")
      run_grid = m.grid
    self.run_grid = run_grid
    pf_refs = []
    for i in range(npf):
      x = inputs[i]
      ty = types[ng + i]
      dt = ty.dtype
      if self.cost_mode:
        arr = None
        shape = tuple(x) if isinstance(x, tuple) else x.shape
      else:
        arr = fix(np.asarray(x), dt).copy()
        shape = arr.shape
      pf_refs.append(Ref(f"pf{i}", ty.space or "smem", dt, shape, (0,) * len(shape), arr))
    reg_inputs = inputs[npf:]
    hbm = []
    for i, x in enumerate(reg_inputs):
      ty = types[ng + npf + i]
      dt = ty.dtype
      if self.cost_mode:
        arr = None
        shape = tuple(x) if isinstance(x, tuple) else x.shape
      else:
        arr = fix(np.asarray(x), dt).copy()
        shape = arr.shape
      hbm.append(Ref(f"in{i}", "any", dt, shape, (0,) * len(shape), arr))
    outs = []
    for j, (dt, shape) in enumerate(out_specs):
      arr = None if self.cost_mode else poison(shape, dt, self.rng)
      root = f"out{j}"
      if alias and j in alias:
        root, arr = f"in{alias[j]}", hbm[alias[j]].arr
      r = Ref(root, "any", dt, tuple(shape), (0,) * len(shape), arr)
      hbm.append(r)
      outs.append(r)
    n_in = len(reg_inputs)
    scratch = []
    vmem = 0
    for k in range(m.n_scratch):
      ty = types[ng + npf + nops + k]
      arr = None
      if not self.cost_mode:
        arr = poison(ty.shape, ty.dtype, self.rng)
      scratch.append(self.with_ids(
          Ref(f"scratch{k}", ty.space, ty.dtype, ty.shape, (0,) * len(ty.shape), arr)))
      if ty.space == "vmem":
        vmem += bytes_of(ty.dtype, ty.shape)
    # Window buffers: double-buffered by the pipeline.
    wins = []
    for p, (tf, wb) in enumerate(m.windows):
      if tf is None:
        wins.append(None)
        continue
      ty = types[ng + npf + p]
      space = ty.space or "vmem"
      wins.append({"tf": tf, "shape": tuple(ty.shape), "space": space,
                   "idx": None, "ref": None, "out": p >= n_in, "hbm": hbm[p]})
      if space == "vmem":
        vmem += 2 * bytes_of(ty.dtype, ty.shape)
    self.cost.vmem_bytes = vmem
    grid_iter = list(np.ndindex(*run_grid)) if run_grid else [()]
    for pid in grid_iter:
      before = self.cost.snap()
      args = list(pid) + pf_refs
      for p, w in enumerate(wins):
        if w is None:
          args.append(hbm[p])
          continue
        bidx = tuple(int(v) for v in self.run_func(w["tf"], list(pid) + pf_refs))
        if bidx != w["idx"]:
          if w["ref"] is not None and w["out"]:
            self.write_back(w)
          w["idx"] = bidx
          self.buffers = [b for b in self.buffers if b is not w["ref"]]
          w["ref"] = self.with_ids(self.fetch(w))
        args.append(w["ref"])
      args += scratch
      self.forget()
      self.env, self.ids = {}, {}
      self.live_vregs = {}
      self.step_peak_vreg = 0
      try:
        self.run_region(m.kernel.regions[0], args)
      except Return:
        pass
      after = self.cost.snap()
      self.cost.steps += 1
      step_rec = {k: after[k] - before[k] for k in Cost.KEYS}
      step_rec["peak_vreg_bytes"] = self.step_peak_vreg
      if self.step_peak_vreg > self.cost.peak_vreg_bytes:
        self.cost.peak_vreg_bytes = self.step_peak_vreg
      self.cost.per_step.append(step_rec)
      if self.dmas and self.cost_mode is False:
        pass  # DMAs may legally stay in flight across steps
    for w in wins:
      if w is not None and w["out"] and w["ref"] is not None:
        self.write_back(w)
    if self.dmas:
      raise SimError(f"{len(self.dmas)} DMA(s) still in flight when the kernel ended: "
                     f"{self.dmas[0]['line']}")
    if self.cost_mode:
      return None
    return [o.arr for o in outs]

  def window_slice(self, w):
    h = w["hbm"]
    sl = []
    for i, s, full in zip(w["idx"], w["shape"], h.shape):
      lo = i * s
      if lo < 0 or lo + s > full:
        raise SimError(f"block index {w['idx']} out of range for {h.root} {h.shape} "
                       f"blocks {w['shape']}")
      sl.append(slice(lo, lo + s))
    return tuple(sl)

  def fetch(self, w):
    h = w["hbm"]
    sl = self.window_slice(w)
    offs = tuple(s.start for s in sl)
    nbytes = bytes_of(h.dtype, w["shape"])
    if w["out"]:
      arr = None if self.cost_mode else poison(w["shape"], h.dtype, self.rng)
    else:
      self.cost.hbm_rd += nbytes
      arr = None if self.cost_mode else h.arr[sl].copy()
    return Ref(f"win:{h.root}", w.get("space", "vmem"), h.dtype, w["shape"], (0,) * len(offs), arr)

  def write_back(self, w):
    h = w["hbm"]
    sl = self.window_slice(w)
    self.cost.hbm_wr += bytes_of(h.dtype, w["shape"])
    if not self.cost_mode:
      h.arr[sl] = w["ref"].arr


def overlaps(a, b):
  if a.root != b.root:
    return False
  for oa, sa, ob, sb in zip(a.offs, a.ext, b.offs, b.ext):
    if oa + sa <= ob or ob + sb <= oa:
      return False
  return True


def load_module(path):
  return Module(to_generic(path))


def simulate(path_or_module, inputs, out_specs, seed=0, grid=None, alias=None, tpu=False):
  mod = path_or_module if isinstance(path_or_module, Module) else load_module(path_or_module)
  return Sim(mod, cost_mode=False, seed=seed, tpu=tpu).run(inputs, out_specs, grid=grid,
                                                           alias=alias)


def count(path_or_module, in_specs, out_specs, grid=None):
  """in_specs: (dtype, shape) per input. Returns the cost dict."""
  mod = path_or_module if isinstance(path_or_module, Module) else load_module(path_or_module)
  s = Sim(mod, cost_mode=True)
  s.run([tuple(sh) for _, sh in in_specs], out_specs, grid=grid)
  return s.cost.as_dict()


def parse_spec(s):
  dt, shape = s.split(":")
  return dt, tuple(int(d) for d in shape.split("x"))


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("module")
  ap.add_argument("--in", dest="ins", action="append", default=[],
                  help="input .npy (concrete) or dtype:AxB (with --cost)")
  ap.add_argument("--out", action="append", default=[], help="output dtype:AxB")
  ap.add_argument("--save", action="append", default=[], help="where to save outputs (.npy)")
  ap.add_argument("--cost", action="store_true")
  a = ap.parse_args()
  outs = [parse_spec(s) for s in a.out]
  try:
    if a.cost:
      c = count(a.module, [parse_spec(s) for s in a.ins], outs)
      c.pop("per_step")
      import json
      print(json.dumps(c))
      return
    res = simulate(a.module, [np.load(p) for p in a.ins], outs)
  except SimError as e:
    print(f"sim error: {e}", file=sys.stderr)
    sys.exit(2)
  except Unsupported as e:
    print(f"unsupported: {e}", file=sys.stderr)
    sys.exit(3)
  for r, p in zip(res, a.save):
    np.save(p, r)


if __name__ == "__main__":
  main()
