#!/usr/bin/env python3
"""The DB_DYN self-attention's masking, checked on the CPU.

  attn_dyn_cpu.py --tuda-cc PATH [--tpu-opt PATH]

Builds attn_self from dit_block_kernels.cpp at a small size (S = 512 rows,
2 heads of 128, q blocks of 256 and kv blocks of 128), once static and once
with -DDB_DYN=1 -DFA_KV_DYN=1, and runs both Mosaic modules here, op by op,
over their grids (test/fuzz/mosaic_interp.py plus the ops attention needs;
bf16 values are rounded to bf16 and held as float32).

For each token count n the dynamic kernel gets the grid extents
ceil(n / 256) and ceil(n / 128) and n itself (scalar prefetch), as
dit_block_graph's DB_DYN program gives them, and q, k and v hold NaN in every
row >= n (the rows a real run leaves unwritten). The first n rows of its
output must match attention over the first n tokens, and at n = S they must be
the static kernel's, bit for bit (the unmasked path is the same code).
"""
import argparse
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "test", "fuzz"))
import mosaic_interp as mi  # noqa: E402

S, H, D, BQ, BK = 512, 2, 128, 256, 128


def bf16(x):
  """Rounds float32 to the nearest bf16 (ties to even), kept as float32."""
  x = np.asarray(x, np.float32)
  b = x.view(np.uint32).astype(np.uint64)
  r = ((b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
  out = r.view(np.float32)
  return np.where(np.isnan(x), np.float32("nan"), out).astype(np.float32)


def vec_shape(line):
  m = re.search(r"-> vector<([\dx]+)x(f32|bf16|i1|i32)>", line)
  if not m:
    return None
  et = "f32" if m.group(2) == "bf16" else m.group(2)
  return tuple(int(d) for d in m.group(1).split("x")), et


mi.vec_shape = vec_shape


def const(op):
  m = re.search(r"value = dense<(0x[0-9A-Fa-f]+)> : vector<([\dx]+)xf32>", op.line)
  if m:
    v = np.uint32(int(m.group(1), 16)).view(np.float32)
    return np.full(tuple(int(d) for d in m.group(2).split("x")), v, np.float32)
  return mi.const(op)


class Interp(mi.Interp):
  def __init__(self, ops, bounds):
    super().__init__(ops, None, None)
    self.bounds = bounds

  def step(self, op):
    nm, o = op.name, [self.get(x) for x in op.operands]
    if nm == "arith.constant":
      vals = [const(op)]
    elif nm == "arith.extf":
      vals = [np.asarray(o[0], np.float32)]
    elif nm == "arith.truncf":
      vals = [bf16(o[0])]
    elif nm == "math.exp":
      with np.errstate(all="ignore"):
        vals = [np.exp(np.asarray(o[0], np.float32)).astype(np.float32)]
    elif nm == "tpu.reciprocal":
      with np.errstate(all="ignore"):
        vals = [(np.float32(1) / o[0]).astype(np.float32)]
    elif nm == "tpu.iota":
      shape, _ = vec_shape(op.line)
      dim = int(re.search(r"dimensions = array<i32: (\d+)>", op.line).group(1))
      vals = [np.broadcast_to(np.arange(shape[dim], dtype=np.int32).reshape(
          [-1 if i == dim else 1 for i in range(len(shape))]), shape).copy()]
    elif nm == "tpu.matmul":
      lhs, rhs, acc = o
      dn = re.search(r"dimension_numbers = #tpu.dot_dimension_numbers<\[(\d)\], \[(\d)\]", op.line)
      lc, rc = int(dn.group(1)), int(dn.group(2))
      a = lhs if lc == 1 else lhs.T
      b = rhs if rc == 0 else rhs.T
      with np.errstate(all="ignore"):
        vals = [(acc + a.astype(np.float32) @ b.astype(np.float32)).astype(np.float32)]
    elif nm == "vector.multi_reduction":
      x, acc = o
      dims = tuple(int(d) for d in re.search(r"reduction_dims = array<i64: ([\d, ]+)>", op.line).group(1).split(","))
      with np.errstate(all="ignore"):
        if "maximumf" in op.line:
          vals = [np.maximum(np.max(x, axis=dims), acc).astype(np.float32)]
        else:
          vals = [(np.sum(x, axis=dims, dtype=np.float32) + acc).astype(np.float32)]
    elif nm == "vector.shape_cast":
      shape, _ = vec_shape(op.line)
      vals = [o[0].reshape(shape)]
    elif nm == "vector.broadcast" and np.ndim(o[0]) > 0:
      shape, _ = vec_shape(op.line)
      vals = [np.broadcast_to(o[0], shape).copy()]
    elif nm == "tpu.iteration_bound":
      vals = [self.bounds[int(re.search(r"dim = (\d+)", op.line).group(1))]]
    elif nm == "memref.load":
      vals = [int(o[0][tuple(int(i) for i in o[1:])])]
    else:
      return super().step(op)
    for r, v in zip(op.results, vals):
      self.env[r] = v
    return None


def run(module, extents, prefetch, inputs, out_shape):
  """Runs the kernel over its grid. module: (pretty, generic) text; extents:
  values of the "?" bounds in order; prefetch: the scalar-prefetch arrays;
  inputs: full arrays."""
  pretty, text = module
  ops = mi.parse(text)
  funcs = {re.search(r'sym_name = "(\w+)"', f.line).group(1): f
           for f in ops[0].regions[0].ops if f.name == "func.func"}
  head = next(l for l in pretty.splitlines() if "window_params" in l)
  kname = re.search(r"func.func @(\w+)", head).group(1)
  kern = funcs[kname]
  bounds = [int(b) for b in re.search(r"iteration_bounds = array<i64: ([-\d, ]+)>",
                                      head).group(1).split(",")]
  ext = iter(extents)
  bounds = [next(ext) if b < 0 else b for b in bounds]
  wins = re.findall(r"transform_indices = @(\w+), window_bounds = array<i64: (\d+), (\d+)>",
                    head)
  nscratch = int(re.search(r"scratch_operands = (\d+)", head).group(1))
  sig = kern.line[kern.line.index("function_type"):]
  mems = re.findall(r"memref<([\dx]+)x(f32|bf16|i32)", sig)
  scratch = [np.full(tuple(int(d) for d in m[0].split("x")), np.nan, np.float32)
             for m in mems[len(mems) - nscratch:]]
  out = np.full(out_shape, np.nan, np.float32)
  oblk, oidx = None, None

  def block_index(name, pid):
    it = Interp(ops, bounds)
    _, r = it.run_region(funcs[name].regions[0], list(pid) + list(prefetch))
    return [int(x) for x in r]

  def flush():
    if oblk is not None:
      (bm, bn), (i, j) = oidx
      out[i * bm:(i + 1) * bm, j * bn:(j + 1) * bn] = oblk

  for pid in np.ndindex(*bounds):
    blocks = []
    for k, (name, bm, bn) in enumerate(wins):
      bm, bn = int(bm), int(bn)
      i, j = block_index(name, pid)
      if k < len(inputs):
        blocks.append(inputs[k][i * bm:(i + 1) * bm, j * bn:(j + 1) * bn].copy())
      else:  # the output window: Mosaic writes it back when its index moves
        if oidx != ((bm, bn), (i, j)):
          flush()
          oblk, oidx = np.full((bm, bn), np.nan, np.float32), ((bm, bn), (i, j))
        blocks.append(oblk)
    Interp(ops, bounds).run_region(kern.regions[0],
                                   list(pid) + list(prefetch) + blocks + scratch)
  flush()
  return out


def build(tuda_cc, tpu_opt, dyn, work):
  defs = [f"-DDB_S={S}", f"-DDB_H={H}", f"-DDB_NS={S // 256}", "-DFA_NAME=attn_self",
          f"-DFA_SKV={S}", f"-DFA_BQ={BQ}", f"-DFA_BK={BK}", f"-DFA_NQ={S // BQ}",
          f"-DFA_NK={S // BK}", f"-DFA_VOFF={2 * H}"]
  ops = [f"bf16[{S},{H * D}]", f"bf16[{S},{H * D}]", f"bf16[{S},{3 * H * D}]"]
  if dyn:
    defs += ["-DDB_DYN=1", "-DFA_KV_DYN=1"]
    ops = ["s32[]", "s32[]", "s32[1]"] + ops
  out = os.path.join(work, f"attn_{int(dyn)}.mlir")
  cmd = [tuda_cc, os.path.join(HERE, "dit_block_kernels.cpp"), "-I", os.path.join(ROOT, "include")]
  cmd += defs + ["-k", "attn_self"]
  for x in ops:
    cmd += ["--operand", x]
  cmd += ["--result", f"bf16[{S},{H * D}]", "--emit", "mosaic", "-o", out]
  subprocess.run(cmd, check=True, cwd=ROOT)
  generic = subprocess.run([tpu_opt, out, "--mlir-print-op-generic"], check=True,
                           capture_output=True, text=True).stdout
  return open(out).read(), generic


def reference(q, k, v, n):
  out = np.zeros((n, H * D))
  for h in range(H):
    qh = q[:n, h * D:(h + 1) * D].astype(np.float64)
    kh = k[:n, h * D:(h + 1) * D].astype(np.float64)
    vh = v[:n, (2 * H + h) * D:(2 * H + h + 1) * D].astype(np.float64)
    s = qh @ kh.T / math.sqrt(D)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    out[:, h * D:(h + 1) * D] = (p / p.sum(axis=1, keepdims=True)) @ vh
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tuda-cc", required=True)
  ap.add_argument("--tpu-opt", default=os.path.join(ROOT, "build/compiler/tpu-opt/tpu-opt"))
  ap.add_argument("--n", default="1,100,128,129,255,256,300,511,512")
  args = ap.parse_args()
  rng = np.random.default_rng(0)
  q = bf16(rng.standard_normal((S, H * D)))
  k = bf16(rng.standard_normal((S, H * D)))
  qkv = bf16(rng.standard_normal((S, 3 * H * D)))
  with tempfile.TemporaryDirectory() as work:
    static = build(args.tuda_cc, args.tpu_opt, False, work)
    dyn = build(args.tuda_cc, args.tpu_opt, True, work)
  out_static = run(static, [], [], [q, k, qkv], (S, H * D))
  ok = True
  for n in (int(x) for x in args.n.split(",")):
    qn, kn, vn = q.copy(), k.copy(), qkv.copy()
    qn[n:], kn[n:], vn[n:] = np.nan, np.nan, np.nan
    pf = [np.array([n], np.int32)]
    out = run(dyn, [-(-n // BQ), -(-n // BK)], pf, [qn, kn, vn], (S, H * D))
    err = float(np.max(np.abs(out[:n] - reference(q, k, qkv, n))))
    good = np.all(np.isfinite(out[:n])) and err < 2e-2
    line = f"n={n}: max |err| {err:.2e} vs attention over {n} tokens"
    if n == S:
      same = np.array_equal(out, out_static)
      line += f", {'same bits as' if same else 'DIFFERS from'} the static kernel"
      good = good and same
    print(line + ("" if good else "  FAIL"))
    ok = ok and good
  print("PASS" if ok else "FAIL")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
