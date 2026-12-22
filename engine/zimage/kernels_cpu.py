#!/usr/bin/env python3
"""The Z-Image kernels' arithmetic, checked on the CPU.

  kernels_cpu.py --tuda-cc PATH [--tpu-opt PATH]

Builds the kernels of zimage_kernels.cpp (rms_mod, res_norm_mod, res_norm,
qk_headnorm_rope, merge_rows) and the SwiGLU GEMM epilogue of
../w8a8_convrot_gemm_kernel.cpp at a small size (2 heads of 128, buckets of
512 rows in blocks of 256), all with run-time row grids, and runs their
Mosaic modules here op by op over the grid (../block/attn_dyn_cpu.py's
interpreter plus the ops these kernels need). Each result is compared with
numpy doing the same math with the same bf16 roundings (zimage_ref's layer
math, which check_diffusers.py ties to diffusers), for a token count n < S:
the used rows must match and the rows past n must stay unwritten.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "engine", "block"))
import attn_dyn_cpu as ad  # noqa: E402

mi = ad.mi
bf16 = ad.bf16
S, H, D, BS = 512, 2, 128, 256
C = H * D
EPS = 1e-5


def vec_shape(line):
  m = re.search(r"-> vector<([\dx]+)x(f32|bf16|i1|i32|i8)>", line)
  if not m:
    return None
  et = {"bf16": "f32", "i8": "i32"}.get(m.group(2), m.group(2))
  return tuple(int(d) for d in m.group(1).split("x")), et


mi.vec_shape = vec_shape
ad.vec_shape = vec_shape


class Interp(ad.Interp):
  def step(self, op):
    nm, o = op.name, [self.get(x) for x in op.operands]
    if nm == "math.rsqrt":
      with np.errstate(all="ignore"):
        vals = [(1.0 / np.sqrt(np.asarray(o[0], np.float64))).astype(np.float32)]
    elif nm == "math.roundeven":
      vals = [np.round(o[0]).astype(np.float32)]  # numpy rounds half to even
    elif nm == "arith.fptosi":
      vals = [np.trunc(o[0]).astype(np.int32)]
    elif nm == "arith.trunci":
      x = o[0]
      vals = [int(x) if np.ndim(x) == 0 else x.astype(np.int8).astype(np.int32)]
    elif nm == "tpu.dynamic_rotate":
      dim = int(re.search(r"dimension = (\d+)", op.line).group(1))
      vals = [np.roll(o[0], int(o[1]), axis=dim)]
    elif nm == "vector.extract_strided_slice":
      off = [int(x) for x in re.search(r"offsets = \[([\d, ]+)\]", op.line).group(1).split(",")]
      sz = [int(x) for x in re.search(r"sizes = \[([\d, ]+)\]", op.line).group(1).split(",")]
      vals = [o[0][tuple(slice(a, a + b) for a, b in zip(off, sz))].copy()]
    else:
      return super().step(op)
    for r, v in zip(op.results, vals):
      self.env[r] = v
    return None


def run(module, extents, prefetch, inputs, out_shapes):
  """Runs a kernel over its grid; like ad.run, with several outputs and i8
  memrefs. Outputs start as NaN, so rows no grid step wrote stay NaN."""
  pretty, text = module
  ops = mi.parse(text)
  funcs = {re.search(r'sym_name = "(\w+)"', f.line).group(1): f
           for f in ops[0].regions[0].ops if f.name == "func.func"}
  head = next(l for l in pretty.splitlines() if "window_params" in l)
  kern = funcs[re.search(r"func.func @(\w+)", head).group(1)]
  bounds = [int(b) for b in re.search(r"iteration_bounds = array<i64: ([-\d, ]+)>",
                                      head).group(1).split(",")]
  ext = iter(extents)
  bounds = [next(ext) if b < 0 else b for b in bounds]
  wins = re.findall(r"transform_indices = @(\w+), window_bounds = array<i64: (\d+), (\d+)>",
                    head)
  nscratch = int(re.search(r"scratch_operands = (\d+)", head).group(1))
  sig = kern.line[kern.line.index("function_type"):]
  mems = re.findall(r"memref<([\dx]+)x(f32|bf16|i32|i8)", sig)
  scratch = [np.full(tuple(int(d) for d in m[0].split("x")), np.nan, np.float32)
             for m in mems[len(mems) - nscratch:]] if nscratch else []
  outs = [np.full(s, np.nan, np.float32) for s in out_shapes]
  cur = [None] * len(outs)  # per output: (block, (bm, bn), (i, j))

  def block_index(name, pid):
    _, r = Interp(ops, bounds).run_region(funcs[name].regions[0], list(pid) + list(prefetch))
    return [int(x) for x in r]

  def flush(k):
    if cur[k] is not None:
      blk, (bm, bn), (i, j) = cur[k]
      outs[k][i * bm:(i + 1) * bm, j * bn:(j + 1) * bn] = blk

  for pid in np.ndindex(*bounds):
    blocks = []
    for k, (name, bm, bn) in enumerate(wins):
      bm, bn = int(bm), int(bn)
      i, j = block_index(name, pid)
      if k < len(inputs):
        blocks.append(inputs[k][i * bm:(i + 1) * bm, j * bn:(j + 1) * bn].copy())
      else:
        ko = k - len(inputs)
        if cur[ko] is None or cur[ko][2] != (i, j):
          flush(ko)
          cur[ko] = (np.full((bm, bn), np.nan, np.float32), (bm, bn), (i, j))
        blocks.append(cur[ko][0])
    Interp(ops, bounds).run_region(kern.regions[0],
                                   list(pid) + list(prefetch) + blocks + scratch)
  for k in range(len(outs)):
    flush(k)
  return outs


def build(args, work, src, kernel, defs, operands, results):
  out = os.path.join(work, kernel + ".mlir")
  cmd = [args.tuda_cc, src, "-I", os.path.join(ROOT, "include")] + defs + ["-k", kernel]
  for x in operands:
    cmd += ["--operand", x]
  for x in results:
    cmd += ["--result", x]
  subprocess.run(cmd + ["--emit", "mosaic", "-o", out], check=True, cwd=ROOT)
  generic = subprocess.run([args.tpu_opt, out, "--mlir-print-op-generic"], check=True,
                           capture_output=True, text=True).stdout
  return open(out).read(), generic


# numpy versions of the kernels' math (float32 with bf16 roundings).
def rms_c(x):
  inv = 1.0 / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1, keepdims=True) + EPS)
  return bf16(x * inv.astype(np.float32))


def ref_rms_mod(x, a):
  return bf16(rms_c(x) * a)


def ref_res(x, y, gw):
  return bf16(x + bf16(rms_c(y) * gw))


def ref_headnorm_rope(t, w, cos, sin):
  out = np.zeros((t.shape[0], C), np.float32)
  for h in range(H):
    n = bf16(rms_c_d(t[:, h * D:(h + 1) * D]) * w)
    sw = n.reshape(-1, D // 2, 2)[:, :, ::-1].reshape(-1, D)
    out[:, h * D:(h + 1) * D] = bf16(n * cos + sw * sin)
  return out


def rms_c_d(x):
  inv = 1.0 / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1, keepdims=True) + EPS)
  return bf16(x * inv.astype(np.float32))


def hadamard(n=256):
  h = np.array([[1.0]])
  while h.shape[0] < n:
    h = np.block([[h, h], [h, -h]])
  return (h / np.sqrt(n)).astype(np.float32)


def ref_gemm_swiglu(x, wq, ws, had, bn):
  K = x.shape[1]
  hf = had.astype(np.float64)
  r = np.concatenate([x[:, g:g + 256].astype(np.float64) @ hf for g in range(0, K, 256)], 1)
  amax = np.maximum(np.abs(r).max(1, keepdims=True), 1e-12)
  xq = np.round(r * (127.0 / amax))
  y = (xq @ wq.T.astype(np.float64)) * (amax / 127.0) * ws
  t = bf16(y.astype(np.float32))
  outs = []
  for j in range(0, wq.shape[0], bn):
    a, b = t[:, j:j + bn // 2], t[:, j + bn // 2:j + bn]
    s = bf16(a / (1.0 + np.exp(-a.astype(np.float64))).astype(np.float32))
    outs.append(bf16(s * b))
  return np.concatenate(outs, 1)


def check(name, got, want, n, tol):
  err = float(np.max(np.abs(got[:n] - want[:n]) / (np.abs(want[:n]) + 1e-2)))
  ok = np.all(np.isfinite(got[:n])) and err <= tol
  unwritten = np.all(np.isnan(got[-(-n // BS) * BS:]))
  print(f"{name}: n={n} max rel err {err:.2e}{'' if unwritten else ', wrote rows past n'}"
        f"{'' if ok and unwritten else '  FAIL'}")
  return ok and unwritten


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tuda-cc", required=True)
  ap.add_argument("--tpu-opt", default=os.path.join(ROOT, "build/compiler/tpu-opt/tpu-opt"))
  args = ap.parse_args()
  rng = np.random.default_rng(0)
  src = os.path.join(HERE, "zimage_kernels.cpp")
  defs = [f"-DZI_S={S}", f"-DZI_H={H}", f"-DZI_BS={BS}", f"-DZI_NS={S // BS}"]
  row = f"bf16[{S},{C}]"
  vec = f"f32[1,{C}]"
  n, n_img = 300, 200
  ext = [-(-n // BS)]
  x = bf16(rng.standard_normal((S, C)) * 3)
  y = bf16(rng.standard_normal((S, C)))
  a = (1 + 0.3 * rng.standard_normal((1, C))).astype(np.float32)
  gw = (0.5 * rng.standard_normal((1, C))).astype(np.float32)
  qkv = bf16(rng.standard_normal((S, 3 * C)) * 2)
  wq = (1 + 0.2 * rng.standard_normal((1, D))).astype(np.float32)
  wk = (1 + 0.2 * rng.standard_normal((1, D))).astype(np.float32)
  ang = rng.uniform(-3, 3, (S, D // 2))
  cos = np.repeat(np.cos(ang), 2, 1).astype(np.float32)
  sin = np.stack([-np.sin(ang), np.sin(ang)], 2).reshape(S, D).astype(np.float32)
  nanpad = lambda t: np.where(np.arange(S)[:, None] < n, t, np.nan).astype(np.float32)
  ok = True
  with tempfile.TemporaryDirectory() as work:
    m = build(args, work, src, "rms_mod", defs, ["s32[]", row, vec], [row])
    (got,) = run(m, ext, [], [nanpad(x), a], [(S, C)])
    ok &= check("rms_mod", got, ref_rms_mod(x, a), n, 1e-2)

    m = build(args, work, src, "res_norm_mod", defs, ["s32[]", row, row, vec, vec], [row, row])
    gx, gm = run(m, ext, [], [nanpad(x), nanpad(y), gw, a], [(S, C), (S, C)])
    xn = ref_res(x, y, gw)
    ok &= check("res_norm_mod x", gx, xn, n, 1e-2)
    ok &= check("res_norm_mod m", gm, ref_rms_mod(xn, a), n, 1e-2)

    m = build(args, work, src, "res_norm", defs, ["s32[]", row, row, vec], [row])
    (gx,) = run(m, ext, [], [nanpad(x), nanpad(y), gw], [(S, C)])
    ok &= check("res_norm", gx, xn, n, 1e-2)

    m = build(args, work, src, "qk_headnorm_rope", defs,
              ["s32[]", f"bf16[{S},{3 * C}]", f"bf16[{S},{3 * C}]", f"f32[1,{D}]",
               f"f32[1,{D}]", f"f32[{S},{D}]", f"f32[{S},{D}]"], [row, row])
    gq, gk = run(m, ext, [], [nanpad(qkv), nanpad(qkv), wq, wk, cos, sin], [(S, C), (S, C)])
    ok &= check("qk_headnorm_rope q", gq, ref_headnorm_rope(qkv[:, :C], wq, cos, sin), n, 2e-2)
    ok &= check("qk_headnorm_rope k", gk, ref_headnorm_rope(qkv[:, C:2 * C], wk, cos, sin), n,
                2e-2)

    m = build(args, work, src, "merge_rows", defs, ["s32[]", "s32[1]", row, row], [row])
    xi = np.where(np.arange(S)[:, None] < n_img, x, np.nan).astype(np.float32)
    capn = np.where(np.arange(S)[:, None] >= n_img, y, np.nan).astype(np.float32)
    (got,) = run(m, ext, [np.array([n_img], np.int32)], [xi, nanpad(capn)], [(S, C)])
    want = np.where(np.arange(S)[:, None] < n_img, x, y)
    ok &= check("merge_rows", got, want, n, 0.0)

    # The SwiGLU GEMM: M = S rows (run-time row blocks), K = 512, N = 1024
    # interleaved w1 / w3 rows in blocks of 512, output 512 wide.
    K, N, BN, BM = 512, 1024, 512, 256
    gdefs = ["-DGM_NAME=g3", "-DGM_DYN=1", f"-DGM_M={S}", f"-DGM_K={K}", f"-DGM_N={N}",
             f"-DGM_BM={BM}", f"-DGM_BN={BN}", f"-DGM_NM={S // BM}", f"-DGM_NN={N // BN}",
             f"-DGM_KC={K}", "-DGM_NBUF=0", "-DGM_BIAS=0", "-DGM_EPI=3"]
    m = build(args, work, os.path.join(ROOT, "engine/w8a8_convrot_gemm_kernel.cpp"),
              "g3", gdefs, ["s32[]", f"bf16[{S},{K}]", f"s8[{N},{K}]", f"f32[1,{N}]",
                            "bf16[256,256]"], [f"bf16[{S},{N // 2}]"])
    xg = bf16(rng.standard_normal((S, K)))
    wg = rng.integers(-127, 128, (N, K)).astype(np.float32)
    sg = (rng.uniform(0.5, 1.5, (1, N)) / (127 * np.sqrt(K))).astype(np.float32)
    had = bf16(hadamard())
    (got,) = run(m, [-(-n // BM)], [], [nanpad(np.pad(xg, ((0, 0), (0, 0)))), wg, sg, had],
                 [(S, N // 2)])
    want = ref_gemm_swiglu(xg, wg, sg, had, BN)
    ok &= check("gemm swiglu", got, want, n, 3e-2)
    # The butterfly rotation (GM_ROT=1, ZI_ROT=1): the same bits for the
    # Sylvester h, so it must match the GM_ROT=0 kernel exactly.
    m = build(args, work, os.path.join(ROOT, "engine/w8a8_convrot_gemm_kernel.cpp"),
              "g3", gdefs + ["-DGM_ROT=1"], ["s32[]", f"bf16[{S},{K}]", f"s8[{N},{K}]",
                                             f"f32[1,{N}]", "bf16[256,256]"],
              [f"bf16[{S},{N // 2}]"])
    (got1,) = run(m, [-(-n // BM)], [], [nanpad(xg), wg, sg, had], [(S, N // 2)])
    ok &= check("gemm swiglu butterfly", got1, want, n, 3e-2)
    same = np.array_equal(got1[:n], got[:n])
    print(f"gemm swiglu butterfly vs 256-wide: {'identical' if same else 'DIFFERENT  FAIL'}")
    ok &= same
  print("PASS" if ok else "FAIL")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
