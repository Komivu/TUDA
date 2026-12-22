#!/usr/bin/env python3
"""Verify <tuda/ops/ops.h> kernels via tuda-cc + CPU Mosaic simulator."""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "compiler", "tuda-evolve"))

KERNEL_SRC = r"""
#include <tuda/tuda.h>
#include <tuda/ops/ops.h>
using namespace tuda;

TUDA_GLOBAL(grid<1>, semantics<parallel>)
void op_rms_norm(Window<VmemRef<float, 16, 128>, 0, 0> x,
                 Window<VmemRef<float, 16, 128>, 0, 0> out) {
  out.store(ops::rms_norm<16, 128>(x.load(), 1e-6f));
}

TUDA_GLOBAL(grid<1>, semantics<parallel>)
void op_swiglu(Window<VmemRef<float, 16, 128>, 0, 0> gate,
               Window<VmemRef<float, 16, 128>, 0, 0> up,
               Window<VmemRef<float, 16, 128>, 0, 0> out) {
  out.store(ops::swiglu(gate.load(), up.load()));
}

TUDA_GLOBAL(grid<1>, semantics<parallel>, scratch<3>)
void op_fa_step(Window<VmemRef<bf16, 128, 128>, 0, 0> q,
                Window<VmemRef<bf16, 128, 128>, 0, 0> k,
                Window<VmemRef<bf16, 128, 128>, 0, 0> v,
                Window<VmemRef<bf16, 128, 128>, 0, 0> o,
                VmemRef<float, 128, 128> m_s,
                VmemRef<float, 128, 128> l_s,
                VmemRef<float, 128, 128> acc_s) {
  m_s.store(full<float, 128, 128>(-1e30f));
  l_s.store(full<float, 128, 128>(0.0f));
  acc_s.store(full<float, 128, 128>(0.0f));
  auto qs = astype<bf16>(astype<float>(q.load()) * (ops::kLog2e * 0.08838834764831845f));
  ops::flash_attn_step_scratch<128, 128, 128, true, true>(
      m_s, l_s, acc_s, qs, k.load(), v.load());
  o.store(ops::flash_attn_finalize<128, 128>(acc_s.load(), l_s.load()));
}
"""


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--tuda-cc", required=True)
  ap.add_argument("--tpu-opt", required=True)
  args = ap.parse_args()
  os.environ["TUDA_TPU_OPT"] = args.tpu_opt
  import mosaic_sim as ms  # noqa: E402
  ms.TPU_OPT = args.tpu_opt

  rng = np.random.default_rng(0)
  with tempfile.TemporaryDirectory() as tmp:
    src = os.path.join(tmp, "ops_test.cpp")
    with open(src, "w") as f:
      f.write(KERNEL_SRC)

    def sim_kernel(name, inputs, out_specs):
      mlir = os.path.join(tmp, f"{name}.mosaic.mlir")
      subprocess.run([args.tuda_cc, src, "-k", name,
                      "-I", os.path.join(ROOT, "include"),
                      "--emit", "mosaic", "-o", mlir], check=True)
      return ms.simulate(mlir, inputs, out_specs)[0]

    # 1. rms_norm
    x = rng.standard_normal((16, 128)).astype(np.float32)
    got = sim_kernel("op_rms_norm", [x], [("f32", (16, 128))])
    ref = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    err = float(np.max(np.abs(got - ref)))
    assert err < 1e-4, f"rms_norm max_abs={err}"
    print(f"rms_norm max_abs={err:.2e}")

    # 2. swiglu
    gate = rng.standard_normal((16, 128)).astype(np.float32)
    up = rng.standard_normal((16, 128)).astype(np.float32)
    got = sim_kernel("op_swiglu", [gate, up], [("f32", (16, 128))])
    ref = (gate / (1.0 + np.exp(-gate))) * up
    err = float(np.max(np.abs(got - ref)))
    assert err < 1e-4, f"swiglu max_abs={err}"
    print(f"swiglu max_abs={err:.2e}")

    # 3. flash_attn_step_scratch (FastOnes + exp2)
    q = (rng.standard_normal((128, 128)).astype(np.float32) * 0.5)
    k = (rng.standard_normal((128, 128)).astype(np.float32) * 0.5)
    v = (rng.standard_normal((128, 128)).astype(np.float32) * 0.5)
    q_b = ms.to_bf16(q)
    k_b = ms.to_bf16(k)
    v_b = ms.to_bf16(v)
    got = sim_kernel("op_fa_step", [q_b, k_b, v_b], [("bf16", (128, 128))])
    s = (q_b * (1.0 / np.sqrt(128.0))) @ k_b.T
    s -= np.max(s, axis=-1, keepdims=True)
    p = np.exp(s)
    p /= np.sum(p, axis=-1, keepdims=True)
    ref = p @ v_b
    err = float(np.max(np.abs(got - ref)))
    assert err < 2e-2, f"flash_attn_step max_abs={err}"
    print(f"flash_attn_step max_abs={err:.2e}")
    print("PASS: tuda-cc.ops.cpu")


if __name__ == "__main__":
  main()
