"""Check full-array ABI diagnostics against real ClangIR and Mosaic output."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CC = None


class Signature(unittest.TestCase):
  def check(self, source, kernel, operands, results, error=None):
    with tempfile.TemporaryDirectory() as tmp:
      out = Path(tmp) / "kernel.mlir"
      cmd = [CC, ROOT / source, "-k", kernel, "-o", out]
      for flag, specs in (("--operand", operands), ("--result", results)):
        for spec in specs:
          cmd.extend([flag, spec])
      run = subprocess.run(cmd, capture_output=True, text=True)
      if error is None:
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("@tpu_custom_call", out.read_text())
      else:
        self.assertNotEqual(run.returncode, 0, cmd)
        self.assertIn(error, run.stderr)
        self.assertFalse(out.exists())

  def test_vector_add(self):
    t = "f32[32,128]"
    for operands, result, error in [
        ([t], t, "expected 3 tensors"),
        ([t, t, t], t, "expected 3 tensors"),
        ([t, "bf16[32,128]"], t, "element type f32"),
        ([t, t], "s32[32,128]", "element type f32"),
        ([t, t], "f32[4096]", "rank 2"),
        ([t, t], "f32[32,128,]", "bad tensor type")]:
      with self.subTest(error=error):
        self.check("examples/vector_add/vector_add_kernel.cpp", "vector_add", operands, [result], error)

  def test_grid_and_prefetch(self):
    src = "test/frontend/spelling_kernels.cpp"
    x, y = "f32[512,256]", "f32[256,512]"
    self.check(src, "dynamic_steps", ["s32[]", "s32[8]", x], [y])
    self.check(src, "dynamic_steps", ["s32[1]", "s32[8]", x], [y], "must be s32[]")
    self.check(src, "dynamic_steps", ["s32[]", "s32[4]", x], [y], "requires the full shape")

  def test_whole_array_and_scratch(self):
    src = "examples/dma/dma_kernel.cpp"
    self.check(src, "dma_copy", ["f32[32,128]"], ["f32[32,128]"])
    self.check(src, "dma_copy", ["f32[8,128]"], ["f32[32,128]"], "requires the full shape")

  def test_unsigned(self):
    self.check("examples/jax_ops/philox_kernel.cpp", "kernel", ["u32[1]", "u32[1,2]"], ["u32[256,256]"])

  def test_forwarded_alias(self):
    # Iteration i writes the input tile of i+1 if x and out alias. With
    # disjoint operands the compiler can pipeline the loop instead.
    with tempfile.TemporaryDirectory() as tmp:
      src = Path(tmp) / "shift.cpp"
      hdr = Path(tmp) / "shift.h"
      src.write_text("""
#include <tuda/tuda.h>
using namespace tuda;
using A = AnyRef<float, 136, 128>;
using B = VmemRef<float, 8, 128>;
TUDA_KERNEL("grid=none")
void shift(A x, A out) {
  run_scoped<B>([&](B b) {
    for (int i = 0; i < 16; ++i) {
      sync_copy(slice<8,128>(x, i * 8, 0), b);
      store(b, load(b) + 1.0f);
      sync_copy(b, slice<8,128>(out, (i + 1) * 8, 0));
    }
  });
}
""")
      cmd = [CC, src, "--kernel-opt", "2", "--emit", "mosaic", "-o", "-"]
      plain = subprocess.check_output(cmd, text=True)
      via_flag = subprocess.check_output(cmd + ["-Xpack", "--alias", "-Xpack", "0:0",
                                               "--operand", "f32[136,128]", "--result", "f32[136,128]",
                                               "--header", hdr], text=True)
      self.assertIn("int aliases[] = {0, 0}", hdr.read_text())
      src.write_text(src.read_text().replace('"grid=none"', '"grid=none", "alias=0:0"'))
      via_source = subprocess.check_output(cmd, text=True)
      self.assertEqual(via_flag, via_source)
      self.assertNotEqual(plain, via_source)


if __name__ == "__main__":
  CC = sys.argv.pop(1)
  unittest.main()
