"""CPU tests: the exported module must carry the TUDA call unchanged. No TPU or torch needed."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import tuda_torch

PACK = None


def pack(tmp, name, operands, results, *extra):
  path = os.path.join(tmp, name + ".stablehlo.mlir")
  with open(os.path.join(tmp, "body"), "wb") as f:
    f.write(b'ML\xefR"quoted" \\ body')
  flags = [x for o in operands for x in ("--operand", o)] + [x for r in results for x in ("--result", r)]
  subprocess.run([PACK, "--kernel-name", name, "--body", os.path.join(tmp, "body"), *flags, *extra, "-o", path],
                 check=True, stderr=subprocess.DEVNULL)
  return path


class Interop(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)

  def test_load(self):
    k = tuda_torch.load(pack(self.tmp.name, "norm", ["s32[]", "bf16[256,1536]", "f32[1,128]"], ["bf16[256,512]"] * 2))
    self.assertEqual(k.name, "norm")
    self.assertEqual(k.operands, (((), "int32"), ((256, 1536), "bfloat16"), ((1, 128), "float32")))
    self.assertEqual(k.results, (((256, 512), "bfloat16"),) * 2)
    self.assertIn("body", json.loads(k.backend_config)["custom_call_config"])
    with open(pack(self.tmp.name, "one", ["f32[8,128]"], ["f32[8,128]"])) as f:
      text = f.read()
    self.assertEqual(tuda_torch.load(text).name, "one")
    with self.assertRaisesRegex(ValueError, "found 0"):
      tuda_torch.load("module {\n // stablehlo\n}")
    line = next(l for l in text.split("\n") if "custom_call" in l)
    with self.assertRaisesRegex(ValueError, "found 2"):
      tuda_torch.load(text.replace(line, line + "\n" + line))
    with self.assertRaisesRegex(ValueError, "row-major"):
      tuda_torch.load(text.replace("dense<[1, 0]>", "dense<[0, 1]>"))

  @unittest.skipUnless(importlib.util.find_spec("jax"), "needs jax")
  def test_export(self):
    import jax
    import jax.numpy as jnp

    path = pack(self.tmp.name, "two", ["s32[]", "bf16[16,256]"], ["bf16[16,256]", "f32[16,128]"])
    kernel, fn = tuda_torch.load(path), tuda_torch.jax_fn(path)
    args = [jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((16, 256), jnp.bfloat16)]
    # The same options as torch.tpu.pallas.jax_op.
    exported = jax.export.export(jax.jit(fn), platforms=["tpu"],
                                 disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")])(*args)
    text = exported.mlir_module()
    body = json.loads(kernel.backend_config)["custom_call_config"]["body"]
    self.assertEqual((text.count("@tpu_custom_call"), text.count(body)), (1, 1))
    self.assertEqual([(a.shape, a.dtype.name) for a in exported.out_avals], list(kernel.results))
    with self.assertRaisesRegex(TypeError, "operand 1 is float32"):
      jax.eval_shape(fn, args[0], jax.ShapeDtypeStruct((16, 256), jnp.float32))
    with self.assertRaisesRegex(TypeError, "takes 2 operands"):
      jax.eval_shape(fn, args[0])


if __name__ == "__main__":
  PACK = sys.argv.pop(1)
  unittest.main()
