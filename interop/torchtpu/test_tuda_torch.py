"""CPU tests: the exported module must carry the TUDA call unchanged. No TPU or torch needed."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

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

  def test_versioned_name(self):
    path = pack(self.tmp.name, "specialized", ["f32[8,128]"], ["f32[8,128]"])
    k = tuda_torch.load(path)
    name = k.versioned_name()
    self.assertTrue(name.startswith("tuda::specialized__jax_"))
    self.assertEqual(tuda_torch.load(Path(path).read_text()).versioned_name(), name)
    self.assertNotEqual(k.versioned_name(backend="stablehlo"), name)
    self.assertTrue(k.versioned_name("ops::custom").startswith("ops::custom__jax_"))
    # Same name, signature and file, different compiled module.
    replaced = pack(self.tmp.name, "specialized", ["f32[8,128]"], ["f32[8,128]"],
                    "--vmem-limit-bytes", "33554432")
    self.assertNotEqual(tuda_torch.load(replaced).versioned_name(), name)

  def test_purity(self):
    for extra, message in [
        (["--alias", "0:0"], "aliasing"), (["--has-side-effect"], "side-effect"),
        (["--collective-id", "0"], "collective"), (["--has-communication"], "collective")]:
      with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, message):
        tuda_torch.load(pack(self.tmp.name, "bad", ["f32[8,128]"], ["f32[8,128]"], *extra))

  def test_wrapper_contract(self):
    path = Path(pack(self.tmp.name, "pair", ["f32[8,128]"] * 2, ["f32[8,128]"] * 2,
                     "--kernel-metadata", '{"note":"has_side_effect = true"}'))
    text = path.read_text()
    self.assertEqual(tuda_torch.load(path).stablehlo, text)
    for before, after in [
        ("(%arg0, %arg1)", "(%arg1, %arg0)"),
        ("return %0#0, %0#1", "return %0#1, %0#0"),
        ("return %0#0", "%1 = stablehlo.negate %arg0 : tensor<8x128xf32>\n    return %0#0"),
        ("tensor<8x128xf32>", "tensor<?x128xf32>"),
        ("dense<[1, 0]>", "dense<[1, 1]>"),
        ("tensor<2xindex>", "tensor<3xindex>"),
        ("api_version = 1", "api_version = 2"),
        ("custom_call_config", "other_config"),
        ("body", "not_body")]:
      with self.subTest(before=before), self.assertRaises(ValueError):
        tuda_torch.load(text.replace(before, after))

  @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
  def test_direct_meta(self):
    import torch
    path = pack(self.tmp.name, "dual", ["s32[]", "bf16[16,256]"], ["bf16[16,256]", "f32[16,128]"])
    registry = mock.Mock()
    with mock.patch.dict(sys.modules, {"torch_tpu._internal.pallas": SimpleNamespace(tpu_torch_pallas=registry)}):
      op = tuda_torch.torch_op(path, "tuda_test::dual", backend="stablehlo")
      with self.assertRaisesRegex(ValueError, "already exists"):
        tuda_torch.torch_op(path, "tuda_test::dual", backend="stablehlo")
    registry.register_custom_kernel.assert_called_once()
    self.assertEqual(registry.register_custom_kernel.call_args.kwargs["serialized_mlir_module"],
                     Path(path).read_text())
    n = torch.empty((), dtype=torch.int32, device="meta")
    x = torch.empty((16, 256), dtype=torch.bfloat16, device="meta")
    a, b = op(n, x)
    self.assertEqual((a.shape, a.dtype), (x.shape, x.dtype))
    self.assertEqual((b.shape, b.dtype), ((16, 128), torch.float32))
    with self.assertRaisesRegex(TypeError, "operand 1"):
      op(n, x.float())
    with self.assertRaisesRegex(TypeError, "operand 1"):
      op(n, x[:8])
    with self.assertRaisesRegex(ValueError, "requires TPU"):
      op(torch.tensor(3), torch.ones(16, 256))
    registry.call_custom_kernel.assert_not_called()

  @unittest.skipUnless(importlib.util.find_spec("jax"), "needs jax")
  def test_fp8(self):
    import jax
    import jax.numpy as jnp

    path = pack(self.tmp.name, "convert", ["f8e4m3fn[32,128]"], ["f8e5m2[32,128]"])
    fn = tuda_torch.jax_fn(path)
    x = jax.ShapeDtypeStruct((32, 128), jnp.float8_e4m3fn)
    exported = jax.export.export(jax.jit(fn), platforms=["tpu"],
                                 disabled_checks=[jax.export.DisabledSafetyCheck.custom_call("ALL")])(x)
    self.assertEqual(exported.out_avals[0].dtype.name, "float8_e5m2")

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
