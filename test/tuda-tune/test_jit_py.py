#!/usr/bin/env python3
"""CPU tests for engine/jit.py and engine/resolve_config.py."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "engine"))
import jit as tuda_jit  # noqa: E402
import resolve_config as rc  # noqa: E402

ARGS = argparse.Namespace(tuda_cc=None, cxx=None)


class ResolveConfigTests(unittest.TestCase):
  def test_precedence_and_derived(self):
    res = rc.resolve_zimage({"TUDA_DEVICE": "v6e"})
    self.assertEqual(res["rows"]["fa_q"], 2304)
    self.assertEqual(res["sh_vars"]["FA_ONES"], 1)
    # Explicit env override wins over preset default.
    res2 = rc.resolve_zimage({"TUDA_DEVICE": "v6e", "FA_BQ": "1536", "FA_BK": "1536", "GF_BN": "2560"})
    self.assertEqual(res2["rows"]["fa_q"], 1536)
    self.assertEqual(res2["ff13_block"], 2560)
    self.assertEqual(res2["kernels"]["attn"]["defines"]["FA_NQ"], "3")
    self.assertEqual(res2["kernels"]["gemm_ff13"]["defines"]["GM_NN"], "8")


class JitSessionTests(unittest.TestCase):
  def setUp(self):
    self.tmp = tempfile.mkdtemp(prefix="tuda-jit-py.")

  def tearDown(self):
    shutil.rmtree(self.tmp)

  def test_dependency_cache(self):
    tmp = Path(self.tmp)
    kernel, header, nested = tmp / "kernel.cpp", tmp / "user.h", tmp / "nested #1.h"
    kernel.write_text('#include "user.h"\n')
    header.write_text('#include "nested #1.h"\n')
    nested.write_text('#define COEFF 1\n')
    tool = tmp / "tpu-opt"
    tool.write_text("tool-v1")
    driver = tmp / "mock-tuda-cc"
    driver.write_text(f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv
pathlib.Path(args[args.index('-o')+1]).write_text(pathlib.Path({str(nested)!r}).read_text())
inputs = {{"headers": [{str(header)!r}, {str(nested)!r}], "tools": [{str(tool)!r}]}}
pathlib.Path(args[args.index('--write-config')+1]).write_text(json.dumps({{"cache_inputs": inputs}}))
""")
    driver.chmod(0o755)
    sess = tuda_jit.JitSession(cache_dir=self.tmp, tuda_cc=str(driver), autotune="off")

    def compile_one():
      return sess.compile_kernel(kernel, "k", [], [], include_dirs=[tmp])

    first = compile_one()
    self.assertFalse(first.cache_hit)
    self.assertTrue(compile_one().cache_hit)
    stamp = nested.stat()
    nested.write_text('#define COEFF 2\n')
    os.utime(nested, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    second = compile_one()
    self.assertNotEqual(first.cache_key, second.cache_key)
    self.assertFalse(second.cache_hit)
    self.assertIn("COEFF 2", second.stablehlo)
    self.assertTrue(compile_one().cache_hit)
    tool.write_text("tool-rebuilt")
    self.assertFalse(compile_one().cache_hit)
    self.assertTrue(compile_one().cache_hit)
    driver.write_text(driver.read_text() + "# new driver\n")
    self.assertFalse(compile_one().cache_hit)

  def test_bundle_dependencies(self):
    tmp = Path(self.tmp)
    dep = tmp / "extra.h"
    dep.write_text("before")
    (tmp / "bundle.cfg.json").write_text(json.dumps({
        "cache_inputs": {"headers": [str(dep)], "tools": []},
    }))
    graph = tmp / "step.mlir"
    graph.touch()
    (tmp / "h3_build.json").touch()
    tuda_jit._record_bundle_inputs(tmp, "h3")
    self.assertTrue(tuda_jit._bundle_ready(tmp, "h3", graph))
    dep.write_text("after")
    self.assertFalse(tuda_jit._bundle_ready(tmp, "h3", graph))
    with patch.dict(os.environ, TUDA_TUNE_DB=str(dep), TUDA_TUNE_DEVICE="TPU v6 lite"):
      session = tuda_jit.JitSession(self.tmp, autotune="off")
      self.assertNotIn("TUDA_TUNE_DB", session._bundle_environment())

  def test_attention_tunable_defaults_and_overrides(self):
    jit = Mock()
    for kind, knob in (("dense", "FA_BQ"), ("varlen", "VFA_BQ"),
                       ("routed", "RFA_BQ"), ("int8_pv", "IFA_BQ"),
                       ("nabla", "NFA_BLK"), ("dual_cross", "DCA_BQ"),
                       ("rope_half", "RA_BS")):
      tuda_jit.compile_attention_kernel(jit, kind)
      args = jit.compile_kernel.call_args.kwargs
      self.assertNotIn(knob, args["defines"])
      self.assertIn(knob, args["tune_defaults"])
      self.assertTrue(args["autotune_on_miss"])
      tuda_jit.compile_attention_kernel(jit, kind, block_q=512)
      args = jit.compile_kernel.call_args.kwargs
      self.assertEqual(args["defines"][knob], 512)
      self.assertFalse(args["autotune_on_miss"])
    tuda_jit.compile_attention_kernel(jit, "dense", exp2=False)
    self.assertEqual(jit.compile_kernel.call_args.kwargs["defines"]["FA_EXP2"], 0)
    for kind, dyn_count in (("varlen", 1), ("int8", 2), ("rope_half", 1)):
      tuda_jit.compile_attention_kernel(jit, kind, dyn=True, live=True)
      self.assertEqual(jit.compile_kernel.call_args.args[2].count("s32[]"), dyn_count)

  def test_fast_prune_and_cache_hit(self):
    if not ARGS.tuda_cc:
      self.skipTest("needs --tuda-cc")
    if importlib.util.find_spec("numpy") is None:
      self.skipTest("the cost model needs numpy")
    src = os.path.join(HERE, "tune_add_kernel.cpp")
    db = os.path.join(self.tmp, "db.json")
    fake = os.path.join(self.tmp, "fake.json")
    with open(fake, "w") as f:
      json.dump({"_device": "TPU v5 lite", "ADD_BM8": 2.0, "ADD_BM16": 0.9,
                 "ADD_BM32": 0.6, "ADD_BM64": 0.4}, f)
    sess = tuda_jit.JitSession(
        cache_dir=os.path.join(self.tmp, "cache"),
        tuda_cc=ARGS.tuda_cc,
        tune_db=db,
        device="TPU v5 lite",
        autotune="fast",
        fast_top_k=2,
        iters=2,
        finals=2,
        final_rounds=2,
        fake=fake,
    )
    k1 = sess.compile_kernel(
        src, "tune_add",
        tune_kernel="canonical_add",
        operands=["f32[64,128]", "f32[64,128]"],
        results=["f32[64,128]"],
        defines={"ADD_M": "64"},
    )
    self.assertFalse(k1.cache_hit)
    self.assertEqual(k1.kernels[0]["tune_source"], "tune_db")
    self.assertTrue(os.path.exists(db))
    with open(db) as f:
      e = json.load(f)["entries"][0]
    self.assertEqual(e["device"], "TPU v5 lite")
    self.assertNotIn("estimated", e)
    self.assertIn("ADD_BM", e["defines"])
    # Check pruned manifest exists and reduced candidate count to <= top_k + 1.
    auto_dirs = [d for d in os.listdir(sess.cache_dir) if d.startswith("autotune_")]
    self.assertEqual(len(auto_dirs), 1)
    m = json.loads((Path(sess.cache_dir) / auto_dirs[0] / "manifest.json").read_text())
    self.assertLessEqual(sum("file" in c for c in m["candidates"]), 3)
    self.assertTrue(os.path.exists(os.path.join(sess.cache_dir, auto_dirs[0], "manifest.full.json")))

    # Second call hits cache cleanly.
    k2 = sess.compile_kernel(
        src, "tune_add",
        tune_kernel="canonical_add",
        operands=["f32[64,128]", "f32[64,128]"],
        results=["f32[64,128]"],
        defines={"ADD_M": "64"},
    )
    self.assertTrue(k2.cache_hit)
    self.assertEqual(k2.cache_key, k1.cache_key)

  def test_fast_without_a_model(self):
    # A device the cost model does not know: every candidate is timed.
    with patch.object(tuda_jit.tt, "main", return_value=0) as main:
      with patch.object(tuda_jit.tt, "estimate", side_effect=tuda_jit.tt.TuneError("no model")):
        sess = tuda_jit.JitSession(cache_dir=self.tmp, tuda_cc="none", device="TPU v9",
                                   tune_db=os.path.join(self.tmp, "db.json"), autotune="fast")
        sess._run_autotune("k.cpp", "k", "k", [], [], {})
    self.assertEqual([c.args[0][0] for c in main.call_args_list], ["build", "run"])


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--tuda-cc")
  ap.add_argument("--cxx")
  ARGS, rest = ap.parse_known_args()
  unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
