#!/usr/bin/env python3
"""Tests of compiler/tuda-tune/tuda_tune.py without a TPU.

  test_tuda_tune.py                 the evaluator, declarations, enumeration
  test_tuda_tune.py --tuda-cc PATH  also build test/tuda-tune/tune_add_kernel.cpp,
                                    run it on the fake TPU (crash, resume,
                                    hang, wrong output, compile error), pick,
                                    and check tuda-cc --tune-db against a
                                    direct compile
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TOOL = os.path.join(ROOT, "compiler", "tuda-tune", "tuda_tune.py")
sys.path.insert(0, os.path.dirname(TOOL))
import tuda_tune as tt  # noqa: E402

ARGS = argparse.Namespace(tuda_cc=None, cxx=None)


class Evaluate(unittest.TestCase):
  def ev(self, text, **env):
    return tt.evaluate(text, env)

  def test_arithmetic(self):
    self.assertEqual(self.ev("1 + 2 * 3"), 7)
    self.assertEqual(self.ev("(1 + 2) * 3"), 9)
    self.assertEqual(self.ev("1 << 4 >> 2"), 4)
    self.assertEqual(self.ev("-7 / 2"), -3)  # C truncation
    self.assertEqual(self.ev("-7 % 2"), -1)
    self.assertEqual(self.ev("4096u / 512"), 8)

  def test_logic(self):
    self.assertEqual(self.ev("1 < 2 && 3 >= 3"), 1)
    self.assertEqual(self.ev("!0 || 0"), 1)
    self.assertEqual(self.ev("5 & 3 | 8 ^ 1"), 1 | (8 ^ 1))
    self.assertEqual(self.ev("A == 0 ? 2 : A", A=0), 2)
    self.assertEqual(self.ev("A == 0 ? 2 : A", A=4), 4)
    self.assertEqual(self.ev("A ? B ? 1 : 2 : 3", A=1, B=0), 2)

  def test_names_and_errors(self):
    self.assertEqual(self.ev("S % BQ == 0", S=4096, BQ=768), 0)
    with self.assertRaisesRegex(tt.TuneError, "unknown name X"):
      self.ev("X + 1")
    with self.assertRaisesRegex(tt.TuneError, "division by zero"):
      self.ev("1 / 0")
    with self.assertRaisesRegex(tt.TuneError, "trailing"):
      self.ev("1 2")


class Declarations(unittest.TestCase):
  def test_parse_and_enumerate(self):
    text = ('int a; tuda_tune_marker("tunable", "BQ", "256, 512, (1 << 10), 512");\n'
            'tuda_tune_marker("tunable", "BK", "512, 1024");\n'
            'tuda_tune_marker("require", "", "S % BQ == 0 && BQ * BK <= LIMIT");\n'
            'tuda_tune_marker("set", "NQ", "S / BQ");\n')
    tun, sets, req = tt.parse_declarations(text)
    self.assertEqual(tun, {"BQ": ["256", "512", "(1 << 10)", "512"], "BK": ["512", "1024"]})
    self.assertEqual(sets, [("NQ", "S / BQ")])
    cands, dropped = tt.enumerate_candidates(tun, sets, req, {"S": 2048, "LIMIT": 512 * 1024})
    ids = [tt.candidate_id(c, tun) for c in cands]
    # 3 distinct BQ x 2 BK = 6; BQ1024 x BK1024 is over LIMIT.
    self.assertEqual(ids, ["BQ256_BK512", "BQ256_BK1024", "BQ512_BK512",
                           "BQ512_BK1024", "BQ1024_BK512"])
    self.assertEqual(dropped, 1)
    self.assertEqual(cands[-1], {"BQ": 1024, "BK": 512, "NQ": 2})

  def test_index_operands(self):
    d = tt.parse_declarations('tuda_tune_marker("tunable", "B", "8");'
                              'tuda_tune_marker("index", "k", "DYN + 1, ROWS")')
    self.assertEqual(tuple(d), ({"B": ["8"]}, [], []))
    self.assertEqual(d.indices, [("k", "DYN + 1", "ROWS")])
    # A model kernel declares its own; the tuner knows no model.
    src = os.path.join(ROOT, "engine", "h3", "h3_kernels.cpp")
    d = tt.read_declarations(ARGS.cxx, src, [os.path.join(ROOT, "include")], {})
    self.assertEqual([k for k, _, _ in d.indices], ["h3_rms_mod"])

  def test_division_by_zero_drops(self):
    cands, dropped = tt.enumerate_candidates(
        {"B": ["0", "2"]}, [("N", "8 / B")], [], {})
    self.assertEqual(cands, [{"B": 2, "N": 4}])
    self.assertEqual(dropped, 1)

  def test_twice(self):
    with self.assertRaisesRegex(tt.TuneError, "declared twice"):
      tt.parse_declarations('tuda_tune_marker("tunable", "A", "1")'
                            'tuda_tune_marker("tunable", "A", "2")')

  def test_key(self):
    self.assertEqual(tt.problem_key("k", ["f32[8,128]"], ["f32[8,128]"], {"S": "2", "B": "1"}),
                     "k|f32[8,128]->f32[8,128]|B=1,S=2")

  def test_workloads(self):
    w1 = tt.parse_workload("1024*0.7:4160,0=(4160+BM-1)/BM,1=4160")
    w2 = tt.parse_workload("512*0.3:1088,0=(1088+BM-1)/BM,1=1088")
    ev = tt.eval_workloads([w1, w2], {"BM": 384})
    self.assertEqual(ev[0], {"name": "1024", "weight": 0.7, "active_rows": 4160,
                             "scalars": {"0": 11, "1": 4160}})
    self.assertEqual(ev[1], {"name": "512", "weight": 0.3, "active_rows": 1088,
                             "scalars": {"0": 3, "1": 1088}})


class AttentionLayouts(unittest.TestCase):
  def test_fixed_abi_tiles(self):
    with open(os.path.join(os.path.dirname(TOOL), "specs", "fa_advanced.json")) as f:
      specs = {k["id"]: k for k in json.load(f)["kernels"]}
    for name, expected in [
        ("int8_fa_qpv0_4096", {}),
        ("int8_fa_qpv1_4096", {"IFA_BK": 1024, "IFA_NK": 4}),
        ("varlen_fa_4096", {}),
        ("routed_fa_proxy_4096", {"RFA_BQ": 1024, "RFA_BK": 1024, "RFA_NQ": 4, "RFA_NK": 4}),
        ("nabla_fa_d128_4096", {"NFA_BLK": 1024, "NFA_NB": 4}),
        ("nabla_fa_d64_4608", {"NFA_BLK": 1536, "NFA_NB": 3}),
    ]:
      spec = specs[name]
      self.assertEqual(tt.layout_params(spec["kernel"], spec), expected)
      self.assertFalse(expected.keys() & spec["defines"].keys())
      # Inconsistent metadata must be rejected before compiling candidates.
      spec["operands"][0] = "s32[1]"
      with self.assertRaises(tt.TuneError):
        tt.layout_params(spec["kernel"], spec)

  def test_invalid_measurements_not_picked(self):
    good = {"id": "ok", "matches_reference": True, "ms": 2.0}
    for bad in ({"ms": float("nan")}, {"ms": float("inf")}, {"ms": -1},
                {"ms": "1.0"}, {"max_abs_diff": float("nan")},
                {"finals": True, "finals_ms": 0}, {"error": "failed"}):
      row = {**good, "id": "bad", "ms": 1.0, **bad}
      self.assertEqual(tt.best_result({}, {"bad": row, "ok": good}), good)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "needs NumPy")
class TuningInputs(unittest.TestCase):
  """Exercise real workload binding on CPU without importing JAX or libtpu."""

  def setUp(self):
    import numpy as np
    self.np = np

  def bench(self, kind, operands, **defines):
    np = self.np
    b = tt.JaxBench.__new__(tt.JaxBench)
    b.kind, b.defs = kind, defines
    b.lead = operands.count("s32[]")
    b.types = [tt.parse_type(t) for t in operands]
    b.fixed = tt.layout_params(kind, {"operands": operands, "defines": defines})
    b.inputs = [np.zeros(dims, np.int32 if dt == "s32" else np.float32) for dt, dims in b.types]
    b.np = b.jnp = np
    b.dev = None
    b.jax = argparse.Namespace(device_put=lambda x, dev: x)
    return b

  def test_varlen(self):
    x = "bf16[512,256]"
    b = self.bench("varlen_flash_attention", ["s32[]", "s32[5]", "s32[1]", x, x, x], VFA_DYN=1)
    self.assertEqual(b._inputs_for()[1].tolist(), [0, 512, 512, 512, 512])
    w = dict(active_rows=381, scalars={"2": 2})
    heads, cu, num, *_ = b._inputs_for(w)
    self.assertEqual((int(heads), int(num[0])), (2, 2))
    self.assertEqual(cu.tolist(), [0, 190, 381, 381, 381])
    self.assertEqual(b._valid_output(b.inputs[3], w).shape, (381, 256))
    for bad in ({"active_rows": 513}, {"scalars": {"2": 5}}, {"scalars": {"0": 3}}):
      with self.assertRaises(tt.TuneError):
        b._inputs_for(bad)

  def test_routed_proxy(self):
    np = self.np
    q, k = "bf16[2,2,512,128]", "bf16[2,4,256,128]"
    b = self.bench("routed_flash_attention", [
        "s32[2,2]", "s32[1]", "s32[2,2,4]", q, k, k, "bf16[2,128,128]",
        "bf16[2,128,128]", "f32[2,2,1,128]"])
    w = {"active_rows": 699}
    counts, live, route, *rest = b._inputs_for(w, {"params": b.fixed})
    self.assertEqual(int(live[0]), 699)
    self.assertEqual(counts.tolist(), [[2, 2], [2, 2]])
    self.assertTrue((route[..., 0] < route[..., 1]).all())
    self.assertTrue(((route >= 0) & (route < 3)).all())
    # The last three proxy groups cover rows [512, 699), not the selected [0, 512).
    self.assertEqual(np.flatnonzero(rest[-1][0, 0, 0] > -1e29).tolist(), [8, 9, 10])
    self.assertEqual(b._valid_output(b.inputs[3], w).shape, (2, 699, 128))
    with self.assertRaisesRegex(tt.TuneError, "incompatible"):
      b._inputs_for(w, {"params": {**b.fixed, "RFA_BQ": 256}})

  def test_nabla(self):
    x = "bf16[1,2,4,256,128]"
    b = self.bench("nabla_flash_attention", ["s32[1,2,4]", "s32[1,2,4,4]", x, x, x])
    counts, route, *_ = b._inputs_for()
    self.assertTrue((counts == 2).all())
    self.assertTrue((route[..., 0] < route[..., 1]).all())
    self.assertTrue(((route >= 0) & (route < 4)).all())

  def test_int8_dynamic_and_scalar_only_workload(self):
    b = self.bench("int8_flash_attention", ["s32[]", "s32[]", "s32[1]"]
                   + ["s8[2,1024,128]"] * 3 + ["f32[2,1,1024]"] * 2
                   + ["f32[2,4,1,128]", "s32[2,4,1,128]"],
                   IFA_QPV=1, IFA_DYN=1, IFA_LIVE=1)
    cand = {"params": {**b.fixed, "IFA_BQ": 512}}
    w = {"scalars": {"2": 701}}
    q, k, live, *_ = b._inputs_for(w, cand)
    self.assertEqual((int(q), int(k), int(live[0])), (2, 3, 701))
    self.assertEqual(b._valid_output(b.inputs[3], w).shape, (2, 701, 128))
    with self.assertRaises(tt.TuneError):
      b._inputs_for({"scalars": {"0": 1, "2": 701}}, cand)

  def test_ff13_uses_same_logical_weights(self):
    np = self.np
    b = self.bench("w8a8_convrot_gemm", ["s32[]", "bf16[16,128]", "s8[16,128]",
                                          "f32[1,16]", "bf16[256,256]", "f32[1,16]"],
                   GM_EPI=3, GM_BIAS=1)
    b.inputs[2][:, 0] = b.inputs[3][0] = b.inputs[5][0] = np.arange(16)
    for bn in (4, 8, 16):
      xs = b._inputs_for({"active_rows": 13}, {"params": {"GM_BN": bn, "GM_BM": 8}})
      self.assertEqual(int(xs[0]), 2)
      for channel in (xs[2][:, 0], xs[3][0], xs[5][0]):
        gate_up = channel.reshape(-1, 2, bn // 2).transpose(1, 0, 2).reshape(-1)
        np.testing.assert_array_equal(gate_up, np.arange(16))

  def test_verification_fails_closed(self):
    np = self.np
    one = np.ones(1)
    ref = [one, one]
    for bad in ([one], [one, np.ones(2)], [one, np.array([np.nan])], [one, np.array([np.inf])]):
      with self.assertRaises(tt.TuneError):
        tt.JaxBench.max_abs_diff(bad, ref)
      with self.assertRaises(tt.TuneError):
        tt.JaxBench.max_abs_diff(ref, bad)
    self.assertEqual(tt.JaxBench.max_abs_diff(ref, ref), (0, 1))


def run(*argv, ok=True):
  p = subprocess.run([sys.executable, TOOL, *argv], capture_output=True, text=True)
  if ok and p.returncode:
    raise AssertionError(f"tuda_tune {' '.join(argv)} failed:\n{p.stdout}\n{p.stderr}")
  return p


class EndToEnd(unittest.TestCase):
  """Build, fake run with a crash and resume, pick, tuda-cc --tune-db."""

  @classmethod
  def setUpClass(cls):
    if not ARGS.tuda_cc:
      raise unittest.SkipTest("needs --tuda-cc")
    cls.tmp = tempfile.mkdtemp(prefix="tuda-tune-test.")
    cls.src = os.path.join(HERE, "tune_add_kernel.cpp")
    cls.types = ["--operand", "f32[64,128]", "--operand", "f32[64,128]",
                 "--result", "f32[64,128]"]
    cls.cands = os.path.join(cls.tmp, "add64")
    extra = ["--cxx", ARGS.cxx] if ARGS.cxx else []
    p = run("build", cls.src, "-k", "tune_add", "-D", "ADD_M=64", *cls.types,
            "-o", cls.cands, "--tuda-cc", ARGS.tuda_cc, "--root", ROOT, *extra)
    assert "4 candidates (4 compiled, 0 rejected), 1 dropped" in p.stdout, p.stdout
    assert "default ADD_BM8" in p.stdout, p.stdout

  @classmethod
  def tearDownClass(cls):
    if getattr(cls, "tmp", None):
      shutil.rmtree(cls.tmp)

  def test_1_manifest(self):
    with open(os.path.join(self.cands, "manifest.json")) as f:
      m = json.load(f)
    self.assertEqual(m["source"], "test/tuda-tune/tune_add_kernel.cpp")
    self.assertEqual(m["default"], "ADD_BM8")
    ids = [c["id"] for c in m["candidates"]]
    self.assertEqual(ids, ["ADD_BM8", "ADD_BM16", "ADD_BM32", "ADD_BM64"])
    self.assertEqual(m["candidates"][1]["params"], {"ADD_BM": 16, "ADD_NB": 4})

  def test_2_tunable_given(self):
    extra = ["--cxx", ARGS.cxx] if ARGS.cxx else []
    p = run("build", self.src, "-k", "tune_add", "-D", "ADD_BM=8", *self.types,
            "-o", os.path.join(self.tmp, "bad"), "--tuda-cc", ARGS.tuda_cc, *extra, ok=False)
    self.assertNotEqual(p.returncode, 0)
    self.assertIn("ADD_BM", p.stderr)

  def test_2_estimate(self):
    if importlib.util.find_spec("numpy") is None:
      self.skipTest("the cost model needs numpy")
    d = os.path.join(self.tmp, "est")
    shutil.copytree(self.cands, d)
    db = os.path.join(self.tmp, "est.json")
    entry = lambda: json.load(open(db))["entries"]
    p = run("estimate", d, "--device", "v5e", "--db", db, "--top", "1")
    self.assertIn("4 candidates estimated", p.stdout)
    # 64 rows in one step beat eight steps of 8 rows.
    self.assertEqual(entry()[0]["defines"], {"ADD_BM": "64", "ADD_NB": "1"})
    self.assertEqual(entry()[0]["device"], "TPU v5 lite")
    self.assertTrue(entry()[0]["estimated"])
    self.assertIn("estimated", run("show", db).stdout)
    with open(os.path.join(d, "manifest.json")) as f:
      self.assertEqual([c["id"] for c in json.load(f)["candidates"]], ["ADD_BM8", "ADD_BM64"])
    # A measurement replaces the estimate, and an estimate no measurement.
    fake = os.path.join(self.tmp, "fake_est.json")
    with open(fake, "w") as f:
      json.dump({"_device": "TPU v5 lite", "ADD_BM8": 1.0, "ADD_BM64": 2.0}, f)
    run("run", d, "--fake", fake, "--db", db)
    self.assertIn("kept", run("estimate", d, "--device", "v5e", "--db", db).stdout)
    self.assertEqual(len(entry()), 1)
    self.assertEqual(entry()[0]["defines"]["ADD_BM"], "8")
    self.assertNotIn("estimated", entry()[0])
    p = run("estimate", d, "--device", "v9", ok=False)
    self.assertIn("no cost model for device", p.stderr)

  def test_3_run_resume_pick(self):
    fake = os.path.join(self.tmp, "fake.json")
    with open(fake, "w") as f:
      json.dump({"ADD_BM8": 2.0, "ADD_BM16": "crash", "ADD_BM32": 0.5,
                 "ADD_BM64": "wrong"}, f)
    codes = [run("run", self.cands, "--fake", fake, ok=False).returncode for _ in range(3)]
    # ADD_BM16 kills the process twice, then is skipped as hung.
    self.assertEqual(codes, [3, 3, 0])
    done, _, device = tt.read_results(os.path.join(self.cands, "results.jsonl"))
    self.assertEqual(device["device_kind"], "fake TPU")
    self.assertIn("hung", done["ADD_BM16"]["error"])
    self.assertFalse(done["ADD_BM64"]["matches_reference"])
    self.assertTrue(done["ADD_BM32"]["matches_reference"])
    # A fourth run has nothing left to do.
    p = run("run", self.cands, "--fake", fake)
    self.assertIn("4/4 candidates measured (0 this run)", p.stdout)
    self.assertIn("ADD_BM64: 1.0000 ms MISMATCH", run("status", self.cands).stdout)

    db = os.path.join(self.tmp, "db.json")
    p = run("pick", self.cands, "--db", db)
    self.assertIn("best ADD_BM32 0.500 ms, default 2.000 ms (4.00x)", p.stdout)
    with open(db) as f:
      e = json.load(f)["entries"][0]
    self.assertEqual(e["defines"], {"ADD_BM": "32", "ADD_NB": "2"})
    self.assertTrue(e["complete"])
    # Picking again replaces the entry rather than adding one.
    run("pick", self.cands, "--db", db)
    with open(db) as f:
      self.assertEqual(len(json.load(f)["entries"]), 1)
    self.assertIn("ADD_BM=32 ADD_NB=2  0.500 ms default 2.000", run("show", db).stdout)

    # tuda-cc with the database: the same StableHLO as the ADD_BM32 candidate.
    out = os.path.join(self.tmp, "tuned.mlir")
    base = [ARGS.tuda_cc, self.src, "-k", "tune_add", "-DADD_M=64", *self.types]
    p = subprocess.run(base + ["--tune-db", db, "--tune-device", "fake TPU", "-o", out],
                       capture_output=True, text=True)
    self.assertEqual(p.returncode, 0, p.stderr)
    self.assertIn("tune_add tuned for fake TPU: ADD_BM=32 ADD_NB=2 (0.5 ms)", p.stderr)
    with open(out) as a, open(os.path.join(self.cands, "ADD_BM32.stablehlo.mlir")) as b:
      self.assertEqual(a.read(), b.read())
    # Another device, or another problem: the source defaults, with a note.
    other = [ARGS.tuda_cc, self.src, "-k", "tune_add", "-DADD_M=128", "-DADD_NB=16",
             "--operand", "f32[128,128]", "--operand", "f32[128,128]",
             "--result", "f32[128,128]"]
    for cmd in (base + ["--tune-device", "TPU v4"], other + ["--tune-device", "fake TPU"]):
      p = subprocess.run(cmd + ["--tune-db", db, "-o", out], capture_output=True, text=True)
      self.assertEqual(p.returncode, 0, p.stderr)
      self.assertIn("has no tuning of tune_add", p.stderr)
    # A tuned name given with -D: none of the tuned values are used.
    p = subprocess.run(base + ["-DADD_BM=16", "-DADD_NB=4", "--tune-db", db,
                               "--tune-device", "fake TPU", "-o", out],
                       capture_output=True, text=True)
    self.assertEqual(p.returncode, 0, p.stderr)
    self.assertIn("-DADD_BM given; not using the tuning of tune_add", p.stderr)
    with open(out) as a, open(os.path.join(self.cands, "ADD_BM16.stablehlo.mlir")) as b:
      self.assertEqual(a.read(), b.read())
    # The kernel with a run-time block count (a leading s32[] operand) takes
    # the static kernel's tuning.
    dyn = [ARGS.tuda_cc, self.src, "-k", "tune_add", "-DADD_M=64", "-DADD_DYN=1",
           "--operand", "s32[]", *self.types]
    p = subprocess.run(dyn + ["--tune-db", db, "--tune-device", "fake TPU", "--emit", "mosaic",
                              "-o", out], capture_output=True, text=True)
    self.assertEqual(p.returncode, 0, p.stderr)
    self.assertIn("tune_add tuned for fake TPU: ADD_BM=32 ADD_NB=2 (0.5 ms) from the entry "
                  "without its 1 leading run-time operand(s)", p.stderr)
    with open(out) as f:
      mosaic = f.read()
    self.assertIn("window_bounds = array<i64: 32, 128>", mosaic)
    self.assertIn("iteration_bounds = array<i64: -9223372036854775808>", mosaic)
    # Renamed kernel (-DADD_NAME=... -k ...) resolves via --tune-kernel.
    dyn_cands = os.path.join(self.tmp, "add64_dyn")
    extra = ["--cxx", ARGS.cxx] if ARGS.cxx else []
    run("build", self.src, "-k", "tune_add", "-D", "ADD_M=64", "-D", "ADD_DYN=1",
        "--operand", "s32[]", *self.types,
        "--workload", "hi:50,0=(50+ADD_BM-1)/ADD_BM",
        "--workload", "lo:20,0=(20+ADD_BM-1)/ADD_BM",
        "-o", dyn_cands, "--tuda-cc", ARGS.tuda_cc, *extra)
    with open(os.path.join(dyn_cands, "manifest.json")) as f:
      dm = json.load(f)
    bm16 = next(c for c in dm["candidates"] if c["id"] == "ADD_BM16")
    self.assertEqual(bm16["workloads"][0]["scalars"], {"0": 4})
    self.assertEqual(bm16["workloads"][1]["scalars"], {"0": 2})
    fake_w = os.path.join(self.tmp, "fake_w.json")
    with open(fake_w, "w") as f:
      json.dump({"ADD_BM8": {"hi": 2.0, "lo": 1.0},
                 "ADD_BM16": {"hi": 0.8, "lo": 0.3},
                 "ADD_BM32": {"hi": 0.9, "lo": 0.6},
                 "ADD_BM64": {"hi": 0.7, "lo": 0.7}}, f)
    run("run", dyn_cands, "--fake", fake_w, "--db", db)
    with open(db) as f:
      entries = json.load(f)["entries"]
    # Exact dynamic entry (ADD_BM16: 0.8 + 0.3 = 1.1 ms < 1.4 / 1.5 / 3.0) wins.
    dyn_e = next(e for e in entries if e["problem"]["operands"][0] == "s32[]")
    self.assertEqual(dyn_e["defines"], {"ADD_BM": "16", "ADD_NB": "4"})

  def test_4_rebuild_invalidates_stale_results(self):
    d = os.path.join(self.tmp, "rebuild_wl")
    extra = ["--cxx", ARGS.cxx] if ARGS.cxx else []
    run("build", self.src, "-k", "tune_add", "-D", "ADD_M=64", "-D", "ADD_DYN=1",
        "--operand", "s32[]", *self.types,
        "--workload", "w:50,0=(50+ADD_BM-1)/ADD_BM",
        "-o", d, "--tuda-cc", ARGS.tuda_cc, *extra)
    fake1 = os.path.join(self.tmp, "fake_r1.json")
    with open(fake1, "w") as f:
      json.dump({"ADD_BM8": 2.0, "ADD_BM16": 1.5, "ADD_BM32": 1.2, "ADD_BM64": 0.4}, f)
    p1 = run("run", d, "--fake", fake1)
    self.assertIn("4/4 candidates measured (4 this run)", p1.stdout)
    # Rebuild into the SAME directory with a different workload.
    run("build", self.src, "-k", "tune_add", "-D", "ADD_M=64", "-D", "ADD_DYN=1",
        "--operand", "s32[]", *self.types,
        "--workload", "w:20,0=(20+ADD_BM-1)/ADD_BM",
        "-o", d, "--tuda-cc", ARGS.tuda_cc, *extra)
    stale = [x for x in os.listdir(d) if x.startswith("results.stale.")]
    self.assertTrue(stale, f"expected results.stale.*.jsonl in {os.listdir(d)}")
    fake2 = os.path.join(self.tmp, "fake_r2.json")
    with open(fake2, "w") as f:
      json.dump({"ADD_BM8": 2.0, "ADD_BM16": 0.3, "ADD_BM32": 1.2, "ADD_BM64": 0.9}, f)
    db = os.path.join(self.tmp, "db_r.json")
    p2 = run("run", d, "--fake", fake2, "--db", db)
    self.assertIn("4/4 candidates measured (4 this run)", p2.stdout)
    with open(db) as f:
      e = json.load(f)["entries"][0]
    self.assertEqual(e["defines"]["ADD_BM"], "16")
    self.assertAlmostEqual(e["ms"], 0.3, places=4)

  def test_5_finals_ranking_isolated_from_screen(self):
    d = os.path.join(self.tmp, "finals_iso")
    extra = ["--cxx", ARGS.cxx] if ARGS.cxx else []
    run("build", self.src, "-k", "tune_add", "-D", "ADD_M=64", *self.types,
        "-o", d, "--tuda-cc", ARGS.tuda_cc, *extra)
    fake = os.path.join(self.tmp, "fake_fin.json")
    with open(fake, "w") as f:
      json.dump({
          "ADD_BM8": 2.0, "ADD_BM16": 0.80, "ADD_BM32": 0.85, "ADD_BM64": 0.92,
          "_finals": {"ADD_BM16": 1.00, "ADD_BM32": 1.01, "ADD_BM8": 2.05},
      }, f)
    db = os.path.join(self.tmp, "db_fin.json")
    run("run", d, "--finals", "2", "--final-rounds", "3", "--fake", fake, "--db", db)
    with open(db) as f:
      e = json.load(f)["entries"][0]
    self.assertEqual(e["defines"]["ADD_BM"], "16")
    self.assertAlmostEqual(e["ms"], 1.0, places=4)
    self.assertEqual(e["timing_stage"], "finals")
    self.assertAlmostEqual(e["default"]["ms"], 2.05, places=4)
    st = run("status", d).stdout
    self.assertIn("finals; screen 0.8000 ms", st)

  def test_6_reference_failure_fails_closed(self):
    d = os.path.join(self.tmp, "ref_fail")
    extra = ["--cxx", ARGS.cxx] if ARGS.cxx else []
    run("build", self.src, "-k", "tune_add", "-D", "ADD_M=64", *self.types,
        "-o", d, "--tuda-cc", ARGS.tuda_cc, *extra)
    fake = os.path.join(self.tmp, "fake_reffail.json")
    with open(fake, "w") as f:
      json.dump({"ADD_BM8": "error", "ADD_BM16": 0.5, "ADD_BM32": 0.6, "ADD_BM64": 0.7}, f)
    p = run("run", d, "--fake", fake, ok=False)
    self.assertNotEqual(p.returncode, 0)
    self.assertIn("reference ADD_BM8 failed", p.stderr)
    with open(os.path.join(d, "results.jsonl")) as f:
      raw = f.read()
    self.assertIn('"reference_error"', raw)
    self.assertNotIn('"reference_ok"', raw)
    db = os.path.join(self.tmp, "db_reffail.json")
    self.assertNotEqual(run("pick", d, "--db", db, ok=False).returncode, 0)

    # --no-verify records matches_reference=None; pick requires --allow-unverified.
    d2 = os.path.join(self.tmp, "no_verify")
    run("build", self.src, "-k", "tune_add", "-D", "ADD_M=64", *self.types,
        "-o", d2, "--tuda-cc", ARGS.tuda_cc, *extra)
    fake2 = os.path.join(self.tmp, "fake_nv.json")
    with open(fake2, "w") as f:
      json.dump({"ADD_BM8": 2.0, "ADD_BM16": 0.5, "ADD_BM32": 0.6, "ADD_BM64": 0.7}, f)
    run("run", d2, "--no-verify", "--fake", fake2)
    self.assertIn("UNVERIFIED", run("status", d2).stdout)
    self.assertNotEqual(run("pick", d2, "--db", db, ok=False).returncode, 0)
    run("pick", d2, "--db", db, "--allow-unverified")
    with open(db) as f:
      e = json.load(f)["entries"][0]
    self.assertEqual(e["defines"]["ADD_BM"], "16")

  def test_7_verify_propagates_attn_gemm_and_ff13_with_spaces_in_device(self):
    # Verify auto_tune.py verify propagates non-default attention & GEMM/FF13
    # configs with spaces in --device ("TPU v6 lite") into compiler args,
    # zimage_rows.h, and zimage_build.json (using a mock tuda-cc so it also
    # validates cleanly without compiling all 13 Z-Image kernels).
    mock_cc = os.path.join(self.tmp, "mock_tuda_cc.py")
    with open(mock_cc, "w") as f:
      f.write("""#!/usr/bin/env python3
import json, sys
args = sys.argv[1:]
defs = {}
kname = "k"
out = cfg = hdr = None
i = 0
while i < len(args):
  a = args[i]
  if a.startswith("-D"):
    kv = a[2:]
    k, sep, v = kv.partition("=")
    defs[k] = v if sep else "1"
  elif a == "-k":
    i += 1; kname = args[i]
  elif a == "-o":
    i += 1; out = args[i]
  elif a == "--write-config":
    i += 1; cfg = args[i]
  elif a == "--header":
    i += 1; hdr = args[i]
  i += 1
if out:
  open(out, "w").write("// mock\\n")
if hdr:
  open(hdr, "w").write("#pragma once\\n")
if cfg:
  json.dump({"defines": defs, "kernels": [{"name": kname, "tune_kernel": kname, "tune_source": "cli", "grid": []}]}, open(cfg, "w"))
""")
    os.chmod(mock_cc, 0o755)
    db_path = os.path.join(self.tmp, "zimage_v6.json")
    db = {
        "tuda_tune_db": 1,
        "entries": [
            {
                "kernel": "attn",
                "key": "attn_test",
                "device": "TPU v6 lite",
                "problem": {
                    "defines": {"DB_S": "4608", "DB_H": "30", "DB_DYN": "1",
                                "FA_KV_DYN": "1", "FA_NAME": "attn", "FA_VOFF": "60", "FA_SKV": "4608"},
                    "operands": ["s32[]", "s32[]", "s32[1]", "bf16[4608,3840]", "bf16[4608,3840]", "bf16[4608,11520]"],
                    "results": ["bf16[4608,3840]"],
                },
                "defines": {"FA_BQ": "1536", "FA_BK": "1536", "FA_EXP2": "1", "FA_T": "0", "FA_ONES": "1", "FA_NKC": "1"},
                "ms": 0.65,
            },
            {
                "kernel": "w8a8_convrot_gemm",
                "key": "ff13_test",
                "device": "TPU v6 lite",
                "problem": {
                    "defines": {"TUDA_MAX_BLOCK_BYTES": "104857600", "GM_DYN": "1",
                                "GM_M": "4608", "GM_K": "3840", "GM_N": "20480", "GM_BIAS": "0", "GM_EPI": "3", "GM_ROT": "1"},
                    "operands": ["s32[]", "bf16[4608,3840]", "s8[20480,3840]", "f32[1,20480]", "bf16[256,256]"],
                    "results": ["bf16[4608,10240]"],
                },
                "defines": {"GM_BM": "768", "GM_BN": "2560", "GM_KC": "3840", "GM_NBUF": "2"},
                "ms": 0.42,
            },
        ],
    }
    with open(db_path, "w") as f:
      json.dump(db, f)
    vout = os.path.join(self.tmp, "verify_zi")
    auto_tool = os.path.join(ROOT, "compiler", "tuda-tune", "auto_tune.py")
    spec = os.path.join(ROOT, "compiler", "tuda-tune", "specs", "zimage.json")
    p = subprocess.run(
        [sys.executable, auto_tool, "verify", spec, "--db", db_path,
         "--device", "TPU v6 lite", "--out", vout, "--tuda-cc", mock_cc,
         "--check-build-only"],
        capture_output=True, text=True,
    )
    self.assertEqual(p.returncode, 0, p.stdout + "\n" + p.stderr)
    with open(os.path.join(vout, "zimage_build.json")) as f:
      bm = json.load(f)
    self.assertEqual(bm["ff13_block"], 2560)
    self.assertEqual(bm["rows"]["fa_q"], 1536)
    self.assertEqual(bm["rows"]["fa_kv"], 1536)
    self.assertEqual(bm["rows"]["ff13"], 768)
    self.assertEqual(bm["fa_ones"], 1)
    with open(os.path.join(vout, "attn.cfg.json")) as f:
      ac = json.load(f)["defines"]
    self.assertEqual((ac["FA_BQ"], ac["FA_BK"], ac["FA_ONES"]), ("1536", "1536", "1"))
    with open(os.path.join(vout, "gemm_ff13.cfg.json")) as f:
      fc = json.load(f)["defines"]
    self.assertEqual((fc["GM_BM"], fc["GM_BN"]), ("768", "2560"))
    with open(os.path.join(vout, "zimage_rows.h")) as f:
      rows_h = f.read()
    self.assertIn("#define ROWS_GF 768", rows_h)
    self.assertIn("#define ROWS_GF_BN 2560", rows_h)
    self.assertIn("#define ROWS_FA_Q 1536", rows_h)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--tuda-cc")
  ap.add_argument("--cxx")
  ARGS, rest = ap.parse_known_args()
  unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
