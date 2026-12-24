#!/usr/bin/env python3
"""Tests of compiler/tuda-evolve without a TPU.

  test_tuda_evolve.py                 lint, the estimator's fitting pieces,
                                      ingest bookkeeping
  test_tuda_evolve.py --tuda-cc PATH --tpu-opt PATH
                                      also build the W8A8 GEMM seed and run it
                                      on the CPU simulator: it must pass, and
                                      four broken pipelines (a missing wait,
                                      a prefetch too far ahead, an extra wait,
                                      stale scratch) must each be caught; then
                                      a whole round: init, gate a variant,
                                      pack a bundle, ingest judge results
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TOOLS = os.path.join(ROOT, "compiler", "tuda-evolve")
sys.path.insert(0, TOOLS)

ARGS = argparse.Namespace(tuda_cc=None, tpu_opt=None, cxx=None)
SEED = os.path.join(ROOT, "engine", "w8a8_convrot_gemm_kernel.cpp")
# Small problems keep the builds and the simulator quick.
PIPE = dict(GM_BM=128, GM_BN=256, GM_KC=1024, GM_NBUF=2)


def lib():
  import evolve_lib
  return evolve_lib


def need_tools(test):
  if not (ARGS.tuda_cc and ARGS.tpu_opt):
    test.skipTest("needs --tuda-cc and --tpu-opt")
  os.environ["TUDA_TUDA_CC"] = ARGS.tuda_cc
  os.environ["TUDA_TPU_OPT"] = ARGS.tpu_opt
  import mosaic_sim
  mosaic_sim.TPU_OPT = ARGS.tpu_opt
  if ARGS.cxx:
    os.environ["TUDA_CXX"] = ARGS.cxx


def mutate(text, old, new):
  assert old in text, old
  return text.replace(old, new, 1)


class Lint(unittest.TestCase):
  def setUp(self):
    self.L = lib()
    self.tgt = self.L.load_target("w8a8_convrot_gemm")
    self.seed = open(SEED).read()

  def test_seed_is_clean(self):
    self.assertEqual(self.L.lint(self.seed, self.tgt), [])

  def test_rejects(self):
    bad = {
        "#include <cstdio>\n": "include",
        'asm("nop");\n': "asm",
        "#pragma once\n": "pragma",
        'extern "C" int f();\n': "extern",
    }
    for add, word in bad.items():
      problems = self.L.lint(add + self.seed, self.tgt)
      self.assertTrue(problems, add)
      self.assertIn(word, " ".join(problems).lower(), add)

  def test_needs_kernel(self):
    self.assertTrue(self.L.lint("#include <tuda/tuda.h>\n", self.tgt))


class Estimator(unittest.TestCase):
  def test_nelder_mead(self):
    import estimate as est
    f = lambda v: (v[0] - 1.5) ** 2 + 4 * (v[1] + 0.5) ** 2
    x = est.nelder_mead(f, np.array([0.0, 0.0]))
    self.assertAlmostEqual(x[0], 1.5, places=3)
    self.assertAlmostEqual(x[1], -0.5, places=3)

  def test_spearman(self):
    import estimate as est
    self.assertAlmostEqual(est.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
    self.assertAlmostEqual(est.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)

  def test_more_work_is_slower(self):
    import estimate as est
    from mosaic_sim import Cost
    step = {k: 0 for k in Cost.KEYS}
    step.update(mxu_rows128=1 << 20, mxu_rows256=1 << 18, vpu32=1 << 20,
                hbm_rd=64 << 20, hbm_wr=8 << 20)
    c = dict(step, steps=4, vmem_bytes=1 << 20, per_step=[step] * 4)
    for dev in ("v5e", "v6e"):
      a, parts, fits = est.estimate_ms(c, dev, {})
      self.assertTrue(fits)
      self.assertEqual(parts["steps"], 4)
      more = dict(step, hbm_rd=step["hbm_rd"] * 8)
      b, _, _ = est.estimate_ms(dict(c, per_step=[more] * 4), dev, {})
      self.assertGreater(b, a, dev)
      c2 = dict(c, vmem_bytes=200 << 20)
      self.assertFalse(est.estimate_ms(c2, dev, {})[2])

  def test_model_2(self):
    import estimate as est
    from mosaic_sim import Cost
    cal = {"v5e": {"model": 2, "params": est.DEFAULT2}}

    def ms(steps=4, live=1 << 20, **k):
      step = dict({k: 0 for k in Cost.KEYS}, peak_vreg_bytes=live)
      step.update(mxu_rows128=1 << 18, vpu32=1 << 22, hbm_rd=1 << 20, **k)
      return est.estimate_ms(dict(step, vmem_bytes=0, per_step=[step] * steps), "v5e", cal)

    base, parts, _ = ms()
    self.assertEqual(parts["steps"], 4)
    self.assertEqual(parts["spill"], 0)
    for more in ({"steps": 5}, {"eup": 1 << 22}, {"live": 64 << 20}, {"hbm_wr": 1 << 30}):
      self.assertGreater(ms(**more)[0], base, more)

  def test_fit_recovers_the_order(self):
    import estimate as est
    r = np.random.default_rng(0)
    truth = np.array([est.DEFAULT2[k] * f for k, f in zip(est.PARAMS2, r.uniform(0.5, 2, 11))])
    samples = []
    for i in range(60):
      f = np.concatenate([r.uniform(0, 1e-3, (1, 8)), r.uniform(0, 1, (1, 1))], 1)
      feats = (f, np.array([r.integers(1, 9)]), f[0, 7])
      samples.append((feats, est.model2_ms(truth, feats), str(i)))
    p, _ = est.fit({"a": samples[:30], "b": samples[30:]}, starts=1)
    rep = est.rank_report(p, samples, "0")
    self.assertGreater(rep["spearman"], 0.98)
    self.assertIn("source_default", rep)

  def test_vreg_spill_penalty(self):
    import estimate as est
    from mosaic_sim import Cost
    base = {k: 0 for k in Cost.KEYS}
    base.update(mxu_rows128=1 << 16, mxu_rows256=1 << 14, hbm_rd=1 << 20)
    fit_step = dict(base, peak_vreg_bytes=64 * 1024)
    spill_step = dict(base, peak_vreg_bytes=4 * 1024 * 1024)
    for dev in ("v5e", "v6e"):
      t_fit, p_fit, _ = est.estimate_ms(
          dict(fit_step, steps=4, vmem_bytes=1 << 20, peak_vreg_bytes=64 * 1024,
               per_step=[fit_step] * 4), dev, {})
      t_spill, p_spill, _ = est.estimate_ms(
          dict(spill_step, steps=4, vmem_bytes=1 << 20,
               peak_vreg_bytes=4 * 1024 * 1024, per_step=[spill_step] * 4), dev, {})
      self.assertEqual(p_fit["spill"], 0.0, dev)
      self.assertGreater(p_spill["spill"], 0.0, dev)
      self.assertGreater(t_spill, t_fit, dev)


class Simulator(unittest.TestCase):
  """The seed on the CPU simulator, and broken copies of it."""

  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.mkdtemp(prefix="tuda-evolve-sim-")
    os.environ["TUDA_EVOLVE_CACHE"] = os.path.join(cls.tmp, "cache")

  @classmethod
  def tearDownClass(cls):
    shutil.rmtree(cls.tmp, ignore_errors=True)

  def check(self, text, params):
    need_tools(self)
    L = lib()
    L.CACHE = os.environ["TUDA_EVOLVE_CACHE"]
    tgt = L.load_target("w8a8_convrot_gemm")
    path = os.path.join(self.tmp, L.text_hash(text) + ".cpp")
    with open(path, "w") as f:
      f.write(text)
    dims = dict(GM_M=512, GM_K=1024, GM_N=768)
    return L.sim_check(tgt, path, dims, params)

  def test_bf16_bitcast(self):
    from types import SimpleNamespace
    import mosaic_sim as sim
    # All payloads, including signaling NaNs and subnormals.
    bits = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    ops = sim.parse("""
      %b = "tpu.bitcast"(%i) : (vector<256x256xi16>) -> vector<256x256xbf16>
      %r = "tpu.bitcast"(%b) : (vector<256x256xbf16>) -> vector<256x256xi16>
    """)
    vm = sim.Sim(SimpleNamespace(grid=()))
    vm.env["%i"] = bits.view(np.int16)
    for op in ops:
      vm.step(op)
    np.testing.assert_array_equal(vm.env["%b"].view(np.uint32), bits.astype(np.uint32) << 16)
    np.testing.assert_array_equal(vm.env["%r"], vm.env["%i"])

  def test_seed_passes(self):
    seed = open(SEED).read()
    for p in (PIPE, dict(GM_BM=128, GM_BN=256, GM_KC=512, GM_NBUF=0),
              dict(PIPE, GM_NBUF=3)):
      ok, detail = self.check(seed, p)
      self.assertIs(ok, True, f"{p}: {detail}")
    import evolve_lib as L
    tgt = L.load_target("w8a8_convrot_gemm")
    cost = L.cost_of(tgt, SEED, dict(GM_M=512, GM_K=1024, GM_N=768),
                     dict(PIPE, GM_NM=4, GM_NN=3))
    self.assertGreater(cost.get("peak_vreg_bytes", 0), 0)

  def test_zimage_res_fusion_sim(self):
    need_tools(self)
    import mosaic_sim
    import subprocess
    tuda_cc = os.environ["TUDA_TUDA_CC"]
    M, K, N, BM, BN, KC, NBUF = 256, 512, 512, 128, 256, 512, 2
    rng = np.random.default_rng(7)
    x = mosaic_sim.to_bf16(rng.normal(size=(M, K)).astype(np.float32) * 0.2)
    wq = rng.integers(-64, 64, size=(N, K), dtype=np.int8)
    ws = rng.uniform(0.01, 0.05, size=(1, N)).astype(np.float32)
    # Orthogonal 256x256 regular Hadamard (Sylvester)
    h1 = np.array([[1.0]], np.float32)
    while h1.shape[0] < 256:
      h1 = np.block([[h1, h1], [h1, -h1]])
    had = mosaic_sim.to_bf16(h1 / 16.0)
    x_res = mosaic_sim.to_bf16(rng.normal(size=(M, N)).astype(np.float32) * 0.5)
    gw = rng.normal(size=(1, N)).astype(np.float32) * 0.3
    a = rng.normal(size=(1, N)).astype(np.float32) * 0.3 + 1.0

    # Reference math matching zimage_kernels.cpp / engine.py roundings.
    def rms_c(arr):
      xf = arr.astype(np.float32)
      inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(1e-5))
      return mosaic_sim.to_bf16(xf * inv)

    xr = np.einsum("sgk,kj->sgj", x.reshape(M, -1, 256).astype(np.float64),
                   had.astype(np.float64)).reshape(M, K).astype(np.float32)
    amax = np.maximum(np.max(np.abs(xr), axis=1, keepdims=True), np.float32(1e-12))
    xq = np.rint(xr * (np.float32(127.0) / amax)).astype(np.int8)
    acc = xq.astype(np.float64) @ wq.astype(np.float64).T
    y = mosaic_sim.to_bf16((acc.astype(np.float32) * (amax / np.float32(127.0)) * ws))
    br = mosaic_sim.to_bf16(rms_c(y) * gw)
    ref_x = mosaic_sim.to_bf16(x_res + br)
    ref_m = mosaic_sim.to_bf16(rms_c(ref_x) * a)

    for mode, kname in ((1, "gemm_res_norm"), (2, "gemm_res_norm_mod")):
      out_mlir = os.path.join(self.tmp, f"{kname}.mosaic.mlir")
      cmd = [
          tuda_cc, SEED, "-DTUDA_MAX_BLOCK_BYTES=104857600",
          f"-DGM_ZIMAGE_RES={mode}", f"-DGM_M={M}", f"-DGM_K={K}", f"-DGM_N={N}",
          f"-DGM_BM={BM}", f"-DGM_BN={BN}", f"-DGM_NM={M // BM}", f"-DGM_NN={N // BN}",
          f"-DGM_KC={KC}", f"-DGM_NBUF={NBUF}", "-DGM_BIAS=0", "-DGM_EPI=0",
          "-DGM_ROT=1", "-k", kname, "--emit", "mosaic",
          "--operand", f"bf16[{M},{K}]", "--operand", f"s8[{N},{K}]",
          "--operand", f"f32[1,{N}]", "--operand", "bf16[256,256]",
          "--operand", f"bf16[{M},{N}]", "--operand", f"f32[1,{N}]",
      ]
      ins = [x, wq, ws, had, x_res, gw]
      outs = [("bf16", (M, N))]
      if mode == 2:
        cmd += ["--operand", f"f32[1,{N}]", "--result", f"bf16[{M},{N}]"]
        ins.append(a)
        outs.append(("bf16", (M, N)))
      cmd += ["--result", f"bf16[{M},{N}]", "-o", out_mlir]
      subprocess.run(cmd, check=True)
      got = mosaic_sim.simulate(out_mlir, ins, outs, seed=3)
      err_x = np.max(np.abs(got[0] - ref_x))
      self.assertLess(err_x, 0.05, f"{kname} x_out max err {err_x}")
      if mode == 2:
        err_m = np.max(np.abs(got[1] - ref_m))
        self.assertLess(err_m, 0.05, f"{kname} m_out max err {err_m}")

  def test_broken_pipelines_are_caught(self):
    seed = open(SEED).read()
    broken = {
        "no wait for the output buffer": (
            "if (j >= 2)  // the copy-out", "if (false)  // the copy-out", "changed"),
        "prefetch one too far": (
            "int ahead = j + GM_NBUF - 1;", "int ahead = j + GM_NBUF;", "in flight"),
        "extra wait": (
            "int slot = j % GM_NBUF;",
            "int slot = j % GM_NBUF; if (j == 1) dma_wait(w.slice<GM_BN, GM_K>(0, 0), "
            "wb[0], wsem[0]);", "hang"),
        "stale scratch": (
            "  rotate_and_quantize(x, h, xq, xr, sx);\n  auto rs =",
            "  if (program_id<0>() == 0) rotate_and_quantize(x, h, xq, xr, sx);\n  auto rs =",
            None),
    }
    for name, (old, new, word) in broken.items():
      ok, detail = self.check(mutate(seed, old, new), PIPE)
      self.assertIs(ok, False, f"{name}: {detail}")
      if word:
        self.assertIn(word, detail, name)


class Round(unittest.TestCase):
  """init, gate, pack and ingest in a scratch store."""

  def setUp(self):
    need_tools(self)
    self.tmp = tempfile.mkdtemp(prefix="tuda-evolve-round-")
    L = lib()
    self.saved = (L.STORE, L.EXPERIENCE, L.CACHE)
    L.STORE = os.path.join(self.tmp, "store")
    L.EXPERIENCE = os.path.join(L.STORE, "experience.jsonl")
    L.CACHE = os.path.join(self.tmp, "cache")
    import tuda_evolve
    self.E = tuda_evolve
    self.exp = L.EXPERIENCE

  def tearDown(self):
    L = lib()
    L.STORE, L.EXPERIENCE, L.CACHE = self.saved
    shutil.rmtree(self.tmp, ignore_errors=True)

  def run_cli(self, *argv):
    self.assertEqual(self.E.main(["--experience", self.exp, *argv]), 0, argv)

  def test_round(self):
    run = os.path.join(self.tmp, "run")
    # attn is the smallest problem; few candidates keep the test short.
    self.run_cli("init", run, "--target", "w8a8_convrot_gemm", "--problem", "attn",
                 "--device", "v5e", "--device", "v6e", "--limit", "3", "--sim-top", "1")
    r = self.E.Run(run)
    self.assertEqual(r.cfg["incumbent"]["v5e"]["vid"], "seed")
    # A variant: the seed without its f32 copy of the rotated block.
    seed = open(SEED).read()
    v = seed.replace("using XR = VmemRef<float, GM_BM, GM_K>;\n", "")
    v = v.replace("inline void rotate_and_quantize(X x, H h, XQ xq, XR xr, SX sx)",
                  "inline void rotate_and_quantize(X x, H h, XQ xq, SX sx)")
    v = v.replace("    xr.store<GM_BM, 128>(r0, 0, g * G);\n"
                  "    xr.store<GM_BM, 128>(r1, 0, g * G + 128);\n", "")
    v = v.replace("    xr.store<GM_BM, G>(r, 0, g * G);\n", "")
    v = v.replace("    auto r = xr.load<GM_BM, G>(0, g * G);\n",
                  "    auto r = matmul<GM_BM, G, G>(x.template load<GM_BM, G>(0, g * G), hm,\n"
                  "                                 full<float, GM_BM, G>(0.0f));\n")
    v = v.replace("GM_BM * GM_K * 5", "GM_BM * GM_K * 1")
    v = v.replace("scratch<3>", "scratch<2>").replace("scratch<7>", "scratch<6>").replace("scratch<8>", "scratch<7>")
    v = v.replace("XQ xq, XR xr,\n                       SX sx", "XQ xq, SX sx")
    v = v.replace("XQ xq, XR xr, SX sx", "XQ xq, SX sx")
    v = v.replace("rotate_and_quantize(x, h, xq, xr, sx)", "rotate_and_quantize(x, h, xq, sx)")
    v = v.replace("GM_ROT 0", "GM_ROT 0")  # ensure variant differs only by XR removal
    v = "// IDEA: recompute the rotation instead of keeping it in f32\n" + v
    vpath = os.path.join(self.tmp, "noxr.cpp")
    with open(vpath, "w") as f:
      f.write(v)
    self.run_cli("gate", run, vpath, "--limit", "3", "--sim-top", "1")
    cands = r.candidates()
    ready = [c for c in cands.values() if c["status"] == "ready" and c["vid"] != "seed"]
    self.assertTrue(ready, json.dumps(list(cands.values()), indent=1)[:2000])
    exp = [json.loads(l) for l in open(self.exp)]
    self.assertTrue(any(x.get("stage") == "gate" and x.get("ok") for x in exp))
    # Pack the best one for the v5e.
    bundle = os.path.join(self.tmp, "bundle")
    self.run_cli("pack", run, "--device", "v5e", "--top", "1", "--max-ratio", "100",
                 "-o", bundle)
    m = json.load(open(os.path.join(bundle, "manifest.json")))
    self.assertEqual(len(m["entries"]), 2)
    self.assertTrue(m["entries"][0]["incumbent"])
    for e in m["entries"]:
      self.assertTrue(os.path.getsize(os.path.join(bundle, e["file"])) > 0)
    for f in ("tpu_judge.py", "mosaic_sim.py", "targets/w8a8_convrot_gemm.py"):
      self.assertTrue(os.path.exists(os.path.join(bundle, f)), f)
    # Judge results as tpu_judge.py writes them: a win, unconfirmed.
    cid = m["entries"][1]["cid"]
    res = os.path.join(self.tmp, "results.jsonl")
    with open(res, "w") as f:
      f.write(json.dumps({"event": "bundle", "device": "v5e", "confirm": False}) + "\n")
      f.write(json.dumps({"cid": m["entries"][0]["cid"], "incumbent": True, "ok": True}) + "\n")
      f.write(json.dumps({"cid": cid, "ok": True, "ms": 0.27, "inc_ms": 0.28,
                          "ratio": 0.964, "noise": 0.002, "win": True}) + "\n")
    self.run_cli("ingest", run, res)
    r = self.E.Run(run)
    self.assertEqual(r.cfg["incumbent"]["v5e"]["vid"], "seed")  # not confirmed yet
    self.assertTrue(r.candidates()[cid]["judged"]["v5e"]["win"])
    # The confirmation bundle holds only that win; its result makes it the incumbent.
    self.run_cli("pack", run, "--device", "v5e", "--confirm", "-o", bundle)
    m = json.load(open(os.path.join(bundle, "manifest.json")))
    self.assertEqual([e["cid"] for e in m["entries"][1:]], [cid])
    # A control rides along: the seed at other knob settings, never judged
    # before. It is recorded as a judgement, not taken for a confirmed win.
    ctl = next(c["cid"] for c in r.candidates().values()
               if c["vid"] == "seed" and c["status"] == "ready"
               and c["params"] != r.cfg["incumbent"]["v5e"]["params"])
    with open(res, "w") as f:
      f.write(json.dumps({"event": "bundle", "device": "v5e", "confirm": True}) + "\n")
      f.write(json.dumps({"cid": cid, "ok": True, "ms": 0.271, "ratio": 0.966,
                          "win": True}) + "\n")
      f.write(json.dumps({"cid": ctl, "ok": True, "ms": 0.281, "ratio": 1.003,
                          "win": False}) + "\n")
    self.run_cli("ingest", run, res)
    r = self.E.Run(run)
    self.assertEqual(r.cfg["incumbent"]["v5e"]["vid"], r.candidates()[cid]["vid"])
    self.assertTrue(r.candidates()[cid]["judged"]["v5e"]["confirmed"])
    jc = r.candidates()[ctl]["judged"]["v5e"]
    self.assertEqual((jc.get("ok"), jc.get("win"), jc.get("confirmed")), (True, False, None))
    self.assertEqual(r.cfg["incumbent"]["v6e"]["vid"], "seed")
    # The prompt carries the result and the idea.
    self.run_cli("prompt", run)
    prompt = open(os.path.join(run, "prompt.md")).read()
    self.assertIn("recompute the rotation", prompt)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("--tuda-cc")
  ap.add_argument("--tpu-opt")
  ap.add_argument("--cxx")
  ARGS, rest = ap.parse_known_args()
  unittest.main(argv=[sys.argv[0]] + rest, verbosity=2)
