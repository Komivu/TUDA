"""CPU tests of dispatch plan selection.

With arguments TUDA_ENGINE TUDA_PACK MOCK_PJRT the driver also runs end to end
against the real engine on the tracing mock device. Only the JAX reference,
which needs a TPU, is replaced.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import tune_dispatch as tune

TOOLS = []


def process(rows, digest="d"):
  trials = [dict(name=n, relative=r, median_us=100 * r, p95_us=p) for n, r, p in rows]
  return dict(bf16_fnv1a64=digest, tuning=dict(search=trials, fastest=min(rows, key=lambda x: x[1])[0]))


class Selection(unittest.TestCase):
  def test_median_over_processes_then_simplest_within_tolerance(self):
    # w32 wins one noisy process by a lot. It is not the best median.
    runs = [process([("w1", 1, 100), ("w4", .41, 260), ("w8", .40, 420), ("w32", w, 1600)])
            for w in (.30, .43, .44)]
    table = tune.combine(runs)
    self.assertEqual([r["name"] for r in table], ["w1", "w4", "w8", "w32"])
    self.assertEqual(table[3]["relative_range"], [.30, .44])
    self.assertEqual(tune.choose(table, .05), dict(selected="w4", fastest="w8", tied=["w4", "w8"]))
    self.assertEqual(tune.choose(table, 0)["selected"], "w8")
    self.assertEqual(tune.choose(table, 0, max_p95_us=300)["selected"], "w4")
    self.assertEqual(tune.choose(table, 0, max_p95_us=1), dict(selected="w1", fastest=None, tied=[]))

  def test_failed_plans_and_bad_data(self):
    run = process([("w1", 1, 1), ("w2", .5, 1)])
    bad = process([("w1", 1, 1), ("w2", .5, 1)])
    bad["tuning"]["search"][1]["error"] = "out of memory"
    self.assertEqual(tune.choose(tune.combine([run, bad]), .05)["selected"], "w1")
    with self.assertRaisesRegex(ValueError, "different plans"):
      tune.combine([run, process([("w1", 1, 1)])])
    with self.assertRaisesRegex(ValueError, "invalid median_us for w2"):
      tune.combine([process([("w1", 1, 1), ("w2", float("nan"), 1)])])
    with self.assertRaisesRegex(ValueError, "failed on replay"):
      tune.replay_summary(dict(selected="w2"), tune.combine([bad]))
    self.assertAlmostEqual(
        tune.replay_summary(dict(selected="w1"), tune.combine([run]))["regret"], 1)

  def test_small_gains_keep_the_baseline(self):
    table = tune.combine([process([("w1", 1, 1), ("w2", .98, 1), ("w4", .94, 1)])])
    self.assertEqual(tune.choose(table, .05), dict(selected="w4", fastest="w4", tied=["w2", "w4"]))
    table = tune.combine([process([("w1", 1, 1), ("w2", .97, 1)])])
    self.assertEqual(tune.choose(table, .05)["selected"], "w1")

  def test_latency_limit_on_replay(self):
    table = tune.combine([process([("w1", 1, 100), ("w4", .41, 260), ("w32", .30, 1600)])])
    result = tune.replay_summary(dict(selected="w4"), table, 300)
    self.assertEqual((result["best"], result["regret"], result["within_limit"]), ("w4", 0, True))
    self.assertEqual(tune.replay_summary(dict(selected="w4"), table)["best"], "w32")
    self.assertFalse(tune.replay_summary(dict(selected="w4"), table, 200)["within_limit"])
    result = tune.replay_summary(dict(selected="w1"), table, 50)
    self.assertEqual((result["best"], result["regret"], result["within_limit"]), (None, None, False))


class Inputs(unittest.TestCase):
  # The same digests are pinned for tuda::bench::DenseInput in test_dispatch.cpp.
  DIGESTS = {
      "walk": ["ba4b8813a6c92825", "9f1ea94254752825", "fe050612d7327c25"],
      "mixed": ["29b8a304ada8b01f", "ce112b513237e21d", "8ca4a68effff2d88"],
      "periodic": ["5ed07ec576fb830d", "7e73713ae1b394da", "df2601c14883ad34"]}

  @unittest.skipUnless(importlib.util.find_spec("ml_dtypes"), "needs ml_dtypes")
  def test_generators(self):
    import bench_dispatch as bench
    self.assertEqual(set(bench.PATTERNS), set(self.DIGESTS))
    for pattern, digests in self.DIGESTS.items():
      got = [bench.fingerprint(x) for x in bench.host_inputs((1, 2, 256, 128), pattern)]
      self.assertEqual(got, digests, pattern)

  @unittest.skipUnless(importlib.util.find_spec("ml_dtypes"), "needs ml_dtypes")
  def test_walk_counts_calls(self):
    import bench_dispatch as bench
    import numpy as np
    from ml_dtypes import bfloat16

    def attention(q, k, v, calls):
      q, k, v = [x.astype(np.float32) for x in (q, k, v)]
      for _ in range(calls):
        s = np.einsum("bhqd,bhkd->bhqk", q, k) / np.float32(128 ** .5)
        p = np.exp(s - s.max(-1, keepdims=True))
        q = (np.einsum("bhqk,bhkd->bhqd", p, v) / p.sum(-1, keepdims=True)).astype(bfloat16).astype(np.float32)
      return q.astype(bfloat16)

    walk = bench.host_inputs((1, 2, 256, 128), "walk")
    good = bench.validate(walk, attention(*walk, 8), 8)
    self.assertTrue(good["counts_calls"] and good["rel_l2"] < .001)
    mean = np.broadcast_to(walk[2].astype(np.float32).mean(2, keepdims=True), walk[0].shape).astype(bfloat16)
    q, k, v = walk
    for wrong in (attention(*walk, 7), attention(*walk, 9), attention(k, q, v, 8), attention(q, v, k, 8), mean):
      with self.assertRaisesRegex(ValueError, "NumPy mismatch"):
        bench.validate(walk, wrong, 8)
    # The older default accepts a chain that stops after two calls.
    mixed = bench.host_inputs((1, 2, 256, 128), "mixed")
    self.assertFalse(bench.validate(mixed, attention(*mixed, 2), 8)["counts_calls"])


class EndToEnd(unittest.TestCase):
  def setUp(self):
    if not TOOLS:
      self.skipTest("needs TUDA_ENGINE TUDA_PACK MOCK_PJRT")

  def run_driver(self, corrupt_after=None):
    engine, pack, plugin = TOOLS
    env = dict(os.environ, TUDA_MOCK_PJRT_TRACE="1", TUDA_PJRT_PLUGIN=plugin)
    real = subprocess.check_output
    commands = []

    def check_output(cmd, text):
      cmd = [str(c) for c in cmd]
      commands.append(cmd)
      if cmd[1].endswith("bench_dispatch.py"):
        # What JAX would report, from the engine's blocking path.
        calls = cmd[cmd.index("--calls") + 1]
        row = json.loads(real([engine, "attn", "--bundle", bundle, "--bench", "--check-output", "--warmup", "0",
                               "--iters", "1", "--graph-calls", calls], text=True, env=env).splitlines()[-1])
        return json.dumps(dict(module_sha256=hashlib.sha256(Path(cmd[2]).read_bytes()).hexdigest(),
                               bf16_fnv1a64=row["bf16_fnv1a64"], platform_version="mock-1"))
      out = real(cmd, text=True, env=env)
      if corrupt_after is not None and len(commands) > (2 if corrupt_after == "interrupt" else corrupt_after):
        if corrupt_after == "interrupt":
          raise KeyboardInterrupt
        out = out.replace('"bf16_fnv1a64": "', '"bf16_fnv1a64": "bad')
      return out

    with tempfile.TemporaryDirectory() as tmp:
      bundle, out = os.path.join(tmp, "dense"), Path(tmp) / "plans.json"
      os.makedirs(bundle)
      (Path(tmp) / "body").write_bytes(b"B")
      ty = "bf16[1,2,256,128]"
      subprocess.run([pack, "--kernel-name", "flash_attention_dit", "--body", os.path.join(tmp, "body"),
                      *["--operand", ty] * 3, "--result", ty, "-o",
                      os.path.join(bundle, "flash_attention_dit.stablehlo.mlir")], check=True,
                     stderr=subprocess.DEVNULL)
      argv = ["tune_dispatch.py", "--engine", engine, "--bundle", bundle, "--out", str(out), "--calls", "4",
              "--inflight", "2", "--depth", "4", "--processes", "2", "--replays", "1", "--iters", "4",
              "--warmup", "0", "--rounds", "2"]
      error = None
      with mock.patch("sys.argv", argv), mock.patch.object(tune.subprocess, "check_output", check_output), \
           contextlib.redirect_stdout(io.StringIO()):
        try:
          tune.main()
        except (ValueError, KeyboardInterrupt) as e:
          error = str(e)
      return json.loads(out.read_text()), commands, error

  def test_driver(self):
    report, commands, error = self.run_driver()
    self.assertIsNone(error)
    self.assertEqual(report["status"], "complete")
    # Two references, then two processes per objective, then one replay each.
    self.assertEqual(len(commands), 2 + 2 * 2 + 2)
    chain = report["objectives"]["chain_us"]
    self.assertEqual([r["name"] for r in chain["search"]], ["g1_i1", "g1_i2", "g2_i1", "g2_i2", "g4_i1"])
    engine_runs = [c for c in commands if "--tune-plan" in c]
    for c, (calls, depth) in zip(engine_runs, [("4", "1")] * 2 + [("1", "4")] * 2):
      for flag, value in (("--chain", calls), ("--async-depth", depth), ("--iters", "4"), ("--rounds", "2"),
                          ("--warmup", "0"), ("--input-pattern", "walk")):
        self.assertEqual(c[c.index(flag) + 1], value, c)
    single = report["objectives"]["independent_us"]
    self.assertEqual([r["name"] for r in single["search"]], ["g1_i1", "g1_i1_w2", "g1_i1_w4"])
    for entry in (chain, single):
      self.assertTrue(all(not r["errors"] for r in entry["search"] + entry["replay"]))
      self.assertGreaterEqual(entry["result"]["regret"], 0)
      self.assertIn(entry["choice"]["selected"], entry["choice"]["tied"])

  def test_wrong_output(self):
    report, _, error = self.run_driver(corrupt_after=2)
    self.assertIn("bf16_fnv1a64", error)
    self.assertEqual((report["status"], report["objectives"]), ("failed", {}))
    # A failure during replay keeps the frozen choice but says so.
    report, _, error = self.run_driver(corrupt_after=2 + 4)
    self.assertIn("bf16_fnv1a64", error)
    self.assertEqual(report["status"], "failed")
    self.assertNotIn("result", report["objectives"]["chain_us"])
    report, _, _ = self.run_driver(corrupt_after="interrupt")
    self.assertEqual((report["status"], report["error"]), ("failed", "KeyboardInterrupt"))


if __name__ == "__main__":
  TOOLS = sys.argv[1:4] if len(sys.argv) == 4 else []
  unittest.main(argv=sys.argv[:1])
