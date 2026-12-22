#!/usr/bin/env python3
"""Judges a tuda-evolve bundle on a TPU: correct first, then faster or not.

  python3 tpu_judge.py BUNDLE --out results.jsonl [--rounds 9] [--iters 20]

Correctness, per candidate (and the incumbent, which must pass too):
  - the reference is the target's own math run by XLA (jax_reference),
    never another kernel;
  - three input sets with seeds drawn here at run time (not in the bundle),
    of different distributions (target.make_inputs: normal, outlier
    channels, very different row scales);
  - every output element is compared (target.compare), NaN and Inf fail;
  - stale-output check: the candidate runs on set A, then B, then A again,
    and each output must match its own set's reference.
Timing, against the incumbent in the same process:
  - rounds alternate the order (incumbent first, then candidate first);
  - each round runs --iters calls cycling over the three input sets, so no
    call sees the inputs of the call before it;
  - the round time is the mean call time; the ratio is the median over
    rounds of candidate/incumbent; noise is the spread of the incumbent's
    own rounds (half the inter-quartile range, relative);
  - a win needs ratio < 1 - max(1%, 3 x noise), and the outputs of the last
    timed calls are checked again.
A win is a claim until `tuda_evolve.py pack --confirm` judges it again in a
fresh process.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# jax at the pinned commit asks Mosaic for serialization version 22 on libtpu
# 0.0.55, which jaxlib 0.12.1 can't write; 0.0.55 reads 20 as well (only for
# the Pallas path; TUDA's StableHLO carries its own Mosaic).
try:
  import jaxlib
  from jax._src import tpu_custom_call
  if jaxlib.__version__ == "0.12.1":
    tpu_custom_call.ir_version_override = lambda: 20
except Exception:  # noqa: BLE001
  pass


def load_target(bundle, name):
  path = os.path.join(bundle, "targets", name + ".py")
  spec = importlib.util.spec_from_file_location("target_" + name, path)
  m = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(m)
  return m


class Exe:
  def __init__(self, path, dev, backend):
    from jax._src import compiler
    from jax._src.interpreters import mlir as jmlir
    from jax._src.lib import _jax as xc
    from jax._src.lib.mlir import ir
    with jmlir.make_ir_context():
      module = ir.Module.parse(open(path).read())
      opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
      self.exe = compiler.backend_compile_and_load(backend, module, xc.DeviceList((dev,)),
                                                    opts, [])

  def __call__(self, inputs):
    res = self.exe.execute_sharded(inputs)
    return [o[0] for o in res.disassemble_into_single_device_arrays()][0]


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("bundle")
  ap.add_argument("--out", required=True)
  ap.add_argument("--rounds", type=int, default=9)
  ap.add_argument("--iters", type=int, default=20)
  ap.add_argument("--any-device", action="store_true",
                  help="run even if the device is not the bundle's")
  a = ap.parse_args()
  import jax
  import jax.numpy as jnp
  from jax._src import xla_bridge

  with open(os.path.join(a.bundle, "manifest.json")) as f:
    m = json.load(f)
  tgt = load_target(a.bundle, m["target"])
  dev = jax.devices()[0]
  backend = xla_bridge.get_backend()

  def log(rec):
    with open(a.out, "a") as f:
      f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)

  log({"event": "bundle", "device": m["device"], "device_kind": dev.device_kind,
       "confirm": m.get("confirm", False), "target": m["target"], "problem": m["problem"]})
  if dev.device_kind != m["device_kind"] and not a.any_device:
    log({"event": "error", "why": f"bundle is for {m['device_kind']}, this is {dev.device_kind}"})
    return 2

  # Inputs: three sets, seeds from the OS, never written anywhere before use.
  seeds = [int.from_bytes(os.urandom(4), "little") for _ in range(3)]
  dists = ["normal", "outliers", "rows"]
  sets, refs = [], []
  ref_fn = jax.jit(tgt.jax_reference)
  for s, dist in zip(seeds, dists):
    host = tgt.make_inputs(np.random.default_rng(s), m["dims"], dist)
    dv = []
    for x, t in zip(host, m["operands"]):
      dt = t.split("[")[0]
      jdt = {"bf16": jnp.bfloat16, "f32": jnp.float32, "s8": jnp.int8,
             "s32": jnp.int32}[dt]
      dv.append(jax.device_put(jnp.asarray(x).astype(jdt), dev))
    sets.append(dv)
    refs.append(np.asarray(jnp.asarray(ref_fn(*dv)).astype(jnp.float32)))
  log({"event": "inputs", "seeds": seeds, "dists": dists})

  def check(exe, k):
    out = np.asarray(jnp.asarray(exe(sets[k])).astype(jnp.float32))
    return tgt.compare(out, refs[k])

  def correctness(exe):
    for k in (0, 1, 2, 0):  # A, B, C, then A again: no stale output
      ok, why = check(exe, k)
      if not ok:
        return False, f"{dists[k]} set: {why}"
    return True, why

  def round_ms(exe):
    jax.block_until_ready(exe(sets[0]))
    t0 = time.perf_counter()
    r = None
    for i in range(a.iters):
      r = exe(sets[i % 3])
    jax.block_until_ready(r)
    return (time.perf_counter() - t0) / a.iters * 1e3

  entries = m["entries"]
  inc = next(e for e in entries if e["incumbent"])
  try:
    inc_exe = Exe(os.path.join(a.bundle, inc["file"]), dev, backend)
    ok, why = correctness(inc_exe)
  except Exception as e:  # noqa: BLE001
    ok, why = False, str(e).splitlines()[0][:300]
  log({"cid": inc["cid"], "incumbent": True, "ok": ok, "check": why})
  if not ok:
    log({"event": "error", "why": "the incumbent fails its own check; nothing judged"})
    return 3

  for e in entries:
    if e["incumbent"]:
      continue
    rec = {"cid": e["cid"], "est_ms": e.get("est_ms")}
    try:
      t0 = time.time()
      exe = Exe(os.path.join(a.bundle, e["file"]), dev, backend)
      rec["compile_s"] = round(time.time() - t0, 2)
      ok, why = correctness(exe)
      rec["ok"], rec["check"] = ok, why
      if not ok:
        rec["why"] = "wrong output: " + why
        log(rec)
        continue
      cand, base = [], []
      for r in range(a.rounds):
        if r % 2 == 0:
          base.append(round_ms(inc_exe))
          cand.append(round_ms(exe))
        else:
          cand.append(round_ms(exe))
          base.append(round_ms(inc_exe))
      cand, base = np.array(cand), np.array(base)
      ratio = float(np.median(cand / base))
      q1, q3 = np.percentile(base, [25, 75])
      noise = float((q3 - q1) / 2 / np.median(base))
      ok2, why2 = check(exe, (a.iters - 1) % 3)
      rec.update(ms=round(float(np.median(cand)), 5), inc_ms=round(float(np.median(base)), 5),
                 ratio=round(ratio, 4), noise=round(noise, 4),
                 win=bool(ok2 and ratio < 1 - max(0.01, 3 * noise)))
      if not ok2:
        rec["ok"], rec["why"] = False, "wrong output after timing: " + why2
    except Exception as ex:  # noqa: BLE001
      rec["ok"] = False
      text = str(ex).strip()
      rec["why"] = (text.splitlines()[0] if text else type(ex).__name__)[:400]
    log(rec)
  return 0


if __name__ == "__main__":
  sys.exit(main())
