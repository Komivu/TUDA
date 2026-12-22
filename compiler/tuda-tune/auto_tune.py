#!/usr/bin/env python3
"""auto_tune.py: multi-kernel & dynamic-workload auto-tuning pipeline for TUDA.

Automates the 4-stage tuning workflow for a whole model / graph spec (JSON):

  1. build   (CPU) enumerate & compile every kernel's candidate space into one
             portable bundle directory (supports dynamic-shape `--workload`
             weighted distributions, e.g. 1024x1024 + 512x512).
  2. run     (TPU) crash-resumable measurement of every kernel in the bundle:
             fast sequential sweep -> interleaved Top-K tournament finals
             (cancelling TPU thermal/clock drift) -> pick into a tune DB.
  3. env     emit shell variables (`GQ_BM=... G2_BN=...`) or `TUDA_TUNE_DB`
             settings resolved from the tune DB for `build_block.sh` /
             `build_zimage.sh` / `build_model.sh`.
  4. verify  (TPU) run the spec's end-to-end graph A/B check (baseline defaults
             vs tuned DB) to confirm whole-graph speedup and numerical accuracy.

Example:
  # Stage 1 (on any Linux/macOS CPU build host):
  python3 compiler/tuda-tune/auto_tune.py build compiler/tuda-tune/specs/zimage.json -o /tmp/zi_bundle

  # Stage 2 (on TPU v5e / v6e):
  python3 compiler/tuda-tune/auto_tune.py run /tmp/zi_bundle --db tune/tpu_v5e.json

  # Stage 3 (export env vars or pass TUDA_TUNE_DB directly to build_zimage.sh):
  python3 compiler/tuda-tune/auto_tune.py env compiler/tuda-tune/specs/zimage.json \
      --db tune/tpu_v5e.json --device "TPU v5 lite"
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import tuda_tune as tt  # noqa: E402

BUNDLE_MANIFEST = "bundle.json"


def load_spec(path):
  with open(path) as f:
    spec = json.load(f)
  if "kernels" not in spec or not isinstance(spec["kernels"], list):
    raise tt.TuneError(f"{path}: spec must contain a 'kernels' list")
  return spec


def _parse_overrides(raw):
  out = {}
  for d in raw:
    k, sep, v = d.partition("=")
    out[k] = v if sep else "1"
  return out


def cmd_build(a):
  spec = load_spec(a.spec)
  overrides = _parse_overrides(a.define)
  os.makedirs(a.out, exist_ok=True)
  common_args = spec.get("tuda_cc_args", [])
  entries = []
  for item in spec["kernels"]:
    if a.only and item["id"] not in a.only:
      continue
    kdir = os.path.join(a.out, item["id"])
    argv = ["build", os.path.join(ROOT, item["source"]),
            "-k", item["kernel"], "-o", kdir, "--root", ROOT,
            "-j", str(a.jobs), "--limit", str(a.limit)]
    if a.tuda_cc:
      argv += ["--tuda-cc", a.tuda_cc]
    if a.cxx:
      argv += ["--cxx", a.cxx]
    defs = dict(item.get("defines", {}))
    for k, v in overrides.items():
      if k in defs:
        defs[k] = v
    for k, v in defs.items():
      argv += ["-D", f"{k}={v}"]
    for op in item.get("operands", []):
      argv += ["--operand", op]
    for res in item.get("results", []):
      argv += ["--result", res]
    for wl in item.get("workloads", []):
      argv += ["--workload", wl]
    for x in common_args + item.get("tuda_cc_args", []):
      argv += [f"-X={x}"]
    rc = tt.main(argv)
    if rc != 0:
      return rc
    entries.append({
        "id": item["id"],
        "kernel": item["kernel"],
        "env_map": item.get("env_map", {}),
    })
  bundle = {
      "tuda_autotune_bundle": 1,
      "name": spec.get("name", os.path.basename(a.spec)),
      "spec": os.path.relpath(os.path.abspath(a.spec), ROOT),
      "entries": entries,
      "verify_cmd": spec.get("verify_cmd"),
  }
  with open(os.path.join(a.out, BUNDLE_MANIFEST), "w") as f:
    json.dump(bundle, f, indent=1)
  shutil.copy(os.path.join(HERE, "tuda_tune.py"), os.path.join(a.out, "tuda_tune.py"))
  shutil.copy(os.path.abspath(__file__), os.path.join(a.out, "auto_tune.py"))
  print(f"Bundle ready: {a.out} ({len(entries)} kernel search spaces)")
  return 0


def cmd_run(a):
  bpath = os.path.join(a.bundle, BUNDLE_MANIFEST)
  with open(bpath) as f:
    bundle = json.load(f)
  deadline = time.time() + a.max_minutes * 60 if a.max_minutes else None
  for item in bundle["entries"]:
    if a.only and item["id"] not in a.only:
      continue
    rem_min = 0.0
    if deadline is not None:
      rem = deadline - time.time()
      if rem <= 0:
        print("auto_tune: time budget exhausted", file=sys.stderr)
        break
      rem_min = max(rem / 60.0, 0.05)
    kdir = os.path.join(a.bundle, item["id"])
    print(f"\n=== Auto-tuning [{item['id']}] ({item['kernel']}) ===", flush=True)
    argv = ["run", kdir,
            "--iters", str(a.iters),
            "--reps", str(a.reps),
            "--finals", str(a.finals),
            "--final-rounds", str(a.final_rounds),
            "--rtol", str(a.rtol)]
    if rem_min > 0:
      argv += ["--max-minutes", str(rem_min)]
    if a.sync:
      argv += ["--sync", a.sync]
    if a.db:
      argv += ["--db", a.db]
    if a.fake:
      argv += ["--fake", a.fake]
    rc = tt.main(argv)
    if rc != 0:
      return rc
  return 0


def cmd_env(a):
  spec = load_spec(a.spec)
  overrides = _parse_overrides(a.define)
  db = tt.load_db(a.db)
  exports = [f"TUDA_TUNE_DB={a.db}", f"TUDA_TUNE_DEVICE={a.device!r}"]
  for item in spec["kernels"]:
    defines = {k: str(v) for k, v in item.get("defines", {}).items()}
    for k, v in overrides.items():
      if k in defines:
        defines[k] = str(v)
    key = tt.problem_key(item["kernel"], item.get("operands", []),
                         item.get("results", []), defines)
    match = next((e for e in db["entries"]
                  if e["device"] == a.device and e["key"] == key), None)
    if not match:
      continue
    for tunable_name, shell_var in item.get("env_map", {}).items():
      if tunable_name in match["defines"]:
        exports.append(f"{shell_var}={match['defines'][tunable_name]}")
  print("\n".join(f"export {x}" for x in exports))
  return 0


def cmd_verify(a):
  spec = load_spec(a.spec)
  db_path = os.path.abspath(a.db)
  env = os.environ.copy()
  env["TUDA_TUNE_DB"] = db_path
  if a.device:
    env["TUDA_TUNE_DEVICE"] = a.device
  if a.tuda_cc:
    env["TUDA_CC"] = a.tuda_cc

  target = spec.get("verify_target")
  if target in ("zimage", "dit_block", "h3"):
    out_dir = a.out or os.path.join(os.path.dirname(db_path), f"verify_{target}")
    directory = "block" if target == "dit_block" else target
    script = os.path.join(ROOT, "engine", directory, f"build_{directory}.sh")
    p_build = subprocess.run(["sh", script, out_dir], cwd=ROOT, env=env)
    if p_build.returncode != 0:
      return p_build.returncode
    sys.path.insert(0, os.path.join(ROOT, "engine"))
    import resolve_config as rc  # noqa: E402
    resolved = rc.verify_built(out_dir)
    # Assert every DB entry matching this spec for the requested device actually took effect.
    db = tt.load_db(db_path)
    device = a.device or env.get("TUDA_TUNE_DEVICE", "")
    if device:
      for item in spec["kernels"]:
        defines = {k: str(v) for k, v in item.get("defines", {}).items()}
        kname = item["kernel"]
        match = None
        for e in db["entries"]:
          if e.get("device") != device or e.get("kernel") != kname:
            continue
          prob = e.get("problem") or {}
          if prob.get("operands") != item.get("operands", []) or prob.get("results") != item.get("results", []):
            continue
          pdefs = prob.get("defines") or {}
          if all(defines.get(k) == str(v) for k, v in pdefs.items()):
            match = e
            break
        if match is None:
          continue
        kid = item["id"]
        # Map spec id -> resolved kernel name (e.g. ew_rms_mod -> rms_mod).
        rname = "rms_mod" if kid == "ew_rms_mod" else kid
        rk = resolved["kernels"].get(rname)
        if not rk:
          raise tt.TuneError(f"verify: resolved_config missing kernel {rname!r} for spec id {kid!r}")
        if not rk.get("source", "").startswith("tune_db"):
          raise tt.TuneError(
              f"verify: DB entry for {kid} ({kname}) on {device!r} did not apply (source={rk.get('source')!r})"
          )
        with open(os.path.join(out_dir, f"{rname}.cfg.json")) as f:
          actual = json.load(f).get("defines") or {}
        for dk, dv in (match.get("defines") or {}).items():
          if dk in rk.get("defines", {}) and str(actual.get(dk)) != str(dv):
            raise tt.TuneError(
                f"verify: {kid} compiled {dk}={actual.get(dk)!r} != DB value {dv!r}"
            )
    print(f"auto-tune verify: config propagation verified in {out_dir}")
    if a.check_build_only:
      return 0
  elif a.check_build_only:
    raise tt.TuneError(f"{a.spec}: --check-build-only requires verify_target zimage, dit_block or h3")

  vcmd = a.cmd or spec.get("verify_cmd")
  if not vcmd:
    raise tt.TuneError(f"{a.spec} defines no verify_cmd (pass --cmd)")
  p = subprocess.run(vcmd, shell=True, cwd=ROOT, env=env)
  return p.returncode


def main(argv=None):
  p = argparse.ArgumentParser(prog="auto-tune", description=__doc__.split("\n")[0])
  sub = p.add_subparsers(dest="cmd", required=True)

  b = sub.add_parser("build", help="compile all kernel search spaces in a spec")
  b.add_argument("spec")
  b.add_argument("-o", "--out", required=True)
  b.add_argument("--only", action="append", default=[])
  b.add_argument("--tuda-cc")
  b.add_argument("--cxx", default=os.environ.get("CXX"))
  b.add_argument("-D", "--define", action="append", default=[],
                 help="override spec problem define KEY=VAL")
  b.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 4)
  b.add_argument("--limit", type=int, default=1000)
  b.set_defaults(fn=cmd_build)

  r = sub.add_parser("run", help="measure & tournament-rank a bundle on TPU")
  r.add_argument("bundle")
  r.add_argument("--db", required=True)
  r.add_argument("--only", action="append", default=[])
  r.add_argument("--iters", type=int, default=25)
  r.add_argument("--reps", type=int, default=3)
  r.add_argument("--finals", type=int, default=5)
  r.add_argument("--final-rounds", type=int, default=7)
  r.add_argument("--rtol", type=float, default=1e-2)
  r.add_argument("--max-minutes", type=float, default=0)
  r.add_argument("--sync")
  r.add_argument("--fake", help=argparse.SUPPRESS)
  r.set_defaults(fn=cmd_run)

  e = sub.add_parser("env", help="print shell exports resolved from a tune DB")
  e.add_argument("spec")
  e.add_argument("--db", required=True)
  e.add_argument("--device", required=True)
  e.add_argument("-D", "--define", action="append", default=[],
                 help="override spec problem define KEY=VAL")
  e.set_defaults(fn=cmd_env)

  v = sub.add_parser("verify", help="run whole-graph verification with TUDA_TUNE_DB")
  v.add_argument("spec")
  v.add_argument("--db", required=True)
  v.add_argument("--device")
  v.add_argument("--cmd")
  v.add_argument("--out", help="output directory for verify build artifacts")
  v.add_argument("--tuda-cc", help="path to tuda-cc executable")
  v.add_argument("--check-build-only", action="store_true",
                 help="build and verify DB config propagation without running on TPU")
  v.set_defaults(fn=cmd_verify)

  a = p.parse_args(argv)
  try:
    return a.fn(a)
  except tt.TuneError as err:
    print(f"auto-tune: {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
  sys.exit(main())
