# Runs fuzz batches (fuzz_gen.py) on a TPU VM: watches the bucket inbox for
# batch .tgz files, runs each case's StableHLO module on the TPU, compares
# with the expected outputs in the batch and uploads a result JSON (plus the
# TPU outputs of the cases that did not match). Between batches it runs a
# tiny TPU op every minute so the VM never looks idle.
#
# A case that never finishes (a goto loop whose counter a reduction deleted)
# hangs the TPU. A watchdog then ends the process after TUDA_FUZZ_TIMEOUT
# seconds (default 120); started again, the runner reports that case as hung
# and goes on with the rest of the batch. So run it in a loop:
#
#   nohup sh -c 'while :; do python3 tpu_runner.py; sleep 3; done' \
#     > runner.log 2>&1 &
#
# Needs jax with a TPU backend and s5cmd with credentials for the bucket.
import json, os, subprocess, tarfile, threading, time, traceback
import numpy as np
import jax, jax.numpy as jnp
from jax._src import compiler, xla_bridge
from jax._src.interpreters import mlir as jmlir
from jax._src.lib import _jax as xc
from jax._src.lib.mlir import ir

INBOX = os.environ.get("TUDA_FUZZ_INBOX", "")
OUT = os.environ.get("TUDA_FUZZ_RESULTS", "")
WORK = os.environ.get("TUDA_FUZZ_WORK", "/content/fuzz/work")
TIMEOUT = float(os.environ.get("TUDA_FUZZ_TIMEOUT", "120"))
STATE = os.path.join(WORK, "running.json")
os.makedirs(WORK, exist_ok=True)
dev = jax.devices()[0]
running_since = None  # time the current case started, for the watchdog


def watchdog():
  while True:
    time.sleep(5)
    t0 = running_since
    if t0 is not None and time.time() - t0 > TIMEOUT:
      log(f"case did not finish in {TIMEOUT:.0f} s; exiting")
      os._exit(3)


def log(*a):
  print(time.strftime("%H:%M:%S"), *a, flush=True)


def run_tuda(path, inputs):
  backend = xla_bridge.get_backend()
  with jmlir.make_ir_context():
    module = ir.Module.parse(open(path).read())
    opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
    exe = compiler.backend_compile_and_load(backend, module,
                                            xc.DeviceList((dev,)), opts, [])
  bufs = [jax.device_put(x, dev) for x in inputs]
  res = exe.execute_sharded(bufs)
  return [np.asarray(o[0]) for o in res.disassemble_into_single_device_arrays()]


def s5(*args):
  return subprocess.run(["s5cmd", *args], capture_output=True, text=True)


def compare(got, want, rtol):
  errs, ok = [], True
  for g, w in zip(got, want):
    if g.shape != w.shape or g.dtype != w.dtype:
      ok = False
      errs.append(f"shape/dtype {g.shape} {g.dtype} vs {w.shape} {w.dtype}")
      continue
    if np.issubdtype(w.dtype, np.integer) or w.dtype == np.bool_:
      bad = int(np.sum(g != w))
      ok &= bad == 0
      errs.append(bad)
      continue
    g64, w64 = g.astype(np.float64), w.astype(np.float64)
    tol = rtol * np.maximum(1.0, np.abs(w64))
    bad = int(np.sum(~(np.abs(g64 - w64) <= tol) & ~(np.isnan(g64) & np.isnan(w64))))
    ok &= bad == 0
    errs.append({"bad": bad,
                 "max_abs": float(np.nanmax(np.abs(g64 - w64))) if g64.size else 0.0})
  return ok, errs


def run_batch(key):
  name = os.path.basename(key)[:-len(".tgz")]
  d = os.path.join(WORK, name)
  os.makedirs(d, exist_ok=True)
  r = s5("cp", INBOX + os.path.basename(key), d + "/batch.tgz")
  if r.returncode:
    log("download failed", r.stderr)
    return
  with tarfile.open(d + "/batch.tgz") as t:
    t.extractall(d, filter="data")
  man = json.load(open(d + "/manifest.json"))
  # Cases that hung an earlier run of this batch (see watchdog).
  hung_file = d + "/hung.txt"
  if os.path.exists(STATE):
    st = json.load(open(STATE))
    if st["batch"] == name:
      with open(hung_file, "a") as f:
        f.write(st["kernel"] + "\n")
    os.remove(STATE)
  hung = set(open(hung_file).read().split()) if os.path.exists(hung_file) else set()
  results, bad_names = [], []
  global running_since
  for k in man["kernels"]:
    rec = {"name": k["name"]}
    if k["name"] in hung:
      rec.update(accepted=True, match=False,
                 error=f"did not finish in {TIMEOUT:.0f} s (hung the TPU)")
      results.append(rec)
      continue
    json.dump({"batch": name, "kernel": k["name"]}, open(STATE, "w"))
    running_since = time.time()
    try:
      inputs = [np.load(os.path.join(d, f)) for f in k["inputs"]]
      want = [np.load(os.path.join(d, f)) for f in k["outputs"]]
      t0 = time.time()
      got = run_tuda(os.path.join(d, k["stablehlo"]), inputs)
      rec["seconds"] = round(time.time() - t0, 3)
      rec["accepted"] = True
      ok, errs = compare(got, want, k.get("rtol", 1e-5))
      rec["match"], rec["errs"] = bool(ok), errs
      if not ok:
        for i, g in enumerate(got):
          np.save(os.path.join(d, k["name"], f"got{i}.npy"), g)
        bad_names.append(k["name"])
    except Exception as e:
      rec["accepted"] = False
      # Mosaic puts the reason and the failing op first, then the module.
      msg = str(e)
      at = msg.find("The MLIR operation involved")
      rec["error"] = msg[:1500] + ("\n" + msg[at:at + 2500] if at > 1500 else "")
    running_since = None
    results.append(rec)
  if os.path.exists(STATE):
    os.remove(STATE)
  out = d + "/result.json"
  json.dump({"batch": name, "results": results}, open(out, "w"), indent=1)
  s5("cp", out, OUT + name + ".json")
  if bad_names:
    with tarfile.open(d + "/got.tgz", "w:gz") as t:
      for b in bad_names:
        t.add(os.path.join(d, b), arcname=b)
    s5("cp", d + "/got.tgz", OUT + name + ".got.tgz")
  s5("rm", INBOX + os.path.basename(key))
  m = sum(1 for r in results if r.get("match"))
  log(f"batch {name}: {m}/{len(results)} match")


def main():
  if not INBOX or not OUT:
    raise SystemExit("set TUDA_FUZZ_INBOX and TUDA_FUZZ_RESULTS (s3://.../) before running")
  threading.Thread(target=watchdog, daemon=True).start()
  x = jnp.ones((256, 256), jnp.float32)
  last_keep = 0.0
  while True:
    try:
      r = s5("ls", INBOX + "*.tgz")
      keys = sorted(l.split()[-1] for l in r.stdout.splitlines()
                    if l.strip().endswith(".tgz"))
      for k in keys:
        run_batch(k)
      if time.time() - last_keep > 60:
        (x @ x).block_until_ready()
        last_keep = time.time()
    except Exception:
      log(traceback.format_exc())
    time.sleep(10)


if __name__ == "__main__":
  main()
