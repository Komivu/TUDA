"""Shared pieces of tuda-evolve: building variants, the CPU gate, the store."""
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "compiler", "tuda-tune"))
import mosaic_sim as ms  # noqa: E402
import tuda_tune as tt  # noqa: E402

STORE = os.path.join(ROOT, "tune", "evolve")
EXPERIENCE = os.path.join(STORE, "experience.jsonl")
CACHE = os.environ.get("TUDA_EVOLVE_CACHE", os.path.join(ROOT, "build", "tuda-evolve-cache"))


class GateError(Exception):
  pass


def tool(name):
  env = os.environ.get("TUDA_" + name.upper().replace("-", "_"))
  if env:
    return env
  p = os.path.join(ROOT, "build", "compiler", name, name)
  if os.path.exists(p):
    return p
  return name


def cxx():
  if os.environ.get("TUDA_CXX"):
    return os.environ["TUDA_CXX"]
  cache = os.path.join(ROOT, "build", "CMakeCache.txt")
  if os.path.exists(cache):
    for line in open(cache):
      if line.startswith("CMAKE_CXX_COMPILER:"):
        return line.split("=", 1)[1].strip()
  return "clang++"


def load_target(name):
  path = name if name.endswith(".py") else os.path.join(HERE, "targets", name + ".py")
  spec = importlib.util.spec_from_file_location("tuda_evolve_target_" + os.path.basename(path)[:-3], path)
  m = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(m)
  m.NAME = os.path.basename(path)[:-3]
  return m


def text_hash(text):
  return hashlib.sha256(text.encode()).hexdigest()[:12]


def parallel(fn, items, jobs=None):
  """[fn(x)] in order; an exception is returned in place of its result."""
  def safe(x):
    try:
      return fn(x)
    except Exception as e:  # noqa: BLE001
      return e
  with concurrent.futures.ThreadPoolExecutor(max_workers=jobs or os.cpu_count() or 4) as ex:
    return list(ex.map(safe, items))


# ---------------------------------------------------------------- lint

ALLOWED_STD = {"cstdint", "cstddef", "type_traits", "utility", "array", "limits",
               "cmath", "climits", "tuple"}


def lint(text, tgt):
  """Problems that make a variant unacceptable whatever its speed: anything
  that reaches outside the kernel, or that could make the judge's numbers
  mean something other than the kernel's own work."""
  bad = []
  if len(text) > 64 * 1024:
    bad.append("source larger than 64 KiB")
  for inc in re.findall(r'#\s*include\s*([<"][^>"]+[>"])', text):
    name = inc[1:-1]
    if not (inc.startswith("<") and (name.startswith("tuda/") or name in ALLOWED_STD)):
      bad.append(f"include {inc} (only <tuda/...> and a few std headers)")
  for word, why in ((r"\basm\b|__asm__", "inline asm"),
                    (r"#\s*pragma", "#pragma"),
                    (r"\bextern\b", "extern"),
                    (r"__(DATE|TIME|TIMESTAMP|COUNTER|FILE)__", "build-dependent macro"),
                    (r"\bgetenv\b|\bfopen\b|\bsystem\s*\(", "host calls"),
                    (r"\balias\s*=", "output aliasing")):
    if re.search(word, text):
      bad.append(why)
  if "TUDA_KERNEL" not in text and "TUDA_GLOBAL" not in text:
    bad.append("no TUDA_KERNEL / TUDA_GLOBAL")
  return bad


# ---------------------------------------------------------------- build

def declarations(tgt, src, dims):
  """(tunables, candidates, defaults) of a variant for the problem dims."""
  inc = [os.path.join(ROOT, "include")]
  defines = {**{k: str(v) for k, v in tgt.EXTRA_DEFINES.items()},
             **{k: str(v) for k, v in dims.items()}}
  tunables, sets, requires = tt.read_declarations(cxx(), src, inc, defines)
  macros = tt.read_macros(cxx(), src, inc, defines)
  env = {k: v for k, v in macros.items() if k not in tunables}
  env.update({k: int(v) for k, v in dims.items()})
  env.update({k: int(v) for k, v in tgt.EXTRA_DEFINES.items()})
  cands, _ = tt.enumerate_candidates(tunables, sets, requires, env) if tunables else ([{}], 0)
  default = {n: macros[n] for n in tunables if n in macros}
  return tunables, cands, default


def compile_kernel(tgt, src, dims, params, emit, out):
  """tuda-cc the variant; emit 'mosaic' or None (StableHLO). Raises GateError
  with tuda-cc's first error line."""
  ops, res = tgt.operands(dims)
  cmd = [tool("tuda-cc"), src, "-k", tgt.KERNEL]
  for d in (tgt.EXTRA_DEFINES, dims, params):
    cmd += [f"-D{k}={v}" for k, v in d.items()]
  for o in ops:
    cmd += ["--operand", o]
  for r in res:
    cmd += ["--result", r]
  if emit:
    cmd += ["--emit", emit]
  # Packing options the kernel was tuned with (e.g. the scoped VMEM limit);
  # without them the TPU compiler can run out of VMEM on a config that fits.
  cmd += list(getattr(tgt, "TUDA_CC_ARGS", ()))
  cmd += ["-o", out]
  p = subprocess.run(cmd, capture_output=True, text=True)
  if p.returncode:
    msg = (p.stderr or p.stdout).strip().splitlines()
    key = [l for l in msg if "error" in l.lower()] or msg
    first = (key[0] if key else f"tuda-cc exit {p.returncode}").replace(ROOT + os.sep, "")
    raise GateError(first[:400])
  return out


def _cache_path(kind, *parts):
  h = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:20]
  d = os.path.join(CACHE, kind)
  os.makedirs(d, exist_ok=True)
  return os.path.join(d, h)


def mosaic_of(tgt, src, dims, params):
  text = open(src).read()
  path = _cache_path("mosaic", text, tgt.KERNEL, dims, params, tgt.EXTRA_DEFINES) + ".mlir"
  if not os.path.exists(path):
    tmp = path + f".{os.getpid()}.tmp"
    compile_kernel(tgt, src, dims, params, "mosaic", tmp)
    os.replace(tmp, path)
  return path


def cost_of(tgt, src, dims, params):
  text = open(src).read()
  path = _cache_path("cost", text, tgt.KERNEL, dims, params, tgt.EXTRA_DEFINES) + ".json"
  if os.path.exists(path):
    with open(path) as f:
      return json.load(f)
  mlir = mosaic_of(tgt, src, dims, params)
  ins, outs = tgt.specs(dims)
  c = ms.count(mlir, ins, outs)
  with open(path + ".tmp", "w") as f:
    json.dump(c, f)
  os.replace(path + ".tmp", path)
  return c


SIM_DISTS = ("outliers", "rows")


def sim_check(tgt, src, dims, params, seed=0, dists=SIM_DISTS):
  """Runs the variant on the CPU simulator on small problems and inputs;
  (ok, detail)."""
  details = []
  for sd, sp in tgt.sim_problems(params, dims):
    mlir = mosaic_of(tgt, src, sd, sp)
    mod = ms.load_module(mlir)
    ins, outs = tgt.specs(sd)
    for k, dist in enumerate(dists):
      rng = np.random.default_rng(seed * 1000 + k)
      inputs = tgt.make_inputs(rng, sd, dist)
      try:
        got = ms.simulate(mod, inputs, outs, seed=seed + k)[0]
      except ms.SimError as e:
        return False, f"{_dims(sd)} {dist}: {e}"
      except ms.Unsupported as e:
        return None, f"simulator: {e}"
      ok, why = tgt.compare(got, tgt.reference(inputs))
      details.append(f"{_dims(sd)} {dist}: {why}")
      if not ok:
        return False, details[-1]
  return True, "; ".join(details)


def _dims(d):
  return "x".join(str(v) for v in d.values())


# ---------------------------------------------------------------- store

def save_variant(tgt, text):
  vid = text_hash(text)
  d = os.path.join(STORE, "variants", tgt.NAME)
  os.makedirs(d, exist_ok=True)
  path = os.path.join(d, vid + ".cpp")
  if not os.path.exists(path):
    with open(path, "w") as f:
      f.write(text)
  return vid, path


def variant_path(tgt, vid):
  if vid == "seed":
    return os.path.join(ROOT, tgt.SEED_SOURCE)
  return os.path.join(STORE, "variants", tgt.NAME, vid + ".cpp")


def append_experience(rec, path=None):
  path = path or EXPERIENCE
  os.makedirs(os.path.dirname(path), exist_ok=True)
  rec = dict(rec, at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
  with open(path, "a") as f:
    f.write(json.dumps(rec, sort_keys=True) + "\n")


def read_experience(path=None):
  path = path or EXPERIENCE
  if not os.path.exists(path):
    return []
  out = []
  with open(path) as f:
    for line in f:
      try:
        out.append(json.loads(line))
      except json.JSONDecodeError:
        pass
  return out


def candidate_id(vid, params):
  return vid + ":" + ",".join(f"{k}={v}" for k, v in sorted(params.items()))
