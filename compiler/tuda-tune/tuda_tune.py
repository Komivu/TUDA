#!/usr/bin/env python3
"""tuda-tune: search the tunable parameters of a TUDA kernel on a TPU.

A kernel declares its tunable macros with TUDA_TUNABLE / TUDA_TUNE_SET /
TUDA_TUNE_REQUIRE (include/tuda/tune.h). Tuning has three steps, so the
TPU (often a short-lived Colab VM) only does the timing:

  build  (CPU host with a TUDA build) enumerate the candidates of one problem,
         compile each with tuda-cc to StableHLO, write CAND_DIR/manifest.json
  run    (TPU host with jax + libtpu) compile and time every candidate,
         check its output against the default configuration, append one line
         per candidate to CAND_DIR/results.jsonl as soon as it is measured;
         a second run skips what is done, so a reclaimed VM loses at most
         the candidate in flight (one that was started twice and never
         finished is skipped as hung)
  pick   (anywhere) put the fastest correct candidate into a tuning database
         (JSON), keyed by kernel, problem (operand and result types, problem
         defines) and TPU kind

Without a TPU, or to save time on one:

  estimate  rank the candidates with a cost model (compiler/tuda-evolve/
         estimate.py; needs numpy and tpu-opt). --db writes its first choice,
         marked "estimated", unless the database has a measured entry; --top N
         keeps the best N candidates and the default for `run`

`tuda-cc --tune-db DB --tune-device KIND` then compiles the kernel with the
tuned defines for that problem; `show` lists a database.

Example (flash attention of engine, S=4096):

  compiler/tuda-tune/tuda_tune.py build engine/flash_attention_dit_kernel.cpp \\
      -k flash_attention_dit -D FA_B=1 -D FA_H=24 -D FA_S=4096 \\
      --operand 'bf16[1,24,4096,128]' --operand 'bf16[1,24,4096,128]' \\
      --operand 'bf16[1,24,4096,128]' --result 'bf16[1,24,4096,128]' \\
      -o /tmp/tune/fa4096
  # on the TPU VM
  python3 tuda_tune.py run /tmp/tune/fa4096
  python3 tuda_tune.py pick /tmp/tune/fa4096 --db tune/tpu_v5e.json

`build`, `pick` and `show` need only the Python standard library.
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import itertools
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

MANIFEST = "manifest.json"
RESULTS = "results.jsonl"
FORMAT = 1


def _sha256_file(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(65536), b""):
      h.update(chunk)
  return h.hexdigest()


def _json_fp(obj):
  data = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
  return hashlib.sha256(data).hexdigest()[:24]


def measure_fingerprint(a):
  return _json_fp({
      "input_generator": 2,  # pre-v2 random metadata made sparse timing invalid
      "seed": a.seed,
      "rtol": a.rtol,
      "iters": a.iters,
      "reps": a.reps,
      "verify": not getattr(a, "no_verify", False),
  })


class TuneError(Exception):
  pass


# --- C integer expressions ---------------------------------------------------
# The subset tune.h allows: integers, names, unary + - ! ~, * / % + - << >>,
# < <= > >= == !=, & ^ |, && ||, ?:, parentheses. / and % truncate toward
# zero as in C.

_TOKEN = re.compile(r"\s*(?:(\d+)[uUlL]*|([A-Za-z_]\w*)|(<<|>>|<=|>=|==|!=|&&|\|\||[-+*/%<>!~&^|?:()]))")

_BINARY = [  # lowest precedence first
    ("||",), ("&&",), ("|",), ("^",), ("&",), ("==", "!="),
    ("<", "<=", ">", ">="), ("<<", ">>"), ("+", "-"), ("*", "/", "%"),
]


def _tokens(text):
  pos, out = 0, []
  text = text.strip()
  while pos < len(text):
    m = _TOKEN.match(text, pos)
    if not m or m.end() == pos:
      raise TuneError(f"cannot read {text!r} at {text[pos:]!r}")
    pos = m.end()
    if m.group(1) is not None:
      out.append(("num", int(m.group(1))))
    elif m.group(2) is not None:
      out.append(("name", m.group(2)))
    else:
      out.append(("op", m.group(3)))
  return out


def _cdiv(a, b, op):
  if b == 0:
    raise TuneError("division by zero")
  q = abs(a) // abs(b)
  q = q if (a >= 0) == (b >= 0) else -q
  return q if op == "/" else a - q * b


def _apply(op, a, b):
  if op in ("/", "%"):
    return _cdiv(a, b, op)
  return {
      "*": lambda: a * b, "+": lambda: a + b, "-": lambda: a - b,
      "<<": lambda: a << b, ">>": lambda: a >> b,
      "<": lambda: int(a < b), "<=": lambda: int(a <= b),
      ">": lambda: int(a > b), ">=": lambda: int(a >= b),
      "==": lambda: int(a == b), "!=": lambda: int(a != b),
      "&": lambda: a & b, "^": lambda: a ^ b, "|": lambda: a | b,
      "&&": lambda: int(bool(a) and bool(b)),
      "||": lambda: int(bool(a) or bool(b)),
  }[op]()


def evaluate(text, env):
  """Value of the C integer expression `text`; names are looked up in env."""
  toks = _tokens(text)
  pos = [0]

  def peek():
    return toks[pos[0]] if pos[0] < len(toks) else ("end", None)

  def take():
    t = peek()
    pos[0] += 1
    return t

  def primary():
    kind, v = take()
    if kind == "num":
      return v
    if kind == "name":
      if v not in env:
        raise TuneError(f"unknown name {v} in {text!r} (give it with -D)")
      return int(env[v])
    if (kind, v) == ("op", "("):
      r = ternary()
      if take() != ("op", ")"):
        raise TuneError(f"missing ) in {text!r}")
      return r
    if kind == "op" and v in "+-!~":
      x = primary()
      return {"+": x, "-": -x, "!": int(not x), "~": ~x}[v]
    raise TuneError(f"unexpected {v!r} in {text!r}")

  def binary(level):
    if level == len(_BINARY):
      return primary()
    left = binary(level + 1)
    while peek()[0] == "op" and peek()[1] in _BINARY[level]:
      op = take()[1]
      left = _apply(op, left, binary(level + 1))
    return left

  def ternary():
    cond = binary(0)
    if peek() == ("op", "?"):
      take()
      a = ternary()
      if take() != ("op", ":"):
        raise TuneError(f"missing : in {text!r}")
      b = ternary()
      return a if cond else b
    return cond

  value = ternary()
  if pos[0] != len(toks):
    raise TuneError(f"trailing text in {text!r}")
  return value


def split_top(text, sep=","):
  """Split at commas outside parentheses."""
  parts, depth, cur = [], 0, ""
  for c in text:
    if c == "(":
      depth += 1
    elif c == ")":
      depth -= 1
    if c == sep and depth == 0:
      parts.append(cur)
      cur = ""
    else:
      cur += c
  parts.append(cur)
  return [p.strip() for p in parts if p.strip()]


# --- declarations --------------------------------------------------------------

_MARKER = re.compile(r'tuda_tune_marker\s*\(\s*"(\w+)"\s*,\s*"(\w*)"\s*,\s*"((?:[^"\\]|\\.)*)"\s*\)')


class Declarations(tuple):
  """(tunables {name: [value exprs]}, sets [(name, expr)], requires [expr]),
  with the TUDA_TUNE_INDEX declarations [(kernel, operand expr, rows expr)] as
  .indices."""

  def __new__(cls, tunables, sets, requires, indices):
    self = super().__new__(cls, (tunables, sets, requires))
    self.indices = indices
    return self


def parse_declarations(preprocessed):
  """Declarations from the -DTUDA_TUNE_LIST preprocessor output."""
  tunables, sets, requires, indices = {}, [], [], []
  for kind, name, arg in _MARKER.findall(preprocessed):
    arg = arg.replace('\\"', '"').replace("\\\\", "\\")
    if kind == "tunable":
      if name in tunables:
        raise TuneError(f"TUDA_TUNABLE({name}) declared twice")
      tunables[name] = split_top(arg)
    elif kind == "set":
      sets.append((name, arg))
    elif kind == "index":
      operand, rows = split_top(arg)
      indices.append((name, operand, rows))
    else:
      requires.append(arg)
  return Declarations(tunables, sets, requires, indices)


def read_declarations(cxx, source, includes, defines):
  cmd = [cxx, "-E", "-P", "-x", "c++", "-std=c++17", "-DTUDA_TUNE_LIST",
         "-DTUDA_HOST_COMPILE"]
  cmd += [f"-I{d}" for d in includes] + [f"-D{k}={v}" for k, v in defines.items()]
  cmd.append(source)
  p = subprocess.run(cmd, capture_output=True, text=True)
  if p.returncode:
    raise TuneError(f"preprocessing {source} failed:\n{p.stderr[-2000:]}")
  return parse_declarations(p.stdout)


def enumerate_candidates(tunables, sets, requires, problem):
  """All tunable combinations with their derived values, and the number that
  TUDA_TUNE_REQUIRE dropped. Each candidate is {name: int} in declaration
  order (tunables, then derived)."""
  names = list(tunables)
  values = []
  for n in names:
    vs = []
    for e in tunables[n]:
      v = evaluate(e, problem)
      if v not in vs:
        vs.append(v)
    values.append(vs)
  out, dropped = [], 0
  for combo in itertools.product(*values):
    env = dict(problem)
    params = dict(zip(names, combo))
    env.update(params)
    ok = True
    for n, e in sets:
      try:
        params[n] = env[n] = evaluate(e, env)
      except TuneError as err:
        if "division by zero" not in str(err):
          raise
        ok = False
        break
    if ok:
      for r in requires:
        try:
          if not evaluate(r, env):
            ok = False
            break
        except TuneError as err:
          if "division by zero" not in str(err):
            raise
          ok = False
          break
    if ok:
      out.append(params)
    else:
      dropped += 1
  return out, dropped


def parse_workload(spec):
  """Parse '[NAME[*WEIGHT]:]ACTIVE_ROWS[,OP_IDX=EXPR,...]'."""
  name, weight, rest = None, 1.0, spec.strip()
  if ":" in rest:
    head, rest = rest.split(":", 1)
    if "*" in head:
      name, w = head.split("*", 1)
      try:
        weight = float(w)
      except ValueError as e:
        raise TuneError(f"invalid workload weight {w!r}") from e
      if not math.isfinite(weight) or weight <= 0:
        raise TuneError("workload weight must be positive and finite")
    else:
      name = head
  parts = split_top(rest, ",")
  if not parts:
    raise TuneError(f"empty --workload {spec!r}")
  active_expr = parts[0]
  scalars = []
  for item in parts[1:]:
    idx_s, eq, expr = item.partition("=")
    if not eq or not idx_s.strip().isdigit():
      raise TuneError(f"bad scalar assignment {item!r} in --workload {spec!r} (expected INDEX=EXPR)")
    scalars.append((int(idx_s.strip()), expr.strip()))
  return {"name": name or active_expr, "weight": weight,
          "active_rows": active_expr, "scalars": scalars}


def eval_workloads(specs, env):
  out = []
  for w in specs:
    rows = evaluate(w["active_rows"], env)
    if rows < 0:
      raise TuneError(f"negative active_rows {rows} in workload {w['name']!r}")
    sc = {str(idx): evaluate(expr, env) for idx, expr in w["scalars"]}
    out.append({"name": w["name"], "weight": w["weight"],
                "active_rows": rows, "scalars": sc})
  return out


def candidate_id(params, tunables):
  return "_".join(f"{n}{params[n]}" for n in tunables)


def problem_key(kernel, operands, results, defines):
  d = ",".join(f"{k}={defines[k]}" for k in sorted(defines))
  return f"{kernel}|{';'.join(operands)}->{';'.join(results)}|{d}"


# --- build --------------------------------------------------------------------

def _default_tool(name):
  here = os.path.dirname(os.path.abspath(__file__))
  sibling = os.path.join(here, name)
  if os.path.exists(sibling):
    return sibling
  root = os.path.dirname(os.path.dirname(here))
  p = os.path.join(root, "build", "compiler", "tuda-cc", name)
  if os.path.exists(p):
    return p
  return shutil.which(name) or name


def _default_cxx():
  if os.environ.get("CXX"):
    return os.environ["CXX"]
  here = os.path.dirname(os.path.abspath(__file__))
  sibling = os.path.join(here, "clang++")
  if os.path.exists(sibling):
    return sibling
  cache = os.path.join(os.path.dirname(os.path.dirname(here)), "build", "CMakeCache.txt")
  if os.path.exists(cache):
    for key in ("TUDA_CLANGIR_CXX:", "CMAKE_CXX_COMPILER:"):
      for line in open(cache):
        if line.startswith(key):
          cand = line.split("=", 1)[1].strip()
          if os.path.exists(cand):
            return cand
  return shutil.which("clang++") or shutil.which("c++") or "clang++"


def cmd_build(a):
  defines = {}
  for d in a.define:
    k, _, v = d.partition("=")
    defines[k] = v if v else "1"
  problem = {}
  for k, v in defines.items():
    try:
      problem[k] = evaluate(v, problem)
    except TuneError:
      pass  # a non-integer define (a flag or a type): passed on, not usable in expressions
  here = os.path.dirname(os.path.abspath(__file__))
  for inc_cand in (
      os.path.join(os.path.dirname(here), "include"),
      os.path.join(os.path.dirname(os.path.dirname(here)), "include"),
  ):
    if os.path.isfile(os.path.join(inc_cand, "tuda", "tuda.h")):
      if inc_cand not in a.include:
        a.include = a.include + [inc_cand]
      break
  decls = read_declarations(a.cxx, a.source, a.include, defines)
  tunables, sets, requires = decls
  # The two independent kernels in dit_attention_aux_kernel.cpp share a
  # translation unit. Do not tune (or persist) the other kernel's controls.
  if "RA_BS" in tunables and "DCA_BQ" in tunables:
    prefix = "RA_" if a.kernel == "rope_half" else "DCA_"
    tunables = {k: v for k, v in tunables.items() if k.startswith(prefix)}
    sets = [(k, v) for k, v in sets if k.startswith(prefix)]
    requires = [r for r in requires if prefix in r]
  if not tunables:
    raise TuneError(f"{a.source} declares no TUDA_TUNABLE")
  for n in tunables:
    if n in defines:
      raise TuneError(f"{n} is tunable; do not give it with -D")
  # The file's own integer macros (its defaults and constants), then the
  # problem defines on top.
  macros = read_macros(a.cxx, a.source, a.include, defines)
  problem_dict = {"defines": defines, "operands": a.operand, "results": a.result,
                  **({"workloads": a.workload} if a.workload else {})}
  kind = input_kind(a.kernel, problem_dict, a.source)
  # These tiles are part of the public tensor ABI. Changing them without
  # repacking operands changes both the computation and the DMA index space.
  for k, v in layout_params(kind, problem_dict, macros).items():
    if k in tunables:
      tunables[k] = [str(v)]
      macros[k] = v
  default = {n: macros[n] for n in tunables if n in macros}
  default = default if len(default) == len(tunables) else None
  env = {k: v for k, v in macros.items() if k not in tunables}
  env.update(problem)
  index_rows = {}
  for name, operand, rows in decls.indices:
    if name == a.kernel:
      i = evaluate(operand, env)
      if i >= len(a.operand) or parse_type(a.operand[i])[0] != "s32" or not parse_type(a.operand[i])[1]:
        raise TuneError(f"TUDA_TUNE_INDEX({name}): operand {i} is not an s32 array")
      index_rows[str(i)] = evaluate(rows, env)
  cands, dropped = enumerate_candidates(tunables, sets, requires, env)
  if a.limit and len(cands) > a.limit:
    raise TuneError(f"{len(cands)} candidates, more than --limit {a.limit}")
  workload_specs = [parse_workload(w) for w in a.workload]
  os.makedirs(a.out, exist_ok=True)
  tuda_cc = a.tuda_cc or _default_tool("tuda-cc")

  def compile_one(params):
    cid = candidate_id(params, tunables)
    path = os.path.join(a.out, cid + ".stablehlo.mlir")
    cmd = [tuda_cc, a.source, "-k", a.kernel]
    for o in a.operand:
      cmd += ["--operand", o]
    for r in a.result:
      cmd += ["--result", r]
    cmd += [f"-I{d}" for d in a.include]
    cmd += [f"-D{k}={v}" for k, v in defines.items()]
    cmd += [f"-D{k}={v}" for k, v in params.items()]
    for x in a.tuda_cc_arg:
      cmd += shlex.split(x)
    cmd += ["-o", path]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    rec = {"id": cid, "params": params}
    if workload_specs:
      cand_env = dict(env)
      cand_env.update(params)
      rec["workloads"] = eval_workloads(workload_specs, cand_env)
    if p.returncode:
      msg = (p.stderr or p.stdout).strip().splitlines()
      key = [l for l in msg if "error" in l.lower()] or msg
      rec["rejected"] = (key[0] if key else f"tuda-cc exit {p.returncode}")[:300]
    else:
      rec["file"] = os.path.basename(path)
      rec["compile_s"] = round(time.time() - t0, 2)
      rec["sha256"] = _sha256_file(path)
      rec["cand_fp"] = _json_fp({
          "id": cid,
          "params": params,
          "sha256": rec["sha256"],
          "workloads": rec.get("workloads"),
      })
    return rec

  with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as ex:
    recs = list(ex.map(compile_one, cands))
  default_id = None
  if default is not None:
    did = candidate_id(default, tunables)
    if any(r["id"] == did and "file" in r for r in recs):
      default_id = did
  decl_dict = {"tunable": tunables, "set": [list(s) for s in sets],
               "require": requires}
  mkey = problem_key(a.kernel, a.operand, a.result, defines)
  build_fp = _json_fp({
      "kernel": a.kernel,
      "key": mkey,
      "problem": problem_dict,
      "declarations": decl_dict,
      "candidates": [(r["id"], r.get("cand_fp")) for r in recs if "file" in r],
  })
  manifest = {
      "tuda_tune": FORMAT,
      "kernel": a.kernel,
      "source": os.path.relpath(os.path.abspath(a.source), a.root) if a.root else a.source,
      "problem": problem_dict,
      "key": mkey,
      "declarations": decl_dict,
      **({"index_rows": index_rows} if index_rows else {}),
      "default": default_id,
      "dropped_by_require": dropped,
      "build_fingerprint": build_fp,
      "candidates": recs,
  }
  res_path = os.path.join(a.out, RESULTS)
  if os.path.exists(res_path):
    all_match = True
    saw_any = False
    with open(res_path) as f:
      for line in f:
        line = line.strip()
        if not line:
          continue
        saw_any = True
        try:
          r = json.loads(line)
        except json.JSONDecodeError:
          all_match = False
          break
        if r.get("build_fingerprint") != build_fp:
          all_match = False
          break
    if saw_any and not all_match:
      stale_path = os.path.join(a.out, f"results.stale.{int(time.time() * 1000)}.jsonl")
      os.replace(res_path, stale_path)
  with open(os.path.join(a.out, MANIFEST), "w") as f:
    json.dump(manifest, f, indent=1)
  ok = sum("file" in r for r in recs)
  print(f"{a.kernel}: {len(recs)} candidates ({ok} compiled, "
        f"{len(recs) - ok} rejected), {dropped} dropped by TUDA_TUNE_REQUIRE, "
        f"default {default_id or 'not among them'} -> {a.out}")
  for r in recs:
    if "rejected" in r:
      print(f"  rejected {r['id']}: {r['rejected']}")
  return 0


def read_macros(cxx, source, includes, defines):
  """{name: int} of every object-like macro of the file (after the problem
  defines) whose value is an integer expression: the file's defaults, such
  as FA_BQ or a constant like G, for evaluating the declarations."""
  cmd = [cxx, "-E", "-dM", "-x", "c++", "-std=c++17", "-DTUDA_TUNE_LIST",
         "-DTUDA_HOST_COMPILE"]
  cmd += [f"-I{d}" for d in includes] + [f"-D{k}={v}" for k, v in defines.items()]
  cmd.append(source)
  p = subprocess.run(cmd, capture_output=True, text=True)
  if p.returncode:
    raise TuneError(f"preprocessing {source} failed:\n{p.stderr[-2000:]}")
  raw = {}
  for line in p.stdout.splitlines():
    m = re.match(r"#define (\w+) (.+)$", line)
    if m and not m.group(1).startswith("__"):
      raw[m.group(1)] = m.group(2)
  env = {}
  for _ in range(4):  # macros defined in terms of other macros
    for name, body in raw.items():
      if name in env:
        continue
      try:
        env[name] = evaluate(body, env)
      except TuneError:
        pass
  return env


# --- run (TPU) ----------------------------------------------------------------

def load_manifest(d):
  with open(os.path.join(d, MANIFEST)) as f:
    m = json.load(f)
  if m.get("tuda_tune") != FORMAT:
    raise TuneError(f"{d}: not a tuda-tune {FORMAT} manifest")
  return m


def read_results_meta(path, manifest=None, measure_fp=None):
  """(done, starts, device, finals_events, active_measure_fp) filtered by
  build/candidate/measurement fingerprints when manifest is provided."""
  done, starts, device, finals_events = {}, {}, None, []
  if not os.path.exists(path):
    return done, starts, device, finals_events, measure_fp
  bfp = manifest.get("build_fingerprint") if manifest else None
  cand_fp_map = (
      {c["id"]: c.get("cand_fp") for c in manifest["candidates"] if "file" in c}
      if manifest else None
  )
  parsed = []
  last_dev_mfp = None
  with open(path) as f:
    for line in f:
      try:
        r = json.loads(line)
      except json.JSONDecodeError:
        continue  # a line cut off by a reclaimed VM
      parsed.append(r)
      if r.get("event") == "device":
        if bfp is None or r.get("build_fingerprint") == bfp:
          if r.get("measure_fingerprint") is not None:
            last_dev_mfp = r.get("measure_fingerprint")
  active_mfp = measure_fp if measure_fp is not None else (last_dev_mfp if manifest is not None else None)
  non_cand_events = ("device", "reference", "reference_ok", "reference_error", "finals_done")
  for r in parsed:
    if bfp is not None and r.get("build_fingerprint") != bfp:
      continue
    if active_mfp is not None and r.get("measure_fingerprint") != active_mfp:
      continue
    ev = r.get("event")
    if ev == "device":
      device = r
    elif ev == "finals_done":
      finals_events.append(r)
    elif ev in ("reference", "reference_ok", "reference_error"):
      # A reference output that never came back counts as a start.
      k = "reference:" + r["id"]
      starts[k] = starts.get(k, 0) + (1 if ev == "reference" else -1)
    elif ev == "start":
      cid = r["id"]
      if cand_fp_map is not None and cand_fp_map.get(cid) is not None and r.get("cand_fp") != cand_fp_map.get(cid):
        continue
      starts[cid] = starts.get(cid, 0) + 1
    elif "id" in r and ev not in non_cand_events:
      cid = r["id"]
      if cand_fp_map is not None and cand_fp_map.get(cid) is not None and r.get("cand_fp") != cand_fp_map.get(cid):
        continue
      done[cid] = r
  return done, starts, device, finals_events, active_mfp


def read_results(path, manifest=None, measure_fp=None):
  """{id: result}, {id: number of starts}, device line (or None)."""
  done, starts, device, _, _ = read_results_meta(path, manifest=manifest, measure_fp=measure_fp)
  return done, starts, device


class _Log:
  def __init__(self, path, sync):
    self.path, self.sync = path, sync

  def write(self, rec):
    with open(self.path, "a") as f:
      f.write(json.dumps(rec) + "\n")
      f.flush()
      os.fsync(f.fileno())
    if self.sync:
      subprocess.run(self.sync, shell=True)


def _numpy_dtype(name, jnp):
  table = {"f32": jnp.float32, "bf16": jnp.bfloat16, "f16": jnp.float16,
           "s8": jnp.int8, "s16": jnp.int16, "s32": jnp.int32,
           "u8": jnp.uint8, "u32": jnp.uint32, "pred": jnp.bool_}
  if name not in table:
    raise TuneError(f"no input generator for {name}")
  return table[name]


def parse_type(t):
  m = re.fullmatch(r"(\w+)\[([\d,\s]*)\]", t.strip())
  if not m:
    raise TuneError(f"cannot read type {t!r}")
  dims = [int(x) for x in m.group(2).split(",") if x.strip()]
  return m.group(1), dims


def input_kind(kernel, problem, source=""):
  # The engine can rename kernels (e.g. both dense and routed -> attn_self).
  defs = problem.get("defines", {})
  if kernel == "int8_quantize_rows":
    return kernel
  for name, prefix in (("varlen_flash_attention", "VFA"),
                       ("routed_flash_attention", "RFA"),
                       ("nabla_flash_attention", "NFA"),
                       ("int8_flash_attention", "IFA"),
                       ("w8a8_convrot_gemm", "GM")):
    if (kernel == name or os.path.basename(source) == name + "_kernel.cpp"
        or defs.get(prefix + "_NAME") == kernel):
      return name
  return kernel


def layout_params(kind, problem, macros=None):
  """Validate fixed attention ABI and return tile values implied by it.

  Called at build and again before running (which can load an older manifest).
  No JAX or NumPy is needed on the build host.
  """
  if kind not in ("routed_flash_attention", "nabla_flash_attention",
                  "int8_flash_attention", "varlen_flash_attention"):
    return {}
  defs = problem.get("defines", {}) if macros is None else macros
  ops = [parse_type(t) for t in problem["operands"]]
  fixed = {}

  def check(ok):
    if not ok:
      raise TuneError(f"{kind}: inconsistent attention operand shapes or defines")

  def dim(key, expected):
    check(int(defs.get(key, expected)) == expected)

  def shape(i, rank):
    check(len(ops) > i and len(ops[i][1]) == rank and min(ops[i][1]) > 0)
    return ops[i][1]

  def check_signature(expected, result):
    check(ops == expected)
    if "results" in problem:
      check([parse_type(t) for t in problem["results"]] == [result])

  if kind == "routed_flash_attention":
    h, nq, bq, d = shape(3, 4)
    _, nk, bk, _ = shape(4, 4)
    s = nq * bq
    dim("RFA_H", h)
    dim("RFA_S", s)
    dim("RFA_PROXY", int(len(ops) == 9))
    group = int(defs.get("RFA_GROUP", 64))
    check(d == 128 and nk * bk == s and group > 0 and s % group == 0)
    q, k = ("bf16", [h, nq, bq, d]), ("bf16", [h, nk, bk, d])
    expected = [("s32", [h, nq]), ("s32", [1]), ("s32", [h, nq, nk]), q, k, k]
    if len(ops) == 9:
      check(bk % group == 0)
      sub = ((s // group + 127) // 128) * 128
      expected += [("bf16", [h, sub, d])] * 2 + [("f32", [h, nq, 1, sub])]
    check_signature(expected, q)
    fixed.update(RFA_BQ=bq, RFA_BK=bk, RFA_NQ=nq, RFA_NK=nk)
  elif kind == "nabla_flash_attention":
    b, h, nb, blk, d = shape(2, 5)
    dim("NFA_B", b)
    dim("NFA_H", h)
    dim("NFA_S", nb * blk)
    check(d == ((int(defs.get("NFA_D", 128)) + 127) // 128) * 128)
    q = ("bf16", [b, h, nb, blk, d])
    check_signature([("s32", [b, h, nb]), ("s32", [b, h, nb, nb]), q, q, q], q)
    fixed.update(NFA_BLK=blk, NFA_NB=nb)
  elif kind == "int8_flash_attention":
    dyn = int(defs.get("IFA_DYN", 0))
    live = int(defs.get("IFA_LIVE", 0))
    lead = [("s32", [])] * (2 * dyn) + [("s32", [1])] * live
    start = len(lead)
    h, s, d = shape(start, 3)
    check(d == 128)
    dim("IFA_H", h)
    dim("IFA_S", s)
    qpv = int(defs.get("IFA_QPV", 0))
    q, out, scale = ("s8", [h, s, 128]), ("bf16", [h, s, 128]), ("f32", [h, 1, s])
    expected = lead + [q, q, q if qpv else out, scale, scale]
    if qpv:
      nk = shape(start + 5, 4)[1]
      check(s % nk == 0)
      expected += [("f32", [h, nk, 1, d]), ("s32", [h, nk, 1, d])]
      fixed.update(IFA_BK=s // nk, IFA_NK=nk)
    check_signature(expected, out)
  else:
    lead = [("s32", [])] * int(defs.get("VFA_DYN", 0))
    start = len(lead)
    max_p1 = shape(start, 1)[0]
    s, width = shape(start + 2, 2)
    dim("VFA_CAP", s)
    dim("VFA_H", width // 128)
    dim("VFA_MAX_SEQS", max_p1 - 1)
    check(max_p1 >= 2 and width % 128 == 0)
    q = ("bf16", [s, width])
    vw = int(defs.get("VFA_V_HEADS", width // 128)) * 128
    check_signature(lead + [("s32", [max_p1]), ("s32", [1]), q, q, ("bf16", [s, vw])], q)
  return fixed


def packed_lengths(capacity, max_seqs, nseqs=1):
  """Contiguous nonempty sequences, terminal offset repeated in unused slots."""
  import numpy as np
  if not 1 <= nseqs <= min(capacity, max_seqs):
    raise TuneError(f"invalid sequence count {nseqs} for {capacity} rows / {max_seqs} sequences")
  cu = np.full(max_seqs + 1, capacity, dtype=np.int32)
  cu[:nseqs] = np.arange(nseqs, dtype=np.int64) * capacity // nseqs
  return cu


def sparse_routes(count_shape, nk, live_nk, live_nq):
  """Half-density synthetic routes, sorted (the drain loop expects the tail last)."""
  import numpy as np
  if not (1 <= live_nk <= nk and 1 <= live_nq <= count_shape[-1]):
    raise TuneError("invalid live extent for sparse attention")
  counts = np.zeros(count_shape, np.int32)
  route = np.zeros((*count_shape, nk), np.int32)
  take = (live_nk + 1) // 2
  counts[..., :live_nq] = take
  start = np.arange(live_nq)[:, None] * live_nk // live_nq
  route[..., :live_nq, :take] = np.sort((start + np.arange(take)) % live_nk, axis=-1)
  return counts, route


def pack_ff13(x, bn):
  """[gate; up] -> [gate_0; up_0; ...] with the same logical output for every BN."""
  n = x.shape[0]
  if bn <= 0 or bn % 2 or n % bn:
    raise TuneError(f"invalid FF13 tile {bn} for {n} channels")
  return x.reshape((2, n // bn, bn // 2, *x.shape[1:])).swapaxes(0, 1).reshape(x.shape)


class JaxBench:
  """Compiles and times candidate StableHLO files on the first jax device."""

  def __init__(self, m, a):
    import numpy as np
    import jax
    import jax.numpy as jnp
    from jax._src import compiler, xla_bridge
    from jax._src.interpreters import mlir as jmlir
    from jax._src.lib import _jax as xc
    from jax._src.lib.mlir import ir
    self.np, self.jax, self.jnp, self.a = np, jax, jnp, a
    self._compiler, self._jmlir, self._xc, self._ir = compiler, jmlir, xc, ir
    self.dev = jax.devices()[0]
    self.backend = xla_bridge.get_backend()
    self.device = {"device_kind": self.dev.device_kind,
                   "platform_version": getattr(self.backend, "platform_version", ""),
                   "jax": jax.__version__}
    self.problem = m["problem"]
    self.defs = self.problem.get("defines", {})
    self.kind = input_kind(m.get("kernel", self.problem.get("kernel", "")), self.problem,
                           m.get("source", ""))
    self.fixed = layout_params(self.kind, self.problem)
    self.types = [parse_type(t) for t in self.problem["operands"]]
    self.lead = 0
    while self.lead < len(self.types) and self.types[self.lead] == ("s32", []):
      self.lead += 1
    key = jax.random.PRNGKey(a.seed)
    self.inputs = []
    for i, (dt, dims) in enumerate(self.types):
      k = jax.random.fold_in(key, i)
      jdt = _numpy_dtype(dt, jnp)
      if jnp.issubdtype(jdt, jnp.floating):
        x = jax.random.normal(k, dims, jnp.float32).astype(jdt)
      elif jdt == jnp.bool_:
        x = jax.random.bernoulli(k, 0.5, dims)
      elif jdt == jnp.int32 and dims in ([], [1]):
        x = jnp.ones(dims, jnp.int32)
      else:
        info = jnp.iinfo(jdt)
        x = jax.random.randint(k, dims, max(int(info.min), -128),
                               min(int(info.max), 127) + 1, jnp.int32).astype(jdt)
      self.inputs.append(jax.device_put(x, self.dev))

    # Generate data in the domain of the operation, not arbitrary bit patterns.
    i = self.lead
    if self.kind == "int8_flash_attention":
      i += int(self.defs.get("IFA_LIVE", 0))
      for j in [i + 3, i + 4] + ([i + 5] if "IFA_NK" in self.fixed else []):
        self.inputs[j] = jnp.full(self.types[j][1], 1 / 64, jnp.float32)
      if "IFA_NK" in self.fixed:
        h, nk, _, d = self.types[i + 6][1]
        self.inputs[i + 6] = self.inputs[i + 2].reshape(h, nk, -1, d).sum(
            axis=2, keepdims=True, dtype=jnp.int32)
    elif self.kind == "w8a8_convrot_gemm":
      # The GM_ROT=1 butterfly requires a Sylvester rotation.
      had = np.ones((1, 1), np.float32)
      for _ in range(8):
        had = np.block([[had, had], [had, -had]])
      self.inputs[i + 3] = jnp.asarray(had / 16, jnp.bfloat16)
      self.inputs[i + 2] = (jnp.abs(self.inputs[i + 2]) + .5) / (64 * math.sqrt(self.inputs[i].shape[1]))
    # Arrays that index a table (TUDA_TUNE_INDEX): every row of it in turn.
    for idx, rows in m.get("index_rows", {}).items():
      dims = self.types[int(idx)][1]
      steps = jnp.arange(dims[0], dtype=jnp.int32) % rows
      self.inputs[int(idx)] = jnp.broadcast_to(steps.reshape([-1] + [1] * (len(dims) - 1)), dims)
    self.inputs = self._inputs_for()

  def _inputs_for(self, w=None, cand=None):
    """Bind logical rows and candidate parameters before warmup, never while timing."""
    np, jnp = self.np, self.jnp
    params = (cand or {}).get("params", {})
    if cand is not None and any(params.get(k) != v for k, v in self.fixed.items()):
      raise TuneError("candidate tile incompatible with operand layout; rebuild the tuning bundle")
    xs = list(self.inputs)
    w = w or {}
    sc = {int(k): v for k, v in w.get("scalars", {}).items()}
    rows = w.get("active_rows", 0)
    i = self.lead

    def live_rows(capacity, index=None):
      n = sc.get(index, rows or capacity)
      if not 1 <= n <= capacity or (rows and n != rows):
        raise TuneError(f"invalid live length {n} (capacity {capacity}, active rows {rows})")
      if index is not None:
        sc[index] = n
      return n

    if (cand is not None and not w and self.kind in
        ("varlen_flash_attention", "routed_flash_attention", "nabla_flash_attention")):
      # The constructor has already bound the full-capacity workload.
      return xs
    if self.kind == "varlen_flash_attention":
      n = live_rows(xs[i + 2].shape[0])
      nseqs = sc.setdefault(i + 1, 1)
      xs[i] = self.jax.device_put(packed_lengths(n, xs[i].size - 1, nseqs), self.dev)
      if i:
        heads = xs[i + 2].shape[-1] // 128
        if sc.setdefault(0, heads) != heads:
          raise TuneError("VFA_DYN grid must cover every head")
    elif self.kind == "routed_flash_attention":
      h, nq, bq, _ = xs[3].shape
      _, nk, bk, _ = xs[4].shape
      n = live_rows(nq * bq, 1)
      if n < nq * bq and not int(self.defs.get("RFA_LIVE", 1)):
        raise TuneError("partial routed workload requires RFA_LIVE=1")
      count, route = sparse_routes((h, nq), nk, (n + bk - 1) // bk, (n + bq - 1) // bq)
      xs[0], xs[2] = self.jax.device_put((count, route), self.dev)
      if len(xs) == 9:
        # Mask the exact tiles and padding; each other proxy represents GROUP keys.
        group = int(self.defs.get("RFA_GROUP", 64))
        pos = np.arange(xs[8].shape[-1]) * group
        bias = np.full(xs[8].shape, -1e30, np.float32)
        for qi in range(nq):
          exact = route[0, qi, :count[0, qi]]
          keep = (pos < n) & ~np.isin(pos // bk, exact)
          bias[:, qi, 0, keep] = np.log(np.minimum(group, n - pos[keep]))
        xs[8] = self.jax.device_put(bias, self.dev)
    elif self.kind == "nabla_flash_attention":
      nb = xs[0].shape[-1]
      xs[0], xs[1] = self.jax.device_put(sparse_routes(xs[0].shape, nb, nb, nb), self.dev)
    elif self.kind in ("int8_flash_attention", "rope_half"):
      has_live = self.types[i] == ("s32", [1])
      token_axis = 0 if self.kind == "rope_half" else 1
      n = live_rows(xs[i + int(has_live)].shape[token_axis], i if has_live else None)
      if self.kind == "int8_flash_attention" and i and params:
        for index, knob in enumerate(("IFA_BQ", "IFA_BK")):
          blocks = (n + params[knob] - 1) // params[knob]
          if sc.setdefault(index, blocks) != blocks:
            raise TuneError(f"invalid dynamic grid for {knob}")
    elif self.kind == "w8a8_convrot_gemm" and int(self.defs.get("GM_EPI", 0)) == 3 and params:
      bn = params["GM_BN"]
      xs[i + 1] = pack_ff13(xs[i + 1], bn)
      xs[i + 2] = pack_ff13(xs[i + 2].T, bn).T
      if int(self.defs.get("GM_BIAS", 0)):
        xs[i + 4] = pack_ff13(xs[i + 4].T, bn).T

    # Dynamic grid extents depend on this candidate's tiles. A single step
    # would measure different token counts and compare uninitialized tails.
    if i and params:
      # GM_BM, FA_BQ, DCA_BQ and the *_BS of element-wise kernels: rows per step.
      for tile_key in [k for k in params if k in ("GM_BM", "DCA_BQ", "FA_BQ") or k.endswith("_BS")]:
        has_live = self.types[i] == ("s32", [1])
        n = live_rows(xs[i + int(has_live)].shape[0], i if has_live else None)
        for index, key in enumerate([tile_key] + (["FA_BK"] if i == 2 else [])):
          extent = (n + params[key] - 1) // params[key]
          if sc.setdefault(index, extent) != extent:
            raise TuneError(f"invalid grid extent for {key} and {n} rows")
        break
    for idx, val in sc.items():
      if not 0 <= idx < len(xs) or self.types[idx] not in (("s32", []), ("s32", [1])):
        raise TuneError(f"operand {idx} is not an s32 scalar")
      xs[idx] = jnp.asarray(val, jnp.int32).reshape(self.types[idx][1])
    return xs

  def _valid_output(self, arr, w):
    w = w or {}
    rows = w.get("active_rows", 0)
    if not rows:
      # A scalar-only workload can still constrain the live token count.
      if self.kind == "routed_flash_attention":
        rows = w.get("scalars", {}).get("1", 0)
      elif self.kind in ("int8_flash_attention", "rope_half"):
        rows = w.get("scalars", {}).get(str(self.lead), 0)
    if not rows:
      return arr
    if self.kind in ("int8_flash_attention", "rope_half"):
      return arr[:, :rows]
    if self.kind == "routed_flash_attention":
      return arr.reshape(arr.shape[0], -1, arr.shape[-1])[:, :rows]
    if self.kind == "nabla_flash_attention":
      return arr.reshape(*arr.shape[:2], -1, arr.shape[-1])[:, :, :rows]
    return arr[:rows] if arr.ndim and arr.shape[0] >= rows else arr

  def compile(self, path):
    with self._jmlir.make_ir_context():
      with open(path) as f:
        module = self._ir.Module.parse(f.read())
      opts = self._compiler.get_compile_options(num_replicas=1, num_partitions=1)
      return self._compiler.backend_compile_and_load(
          self.backend, module, self._xc.DeviceList((self.dev,)), opts, [])

  def call(self, exe, inputs=None):
    res = exe.execute_sharded(inputs if inputs is not None else self.inputs)
    return [o[0] for o in res.disassemble_into_single_device_arrays()]

  def output(self, exe, cand=None):
    jnp, np = self.jnp, self.np
    wls = (cand or {}).get("workloads")
    outs = []
    for w in wls or [None]:
      for x in self.call(exe, self._inputs_for(w, cand)):
        arr = np.asarray(jnp.asarray(x).astype(jnp.float32))
        outs.append(self._valid_output(arr, w))
    return outs

  def _time_inputs_ms(self, exe, inputs):
    jax = self.jax
    jax.block_until_ready(self.call(exe, inputs))
    best = float("inf")
    for _ in range(self.a.reps):
      t0 = time.perf_counter()
      for _ in range(self.a.iters):
        r = self.call(exe, inputs)
      jax.block_until_ready(r)
      best = min(best, (time.perf_counter() - t0) / self.a.iters)
    return best * 1e3

  def time_ms(self, exe, cand=None):
    wls = (cand or {}).get("workloads")
    if not wls:
      return self._time_inputs_ms(exe, self._inputs_for(None, cand)), None
    per_w = {}
    total = 0.0
    for w in wls:
      ms = self._time_inputs_ms(exe, self._inputs_for(w, cand))
      per_w[w["name"]] = round(ms, 4)
      total += w.get("weight", 1.0) * ms
    return total, per_w

  def interleaved_finals(self, finalists, rounds):
    """Re-time [(cid, exe, cand)] in alternating forward/reverse order to cancel
    thermal and clock drift; returns {cid: (ms, workload_ms_or_None)}."""
    np, jax = self.np, self.jax
    has_wls = any((c or {}).get("workloads") for _, _, c in finalists)
    n_w = len(finalists[0][2].get("workloads") or [None])
    w_samples = {cid: [[] for _ in range(n_w)] for cid, _, _ in finalists}
    prepped = [(cid, exe, c, [self._inputs_for(w, c) for w in c.get("workloads") or [None]])
               for cid, exe, c in finalists]
    for wi in range(n_w):
      for r in range(rounds):
        order = prepped if r % 2 == 0 else list(reversed(prepped))
        for cid, exe, _, inps in order:
          xs = inps[wi]
          jax.block_until_ready(self.call(exe, xs))
          t0 = time.perf_counter()
          for _ in range(self.a.iters):
            out = self.call(exe, xs)
          jax.block_until_ready(out)
          w_samples[cid][wi].append((time.perf_counter() - t0) / self.a.iters * 1e3)
    if not has_wls:
      return {cid: (float(np.median(samples[0])), None) for cid, samples in w_samples.items()}
    out_map = {}
    for cid, _, c in finalists:
      per_w, tot = {}, 0.0
      for wi, w in enumerate(c["workloads"]):
        med = float(np.median(w_samples[cid][wi]))
        per_w[w["name"]] = round(med, 4)
        tot += w.get("weight", 1.0) * med
      out_map[cid] = (tot, per_w)
    return out_map

  @staticmethod
  def max_abs_diff(out, ref):
    import numpy as np
    if not out or len(out) != len(ref):
      raise TuneError("missing or mismatched outputs")
    err = scale = 0.0
    for i, (o, r) in enumerate(zip(out, ref)):
      if o.shape != r.shape or not o.size:
        raise TuneError(f"output {i}: empty or mismatched shapes {o.shape} vs {r.shape}")
      if not np.isfinite(o).all() or not np.isfinite(r).all():
        raise TuneError(f"output {i}: non-finite value in candidate or reference")
      diff = float(np.max(np.abs(o - r)))
      if not math.isfinite(diff):
        raise TuneError(f"output {i}: non-finite error")
      err = max(err, diff)
      scale = max(scale, float(np.max(np.abs(r))))
    return err, scale or 1.0


class FakeBench:
  """For tests without a TPU: --fake FILE maps candidate ids to a time in ms,
  "error" (the compile fails), "wrong" (output differs from the reference)
  or "crash" (the process dies after the start line, as a reclaimed VM
  does). Ids not in the file take 1.0 ms."""

  def __init__(self, m, a):
    with open(a.fake) as f:
      self.table = json.load(f)
    ft = self.table.get("_finals")
    self.finals_table = ft if isinstance(ft, dict) else {}
    self.device = {"device_kind": self.table.get("_device", "fake TPU"),
                   "platform_version": "fake", "jax": ""}

  def compile(self, path):
    cid = os.path.basename(path).split(".")[0]
    v = self.table.get(cid, 1.0)
    if v == "error":
      raise RuntimeError(f"fake compile error for {cid}")
    if v == "crash":
      os._exit(3)
    return cid

  def output(self, exe, cand=None):
    return [1.0 if self.table.get(exe) == "wrong" else 0.0]

  def _eval_entry(self, v, cand=None):
    if isinstance(v, dict):
      wls = (cand or {}).get("workloads") or []
      per_w = {w["name"]: float(v.get(w["name"], 1.0)) for w in wls}
      tot = sum(w.get("weight", 1.0) * per_w[w["name"]] for w in wls)
      return (tot if wls else 1.0), (per_w or None)
    return (float(v) if not isinstance(v, str) else 1.0), None

  def time_ms(self, exe, cand=None):
    return self._eval_entry(self.table.get(exe, 1.0), cand)

  def interleaved_finals(self, finalists, rounds):
    out = {}
    for cid, exe, c in finalists:
      if cid in self.finals_table:
        out[cid] = self._eval_entry(self.finals_table[cid], c)
      else:
        out[cid] = self.time_ms(exe, c)
    return out

  @staticmethod
  def max_abs_diff(out, ref):
    return max(abs(o - r) for o, r in zip(out, ref)), 1.0


def _valid_ms(ms):
  return type(ms) in (int, float) and math.isfinite(ms) and ms > 0


def _is_verified_ok(r, allow_unverified=False):
  if "error" in r or any(not _valid_ms(r[k]) for k in ("ms", "screen_ms", "finals_ms") if k in r):
    return False
  if not _valid_ms(r.get("ms", r.get("screen_ms", r.get("finals_ms")))):
    return False
  if "max_abs_diff" in r and (type(r["max_abs_diff"]) not in (int, float)
                              or not math.isfinite(r["max_abs_diff"]) or r["max_abs_diff"] < 0):
    return False
  mr = r.get("matches_reference")
  if mr is True:
    return True
  if allow_unverified and mr is None:
    return True
  return False


def cmd_run(a):
  if a.iters < 1 or a.reps < 1 or not math.isfinite(a.rtol) or a.rtol < 0:
    raise TuneError("iters and reps must be positive and rtol finite and non-negative")
  m = load_manifest(a.dir)
  bfp = m.get("build_fingerprint")
  mfp = measure_fingerprint(a)
  res_path = os.path.join(a.dir, RESULTS)
  done, starts, device, finals_events, _ = read_results_meta(res_path, manifest=m, measure_fp=mfp)
  log = _Log(res_path, a.sync)

  def emit(rec):
    stamped = dict(rec)
    if bfp is not None:
      stamped["build_fingerprint"] = bfp
    stamped["measure_fingerprint"] = mfp
    log.write(stamped)

  bench = FakeBench(m, a) if a.fake else JaxBench(m, a)
  kind = bench.device["device_kind"]
  if device and device.get("device_kind") != kind:
    raise TuneError(f"{res_path} was measured on {device['device_kind']}, this is {kind}")
  if not device:
    emit(dict(event="device", **bench.device))

  cands = [c for c in m["candidates"] if "file" in c]
  # The default configuration first: its output is the reference.
  cands.sort(key=lambda c: c["id"] != m.get("default"))
  ref = None
  ref_id = m.get("default") or (cands[0]["id"] if cands else None)
  pending = [c for c in cands if c["id"] not in done]
  if not a.no_verify and ref_id and pending:
    if starts.get("reference:" + ref_id, 0) >= 2:
      raise TuneError(f"reference {ref_id} hung twice; cannot verify candidates")
    ref_cand = next(c for c in cands if c["id"] == ref_id)
    emit({"event": "reference", "id": ref_id})
    try:
      ref = bench.output(bench.compile(os.path.join(a.dir, ref_cand["file"])), ref_cand)
      bench.max_abs_diff(ref, ref)  # reject invalid references before timing candidates
      emit({"event": "reference_ok", "id": ref_id})
    except Exception as e:  # noqa: BLE001
      emit({"event": "reference_error", "id": ref_id, "error": str(e).strip()[:400]})
      raise TuneError(f"reference {ref_id} failed: {e}") from e
  deadline = time.time() + a.max_minutes * 60 if a.max_minutes else None
  n_new = 0
  for c in cands:
    cid = c["id"]
    if cid in done:
      continue
    cfp = c.get("cand_fp")
    if starts.get(cid, 0) >= 2:
      emit({"id": cid, "params": c["params"], "cand_fp": cfp,
            "error": "hung: started twice, never finished"})
      continue
    if deadline and time.time() > deadline:
      print("time budget used up", file=sys.stderr)
      break
    emit({"event": "start", "id": cid, "cand_fp": cfp})
    rec = {"id": cid, "params": c["params"], "cand_fp": cfp, "stage": "screen"}
    try:
      t0 = time.time()
      exe = bench.compile(os.path.join(a.dir, c["file"]))
      rec["tpu_compile_s"] = round(time.time() - t0, 3)
      if a.no_verify:
        rec["matches_reference"] = None
        rec["verified"] = False
      elif ref is not None:
        err, scale = bench.max_abs_diff(bench.output(exe, c), ref)
        rec["max_abs_diff"] = err
        rec["matches_reference"] = bool(err <= a.rtol * scale)
        rec["verified"] = True
      ms, per_w = bench.time_ms(exe, c)
      if not _valid_ms(ms):
        raise TuneError("non-positive or non-finite measurement")
      rec["screen_ms"] = ms
      rec["ms"] = ms
      if per_w is not None:
        rec["screen_workload_ms"] = per_w
        rec["workload_ms"] = per_w
    except Exception as e:  # noqa: BLE001
      text = str(e).strip()
      rec["error"] = text.splitlines()[0][:400] if text else type(e).__name__
    emit(rec)
    n_new += 1
    print(json.dumps(rec), flush=True)
  done, _, _, finals_events, _ = read_results_meta(res_path, manifest=m, measure_fp=mfp)
  finals_already_done = (n_new == 0 and any(e.get("finals_k") == a.finals for e in finals_events))
  if a.finals > 1 and a.final_rounds > 0 and not finals_already_done:
    cand_by_id = {c["id"]: c for c in cands}
    valid = [r for r in done.values()
             if "screen_ms" in r and _is_verified_ok(r, a.allow_unverified) and r["id"] in cand_by_id]
    valid.sort(key=lambda r: r["screen_ms"])
    top = valid[:a.finals]
    if (ref_id and ref_id in done and "screen_ms" in done[ref_id] and
        _is_verified_ok(done[ref_id], a.allow_unverified) and
        all(r["id"] != ref_id for r in top)):
      top.append(done[ref_id])
    if len(top) >= 2:
      finalists = [(r["id"], bench.compile(os.path.join(a.dir, cand_by_id[r["id"]]["file"])),
                    cand_by_id[r["id"]]) for r in top]
      fin = bench.interleaved_finals(finalists, a.final_rounds)
      for r in top:
        cid = r["id"]
        f_ms, f_pw = fin[cid]
        if not _valid_ms(f_ms):
          raise TuneError(f"invalid finals timing for {cid}")
        upd = dict(r, stage="finals", finals=True, finals_ms=f_ms, ms=f_ms)
        if f_pw is not None:
          upd["finals_workload_ms"] = f_pw
          upd["workload_ms"] = f_pw
        emit(upd)
      emit({"event": "finals_done", "finals_k": a.finals,
            "finalists": [r["id"] for r in top]})
      done, _, _, _, _ = read_results_meta(res_path, manifest=m, measure_fp=mfp)
  print(f"{len(done)}/{len(cands)} candidates measured ({n_new} this run)")
  if a.db:
    return pick(a.dir, a.db, allow_unverified=a.allow_unverified)
  return 0


# --- pick / database ----------------------------------------------------------

def load_db(path):
  if not os.path.exists(path):
    return {"tuda_tune_db": FORMAT, "entries": []}
  with open(path) as f:
    db = json.load(f)
  if db.get("tuda_tune_db") != FORMAT:
    raise TuneError(f"{path}: not a tuda-tune {FORMAT} database")
  return db


def save_db(path, db):
  db["entries"].sort(key=lambda e: (e["device"], e["kernel"], e["key"]))
  tmp = path + ".tmp"
  with open(tmp, "w") as f:
    json.dump(db, f, indent=1)
    f.write("\n")
  os.replace(tmp, path)


def best_result(m, done, allow_unverified=False):
  verified = [r for r in done.values() if _is_verified_ok(r, allow_unverified)]
  finalists = [r for r in verified if r.get("finals") is True and "finals_ms" in r]
  if finalists:
    return min(finalists, key=lambda r: r["finals_ms"])
  screened = [r for r in verified if "screen_ms" in r or "ms" in r]
  if not screened:
    return None
  return min(screened, key=lambda r: r.get("screen_ms", r.get("ms")))


def pick(cand_dir, db_path, allow_unverified=False):
  m = load_manifest(cand_dir)
  done, _, device = read_results(os.path.join(cand_dir, RESULTS), manifest=m)
  if not device:
    raise TuneError(f"{cand_dir}: no results matching current build yet (run it on a TPU first)")
  best = best_result(m, done, allow_unverified=allow_unverified)
  if not best:
    raise TuneError(f"{cand_dir}: no verified candidate ran correctly")
  has_finals = any(
      _is_verified_ok(r, allow_unverified) and r.get("finals") is True and "finals_ms" in r
      for r in done.values()
  )
  best_ms = best["finals_ms"] if has_finals else best.get("screen_ms", best.get("ms"))
  n_cands = sum("file" in c for c in m["candidates"])
  entry = {
      "kernel": m["kernel"],
      "key": m["key"],
      "device": device["device_kind"],
      "platform_version": device.get("platform_version", ""),
      "problem": m["problem"],
      "defines": {k: str(v) for k, v in best["params"].items()},
      "ms": round(best_ms, 4) or best_ms,
      "timing_stage": "finals" if has_finals else "screen",
      "measured": len(done),
      "candidates": n_cands,
      "complete": len(done) >= n_cands,
      "source": m["source"],
      "tuned": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
  }
  default = m.get("default")
  if default and default in done and _is_verified_ok(done[default], allow_unverified):
    dr = done[default]
    if has_finals and "finals_ms" in dr:
      entry["default"] = {"id": default, "ms": round(dr["finals_ms"], 4)}
    elif not has_finals and ("screen_ms" in dr or "ms" in dr):
      entry["default"] = {"id": default, "ms": round(dr.get("screen_ms", dr.get("ms")), 4)}
  db = load_db(db_path)
  db["entries"] = [e for e in db["entries"]
                   if not (e["key"] == entry["key"] and e["device"] == entry["device"])]
  db["entries"].append(entry)
  save_db(db_path, db)
  speed = ""
  if "default" in entry:
    speed = f", default {entry['default']['ms']:.3f} ms ({entry['default']['ms'] / entry['ms']:.2f}x)"
  state = "" if entry["complete"] else f" (partial: {len(done)}/{n_cands} measured)"
  print(f"{entry['device']} {m['kernel']}: best {best['id']} {best_ms:.3f} ms{speed}{state} -> {db_path}")
  return 0


def estimate(cand_dir, kind, top=0, db_path=None, jobs=None):
  """Ranks the candidates by estimated time: [(ms, candidate)]."""
  evolve = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tuda-evolve")
  if not os.path.isfile(os.path.join(evolve, "estimate.py")):
    raise TuneError(f"estimate needs {evolve}/estimate.py (a source tree, not the installed SDK)")
  if evolve not in sys.path:
    sys.path.insert(0, evolve)
  import estimate as est
  m = load_manifest(cand_dir)
  try:
    ranked = est.rank_candidates(cand_dir, m, kind, jobs=jobs)
  except (ValueError, OSError, subprocess.CalledProcessError) as e:
    raise TuneError(f"{cand_dir}: {e}") from e
  if top:
    keep = {c["id"] for _, c in ranked[:top]} | {m.get("default")}
    full = os.path.join(cand_dir, "manifest.full.json")
    if not os.path.exists(full):
      shutil.copy(os.path.join(cand_dir, MANIFEST), full)
    m["candidates"] = [c for c in m["candidates"] if "file" not in c or c["id"] in keep]
    m["build_fingerprint"] = _json_fp({
        "kernel": m["kernel"],
        "key": m["key"],
        "problem": m["problem"],
        "declarations": m["declarations"],
        "candidates": [(c["id"], c.get("cand_fp")) for c in m["candidates"] if "file" in c],
    })
    with open(os.path.join(cand_dir, MANIFEST), "w") as f:
      json.dump(m, f, indent=1)
  if db_path:
    ms, best = ranked[0]
    device = est.DEVICES[est.device_name(kind)]["kind"]
    db = load_db(db_path)
    same = [e for e in db["entries"] if e["key"] == m["key"] and e["device"] == device]
    if any(not e.get("estimated") for e in same):
      print(f"{device} {m['kernel']}: {db_path} has a measured entry, kept")
    else:
      db["entries"] = [e for e in db["entries"] if e not in same]
      db["entries"].append({
          "kernel": m["kernel"],
          "key": m["key"],
          "device": device,
          "problem": m["problem"],
          "defines": {k: str(v) for k, v in best["params"].items()},
          "ms": round(ms, 4),
          "estimated": True,
          "candidates": len(ranked),
          "source": m["source"],
          "tuned": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
      })
      save_db(db_path, db)
      print(f"{device} {m['kernel']}: estimated best {best['id']} -> {db_path}")
  return ranked


def cmd_estimate(a):
  ranked = estimate(a.dir, a.device, top=a.top, db_path=a.db, jobs=a.jobs)
  for ms, c in ranked[:a.top or 10]:
    print(f"  {c['id']}: {ms:.3f} ms (estimated)")
  print(f"{len(ranked)} candidates estimated")
  return 0


def cmd_pick(a):
  return pick(a.dir, a.db, allow_unverified=a.allow_unverified)


def cmd_show(a):
  db = load_db(a.db)
  for e in db["entries"]:
    d = " ".join(f"{k}={v}" for k, v in e["defines"].items())
    base = f" default {e['default']['ms']:.3f}" if "default" in e else ""
    part = " estimated" if e.get("estimated") else (
        "" if e.get("complete", True) else f" partial {e['measured']}/{e['candidates']}")
    print(f"{e['device']}  {e['key']}\n    {d}  {e['ms']:.3f} ms{base}{part}")
  return 0


def cmd_status(a):
  m = load_manifest(a.dir)
  done, starts, device = read_results(os.path.join(a.dir, RESULTS), manifest=m)
  cands = [c for c in m["candidates"] if "file" in c]
  rows = []
  for c in cands:
    r = done.get(c["id"])
    if r is None:
      state = f"started {starts[c['id']]}x" if c["id"] in starts else "pending"
    elif "finals_ms" in r or "screen_ms" in r or "ms" in r:
      if "finals_ms" in r:
        state = f"{r['finals_ms']:.4f} ms (finals; screen {r.get('screen_ms', r['ms']):.4f} ms)"
      else:
        state = f"{r.get('screen_ms', r['ms']):.4f} ms"
      mr = r.get("matches_reference")
      if mr is False:
        state += " MISMATCH"
      elif mr is None:
        state += " UNVERIFIED"
    else:
      state = "error: " + r.get("error", "")[:80]
    sort_ms = r.get("finals_ms", r.get("screen_ms", r.get("ms", 1e9))) if r else 2e9
    rows.append((sort_ms, c["id"], state))
  for _, cid, state in sorted(rows):
    mark = " (default)" if cid == m.get("default") else ""
    print(f"  {cid}{mark}: {state}")
  print(f"{len(done)}/{len(cands)} measured" + (f" on {device['device_kind']}" if device else ""))
  return 0


def main(argv=None):
  p = argparse.ArgumentParser(prog="tuda-tune", description=__doc__.split("\n")[0])
  sub = p.add_subparsers(dest="cmd", required=True)

  b = sub.add_parser("build", help="compile the candidates of one problem")
  b.add_argument("source")
  b.add_argument("-k", "--kernel", required=True)
  b.add_argument("--operand", action="append", default=[])
  b.add_argument("--result", action="append", default=[])
  b.add_argument("-D", dest="define", action="append", default=[],
                 help="problem define NAME=VALUE (not a tunable)")
  b.add_argument("--workload", action="append", default=[],
                 help="dynamic-shape workload '[NAME[*WEIGHT]:]ACTIVE_ROWS[,OP_IDX=EXPR,...]' "
                 "(repeatable; evaluates candidate-dependent grid extents such as "
                 "'1024:4160,0=(4160+GM_BM-1)/GM_BM')")
  b.add_argument("-I", dest="include", action="append", default=[])
  b.add_argument("-o", "--out", required=True, help="candidate directory")
  b.add_argument("-X", dest="tuda_cc_arg", action="append", default=[],
                 help="extra tuda-cc arguments, split like a shell line "
                 "(e.g. -X='-Xpack --vmem-limit-bytes -Xpack 104857600')")
  b.add_argument("--tuda-cc")
  b.add_argument("--cxx", default=_default_cxx(),
                 help="preprocessor for the declarations")
  b.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
  b.add_argument("--limit", type=int, default=1000,
                 help="refuse to build more candidates than this (0: no limit)")
  b.add_argument("--root", help="write the source path relative to this directory")
  b.set_defaults(fn=cmd_build)

  r = sub.add_parser("run", help="time the candidates on the TPU (needs jax)")
  r.add_argument("dir")
  r.add_argument("--iters", type=int, default=30)
  r.add_argument("--reps", type=int, default=3)
  r.add_argument("--finals", type=int, default=5,
                 help="re-time top K valid candidates in interleaved A/B rounds (0/1 disables)")
  r.add_argument("--final-rounds", type=int, default=5,
                 help="interleaved rounds for --finals")
  r.add_argument("--seed", type=int, default=0)
  r.add_argument("--rtol", type=float, default=1e-2,
                 help="max |out - reference| as a fraction of max |reference|")
  r.add_argument("--no-verify", action="store_true",
                 help="skip reference output check (disables pick unless --allow-unverified)")
  r.add_argument("--allow-unverified", action="store_true",
                 help="allow unverified candidates in finals and pick when --no-verify is set")
  r.add_argument("--sync", help="shell command run after every result line "
                 "(e.g. copy results.jsonl off the VM)")
  r.add_argument("--max-minutes", type=float, default=0)
  r.add_argument("--db", help="also pick into this database when done")
  r.add_argument("--fake", help=argparse.SUPPRESS)  # tests: FakeBench
  r.set_defaults(fn=cmd_run)

  k = sub.add_parser("pick", help="put the best candidate into a database")
  k.add_argument("dir")
  k.add_argument("--db", required=True)
  k.add_argument("--allow-unverified", action="store_true",
                 help="allow picking candidates measured with --no-verify")
  k.set_defaults(fn=cmd_pick)

  e = sub.add_parser("estimate", help="rank the candidates with a cost model, without a TPU")
  e.add_argument("dir")
  e.add_argument("--device", required=True, help="v5e, v6e or a TPU kind such as 'TPU v5 lite'")
  e.add_argument("--top", type=int, default=0,
                 help="keep only this many candidates (and the default) for `run`")
  e.add_argument("--db", help="write the first choice, unless there is a measured entry")
  e.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
  e.set_defaults(fn=cmd_estimate)

  s = sub.add_parser("status", help="results of a candidate directory so far")
  s.add_argument("dir")
  s.set_defaults(fn=cmd_status)

  w = sub.add_parser("show", help="list a tuning database")
  w.add_argument("db")
  w.set_defaults(fn=cmd_show)

  a = p.parse_args(argv)
  try:
    return a.fn(a)
  except TuneError as e:
    print(f"tuda-tune: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
  sys.exit(main())
