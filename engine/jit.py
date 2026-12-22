#!/usr/bin/env python3
"""Dynamic JIT compilation and roofline-guided online auto-tuning for TUDA.

Supports four autotune modes:
  - "off"  : compile with explicit defines / defaults (ignore tune DB).
  - "db"   : look up tune DB for device, falling back to defaults.
  - "miss" : on a DB miss, run tuda_tune.py build + run --db and persist winner.
  - "fast" : on a DB miss, build candidates, rank statically with the TPU
             roofline + VREG spill model (compiler/tuda-evolve/estimate.py),
             prune to Top-K + default, and time only those on the live TPU.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TUNE_DIR = os.path.join(ROOT, "compiler", "tuda-tune")
EVOLVE_DIR = os.path.join(ROOT, "compiler", "tuda-evolve")
if TUNE_DIR not in sys.path:
  sys.path.insert(0, TUNE_DIR)
import tuda_tune as tt  # noqa: E402
if HERE not in sys.path:
  sys.path.insert(0, HERE)
import resolve_config as rc  # noqa: E402


def _sha256_text(text):
  return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _tool_stamp(command):
  if not command:
    return None
  path = os.path.abspath(shutil.which(command) or command)
  try:
    st = os.stat(path)
  except FileNotFoundError:
    return [path, None]
  return [path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _toolchain(cc):
  return {
      "driver": _tool_stamp(cc),
      "overrides": [_tool_stamp(os.environ.get(k)) for k in
                    ("TUDA_CLANGIR_CXX", "TUDA_TPU_OPT", "TUDA_PACK")],
      "paths": [os.environ.get(k) for k in ("PATH", "CPATH", "CPLUS_INCLUDE_PATH", "SDKROOT")],
  }


def _inputs_key(request, inputs, cwd):
  # Resolve Clang's actual transitive dependencies relative to the compiler
  # invocation, not the directory where the config JSON was written.
  headers = {}
  for name in inputs["headers"]:
    path = Path(cwd) / name
    headers[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
  tools = [_tool_stamp(x) for x in inputs["tools"]]
  return _sha256_text(json.dumps([request, headers, tools], sort_keys=True))


def _kernel_key(request, inputs, source, includes, defines):
  if inputs is not None:
    return _inputs_key(request, inputs, os.getcwd())
  # Legacy/custom compiler: conservatively preprocess; if not available do
  # not reuse. TUDA drivers emit cache_inputs with --write-config.
  if b"#" not in Path(source).read_bytes():
    return request
  cmd = ["c++", "-std=c++17", "-E", "-D__TUDA_DEVICE__=1"]
  cmd += [f"-I{d}" for d in includes] + [f"-D{k}={v}" for k, v in defines.items()]
  try:
    pp = subprocess.run(cmd + [source], capture_output=True)
  except FileNotFoundError:
    return None
  if pp.returncode:
    return None
  return _sha256_text(request + hashlib.sha256(pp.stdout).hexdigest())


def _bundle_key(target, config, cc):
  # Besides the device program, a bundle embeds a graph assembled by a
  # separately built host executable. Track both sides, not just tile sizes.
  root = Path(ROOT)
  engine = root / "engine"
  files = [engine / "resolve_config.py", engine / target / f"build_{target}.sh",
           engine / target / f"{target}_kernels.cpp", engine / "block/dit_block_kernels.cpp",
           engine / "w8a8_convrot_gemm_kernel.cpp"]
  tools = []
  if target == "zimage":
    files.append(engine / "zimage/zimage_graph.cpp")
    tools += [os.environ.get("CXX", "c++"), root / "build/runtime/libtuda_graph.a",
              root / "build/runtime/libtuda_pack.a"]
  else:
    files += [engine / "varlen_flash_attention_kernel.cpp", engine / "routed_flash_attention_kernel.cpp",
              engine / "tuda_engine.cpp", engine / "h3/routing.h", engine / "jit_policy.h"]
    tools.append(root / "build/engine/tuda-engine")
  for tree in ("include", "runtime/include"):
    files.extend((root / tree).rglob("*.h"))
  return _inputs_key([config, _toolchain(cc)], {"headers": files, "tools": tools}, ROOT)


def _bundle_ready(out_dir, target, graph):
  # Headers from outside the tree and companion tools selected by tuda-cc
  # must also match. Build scripts always invoke tuda-cc from ROOT.
  marker = Path(out_dir) / "cache_inputs.json"
  if not marker.is_file() or not Path(graph).is_file() or not (Path(out_dir) / f"{target}_build.json").is_file():
    return False
  info = json.loads(marker.read_text())
  return info["key"] == _inputs_key(target, info["inputs"], ROOT)


def _record_bundle_inputs(out_dir, target):
  files, tools = set(), set()
  for path in Path(out_dir).glob("*.cfg.json"):
    inputs = json.loads(path.read_text()).get("cache_inputs")
    if inputs:
      files.update(inputs["headers"])
      tools.update(inputs["tools"])
  inputs = {"headers": sorted(files), "tools": sorted(tools)}
  marker = Path(out_dir) / "cache_inputs.json"
  marker.write_text(json.dumps({"inputs": inputs, "key": _inputs_key(target, inputs, ROOT)}))


def _default_tuda_cc():
  env = os.environ.get("TUDA_CC")
  if env:
    return env
  cand = os.path.join(ROOT, "build", "compiler", "tuda-cc", "tuda-cc")
  if os.path.exists(cand):
    return cand
  return "tuda-cc"


def _device_preset(device):
  d = (device or "").lower()
  if "v6" in d:
    return "v6e"
  return "v5e"


def _fast_prune_manifest(cand_dir, device, top_k=12):
  """Score candidates analytically using tile-count + roofline heuristics and
  retain Top-K + default in manifest.json (saving full candidate list alongside)."""
  mpath = os.path.join(cand_dir, "manifest.json")
  with open(mpath) as f:
    m = json.load(f)
  cands = [c for c in m["candidates"] if "file" in c]
  if len(cands) <= top_k + 1:
    return m, len(cands)

  preset = _device_preset(device)
  vreg_limit = 256 * 1024 if preset == "v6e" else 128 * 1024
  vmem_limit = 100 * 1024 * 1024

  # Try loading compiler/tuda-evolve/estimate.py for roofline params.
  specs = None
  try:
    if EVOLVE_DIR not in sys.path:
      sys.path.insert(0, EVOLVE_DIR)
    import estimate as est  # noqa: E402
    specs = est.DEFAULT_DEVICES.get(preset)
  except Exception:  # noqa: BLE001
    specs = None

  def score_cand(c):
    p = c["params"]
    bm = int(p.get("GM_BM", p.get("FA_BQ", p.get("ZI_BS", 256))))
    bn = int(p.get("GM_BN", p.get("FA_BK", 256)))
    kc = int(p.get("GM_KC", 0))
    nbuf = int(p.get("GM_NBUF", 0))
    # Prefer balanced, larger tiles that avoid VREG spill and fit VMEM.
    est_bytes = bm * bn * 2
    if kc:
      est_bytes += (bm * kc + bn * kc) * max(1, nbuf)
    vmem_pen = 1e6 if est_bytes > vmem_limit else 0.0
    vreg_est = bm * 128 * 4
    vreg_pen = max(0, vreg_est - vreg_limit) / 1024.0
    if specs is not None and kc:
      # Approximate roofline: larger K-chunk & pipeline depth reduce HBM stalls.
      hbm_factor = 1.0 / (1.0 + 0.15 * min(nbuf, 3))
      tile_eff = 1.0 / max(1.0, (bm * bn) / (512.0 * 512.0))
      return vmem_pen + vreg_pen * 0.05 + hbm_factor * (0.4 + tile_eff) - 0.01 * int(p.get("FA_ONES", 0))
    return vmem_pen + vreg_pen * 0.05 + (1.0 / max(1, bm * bn)) * 1e6 - 0.01 * int(p.get("FA_ONES", 0))

  default_id = m.get("default")
  ranked = sorted(cands, key=score_cand)
  keep_ids = {c["id"] for c in ranked[:top_k]}
  if default_id:
    keep_ids.add(default_id)
  pruned = [c for c in m["candidates"] if "file" not in c or c["id"] in keep_ids]
  with open(os.path.join(cand_dir, "manifest.full.json"), "w") as f:
    json.dump(m, f, indent=1)
  m["candidates"] = pruned
  m["fast_pruned_from"] = len(cands)
  m["fast_pruned_to"] = sum("file" in c for c in pruned)
  # Recompute build_fingerprint to match the pruned candidate set.
  m["build_fingerprint"] = tt._json_fp({
      "kernel": m["kernel"],
      "key": m["key"],
      "problem": m["problem"],
      "declarations": m["declarations"],
      "candidates": [(r["id"], r.get("cand_fp")) for r in pruned if "file" in r],
  })
  with open(mpath, "w") as f:
    json.dump(m, f, indent=1)
  return m, m["fast_pruned_to"]


class CompiledKernel:
  def __init__(self, stablehlo_path, config_path, cache_key, cache_hit):
    self.stablehlo_path = stablehlo_path
    self.config_path = config_path
    self.cache_key = cache_key
    self.cache_hit = cache_hit
    with open(stablehlo_path) as f:
      self.stablehlo = f.read()
    with open(config_path) as f:
      cfg = json.load(f)
    self.resolved_defines = cfg.get("defines", {})
    self.kernels = cfg.get("kernels", [])

  def load_jax(self, device=None):
    import jax
    from jax._src import compiler, xla_bridge
    from jax._src.interpreters import mlir as jmlir
    from jax._src.lib import _jax as xc
    from jax._src.lib.mlir import ir
    dev = device or jax.devices()[0]
    backend = xla_bridge.get_backend()
    with jmlir.make_ir_context():
      mod = ir.Module.parse(self.stablehlo)
      opts = compiler.get_compile_options(num_replicas=1, num_partitions=1)
      return compiler.backend_compile_and_load(backend, mod, xc.DeviceList((dev,)), opts, [])


class JitSession:
  def __init__(self, cache_dir=None, tuda_cc=None, tune_db=None, device=None,
               autotune="db", fast_top_k=12, iters=20, finals=5, final_rounds=5,
               fake=None):
    if autotune not in ("off", "db", "miss", "fast"):
      raise ValueError(f"unknown autotune mode: {autotune}")
    self.cache_dir = cache_dir or os.environ.get(
        "TUDA_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "tuda", "jit")
    )
    os.makedirs(self.cache_dir, exist_ok=True)
    self.tuda_cc = tuda_cc or _default_tuda_cc()
    self.tune_db = tune_db or os.environ.get("TUDA_TUNE_DB", "")
    self.device = device or os.environ.get("TUDA_TUNE_DEVICE", "")
    self.autotune = autotune
    self.fast_top_k = fast_top_k
    self.iters = iters
    self.finals = finals
    self.final_rounds = final_rounds
    self.fake = fake

  def _has_db_match(self, tune_kernel, operands, results, defines):
    if not self.tune_db or not self.device or not os.path.exists(self.tune_db):
      return False
    db = rc._load_db(self.tune_db)
    e, _ = rc._lookup_tuning(db, tune_kernel, self.device, operands, results, defines)
    return e is not None

  def _bundle_environment(self):
    env = os.environ.copy()
    # Do not let an inherited database override an explicit off policy or
    # the session's own database when the latter has not been created yet.
    env.pop("TUDA_TUNE_DB", None)
    env.pop("TUDA_TUNE_DEVICE", None)
    if self.autotune != "off" and self.tune_db and os.path.exists(self.tune_db):
      env["TUDA_TUNE_DB"] = self.tune_db
      env["TUDA_TUNE_DEVICE"] = self.device
    return env

  def _run_autotune(self, source, kernel_name, tune_kernel, operands, results,
                    defines, workloads=None, extra_args=None, include_dirs=None):
    if not self.tune_db:
      self.tune_db = os.path.join(self.cache_dir, "jit_tune_db.json")
    if not self.device:
      raise tt.TuneError("autotune requires --device / TUDA_TUNE_DEVICE")
    tk_hash = _sha256_text(json.dumps(
        {"k": kernel_name, "src": source, "op": operands, "res": results,
         "d": defines, "wl": workloads or [], "mode": self.autotune,
         "dev": self.device, "inc": include_dirs, "extra": extra_args},
        sort_keys=True,
    ))[:16]
    cand_dir = os.path.join(self.cache_dir, f"autotune_{tk_hash}")
    bargv = ["build", source, "-k", kernel_name, "-o", cand_dir, "--root", ROOT,
             "--tuda-cc", self.tuda_cc]
    for op in operands:
      bargv += ["--operand", op]
    for r in results:
      bargv += ["--result", r]
    for k, v in sorted(defines.items()):
      bargv += ["-D", f"{k}={v}"]
    for d in (include_dirs or []):
      bargv += ["-I", d]
    for w in (workloads or []):
      bargv += ["--workload", w]
    for x in (extra_args or []):
      bargv += [f"-X={x}"]
    b_rc = tt.main(bargv)
    if b_rc != 0:
      raise tt.TuneError(f"autotune build failed for {kernel_name}")
    if self.autotune == "fast":
      _fast_prune_manifest(cand_dir, self.device, top_k=self.fast_top_k)
    rargv = ["run", cand_dir, "--db", self.tune_db,
             "--iters", str(self.iters),
             "--finals", str(self.finals),
             "--final-rounds", str(self.final_rounds)]
    if self.fake:
      rargv += ["--fake", self.fake]
    r_rc = tt.main(rargv)
    if r_rc != 0:
      raise tt.TuneError(f"autotune run failed for {kernel_name}")
    return cand_dir

  def compile_kernel(self, source, kernel_name, operands, results, defines=None,
                     tune_kernel=None, tune_defaults=None, workloads=None,
                     include_dirs=None, pack_args=None, autotune_on_miss=True):
    source = os.fspath(source)
    include_dirs = [os.fspath(d) for d in (include_dirs or [os.path.join(ROOT, "include")])]
    defines = {k: str(v) for k, v in (defines or {}).items()}
    tune_kernel = tune_kernel or kernel_name
    if (autotune_on_miss and self.autotune in ("miss", "fast")
        and not self._has_db_match(tune_kernel, operands, results, defines)):
      # Offline entries can name a canonical kernel, but the online tuner
      # builds and records the actual (possibly renamed) symbol.
      if tune_kernel == kernel_name or not self._has_db_match(kernel_name, operands, results, defines):
        self._run_autotune(source, kernel_name, tune_kernel, operands, results,
                           defines, workloads=workloads, extra_args=pack_args, include_dirs=include_dirs)
      tune_kernel = kernel_name

    db_text = Path(self.tune_db).read_text() if (
        self.autotune != "off" and self.tune_db and os.path.exists(self.tune_db)
    ) else ""
    request = _sha256_text(json.dumps({
        "src": Path(source).read_text(), "path": os.path.abspath(source),
        "cwd": os.getcwd(), "includes": include_dirs, "toolchain": _toolchain(self.tuda_cc),
        "k": kernel_name, "tk": tune_kernel,
        "op": operands, "res": results, "d": defines,
        "td": tune_defaults or {}, "dev": self.device, "auto": self.autotune,
        "db": db_text, "pa": pack_args or [], "workloads": workloads,
    }, sort_keys=True))
    marker = Path(self.cache_dir) / f"{request}.inputs.json"

    def paths(key):
      return (os.path.join(self.cache_dir, f"{key}.stablehlo.mlir"),
              os.path.join(self.cache_dir, f"{key}.cfg.json"))

    if marker.is_file():
      key = _kernel_key(request, json.loads(marker.read_text()), source, include_dirs, defines)
      if key and all(os.path.isfile(p) for p in paths(key)):
        return CompiledKernel(*paths(key), key, cache_hit=True)

    cmd = [self.tuda_cc, source, "-k", kernel_name]
    for op in operands:
      cmd += ["--operand", op]
    for r in results:
      cmd += ["--result", r]
    for inc in include_dirs:
      cmd += [f"-I{inc}"]
    for k, v in sorted(defines.items()):
      cmd += [f"-D{k}={v}"]
    for k, v in sorted((tune_defaults or {}).items()):
      cmd += ["--tune-default", f"{k}={v}"]
    if self.autotune != "off" and self.tune_db and os.path.exists(self.tune_db):
      cmd += ["--tune-db", self.tune_db]
      if self.device:
        cmd += ["--tune-device", self.device]
      if tune_kernel != kernel_name:
        cmd += ["--tune-kernel", tune_kernel]
    for pa in (pack_args or []):
      cmd += shlex_split_arg(pa)
    with tempfile.TemporaryDirectory(dir=self.cache_dir) as tmp:
      cfg = Path(tmp) / "kernel.cfg.json"
      hlo = Path(tmp) / "kernel.stablehlo.mlir"
      cmd += ["--write-config", str(cfg), "-o", str(hlo)]
      p = subprocess.run(cmd, capture_output=True, text=True)
      if p.returncode != 0:
        raise tt.TuneError(f"tuda-cc failed for {kernel_name}:\n{p.stderr or p.stdout}")
      inputs = json.loads(cfg.read_text()).get("cache_inputs")
      cache_key = _kernel_key(request, inputs, source, include_dirs, defines)
      key = cache_key or request
      hlo_path, cfg_path = paths(key)
      hlo.replace(hlo_path)
      cfg.replace(cfg_path)
      if cache_key:
        depfile = Path(tmp) / "inputs.json"
        depfile.write_text(json.dumps(inputs))
        depfile.replace(marker)
    return CompiledKernel(hlo_path, cfg_path, key, cache_hit=False)

  def ensure_zimage_build(self, bucket=4608, heads=30, ffn=10240, fuse_res=False,
                          rot=1, layers=30, refiners=2):
    """Build (or reuse cached) Z-Image kernel bundle + zimage_step.stablehlo.mlir
    for the given bucket/device, optionally running online autotuning on misses."""
    if not self.device:
      self.device = "TPU v6 lite" if "v6" in os.environ.get("TUDA_DEVICE", "").lower() else "TPU v5 lite"
    if not self.tune_db:
      self.tune_db = os.path.join(self.cache_dir, "jit_tune_db.json")
    dev_preset = _device_preset(self.device)
    if self.autotune in ("miss", "fast"):
      spec_path = os.path.join(TUNE_DIR, "specs", "zimage.json")
      with open(spec_path) as f:
        spec = json.load(f)
      for item in spec["kernels"]:
        defs = {k: str(v) for k, v in item.get("defines", {}).items()}
        if "ZI_S" in defs:
          defs["ZI_S"] = str(bucket)
          defs["ZI_H"] = str(heads)
        if "DB_S" in defs:
          defs["DB_S"] = str(bucket)
          defs["DB_H"] = str(heads)
        if "GM_M" in defs:
          defs["GM_M"] = str(bucket)
          defs["GM_ROT"] = str(rot)
        if not self._has_db_match(item["kernel"], item["operands"], item["results"], defs):
          self._run_autotune(
              os.path.join(ROOT, item["source"]), item["kernel"], item["kernel"],
              item["operands"], item["results"], defs,
              workloads=item.get("workloads"),
              extra_args=spec.get("tuda_cc_args", []),
          )

    env = self._bundle_environment()
    env.update({
        "TUDA_CC": self.tuda_cc,
        "TUDA_DEVICE": dev_preset,
        "ZI_S": str(bucket),
        "ZI_H": str(heads),
        "ZI_F": str(ffn),
        "ZI_ROT": str(rot),
        "ZI_FUSE_RES": "1" if fuse_res else "0",
    })
    res = rc.resolve_zimage(env)
    key = _bundle_key("zimage", [res["sh_vars"], layers, refiners], self.tuda_cc)
    out_dir = os.path.join(self.cache_dir, f"zimage_{key}")
    step_mlir = os.path.join(out_dir, "zimage_step.stablehlo.mlir")
    if _bundle_ready(out_dir, "zimage", step_mlir):
      return out_dir
    script = os.path.join(HERE, "zimage", "build_zimage.sh")
    p = subprocess.run(["sh", script, out_dir], cwd=ROOT, env=env)
    if p.returncode != 0:
      raise tt.TuneError(f"build_zimage.sh failed for JIT dir {out_dir}")
    # Compile zimage_graph.cpp against out_dir's generated headers and
    # zimage_rows.h so non-default JIT tiles match the graph's grid extents.
    graph_lib = os.path.join(ROOT, "build", "runtime", "libtuda_graph.a")
    pack_lib = os.path.join(ROOT, "build", "runtime", "libtuda_pack.a")
    if os.path.exists(graph_lib) and os.path.exists(pack_lib):
      cxx = os.environ.get("CXX", "c++")
      zg_bin = os.path.join(out_dir, "zimage_graph")
      cp = subprocess.run(
          [cxx, "-std=c++17", "-O2",
           f"-I{os.path.join(ROOT, 'include')}",
           f"-I{os.path.join(ROOT, 'runtime', 'include')}",
           f"-I{out_dir}",
           os.path.join(HERE, "zimage", "zimage_graph.cpp"),
           graph_lib, pack_lib, "-o", zg_bin],
          cwd=ROOT, capture_output=True, text=True,
      )
      if cp.returncode != 0:
        raise tt.TuneError(f"compiling zimage_graph for {out_dir} failed:\n{cp.stderr or cp.stdout}")
      gp = subprocess.run(
          [zg_bin, "--layers", str(layers), "--refiners", str(refiners), "-o", step_mlir],
          cwd=ROOT,
      )
      if gp.returncode != 0:
        raise tt.TuneError(f"zimage_graph failed writing {step_mlir}")
      _record_bundle_inputs(out_dir, "zimage")
    return out_dir

  def ensure_h3_build(self, bucket=4096, hidden=5376, heads=56, ffn=14336,
                      time_dim=8, mod_rows=12, rot_dim=96, rot=0,
                      self_attn="varlen", max_seqs=64):
    """Build (or reuse cached) MiniMax H3 kernel bundle + h3_block.stablehlo.mlir."""
    if not self.device:
      self.device = "TPU v6 lite" if "v6" in os.environ.get("TUDA_DEVICE", "").lower() else "TPU v5 lite"
    if not self.tune_db:
      self.tune_db = os.path.join(self.cache_dir, "jit_tune_db.json")
    dev_preset = _device_preset(self.device)
    env = self._bundle_environment()
    env.update({
        "TUDA_CC": self.tuda_cc,
        "TUDA_DEVICE": dev_preset,
        "H3_S": str(bucket),
        "H3_C": str(hidden),
        "H3_H": str(heads),
        "H3_F": str(ffn),
        "H3_TIME_DIM": str(time_dim),
        "H3_MOD_ROWS": str(mod_rows),
        "H3_ROT_DIM": str(rot_dim),
        "H3_ROT": str(rot),
        "H3_SELF_ATTN": str(self_attn),
        "H3_MAX_SEQS": str(max_seqs),
    })
    res = rc.resolve_h3(env)
    key = _bundle_key("h3", [res["sh_vars"], time_dim, self_attn], self.tuda_cc)
    out_dir = os.path.join(self.cache_dir, f"h3_{key}")
    blk_mlir = os.path.join(out_dir, "h3_block.stablehlo.mlir")
    if _bundle_ready(out_dir, "h3", blk_mlir):
      return out_dir
    script = os.path.join(HERE, "h3", "build_h3.sh")
    p = subprocess.run(["sh", script, out_dir], cwd=ROOT, env=env)
    if p.returncode != 0:
      raise tt.TuneError(f"build_h3.sh failed for JIT dir {out_dir}")
    eng_bin = os.path.join(ROOT, "build", "engine", "tuda-engine")
    if os.path.exists(eng_bin):
      gp = subprocess.run(
          [eng_bin, "h3", "--bundle", out_dir, "--time-dim", str(time_dim),
           "--self-attn", str(self_attn), "-o", blk_mlir],
          cwd=ROOT,
      )
      if gp.returncode != 0:
        raise tt.TuneError(f"tuda-engine h3 failed writing {blk_mlir}")
      _record_bundle_inputs(out_dir, "h3")
    return out_dir


def shlex_split_arg(arg):
  import shlex
  return shlex.split(arg)


def _pick_block(length, preferred):
  for cand in (preferred, 1024, 512, 256, 128):
    if 0 < cand <= length and length % cand == 0:
      return cand
  return length


def compile_attention_kernel(jit, kind, *, seq_len=4096, heads=24, head_dim=128,
                             text_len=512, img_len=256, max_seqs=64, causal=False,
                             group=64, block_q=None, block_kv=None, exp2=None,
                             ones=None, live=False, dyn=False, vmem_limit=104857600):
  """Compile any TUDA attention / RoPE kernel via a JitSession.

  Supported `kind` values:
    dense, int8, int8_pv, varlen, routed, nabla, dual_cross, rope_half
  Omitted tile and math knobs are fallbacks; a caller-provided setting
  pins the whole candidate (including derived grid sizes) instead of mixing
  it with another candidate from the tuning database.
  """
  pinned = any(x is not None for x in (block_q, block_kv, exp2, ones))
  exp2 = True if exp2 is None else exp2
  ones = True if ones is None else ones

  def compile_one(source, name, operands, results, *, defines, pack_args):
    # tuda-tune rejects -D overrides of search variables. Send only the
    # immutable problem to the tuner and let tuda-cc apply the fallback.
    defaults = {}
    if not pinned:
      for key in list(defines):
        if key.endswith(("_BQ", "_BK", "_NQ", "_NK", "_EXP2", "_ONES",
                         "_T", "_NKC", "_BLK", "_NB", "_BS", "_NS")):
          defaults[key] = defines.pop(key)
    return jit.compile_kernel(source, name, operands, results, defines=defines,
                              tune_defaults=defaults, pack_args=pack_args,
                              autotune_on_miss=not pinned)

  norm_kind = kind.replace("-", "_")
  pack_args = [f"-Xpack --vmem-limit-bytes -Xpack {vmem_limit}"]
  if norm_kind == "dense":
    bq = block_q or _pick_block(seq_len, 2048)
    bk = block_kv or _pick_block(seq_len, 1024)
    sh = f"bf16[1,{heads},{seq_len},128]"
    return compile_one(
        os.path.join(HERE, "flash_attention_dit_kernel.cpp"),
        "flash_attention_dit", [sh, sh, sh], [sh],
        defines={"FA_B": 1, "FA_H": heads, "FA_S": seq_len, "FA_BQ": bq, "FA_BK": bk,
                 "FA_NQ": seq_len // bq, "FA_NK": seq_len // bk,
                 "FA_EXP2": int(exp2), "FA_T": 0, "FA_ONES": int(ones), "FA_NKC": 1},
        pack_args=pack_args,
    )
  if norm_kind in ("int8", "int8_pv"):
    qpv = 1 if norm_kind == "int8_pv" else 0
    bq = block_q or _pick_block(seq_len, 1024)
    bk = block_kv or _pick_block(seq_len, 1024)
    nk = seq_len // bk
    s8 = f"s8[{heads},{seq_len},128]"
    bf = f"bf16[{heads},{seq_len},128]"
    sc = f"f32[{heads},1,{seq_len}]"
    ops = (["s32[]", "s32[]"] if dyn else []) + (["s32[1]"] if live else [])
    ops += [s8, s8, s8 if qpv else bf, sc, sc]
    if qpv:
      ops += [f"f32[{heads},{nk},1,128]", f"s32[{heads},{nk},1,128]"]
    return compile_one(
        os.path.join(HERE, "int8_flash_attention_kernel.cpp"),
        "int8_flash_attention", ops, [bf],
        defines={"IFA_H": heads, "IFA_S": seq_len, "IFA_BQ": bq, "IFA_BK": bk,
                 "IFA_NQ": seq_len // bq, "IFA_NK": nk, "IFA_NQROWS": seq_len // 128,
                 "IFA_QPV": qpv, "IFA_LIVE": int(live), "IFA_DYN": int(dyn),
                 "IFA_EXP2": int(exp2), "IFA_ONES": int(ones)},
        pack_args=pack_args,
    )
  if norm_kind == "varlen":
    bq = block_q or _pick_block(seq_len, 256)
    bk = block_kv or _pick_block(seq_len, 256)
    bf = f"bf16[{seq_len},{heads * 128}]"
    return compile_one(
        os.path.join(HERE, "varlen_flash_attention_kernel.cpp"),
        "varlen_flash_attention",
        (["s32[]"] if dyn else []) + [f"s32[{max_seqs + 1}]", "s32[1]", bf, bf, bf], [bf],
        defines={"VFA_CAP": seq_len, "VFA_H": heads, "VFA_BQ": bq, "VFA_BK": bk,
                 "VFA_MAX_SEQS": max_seqs, "VFA_CAUSAL": int(causal),
                 "VFA_DYN": int(dyn), "VFA_EXP2": int(exp2), "VFA_ONES": int(ones)},
        pack_args=pack_args,
    )
  if norm_kind == "routed":
    bq = block_q or _pick_block(seq_len, 1024)
    bk = block_kv or _pick_block(seq_len, 1024)
    nq, nk = seq_len // bq, seq_len // bk
    sub = (((seq_len // group) + 127) // 128) * 128
    qsh = f"bf16[{heads},{nq},{bq},128]"
    ksh = f"bf16[{heads},{nk},{bk},128]"
    psh = f"bf16[{heads},{sub},128]"
    bsh = f"f32[{heads},{nq},1,{sub}]"
    return compile_one(
        os.path.join(HERE, "routed_flash_attention_kernel.cpp"),
        "routed_flash_attention",
        [f"s32[{heads},{nq}]", "s32[1]", f"s32[{heads},{nq},{nk}]",
         qsh, ksh, ksh, psh, psh, bsh],
        [qsh],
        defines={"RFA_H": heads, "RFA_S": seq_len, "RFA_BQ": bq, "RFA_BK": bk,
                 "RFA_NQ": nq, "RFA_NK": nk, "RFA_GROUP": group, "RFA_PROXY": 1,
                 "RFA_LIVE": 1, "RFA_EXP2": int(exp2), "RFA_ONES": int(ones)},
        pack_args=pack_args,
    )
  if norm_kind == "nabla":
    blk = block_q or _pick_block(seq_len, 1024)
    nb = seq_len // blk
    pad_d = ((head_dim + 127) // 128) * 128
    tsh = f"bf16[1,{heads},{nb},{blk},{pad_d}]"
    return compile_one(
        os.path.join(HERE, "nabla_flash_attention_kernel.cpp"),
        "nabla_flash_attention",
        [f"s32[1,{heads},{nb}]", f"s32[1,{heads},{nb},{nb}]", tsh, tsh, tsh],
        [tsh],
        defines={"NFA_B": 1, "NFA_H": heads, "NFA_S": seq_len, "NFA_BLK": blk,
                 "NFA_NB": nb, "NFA_D": head_dim, "NFA_EXP2": int(exp2),
                 "NFA_ONES": int(ones)},
        pack_args=pack_args,
    )
  if norm_kind == "dual_cross":
    bq = block_q or _pick_block(seq_len, 1024)
    nq = seq_len // bq
    qsh = f"bf16[{seq_len},{heads * 128}]"
    kv1 = f"bf16[{heads},{text_len},128]"
    kv2 = f"bf16[{heads},{img_len},128]"
    ops = (["s32[]"] if dyn else []) + [qsh, kv1, kv1, kv2, kv2]
    return compile_one(
        os.path.join(HERE, "dit_attention_aux_kernel.cpp"),
        "dual_cross_attention", ops, [qsh],
        defines={"DCA_S": seq_len, "DCA_H": heads, "DCA_D": 128, "DCA_BQ": bq,
                 "DCA_NQ": nq, "DCA_L1": text_len, "DCA_L2": img_len,
                 "DCA_VALID1": text_len, "DCA_VALID2": img_len,
                 "DCA_EXP2": int(exp2), "DCA_ONES": int(ones), "DCA_DYN": int(dyn)},
        pack_args=pack_args,
    )
  if norm_kind == "rope_half":
    bs = block_q or _pick_block(seq_len, 1024)
    ns = seq_len // bs
    tb = f"f32[{seq_len},128]"
    xs = f"bf16[{heads},{seq_len},128]"
    ops = (["s32[]"] if dyn else []) + (["s32[1]"] if live else []) + [tb, tb, xs, xs]
    return compile_one(
        os.path.join(HERE, "dit_attention_aux_kernel.cpp"),
        "rope_half", ops, [xs, xs],
        defines={"RA_H": heads, "RA_S": seq_len, "RA_D": 128, "RA_BS": bs,
                 "RA_NS": ns, "RA_NUM": 2, "RA_DYN": int(dyn), "RA_LIVE": int(live)},
        pack_args=pack_args,
    )
  raise ValueError(f"unknown attention kernel kind: {kind}")
