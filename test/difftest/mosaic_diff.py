#!/usr/bin/env python3
"""Differential check of two tpu_custom_call StableHLO modules (Pallas vs TUDA).

No TPU is needed. Both modules are read with the same jaxlib MLIR bindings and
the same Mosaic TPU dialect (registered by jaxlib), so neither side's own tools
judge the other. For each side:

  1. find the `stablehlo.custom_call @tpu_custom_call` and the wrapper around it;
  2. decode backend_config (JSON) and its base64 `body` (MLIR bytecode);
  3. parse the body, read `stable_mosaic.version`, run
     `mosaic-serde{serialize=false}` to get the real tpu/arith/vector/func ops
     back and verify them;
  4. print every function in generic form without locations, with SSA names
     renumbered in order of appearance  -> the "raw" view;
  5. clone, run canonicalize + cse, sort the constants it hoisted to the top of
     each function, print the same way -> the "canonical" view.

Then compare, section by section: StableHLO wrapper, custom_call attributes,
backend_config fields, bytecode header, module attributes, kernel signature,
each kernel attribute (window_params, iteration_bounds, dimension_semantics,
...), the transform_* index maps, and the kernel body op by op.

Each difference is classified:
  cosmetic  - cannot change what libtpu compiles: names, locations, the
              bytecode producer string, metadata jax adds for itself, and body
              differences that disappear after canonicalize + cse (dead ops,
              duplicate constants, SSA numbering, the order of the constants
              canonicalize hoists to the top of a function);
  semantic  - anything else, i.e. libtpu could see a different kernel or
              different compile options.
A semantic difference is "accepted" when known_differences.json lists it with
a reason; otherwise the run fails (exit 1).

This checks lowering equivalence only. It says nothing about numerics or
performance on a real TPU.

  python3 mosaic_diff.py --name NAME PALLAS.mlir TUDA.mlir [--report out.md]
"""
import argparse
import base64
import difflib
import fnmatch
import json
import os
import re
import sys

from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib import tpu
from jaxlib.mlir import ir
from jaxlib.mlir.passmanager import PassManager


# ---------------------------------------------------------------------------
# MLIR helpers

def make_context():
  ctx = jax_mlir.make_ir_context()
  tpu.register_dialect(ctx)
  ctx.allow_unregistered_dialects = True
  return ctx


def op_asm(op):
  return op.get_asm(print_generic_op_form=True, enable_debug_info=False,
                    assume_verified=True)


_SSA = re.compile(r"%[A-Za-z0-9_$.\-]+(?:#\d+)?")
_BB = re.compile(r"\^bb\d+")


def normalize(text):
  """Renumber SSA values and blocks in order of first appearance."""
  names = {}
  blocks = {}

  def ssa(m):
    tok = m.group(0)
    if tok not in names:
      names[tok] = f"%v{len(names)}"
    return names[tok]

  def bb(m):
    tok = m.group(0)
    if tok not in blocks:
      blocks[tok] = f"^b{len(blocks)}"
    return blocks[tok]

  out = []
  for line in text.splitlines():
    line = line.rstrip()
    if not line.strip():
      continue
    out.append(_BB.sub(bb, _SSA.sub(ssa, line)))
  return out


def attr_str(attr):
  return str(attr)


def attrs_of(op, skip=()):
  """{name: printed attribute} for an operation's (inherent + discardable)
  attributes, robust to the binding returning NamedAttributes or names."""
  out = {}
  attrs = op.attributes
  for i in range(len(attrs)):
    na = attrs[i]
    if na.name in skip:
      continue
    out[na.name] = attr_str(na.attr)
  return out


def unescape_mlir_string(s):
  # MLIR string attributes escape bytes as \XX (hex) and \\ / \".
  return re.sub(r'\\([0-9A-Fa-f]{2}|\\|")',
                lambda m: m.group(1) if m.group(1) in ('\\', '"')
                else chr(int(m.group(1), 16)), s)


# ---------------------------------------------------------------------------
# Extraction

class Side:
  """Everything we compare, extracted from one StableHLO module."""

  def __init__(self, label, path, ctx, pick=None):
    self.label = label
    self.path = path
    self.pick = pick
    with open(path) as f:
      text = f.read()
    with ctx, ir.Location.unknown():
      self.module = ir.Module.parse(text)
      self._extract_wrapper()
      self._extract_body(ctx)

  # -- StableHLO wrapper --------------------------------------------------
  def _extract_wrapper(self):
    mod = self.module.operation
    self.wrapper_module_attrs = attrs_of(mod)
    calls = []
    mains = []

    def walk(op):
      for region in op.regions:
        for block in region:
          for o in block:
            if o.operation.name == "func.func":
              mains.append(o)
            if (o.operation.name == "stablehlo.custom_call" and
                ir.StringAttr(o.attributes["call_target_name"]).value
                == "tpu_custom_call"):
              calls.append(o)
            walk(o)
    walk(mod)
    if len(calls) > 1 and self.pick:
      # A module with several kernels (e.g. a backward pass: residual forward,
      # dq and dkv): compare the one with the same kernel_name.
      calls = [c for c in calls if "kernel_name" in c.attributes and
               ir.StringAttr(c.attributes["kernel_name"]).value == self.pick]
    if len(calls) != 1:
      raise SystemExit(f"{self.path}: expected one tpu_custom_call, "
                       f"found {len(calls)}")
    call = calls[0]
    self.main_signature = [attr_str(m.attributes["function_type"])
                           for m in mains
                           if ir.StringAttr(m.attributes["sym_name"]).value
                           == "main"]
    self.call_attrs = attrs_of(call, skip=("backend_config",))
    self.call_operand_types = [str(v.type) for v in call.operands]
    self.call_result_types = [str(r.type) for r in call.results]
    self.backend_config_raw = ir.StringAttr(
        call.attributes["backend_config"]).value

  # -- backend_config and body ---------------------------------------------
  def _extract_body(self, ctx):
    raw = self.backend_config_raw
    cfg = json.loads(raw)
    ccc = cfg["custom_call_config"]
    self.backend_config_keys = list(cfg.keys())
    self.config_fields = {k: json.dumps(v) for k, v in ccc.items()
                          if k != "body"}
    self.config_key_order = list(ccc.keys())
    body_b64 = ccc["body"]
    # Byte layout of the JSON with the body blanked out: catches spacing and
    # key-order differences that json.loads hides.
    self.config_skeleton = raw.replace(body_b64, "<body>")
    bc = base64.b64decode(body_b64)
    self.body_bytes = bc
    self.bytecode_header = self._bytecode_header(bc)
    self.body_module = ir.Module.parse(bc)
    mod = self.body_module.operation
    self.module_attrs = attrs_of(mod)
    self.serialized_ops = sorted({o.operation.name for o in self._walk_ops(mod)})
    PassManager.parse(
        "builtin.module(mosaic-serde{serialize=false})").run(mod)
    mod.verify()
    self.funcs = self._funcs(self.body_module)
    canon = self.body_module.operation.clone()
    PassManager.parse("builtin.module(canonicalize,cse)").run(canon)
    self._sort_hoisted_constants(canon)
    self.canon_funcs = self._funcs_of(canon)
    self.canon_ops = sorted({o.operation.name for o in self._walk_ops(canon)})
    self.kernel = self._kernel_name()

  @staticmethod
  def _bytecode_header(bc):
    if not bc.startswith(b"ML\xefR"):
      return {"magic": repr(bc[:4])}
    # magic, varint version, then NUL-terminated producer string.
    i = 4
    version = 0
    shift = 0
    # MLIR uses a prefix-varint; version fits in one byte for v0..v6.
    first = bc[i]
    version = first >> 1 if first & 1 else first
    i += 1
    end = bc.index(b"\0", i)
    return {"bytecode_version": str(version),
            "producer": bc[i:end].decode("utf-8", "replace")}

  @staticmethod
  def _sort_hoisted_constants(mod):
    """Canonicalize hoists constants to the top of each function in the order
    it first meets them, which depends on where each side emitted them. Put
    that leading run of arith.constant ops in a fixed order (by printed text)
    so the order alone does not show up as a body difference."""
    for f in mod.regions[0].blocks[0]:
      if f.operation.name != "func.func" or not f.regions[0].blocks:
        continue
      block = f.regions[0].blocks[0]
      consts = []
      for o in block:
        if o.operation.name != "arith.constant":
          break
        consts.append(o.operation)
      if len(consts) < 2:
        continue
      after = None
      for o in block:
        if o.operation not in consts:
          after = o.operation
          break
      if after is None:
        continue
      for c in sorted(consts, key=lambda c: str(c.attributes["value"])):
        c.move_before(after)

  @staticmethod
  def _walk_ops(op):
    for region in op.regions:
      for block in region:
        for o in block:
          yield o
          yield from Side._walk_ops(o)

  def _funcs(self, module):
    return self._funcs_of(module.operation)

  @staticmethod
  def _funcs_of(mod):
    funcs = {}
    for o in mod.regions[0].blocks[0]:
      if o.operation.name == "func.func":
        name = ir.StringAttr(o.attributes["sym_name"]).value
        attrs = attrs_of(o, skip=("sym_name",))
        body = []
        for region in o.regions:
          for block in region:
            for inner in block:
              body.append(op_asm(inner))
        args = [str(a.type) for a in o.regions[0].blocks[0].arguments]
        funcs[name] = {"attrs": attrs, "body": normalize("\n".join(body)),
                       "args": args}
    return funcs

  def _kernel_name(self):
    for name, f in self.funcs.items():
      if "window_params" in f["attrs"] or "iteration_bounds" in f["attrs"]:
        return name
    return next(iter(self.funcs))


# ---------------------------------------------------------------------------
# Comparison

COSMETIC_RULES = [
    # (section, item glob, reason)
    ("wrapper", "module.sym_name",
     "module name of the StableHLO wrapper (jit_<fn> vs tuda_<kernel>)"),
    ("wrapper", "module.jax.uses_shape_polymorphism",
     "jax export bookkeeping, not read by XLA's TPU compiler"),
    ("wrapper", "main.signature",
     "only arg/result attributes (jax.result_info) differ"),
    ("custom_call", "mhlo.frontend_attributes",
     "jax's kernel_metadata (empty here); XLA ignores it for compilation"),
    ("bytecode", "producer",
     "MLIR producer string in the bytecode header (different LLVM build)"),
]


class Report:
  def __init__(self, name, known, variant=None):
    self.name = name
    self.variant = variant
    self.rows = []      # (section, item, kind, pallas, tuda, note)
    self.details = []   # (title, unified diff lines)
    self.known = known

  def cmp(self, section, item, pallas, tuda, kind_if_diff="semantic",
          note=""):
    if pallas == tuda:
      self.rows.append((section, item, "same", pallas, tuda, note))
      return True
    kind = kind_if_diff
    for sec, glob, reason in COSMETIC_RULES:
      if sec == section and fnmatch.fnmatch(item, glob):
        kind, note = "cosmetic", reason
    if kind == "semantic":
      for k in self.known:
        if (k["kernel"] in (self.name, "*") and k["section"] == section
            and k.get("variant", self.variant) == self.variant
            and fnmatch.fnmatch(item, k["item"])):
          kind, note = "accepted", k["reason"]
    self.rows.append((section, item, kind, pallas, tuda, note))
    return False

  def unaccepted(self):
    return [r for r in self.rows if r[2] == "semantic"]

  def render(self):
    out = [f"## {self.name}", ""]
    counts = {}
    for r in self.rows:
      counts[r[2]] = counts.get(r[2], 0) + 1
    out.append(", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    out.append("")
    out.append("| section | item | result | Pallas | TUDA | note |")
    out.append("| --- | --- | --- | --- | --- | --- |")

    def cell(s):
      s = str(s)
      if len(s) > 90:
        s = s[:87] + "..."
      return "`" + s.replace("|", "\\|").replace("`", "'") + "`" if s else ""
    for sec, item, kind, p, t, note in self.rows:
      if kind == "same":
        out.append(f"| {sec} | {item} | same | {cell(p)} | | {note} |")
      else:
        out.append(f"| {sec} | {item} | **{kind}** | {cell(p)} | {cell(t)} "
                   f"| {note} |")
    for title, lines in self.details:
      out += ["", f"### {title}", "", "```diff"] + lines + ["```"]
    return "\n".join(out) + "\n"


def compare(name, p, t, known, variant=None):
  r = Report(name, known, variant)

  # StableHLO wrapper.
  for key in sorted(set(p.wrapper_module_attrs) | set(t.wrapper_module_attrs)):
    r.cmp("wrapper", f"module.{key}", p.wrapper_module_attrs.get(key),
          t.wrapper_module_attrs.get(key))
  r.cmp("wrapper", "custom_call.operand_types", p.call_operand_types,
        t.call_operand_types)
  r.cmp("wrapper", "custom_call.result_types", p.call_result_types,
        t.call_result_types)
  strip = lambda sigs: [re.sub(r"\{[^{}]*\}", "", s) for s in sigs]
  if not r.cmp("wrapper", "main.types", strip(p.main_signature),
                strip(t.main_signature)):
    pass
  else:
    r.cmp("wrapper", "main.signature", p.main_signature, t.main_signature)

  # custom_call attributes. An attribute left out means its default value
  # (jax's printer elides api_version = 1 and has_side_effect = false).
  defaults = {"api_version": "1 : i32", "has_side_effect": "false"}
  for key in sorted(set(p.call_attrs) | set(t.call_attrs)):
    pv, tv = p.call_attrs.get(key), t.call_attrs.get(key)
    if pv != tv and (pv or defaults.get(key)) == (tv or defaults.get(key)):
      r.cmp("custom_call", key, pv, tv, kind_if_diff="cosmetic",
            note="one side spells out the default value")
    else:
      r.cmp("custom_call", key, pv, tv)

  # backend_config.
  r.cmp("backend_config", "top-level keys", p.backend_config_keys,
        t.backend_config_keys)
  r.cmp("backend_config", "custom_call_config key order", p.config_key_order,
        t.config_key_order)
  for key in sorted(set(p.config_fields) | set(t.config_fields)):
    r.cmp("backend_config", key, p.config_fields.get(key),
          t.config_fields.get(key))
  r.cmp("backend_config", "JSON bytes (body blanked)", p.config_skeleton,
        t.config_skeleton)

  # Bytecode / serialized module.
  for key in sorted(set(p.bytecode_header) | set(t.bytecode_header)):
    r.cmp("bytecode", key, p.bytecode_header.get(key),
          t.bytecode_header.get(key))
  for key in sorted(set(p.module_attrs) | set(t.module_attrs)):
    r.cmp("module", key, p.module_attrs.get(key), t.module_attrs.get(key))
  # An op that only one side emits but canonicalize removes (Pallas' identity
  # vector.shape_cast before a store when it lowers under a TPU mesh, e.g. for
  # run_scoped) cannot reach libtpu's own canonicalization in a different
  # form; the body comparison below still checks everything that is left.
  same_after_canon = p.canon_ops == t.canon_ops
  r.cmp("module", "serialized op names", p.serialized_ops, t.serialized_ops,
        kind_if_diff="cosmetic" if same_after_canon else "semantic",
        note="ops as stored by mosaic-serde (stable_mosaic.*)" +
        ("; the same set after canonicalize+cse" if same_after_canon else ""))

  # Functions.
  r.cmp("module", "functions", list(p.funcs), list(t.funcs))
  r.cmp("module", "kernel name", p.kernel, t.kernel)
  pk, tk = p.funcs.get(p.kernel), t.funcs.get(t.kernel)
  if pk and tk:
    for key in sorted(set(pk["attrs"]) | set(tk["attrs"])):
      r.cmp("kernel", key, pk["attrs"].get(key), tk["attrs"].get(key))
  for fname in sorted(set(p.funcs) | set(t.funcs)):
    pf, tf = p.funcs.get(fname), t.funcs.get(fname)
    pc, tc = p.canon_funcs.get(fname), t.canon_funcs.get(fname)
    where = "kernel" if fname == p.kernel else "transform"
    if pf is None or tf is None:
      r.cmp(where, f"{fname}", "present" if pf else None,
            "present" if tf else None)
      continue
    if where == "transform":
      r.cmp(where, f"{fname}.function_type", pf["attrs"].get("function_type"),
            tf["attrs"].get("function_type"))
    raw_same = pf["body"] == tf["body"]
    canon_same = pc["body"] == tc["body"]
    if raw_same:
      r.cmp(where, f"{fname} body", "identical op for op", "identical op for op")
    elif canon_same:
      r.cmp(where, f"{fname} body (raw)",
            f"{len(pf['body'])} ops: " + "; ".join(pf["body"]),
            f"{len(tf['body'])} ops: " + "; ".join(tf["body"]),
            kind_if_diff="cosmetic",
            note="differs as emitted, identical after canonicalize+cse")
      r.details.append((f"{fname}: raw body (Pallas → TUDA)",
                        list(difflib.unified_diff(pf["body"], tf["body"],
                                                  "pallas", "tuda",
                                                  lineterm="", n=50))[2:]))
    else:
      r.cmp(where, f"{fname} body (canonical)",
            f"{len(pc['body'])} ops: " + "; ".join(pc["body"]),
            f"{len(tc['body'])} ops: " + "; ".join(tc["body"]),
            note="differs after canonicalize+cse; see the diff below")
      r.details.append((f"{fname}: canonical body (Pallas → TUDA)",
                        list(difflib.unified_diff(pc["body"], tc["body"],
                                                  "pallas", "tuda",
                                                  lineterm="", n=50))[2:]))
  return r


def main(argv):
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("pallas")
  ap.add_argument("tuda")
  ap.add_argument("--name", required=True)
  ap.add_argument("--report", help="write the markdown report here")
  ap.add_argument("--known", default=os.path.join(
      os.path.dirname(os.path.abspath(__file__)), "known_differences.json"))
  ap.add_argument("--variant", help="Pallas entry name (pallas_kernels.py); "
                  "known_differences.json entries may be limited to one")
  ap.add_argument("--dump-dir", help="also write decoded raw/canonical MLIR")
  a = ap.parse_args(argv)

  known = []
  if a.known and os.path.exists(a.known):
    with open(a.known) as f:
      known = json.load(f)["accepted"]

  ctx = make_context()
  t = Side("tuda", a.tuda, ctx)
  p = Side("pallas", a.pallas, ctx, pick=t.kernel)
  rep = compare(a.name, p, t, known, a.variant)
  text = rep.render()
  if a.dump_dir:
    os.makedirs(a.dump_dir, exist_ok=True)
    for side in (p, t):
      with ctx:
        with open(os.path.join(a.dump_dir,
                               f"{a.name}.{side.label}.mosaic.mlir"), "w") as f:
          f.write(str(side.body_module))
  if a.report:
    with open(a.report, "w") as f:
      f.write(text)
  sys.stdout.write(text)
  bad = rep.unaccepted()
  if bad:
    print(f"\nFAIL: {a.name}: {len(bad)} unexplained semantic difference(s): "
          + ", ".join(f"{s}/{i}" for s, i, *_ in bad))
    return 1
  print(f"\nPASS: {a.name}: no unexplained semantic differences "
        "(lowering equivalence only; numerics and performance not checked)")
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
