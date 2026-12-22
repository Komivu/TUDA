#!/usr/bin/env python3
"""tuda-evolve: an agent proposes kernel structures, the tools keep it honest.

One round of the loop:

  propose   an agent (any LLM or a person) writes variants of the kernel's
            source: new tiling, fusion or pipeline structures, each with its
            own TUDA_TUNABLE knobs. It sees the incumbent, the experience
            store (what was tried, what won, what broke and why) and the cost
            breakdown of the best kernel so far.
  gate      on the CPU, per variant: lint (nothing outside the kernel),
            build every TUDA_TUNABLE combination with tuda-cc, count its cost
            with mosaic_sim and estimate its time per device (estimate.py),
            then run the best few by estimate on mosaic_sim's strict CPU
            simulator against the target's own reference math. Only
            candidates that pass go on.
  pack      a bundle for one device: StableHLO of the incumbent and of the
            best unmeasured candidates, the judge, the target spec.
  judge     tpu_judge.py on the TPU: independent XLA reference, hidden input
            seeds, several input distributions, a stale-output check, then
            interleaved timing against the incumbent with rotating inputs.
            A win must beat the incumbent by more than the noise, and is
            confirmed in a second, fresh process before it counts.
  ingest    the results go into the run and into the experience store
            (tune/evolve/experience.jsonl, variants under tune/evolve/variants),
            so the next round, the next kernel and the next device start
            from what is known.

Commands:
  init RUN --target T --problem P --device v5e [--device v6e]
  prompt RUN                write the proposer prompt (RUN/prompt.md)
  propose RUN --proposer dir|command|anthropic [...]
  gate RUN VARIANT.cpp ... [--idea TEXT] [--parent VID]
  pack RUN --device v5e [--top N] [--confirm] -o BUNDLE
  ingest RUN RESULTS.jsonl
  status RUN
  queue RUN --device v6e    the candidates waiting for that device, by estimate

See compiler/tuda-evolve/README.md.
"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estimate as est  # noqa: E402
import evolve_lib as lib  # noqa: E402

CAL = os.path.join(lib.STORE, "estimator.json")


# ---------------------------------------------------------------- run state

class Run:
  def __init__(self, path):
    self.path = path
    with open(os.path.join(path, "run.json")) as f:
      self.cfg = json.load(f)
    self.tgt = lib.load_target(self.cfg["target"])
    self.dims = self.tgt.PROBLEMS[self.cfg["problem"]]

  def save(self):
    with open(os.path.join(self.path, "run.json"), "w") as f:
      json.dump(self.cfg, f, indent=1)

  @property
  def cands_path(self):
    return os.path.join(self.path, "candidates.jsonl")

  def candidates(self):
    """{cid: record}, later lines updating earlier ones."""
    out = {}
    if os.path.exists(self.cands_path):
      with open(self.cands_path) as f:
        for line in f:
          try:
            r = json.loads(line)
          except json.JSONDecodeError:
            continue
          out.setdefault(r["cid"], {}).update(r)
    return out

  def add(self, rec):
    with open(self.cands_path, "a") as f:
      f.write(json.dumps(rec, sort_keys=True) + "\n")


def incumbent_from_db(tgt, dims, dev):
  path = os.path.join(lib.ROOT, "tune", f"tpu_{dev}.json")
  if not os.path.exists(path):
    return None
  ops, res = tgt.operands(dims)
  defines = {**{k: str(v) for k, v in dims.items()},
             **{k: str(v) for k, v in tgt.EXTRA_DEFINES.items()}}
  key = lib.tt.problem_key(tgt.KERNEL, ops, res, defines)
  with open(path) as f:
    db = json.load(f)
  for e in db["entries"]:
    if e["key"] == key:
      return {"vid": "seed", "params": {k: int(v) for k, v in e["defines"].items()},
              "ms": e["ms"], "source": "tune/" + os.path.basename(path)}
  return None


def cmd_init(a):
  tgt = lib.load_target(a.target)
  if a.problem not in tgt.PROBLEMS:
    raise SystemExit(f"{a.target} has no problem {a.problem}: {sorted(tgt.PROBLEMS)}")
  dims = tgt.PROBLEMS[a.problem]
  os.makedirs(a.run, exist_ok=True)
  inc = {}
  for dev in a.device:
    i = incumbent_from_db(tgt, dims, dev)
    if i is None:
      _, cands, default = lib.declarations(tgt, os.path.join(lib.ROOT, tgt.SEED_SOURCE), dims)
      i = {"vid": "seed", "params": default, "ms": None, "source": "the seed's defaults"}
    inc[dev] = i
  cfg = {"target": a.target, "problem": a.problem, "devices": a.device,
         "incumbent": inc, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
  with open(os.path.join(a.run, "run.json"), "w") as f:
    json.dump(cfg, f, indent=1)
  r = Run(a.run)
  # The incumbent goes through the same gate, so its estimate is on record.
  gate_variant(r, os.path.join(lib.ROOT, tgt.SEED_SOURCE), "seed", None,
               "the tuned seed kernel", a, extra=[i["params"] for i in inc.values()])
  for dev, i in inc.items():
    print(f"{dev}: incumbent seed {i['params']} {i['ms']} ms ({i['source']})")
  return 0


# ---------------------------------------------------------------- gate

def gate_variant(r, src, vid, parent, idea, a, extra=()):
  """Gates one variant; returns the list of its candidate records."""
  tgt, dims = r.tgt, r.dims
  cal = est.load_calibration(CAL)
  devs = r.cfg["devices"]
  text = open(src).read()
  base = {"vid": vid, "parent": parent, "idea": idea, "target": tgt.NAME,
          "problem": r.cfg["problem"]}
  problems = lib.lint(text, tgt) if vid != "seed" else []
  if problems:
    lib.append_experience(dict(base, stage="lint", ok=False, why="; ".join(problems)),
                          a.experience)
    print(f"{vid}: rejected by lint: {'; '.join(problems)}")
    return []
  try:
    tunables, cands, default = lib.declarations(tgt, src, dims)
  except Exception as e:  # noqa: BLE001
    lib.append_experience(dict(base, stage="declarations", ok=False, why=str(e)[:400]),
                          a.experience)
    print(f"{vid}: cannot read its declarations: {str(e)[:300]}")
    return []
  for p in extra:
    if p not in cands and set(p) == set(cands[0] if cands else {}) and vid == "seed":
      cands.append(p)
  if a.limit and len(cands) > a.limit:
    cands = cands[:a.limit]
  costs = lib.parallel(lambda p: lib.cost_of(tgt, src, dims, p), cands, a.jobs)
  recs = []
  for p, c in zip(cands, costs):
    rec = dict(base, cid=lib.candidate_id(vid, p), params=p)
    if isinstance(c, Exception):
      rec.update(status="build_fail", why=str(c)[:300])
    else:
      rec["est"] = {}
      fits_all = True
      for dev in devs:
        ms_, parts, fits = est.estimate_ms(c, dev, cal)
        rec["est"][dev] = {"ms": round(ms_, 4), "fits_vmem": fits,
                           **{k: round(v, 4) for k, v in parts.items() if k != "steps"},
                           "steps": parts["steps"]}
        fits_all &= fits
      rec["vmem_mb"] = round(c["vmem_bytes"] / 2**20, 1)
      rec["status"] = "estimated" if fits_all else "too_big"
    recs.append(rec)
  ok = [x for x in recs if x["status"] == "estimated"]
  ok.sort(key=lambda x: x["est"][devs[0]]["ms"])
  # The CPU simulator on the best few by estimate per device (and on any
  # candidate given explicitly, such as the incumbent).
  chosen = []
  for dev in devs:
    for x in sorted(ok, key=lambda x: x["est"][dev]["ms"])[:a.sim_top]:
      if x not in chosen:
        chosen.append(x)
  for x in ok:
    if x["params"] in list(extra) and x not in chosen:
      chosen.append(x)
  sims = lib.parallel(lambda x: lib.sim_check(tgt, src, dims, x["params"], seed=a.seed),
                      chosen, a.jobs)
  for x, s in zip(chosen, sims):
    if isinstance(s, Exception):
      x.update(status="sim_error", why=str(s)[:300])
      continue
    passed, detail = s
    x["sim"] = detail[:400]
    x["status"] = {True: "ready", False: "sim_fail", None: "unverified"}[passed]
  for x in recs:
    r.add(x)
  n_ready = sum(x["status"] == "ready" for x in recs)
  fails = [x for x in recs if x["status"] in ("sim_fail", "build_fail")]
  best = {dev: min((x["est"][dev]["ms"] for x in recs if x["status"] == "ready"), default=None)
          for dev in devs}
  lib.append_experience(dict(base, stage="gate", ok=n_ready > 0, candidates=len(recs),
                             ready=n_ready, best_est=best,
                             failures=[f"{x['cid']}: {x.get('why') or x.get('sim')}"[:200]
                                       for x in fails[:5]]), a.experience)
  print(f"{vid}: {len(recs)} candidates, {n_ready} pass the CPU gate, "
        f"{sum(x['status'] == 'build_fail' for x in recs)} do not build, "
        f"{sum(x['status'] == 'sim_fail' for x in recs)} fail the simulator; "
        f"best estimate " + ", ".join(f"{d} {b} ms" for d, b in best.items()))
  for x in fails[:5]:
    print(f"  {x['status']} {x['cid']}: {x.get('why') or x.get('sim')}")
  return recs


def cmd_gate(a):
  r = Run(a.run)
  for path in a.variant:
    text = open(path).read()
    vid, stored = lib.save_variant(r.tgt, text)
    gate_variant(r, stored, vid, a.parent, a.idea or _idea_of(text), a,
                 extra=_incumbent_params(r))
  return 0


def _incumbent_params(r):
  """The incumbents' knob settings: a variant is also simulated there when it
  has the same knobs, the cleanest A/B against the incumbent."""
  return [i["params"] for i in r.cfg["incumbent"].values()]


def _idea_of(text):
  for line in text.splitlines():
    if line.strip().startswith("// IDEA:"):
      return line.split("IDEA:", 1)[1].strip()
  return ""


# ---------------------------------------------------------------- pack / ingest

def cmd_pack(a):
  r = Run(a.run)
  tgt, dims = r.tgt, r.dims
  inc = r.cfg["incumbent"][a.device]
  cands = r.candidates()
  if a.confirm:
    pick = [c for c in cands.values() if c.get("judged", {}).get(a.device, {}).get("win")
            and not c.get("judged", {}).get(a.device, {}).get("confirmed")]
  else:
    pick = [c for c in cands.values() if c["status"] == "ready"
            and a.device not in c.get("judged", {})
            and (a.include_seed or c["vid"] != "seed")
            and not (c["vid"] == inc["vid"] and c["params"] == inc["params"])]
    # Ties go to the incumbent's own knob settings: the cleanest A/B.
    pick.sort(key=lambda c: (c["est"][a.device]["ms"], c["params"] != inc["params"]))
    if a.max_ratio:
      inc_cid = lib.candidate_id(inc["vid"], inc["params"])
      inc_est = cands.get(inc_cid, {}).get("est", {}).get(a.device, {}).get("ms")
      if inc_est:
        pick = [c for c in pick if c["est"][a.device]["ms"] <= a.max_ratio * inc_est]
    # A few settings per structure, so one variant can't fill the bundle.
    per, kept = {}, []
    for c in pick:
      if per.get(c["vid"], 0) < a.per_variant:
        per[c["vid"]] = per.get(c["vid"], 0) + 1
        kept.append(c)
    pick = kept[:a.top]
  if not pick:
    print("nothing to judge")
    return 1
  out = a.out
  if os.path.exists(out):
    shutil.rmtree(out)
  os.makedirs(out)
  entries = []
  inc_rec = dict(cands.get(lib.candidate_id(inc["vid"], inc["params"]), {}),
                 vid=inc["vid"], params=inc["params"], incumbent=True)
  for c in [inc_rec] + pick:
    src = lib.variant_path(tgt, c["vid"])
    cid = lib.candidate_id(c["vid"], c["params"])
    fname = lib.text_hash(cid) + ".stablehlo.mlir"
    lib.compile_kernel(tgt, src, dims, c["params"], None, os.path.join(out, fname))
    entries.append({"cid": cid, "file": fname, "incumbent": bool(c.get("incumbent")),
                    "est_ms": c.get("est", {}).get(a.device, {}).get("ms")})
  ops, res = tgt.operands(dims)
  manifest = {"tuda_evolve_bundle": 1, "target": tgt.NAME, "problem": r.cfg["problem"],
              "dims": dims, "operands": ops, "results": res, "device": a.device,
              "device_kind": est.DEVICES[a.device]["kind"], "confirm": a.confirm,
              "entries": entries}
  with open(os.path.join(out, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1)
  shutil.copy(os.path.join(HERE, "tpu_judge.py"), out)
  shutil.copy(os.path.join(HERE, "mosaic_sim.py"), out)
  os.makedirs(os.path.join(out, "targets"))
  shutil.copy(os.path.join(HERE, "targets", tgt.NAME + ".py"), os.path.join(out, "targets"))
  print(f"{out}: incumbent + {len(pick)} candidates for {a.device}"
        + (" (confirmation)" if a.confirm else ""))
  print(f"  on the TPU: python3 {out}/tpu_judge.py {out} --out results.jsonl")
  return 0


def cmd_ingest(a):
  r = Run(a.run)
  cands = r.candidates()
  dev_name = None
  n = 0
  with open(a.results) as f:
    rows = [json.loads(l) for l in f if l.strip()]
  meta = next((x for x in rows if x.get("event") == "bundle"), {})
  dev = meta.get("device")
  confirm = meta.get("confirm", False)
  best = None
  for x in rows:
    if x.get("event") or "cid" not in x:
      continue
    cid = x["cid"]
    if x.get("incumbent"):
      continue
    c = cands.get(cid)
    if c is None:
      print(f"unknown candidate {cid}", file=sys.stderr)
      continue
    judged = c.get("judged", {})
    j = judged.get(dev, {})
    # A confirmation bundle can carry controls that were never judged (e.g. the
    # seed at the winner's knob settings): record those as a plain judgement.
    if confirm and j.get("win"):
      j["confirmed"] = bool(x.get("win"))
      j["confirm_ratio"] = x.get("ratio")
    else:
      j = {k: x.get(k) for k in ("ok", "ms", "inc_ms", "ratio", "noise", "win", "why",
                                 "check")}
    judged[dev] = j
    r.add({"cid": cid, "judged": judged})
    dev_name = dev
    n += 1
    lib.append_experience({"stage": "confirm" if confirm else "judge", "device": dev,
                           "target": r.tgt.NAME, "problem": r.cfg["problem"],
                           "vid": c["vid"], "params": c["params"], "idea": c.get("idea"),
                           "est_ms": c.get("est", {}).get(dev, {}).get("ms"),
                           **{k: x.get(k) for k in ("ok", "ms", "inc_ms", "ratio",
                                                    "noise", "win", "why")}},
                          a.experience)
    if confirm and j.get("confirmed") and (
        best is None or (x.get("ratio") or 9e9) < (best[0].get("ratio") or 9e9)):
      best = (x, c)
  # The fastest confirmed win (by its ratio to the incumbent in the same
  # process) becomes the incumbent; the others stay on record as wins.
  if best:
    x, c = best
    inc = r.cfg["incumbent"][dev]
    print(f"new incumbent on {dev}: {x['cid']} {x['ms']} ms "
          f"(ratio {x.get('ratio')} to {x.get('inc_ms')} ms; recorded {inc['ms']})")
    r.cfg["incumbent"][dev] = {"vid": c["vid"], "params": c["params"], "ms": x["ms"],
                               "source": "tuda-evolve " + os.path.basename(a.results)}
    r.save()
  print(f"{n} results for {dev_name}")
  return 0


# ---------------------------------------------------------------- status / queue

def cmd_status(a):
  r = Run(a.run)
  cands = r.candidates()
  devs = r.cfg["devices"]
  print(f"{r.cfg['target']} {r.cfg['problem']} {r.dims}")
  for dev in devs:
    inc = r.cfg["incumbent"][dev]
    print(f"  {dev} incumbent: {inc['vid']} {inc['params']} {inc['ms']} ms")
  by = {}
  for c in cands.values():
    by[c["status"]] = by.get(c["status"], 0) + 1
  print("  candidates: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
  for dev in devs:
    judged = [c for c in cands.values() if dev in c.get("judged", {})]
    judged.sort(key=lambda c: c["judged"][dev].get("ratio") or 9e9)
    for c in judged[:a.n]:
      j = c["judged"][dev]
      tag = "WIN" if j.get("win") else ("ok" if j.get("ok") else "FAIL")
      if j.get("confirmed"):
        tag = "WIN, confirmed"
      print(f"  {dev} {tag:15} {c['cid'][:70]:70} {j.get('ms')} ms ratio {j.get('ratio')} "
            f"(est {c['est'][dev]['ms']}) {c.get('idea', '')[:60]}")
  return 0


def cmd_queue(a):
  r = Run(a.run)
  cands = [c for c in r.candidates().values()
           if c["status"] == "ready" and a.device not in c.get("judged", {})
           and (a.include_seed or c["vid"] != "seed")]
  cands.sort(key=lambda c: c["est"][a.device]["ms"])
  for c in cands[:a.n]:
    print(f"{c['est'][a.device]['ms']:8.4f} ms  {c['cid']}  {c.get('idea', '')[:70]}")
  return 0


# ---------------------------------------------------------------- prompt / propose

def build_prompt(r, a):
  tgt, dims = r.tgt, r.dims
  devs = r.cfg["devices"]
  cands = r.candidates()
  exp = [x for x in lib.read_experience(a.experience) if x.get("target") == tgt.NAME]
  lines = []
  lines.append(f"# Make the TUDA kernel `{tgt.KERNEL}` faster ({r.cfg['problem']}: "
               + ", ".join(f"{k}={v}" for k, v in dims.items()) + ")\n")
  lines.append("You write variants of a TPU kernel in TUDA (C++ that tuda-cc lowers "
               "to Mosaic). Change the structure: tiling, what is fused, how data "
               "moves (Windows vs own DMA pipelines), what is recomputed or kept in "
               "VMEM. Leave the sweep of block sizes to the tools: declare every knob "
               "with TUDA_TUNABLE (and TUDA_TUNE_REQUIRE for what must hold, VMEM "
               "included); every combination is built, estimated and the best are "
               "checked on a CPU simulator before a TPU times them.\n")
  lines.append("## Contract\n")
  lines.append((tgt.__doc__ or "").strip() + "\n")
  lines.append("- Same kernel name, operands and results; honour the problem macros "
               "(" + ", ".join(dims) + ").\n- Only <tuda/...> includes; no asm, "
               "pragmas, extern, host calls or output aliasing.\n- The output must be "
               "the reference math within the target's tolerance for any input; "
               "special-casing the test inputs is detected and is pointless.\n")
  lines.append("## Where the time goes\n")
  for dev in devs:
    inc = r.cfg["incumbent"][dev]
    rec = cands.get(lib.candidate_id(inc["vid"], inc["params"]), {})
    e = rec.get("est", {}).get(dev, {})
    roof = tgt.roofline_ms(dims, est.DEVICES[dev]) if hasattr(tgt, "roofline_ms") else None
    lines.append(f"- {dev}: incumbent {inc['vid']} {inc['params']}, measured {inc['ms']} ms; "
                 f"roofline {roof and round(roof, 3)} ms; model: mxu {e.get('mxu')} ms, "
                 f"hbm {e.get('hbm')} ms, vpu {e.get('vpu')} ms, ld/st {e.get('ldst')} ms "
                 f"(summed over {e.get('steps')} grid steps, before overlap)")
  lines.append("")
  judged = [x for x in exp if x.get("stage") in ("judge", "confirm")]
  if judged:
    lines.append("## Measured so far (ratio < 1 is faster than the incumbent)\n")
    for x in sorted(judged, key=lambda x: x.get("ratio") or 9)[:12]:
      lines.append(f"- {x['device']} {x['vid']} {x.get('params')}: "
                   + (f"{x.get('ms'):.4f} ms, ratio {x.get('ratio'):.3f}" if x.get("ok")
                      else f"failed: {x.get('why')}")
                   + f" -- {x.get('idea') or ''}")
    lines.append("")
  gates = [x for x in exp if x.get("stage") in ("gate", "lint", "declarations")]
  if gates:
    lines.append("## Ideas already tried (do not repeat them)\n")
    for x in gates[-20:]:
      what = (f"best estimate {x.get('best_est')}" if x.get("ok")
              else f"rejected at {x['stage']}: {x.get('why') or '; '.join(x.get('failures', []))[:200]}")
      lines.append(f"- {x['vid']}: {x.get('idea') or ''} -> {what}")
    lines.append("")
  lines.append("## The incumbent\n")
  inc = r.cfg["incumbent"][devs[0]]
  lines.append("```cpp\n" + open(lib.variant_path(tgt, inc["vid"])).read() + "```\n")
  lines.append("## What to send back\n")
  lines.append(f"Up to {a.n} variants. Each is a complete C++ file in a ```cpp block "
               "whose first line is `// IDEA: <one sentence: what changes and why it "
               "should be faster>`. Prefer ideas that remove work the model shows as "
               "the bottleneck over ones that only reshuffle it.")
  return "\n".join(lines) + "\n"


def cmd_prompt(a):
  r = Run(a.run)
  text = build_prompt(r, a)
  path = a.out or os.path.join(a.run, "prompt.md")
  with open(path, "w") as f:
    f.write(text)
  print(path)
  return 0


def cmd_propose(a):
  import proposers
  r = Run(a.run)
  prompt = build_prompt(r, a)
  inbox = os.path.join(a.run, "inbox")
  os.makedirs(inbox, exist_ok=True)
  files = proposers.run(a.proposer, prompt, inbox, a)
  for path in files:
    text = open(path).read()
    vid, stored = lib.save_variant(r.tgt, text)
    gate_variant(r, stored, vid, a.parent, _idea_of(text), a, extra=_incumbent_params(r))
  return 0


# ---------------------------------------------------------------- main

def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--experience", default=lib.EXPERIENCE,
                  help="experience store (default tune/evolve/experience.jsonl)")
  sub = ap.add_subparsers(dest="cmd", required=True)

  def gate_opts(p):
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    p.add_argument("--sim-top", type=int, default=4,
                   help="candidates per device run on the CPU simulator")
    p.add_argument("--limit", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)

  p = sub.add_parser("init")
  p.add_argument("run")
  p.add_argument("--target", required=True)
  p.add_argument("--problem", required=True)
  p.add_argument("--device", action="append", required=True, choices=sorted(est.DEVICES))
  gate_opts(p)
  p.set_defaults(fn=cmd_init)

  p = sub.add_parser("gate")
  p.add_argument("run")
  p.add_argument("variant", nargs="+")
  p.add_argument("--idea")
  p.add_argument("--parent", default="seed")
  gate_opts(p)
  p.set_defaults(fn=cmd_gate)

  p = sub.add_parser("pack")
  p.add_argument("run")
  p.add_argument("--device", required=True, choices=sorted(est.DEVICES))
  p.add_argument("--top", type=int, default=6)
  p.add_argument("--max-ratio", type=float, default=1.15,
                 help="skip candidates estimated slower than this x the incumbent")
  p.add_argument("--confirm", action="store_true",
                 help="re-judge this device's unconfirmed wins in a fresh process")
  p.add_argument("-o", "--out", required=True)
  p.add_argument("--include-seed", action="store_true",
                 help="also the seed's own settings (tuda-tune has measured those)")
  p.add_argument("--per-variant", type=int, default=2,
                 help="at most this many knob settings of one variant")
  p.set_defaults(fn=cmd_pack)

  p = sub.add_parser("ingest")
  p.add_argument("run")
  p.add_argument("results")
  p.set_defaults(fn=cmd_ingest)

  p = sub.add_parser("status")
  p.add_argument("run")
  p.add_argument("-n", type=int, default=10)
  p.set_defaults(fn=cmd_status)

  p = sub.add_parser("queue")
  p.add_argument("run")
  p.add_argument("--device", required=True, choices=sorted(est.DEVICES))
  p.add_argument("-n", type=int, default=20)
  p.add_argument("--include-seed", action="store_true")
  p.set_defaults(fn=cmd_queue)

  p = sub.add_parser("prompt")
  p.add_argument("run")
  p.add_argument("-n", type=int, default=3)
  p.add_argument("-o", "--out")
  p.set_defaults(fn=cmd_prompt)

  p = sub.add_parser("propose")
  p.add_argument("run")
  p.add_argument("--proposer", required=True, choices=["dir", "command", "anthropic", "replay"])
  p.add_argument("--command", help="for --proposer command: reads the prompt on stdin")
  p.add_argument("--replay", help="for --proposer replay: a file holding a reply")
  p.add_argument("--model", default="claude-opus-5-5")
  p.add_argument("--yes-spend", action="store_true",
                 help="required for --proposer anthropic: it calls the paid API")
  p.add_argument("-n", type=int, default=3)
  p.add_argument("--parent", default="seed")
  gate_opts(p)
  p.set_defaults(fn=cmd_propose)

  a = ap.parse_args(argv)
  return a.fn(a)


if __name__ == "__main__":
  sys.exit(main())
