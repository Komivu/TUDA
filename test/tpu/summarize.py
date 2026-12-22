"""Summarize the JSON files run_all.sh wrote: python3 summarize.py OUTDIR"""
import glob
import json
import sys

rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
  rows += json.load(open(f))
ok = [r for r in rows if r.get("accepted") and r.get("comparison_version") == 2
      and r.get("bitwise_equal")]
numeric = [r for r in rows if r.get("accepted") and r.get("numerically_equal", r.get("bitwise_equal"))]
print(len(rows), "kernels;", len(numeric), "accepted + numerically equal;",
      len(ok), "accepted + byte-identical (v2 comparisons only)")
for r in rows:
  if r in ok or (r in numeric and "comparison_version" not in r):
    continue
  msg = (r.get("error") or r.get("harness_error") or "").strip()
  msg = msg.splitlines()[-1] if msg else ""
  print("-", r["variant"], r.get("kernel"), "accepted=%s" % r.get("accepted"),
        "err=%s" % r.get("max_abs_err"), "scale=%s" % r.get("ref_scale"),
        "exit=%s" % r.get("process_exit"), "|", msg[-260:])
sp = sorted(r["speed_vs_pallas"] for r in numeric if r.get("speed_vs_pallas"))
if sp:
  print("speed ratio min %.3f median %.3f max %.3f" % (sp[0], sp[len(sp) // 2], sp[-1]))
