#!/usr/bin/env python3
"""Shrinks a fuzz kernel while a command keeps failing the same way.

  reduce.py kernel.cpp 'PATTERN' [-- CMD...]

Deletes lines (and balanced { ... } blocks) of the kernel body as long as
running CMD (default: tuda-cc FILE -k fuzz --emit mosaic) on the candidate
still prints PATTERN. Writes the result next to the input as *.min.cpp.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def fails(lines, pattern, cmd):
  with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as f:
    f.write("\n".join(lines) + "\n")
    path = f.name
  try:
    r = subprocess.run([c.replace("FILE", path) for c in cmd],
                       capture_output=True, text=True, timeout=120)
    return re.search(pattern, r.stdout + r.stderr) is not None
  except subprocess.TimeoutExpired:
    return False
  finally:
    os.unlink(path)


def block_end(lines, i):
  depth = 0
  for j in range(i, len(lines)):
    depth += lines[j].count("{") - lines[j].count("}")
    if depth <= 0:
      return j
  return i


def main(argv):
  src, pattern = argv[0], argv[1]
  cmd = argv[3:] if len(argv) > 2 and argv[2] == "--" else [
      os.path.join(ROOT, "build/compiler/tuda-cc/tuda-cc"), "FILE", "-k", "fuzz",
      "--emit", "mosaic", "-o", "/dev/null"]
  lines = open(src).read().splitlines()
  start = next(i for i, l in enumerate(lines) if l.startswith("void fuzz(")) + 1
  assert fails(lines, pattern, cmd), "the input does not fail"
  changed = True
  while changed:
    changed = False
    i = start
    while i < len(lines) - 1:
      ends = {i, block_end(lines, i)}
      for e in sorted(ends, reverse=True):
        cand = lines[:i] + lines[e + 1:]
        if fails(cand, pattern, cmd):
          lines = cand
          changed = True
          break
      else:
        i += 1
  out = re.sub(r"\.cpp$", ".min.cpp", src)
  open(out, "w").write("\n".join(lines) + "\n")
  print(out)


if __name__ == "__main__":
  main(sys.argv[1:])
