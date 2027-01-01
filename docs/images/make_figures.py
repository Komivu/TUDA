#!/usr/bin/env python3
"""Write the figures of the docs as SVG, in a light and a dark version each.

  python3 docs/images/make_figures.py

Only the standard library is needed. performance-*.svg reads its numbers from
interop/torchtpu/results.
"""
import json
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "interop" / "torchtpu" / "results"
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "light": dict(bg="#ffffff", zone="#f6f7f9", card="#ffffff", line="#d5d9de", ink="#191919", dim="#5c6166",
                  blue="#257de0", orange="#f47230", aqua="#00b894", tint="#e8f1fd", grid="#e6e8eb"),
    "dark": dict(bg="#0d1117", zone="#161b22", card="#0d1117", line="#363c45", ink="#efefef", dim="#a3a9b1",
                 blue="#338ced", orange="#e76624", aqua="#00a888", tint="#14263d", grid="#272d36"),
}


class Svg:
  def __init__(self, w, h, title, desc, c):
    self.w, self.h, self.c, self.title, self.desc, self.out = w, h, c, title, desc, []

  def add(self, s):
    self.out.append(s)

  def rect(self, x, y, w, h, fill, stroke=None, r=8, dash=False):
    extra = f' stroke="{stroke}"' if stroke else ""
    extra += ' stroke-dasharray="5 4"' if dash else ""
    self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"{extra}/>')

  def text(self, x, y, s, size=14, color="ink", weight=400, anchor="start", mono=False):
    self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{self.c.get(color, color)}" font-weight="{weight}" '
             f'text-anchor="{anchor}"{f""" font-family="{MONO}" """ if mono else ""} xml:space="preserve">{escape(s)}</text>')

  def arrow(self, points, color="dim", dash=False, width=1.6):
    d = "M" + " L".join(f"{x} {y}" for x, y in points)
    self.add(f'<path d="{d}" fill="none" stroke="{self.c[color]}" stroke-width="{width}" '
             f'{"stroke-dasharray=" + chr(34) + "5 4" + chr(34) if dash else ""} marker-end="url(#{color})"/>')

  def card(self, x, y, w, h, head, *lines, accent=None, mono=False):
    self.rect(x, y, w, h, self.c["card"], self.c["line"])
    if accent:
      self.rect(x, y, 4, h, self.c[accent], r=2)
    top = y + h / 2 - 9 * len(lines) + 5
    self.text(x + 16, top, head, 15, weight=600, mono=mono)
    for i, s in enumerate(lines):
      self.text(x + 16, top + 19 * (i + 1), s, 13, "dim")

  def save(self, path):
    marks = "".join(f'<marker id="{k}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" '
                    f'orient="auto-start-reverse"><path d="M0 0 L8 4 L0 8 z" fill="{self.c[k]}"/></marker>'
                    for k in ("dim", "blue"))
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                    f'height="{self.h}" role="img" aria-labelledby="t d" font-family="{FONT}">\n'
                    f'<title id="t">{escape(self.title)}</title>\n<desc id="d">{escape(self.desc)}</desc>\n'
                    f'<defs>{marks}</defs>\n<rect width="{self.w}" height="{self.h}" fill="{self.c["bg"]}"/>\n'
                    + "\n".join(self.out) + "\n</svg>\n")


def overview(c):
  s = Svg(1120, 440, "How TUDA works",
          "A C++17 kernel goes through tuda-cc: ClangIR, Mosaic MLIR, the optimizer and a StableHLO file. "
          "That file runs on a TPU from a C++ program or from PyTorch. tuda-tune feeds measured settings back.", c)
  for x, w, n, head, sub in [(20, 250, "1", "Write", "any editor"),
                             (290, 500, "2", "Compile", "Linux x86-64, no TPU needed"),
                             (810, 290, "3", "Run", "TPU VM, no compiler needed")]:
    s.rect(x, 20, w, 400, c["zone"], r=12)
    s.add(f'<circle cx="{x + 28}" cy="48" r="12" fill="{c["blue"]}"/>')
    s.text(x + 28, 53, n, 14, "#ffffff", 600, "middle")
    s.text(x + 50, 54, head, 17, weight=600)
    s.text(x + 50 + {"Write": 51, "Compile": 73, "Run": 41}[head], 54, sub, 13, "dim")

  s.card(40, 90, 210, 170, "")
  s.text(56, 118, "C++17 kernel", 15, weight=600)
  for i, line in enumerate(["TUDA_GLOBAL(grid<4>)", "void add(Rows x, Rows y,", "         Rows z) {", "  z.store(x.load()",
                            "        + y.load());", "}"]):
    s.text(56, 144 + 18 * i, line, 11.5, mono=True)

  s.rect(300, 74, 480, 214, "none", c["line"], r=10)
  s.text(312, 97, "tuda-cc", 15, weight=600, mono=True)
  s.card(310, 110, 215, 66, "ClangIR", "real C++ front end")
  s.card(555, 110, 215, 66, "Mosaic MLIR", "OpenXLA's TPU kernel dialect")
  s.card(555, 210, 215, 66, "Optimizer", "--kernel-opt 2, optional")
  s.card(310, 210, 215, 66, "StableHLO file", "portable, one custom call", accent="blue")
  s.arrow([(250, 143), (306, 143)])
  s.arrow([(525, 143), (551, 143)])
  s.arrow([(662, 176), (662, 206)])
  s.arrow([(555, 243), (529, 243)])

  s.card(830, 90, 250, 66, "C++ program", "TUDA runtime, no Python")
  s.card(830, 172, 250, 66, "PyTorch", "an operator through TorchTPU")
  s.card(830, 290, 250, 66, "TPU v5e, v6e", "libtpu does the final compile", accent="blue")
  s.add(f'<path d="M417 276 L417 306 L800 306 L800 123" fill="none" stroke="{c["blue"]}" stroke-width="2"/>')
  s.arrow([(800, 123), (826, 123)], "blue", width=2)
  s.arrow([(800, 205), (826, 205)], "blue", width=2)
  s.arrow([(955, 238), (955, 286)])

  s.card(300, 330, 480, 66, "tuda-tune", "tries tile sizes on a TPU and keeps the fastest", mono=True)
  s.arrow([(955, 356), (955, 376), (784, 376)], dash=True)
  s.arrow([(350, 330), (350, 292)], dash=True)
  return s


def optimizer(c):
  s = Svg(1120, 400, "What the optimizer does to a kernel",
          "As written, every block is copied in, computed and copied out before the next one starts. "
          "With --kernel-opt 2 the copies of neighbouring blocks overlap the computation.", c)
  kinds = [("copy in", "blue"), ("compute", "orange"), ("copy out", "aqua")]
  x0, unit, bar = 130, 52, 22

  def rows(y, slots):
    for i, (name, color) in enumerate(kinds):
      yy = y + 32 * i
      s.text(x0 - 14, yy + 16, name, 13, "dim", anchor="end")
      s.add(f'<line x1="{x0}" x2="1090" y1="{yy + 27}" y2="{yy + 27}" stroke="{c["grid"]}"/>')
      for block, start, length in slots[i]:
        s.rect(x0 + unit * start + 1, yy, unit * length - 2, bar, c[color], r=4)
        s.text(x0 + unit * (start + length / 2), yy + 16, str(block), 13, "#ffffff", 600, "middle")

  n = 6
  s.text(24, 40, "As written", 16, weight=600)
  s.text(114, 40, "each block waits for its own copies", 13, "dim")
  rows(60, [[(b + 1, 3 * b, 1) for b in range(n)], [(b + 1, 3 * b + 1, 1) for b in range(n)],
            [(b + 1, 3 * b + 2, 1) for b in range(n)]])
  s.text(24, 212, "--kernel-opt 2", 16, weight=600, mono=True)
  s.text(170, 212, "the next block is copied in, and the last one out, while this one is computed", 13, "dim")
  rows(232, [[(b + 1, b, 1) for b in range(n)], [(b + 1, b + 1, 1) for b in range(n)],
             [(b + 1, b + 2, 1) for b in range(n)]])
  end = x0 + unit * (n + 2)
  s.add(f'<line x1="{end}" x2="{end}" y1="224" y2="330" stroke="{c["dim"]}" stroke-width="1.5" stroke-dasharray="6 4"/>')
  s.text(end + 12, 248, "same output, bit for bit", 14, weight=600)
  s.text(24, 372, "Numbers are blocks of the array, time runs to the right. A schematic: real copies and computations "
         "differ in length.", 13, "dim")
  return s


def layers(c):
  s = Svg(1120, 372, "What belongs to TUDA and what is an example",
          "The SDK holds the compiler, the runtime, the tuner and the PyTorch adapter. Sample kernels and the model "
          "runners for Z-Image, Wan and MiniMax H3 are examples built on top and are not in the SDK.", c)
  s.rect(20, 20, 1080, 150, "none", c["line"], r=12, dash=True)
  s.text(40, 50, "Examples", 17, weight=600)
  s.text(128, 50, "in the repository, not in the SDK", 13, "dim")
  for x, w, head, sub in [(40, 300, "examples/", "small kernels, one feature each"),
                          (360, 226, "engine/zimage", "Z-Image-Turbo"),
                          (606, 226, "engine/model", "Wan2.2 TI2V-5B"),
                          (852, 228, "engine/h3", "MiniMax H3")]:
    s.card(x, 70, w, 76, head, sub, mono=True)
  s.arrow([(560, 170), (560, 200)])
  s.text(574, 191, "use", 13, "dim")
  s.rect(20, 204, 1080, 150, c["tint"], r=12)
  s.text(40, 234, "TUDA SDK", 17, weight=600)
  s.text(134, 234, "what a release contains", 13, "dim")
  for i, (head, sub) in enumerate([("compiler/", "tuda-cc, tpu-opt, ClangIR"), ("include/tuda/", "kernel language and ops"),
                                   ("runtime/", "load, run, graphs, plans"), ("compiler/tuda-tune", "search for tile sizes"),
                                   ("interop/torchtpu", "PyTorch operators")]):
    s.card(40 + 210 * i, 254, 200, 76, head, sub, accent="blue", mono=True)
  return s


def medians():
  """{(chip, case): (TUDA ms, baseline ms)}, compiled mode, public JAX adapter."""
  def read(name):
    return [json.loads(line) for line in (RESULTS / name).read_text().splitlines()]

  out = {}
  for r in read("paired-v6e-20261231.jsonl"):
    if r.get("backend") == "jax" and "median_ms" in r:
      out.setdefault(("v6e", r["case"]), {})[r["variant"]] = r["median_ms"]
  v6 = {k: (v["tuned"], v.get("SDPA", v.get("XLA"))) for k, v in out.items()}
  adapter, attn = None, {}
  for r in read("v5e-20261230.jsonl"):
    adapter = r.get("adapter", adapter)
    if adapter == "jax" and r.get("case") == "attention" and "median_ms" in r:
      attn[r["op"]] = r["median_ms"]
  backend, ff2 = None, {}
  for r in read("ff2-v5e-20261230.jsonl"):
    backend = r.get("backend", backend)
    if backend == "jax" and "median_ms" in r:
      ff2[r["op"]] = r["median_ms"]
  return {**v6, ("v5e", "attention"): (attn["TUDA.compile"], attn["SDPA.compile"]),
          ("v5e", "ff2"): (ff2["TUDA.compile"], ff2["XLA.compile"])}


def performance(c):
  data = medians()
  s = Svg(1120, 300, "TUDA kernels called from PyTorch, milliseconds per call",
          "; ".join(f"{case} on {chip}: TUDA {a:.2f} ms, baseline {b:.2f} ms" for (chip, case), (a, b) in data.items()), c)
  s.text(24, 36, "Called from PyTorch, ms per call (lower is better)", 16, weight=600)
  for x, name, color in [(24, "TUDA", "blue"), (100, "baseline", "orange")]:
    s.rect(x, 52, 12, 12, c[color], r=3)
    s.text(x + 18, 63, name, 13, "dim")
  for px, case, head, sub, ticks in [
      (24, "attention", "Attention", "bf16, 24 heads x 4096 tokens, against PyTorch SDPA", [0, 0.5, 1.0, 1.5]),
      (584, "ff2", "INT8 matrix product", "4096 x 12288 to 3072, against the same math in XLA", [0, 1, 2, 3, 4])]:
    s.text(px, 98, head, 15, weight=600)
    s.text(px, 117, sub, 13, "dim")
    x0, width = px + 44, 430
    scale = width / ticks[-1]
    for t in ticks:
      x = x0 + t * scale
      s.add(f'<line x1="{x}" x2="{x}" y1="132" y2="262" stroke="{c["line" if t == 0 else "grid"]}"/>')
      s.text(x, 282, f"{t:g}", 12, "dim", anchor="middle")
    for i, chip in enumerate(("v5e", "v6e")):
      y = 140 + 62 * i
      s.text(x0 - 10, y + 27, chip, 14, anchor="end", weight=600)
      for j, (v, color) in enumerate(zip(data[chip, case], ("blue", "orange"))):
        yy, w = y + 22 * j, v * scale
        s.add(f'<path d="M{x0} {yy} h{w - 4:.1f} a4 4 0 0 1 4 4 v12 a4 4 0 0 1 -4 4 h-{w - 4:.1f} z" fill="{c[color]}"/>')
        s.text(x0 + w + 8, yy + 15, f"{v:.2f}", 13)
  return s


if __name__ == "__main__":
  for figure in (overview, optimizer, layers, performance):
    for theme, colors in THEMES.items():
      figure(colors).save(HERE / f"{figure.__name__}-{theme}.svg")
  print({k: tuple(round(x, 3) for x in v) for k, v in medians().items()})
