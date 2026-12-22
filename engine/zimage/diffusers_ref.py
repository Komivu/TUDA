#!/usr/bin/env python3
"""The reference: diffusers' ZImagePipeline on the CPU, bf16, for the same
prompt, size, steps and seed as compare.py, and the comparison with it.

  diffusers_ref.py run --model SNAPSHOT --out OUT_DIR [--size 512x512]
                       [--steps 8] [--seed 42] [--prompt TEXT]
  diffusers_ref.py compare --out OUT_DIR [--size 512x512]

`run` saves diffusers_<size>.png and diffusers_<size>_latents.npy (the latent
after each step, from callback_on_step_end). `compare` reads those and
compare.py's xla_ / tuda_ files of the same size in OUT_DIR and appends a
record diffusers.<size> to results.jsonl: per-step latent errors and image
PSNR of the JAX bf16 DiT and of the TUDA engine against diffusers.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare import PROMPT, psnr, rel  # noqa: E402


def run(a):
  import torch
  from diffusers import ZImagePipeline

  torch.set_num_threads(os.cpu_count())
  w, h = (int(v) for v in a.size.split("x"))
  pipe = ZImagePipeline.from_pretrained(a.model, torch_dtype=torch.bfloat16)
  lats = []

  def cb(pipe_, i, t, kw):
    lats.append(kw["latents"][0].float().numpy().copy())
    return {}

  t0 = time.perf_counter()
  img = pipe(prompt=a.prompt, height=h, width=w, num_inference_steps=a.steps, guidance_scale=0.0,
             generator=torch.Generator("cpu").manual_seed(a.seed), callback_on_step_end=cb,
             callback_on_step_end_tensor_inputs=["latents"]).images[0]
  dt = time.perf_counter() - t0
  img.save(os.path.join(a.out, f"diffusers_{a.size}.png"))
  np.save(os.path.join(a.out, f"diffusers_{a.size}_latents.npy"), np.stack(lats))
  print(json.dumps(dict(name=f"diffusers_cpu.{a.size}", seconds=round(dt, 1))))


def compare(a):
  from PIL import Image

  ref = np.load(os.path.join(a.out, f"diffusers_{a.size}_latents.npy"))
  rimg = np.asarray(Image.open(os.path.join(a.out, f"diffusers_{a.size}.png")))
  rec = dict(name=f"diffusers.{a.size}")
  for name in ("xla", "tuda"):
    path = os.path.join(a.out, f"{name}_{a.size}_latents.npy")
    if not os.path.exists(path):
      continue
    lats = np.load(path)
    rec[f"{name}_latent_rel_err"] = [round(rel(x, y), 5) for x, y in zip(lats, ref)]
    img = np.asarray(Image.open(os.path.join(a.out, f"{name}_{a.size}.png")))
    rec[f"{name}_psnr"] = round(psnr(img, rimg), 2)
  print(json.dumps(rec))
  with open(os.path.join(a.out, "results.jsonl"), "a") as f:
    f.write(json.dumps(rec) + "\n")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("mode", choices=["run", "compare"])
  ap.add_argument("--model")
  ap.add_argument("--out", required=True)
  ap.add_argument("--size", default="512x512")
  ap.add_argument("--steps", type=int, default=8)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--prompt", default=PROMPT)
  a = ap.parse_args()
  os.makedirs(a.out, exist_ok=True)
  run(a) if a.mode == "run" else compare(a)


if __name__ == "__main__":
  main()
