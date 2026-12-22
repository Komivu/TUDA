#!/usr/bin/env python3
"""Z-Image-Turbo on one TPU: the TUDA engine against the XLA bf16 DiT.

  compare.py --model SNAPSHOT --build BUILD_DIR --out OUT_DIR
             [--prompt TEXT] [--seed 42] [--steps 8]
             [--sizes 1024x1024,512x512] [--tuda-only-sizes 1280x768]

One prompt, the same initial noise, the same text encoder, caption refiner,
sampler and VAE on both sides; only the DiT differs:
  xla   zimage_ref.dit_forward, bf16, one jit (what diffusers computes)
  tuda  the zimage_graph program, W8A8 ConvRot (engine.py)
For each size in --sizes both run the whole sampling loop; the TUDA program is
compiled once and serves every size (run-time token counts), including the
--tuda-only-sizes. Before sampling, the TUDA graph's first step is checked
against tuda_math_step (the same arithmetic in XLA) and against the bf16 DiT.

OUT_DIR gets results.jsonl (one record per measurement, written as it is
measured), the images (<backend>_<size>.png) and each step's latent
(<backend>_<size>_latents.npy, [steps, 16, h, w]); diffusers_ref.py's output
for the same prompt and seed can be compared with these afterwards
(--compare-diffusers DIR).

Records:
  text_encoder     Qwen3-4B, ms per prompt (median of 5 compiled calls)
  caption          caption embedder + context refiners, ms
  xla.<size>       bf16 DiT: ms per step (best of 3 after warm-up), sampling
  pack             W8A8 quantization of all blocks on the device, s
  compile          the TUDA program, s
  check.<size>     the graph's first step vs tuda_math_step and vs bf16
  tuda.<size>      TUDA: graph ms, step ms (cond + graph + patchify), the
                   per-step latent error against xla.<size>, image PSNR
  vae.<size>       VAE decode, ms
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np

import jax
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E  # noqa: E402
import zimage_ref as Z  # noqa: E402

PROMPT = ("A red fox sitting in a snowy birch forest at sunrise, soft golden light, "
          "a wooden sign beside it that reads \"TUDA\", photorealistic")


def rel(a, b):
  a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
  return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def psnr(a, b):
  mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
  return float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else float("inf")


def best_ms(fn, n=3, reps=3):
  jax.block_until_ready(fn())
  best = 1e9
  for _ in range(reps):
    t0 = time.perf_counter()
    for _ in range(n):
      r = fn()
    jax.block_until_ready(r)
    best = min(best, (time.perf_counter() - t0) / n)
  return best * 1e3


def size_of(s):
  w, h = (int(v) for v in s.split("x"))
  return w, h


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", required=True)
  ap.add_argument("--build", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--prompt", default=PROMPT)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--steps", type=int, default=8)
  ap.add_argument("--sizes", default="1024x1024,512x512")
  ap.add_argument("--tuda-only-sizes", default="1280x768")
  ap.add_argument("--skip-xla", action="store_true",
                  help="reuse OUT_DIR's xla latents / first-step outputs from an earlier run")
  ap.add_argument("--convrot", help="also run the TUDA graph with this ComfyUI int8 ConvRot "
                  "transformer file's weights (engine.ConvRotWeights), as 'convrot'")
  ap.add_argument("--convrot-build", help="the build directory for --convrot (default --build): "
                  "it needs a ZI_ROT=0 build, since the default butterfly GEMMs hold only for "
                  "the engine's own (Sylvester) rotation")
  ap.add_argument("--pack-cache", help="a folder for the packed int8 weights (per variant): "
                  "written after packing, read instead of the checkpoint when present")
  ap.add_argument("--skip-own", action="store_true",
                  help="skip the TUDA run with the engine's own quantization")
  a = ap.parse_args()
  if a.convrot:  # before the long model load: the ConvRot rotation needs ZI_ROT=0
    cb = a.convrot_build or a.build
    if json.load(open(os.path.join(cb, "zimage_build.json"))).get("rot", 0) == 1:
      sys.exit(f"{cb} is a ZI_ROT=1 (butterfly) build, exact only for the engine's own "
               "Sylvester rotation; give --convrot-build a ZI_ROT=0 build")
  os.makedirs(a.out, exist_ok=True)
  dev = jax.devices()[0]
  log = open(os.path.join(a.out, "results.jsonl"), "a")

  def emit(**rec):
    rec["device"] = dev.device_kind
    print(json.dumps(rec), flush=True)
    log.write(json.dumps(rec) + "\n")
    log.flush()

  sizes = [s for s in a.sizes.split(",") if s]
  extra = [s for s in a.tuda_only_sizes.split(",") if s]
  from PIL import Image

  # ---- prompt
  feats, ids, te_ms = E.encode_prompt(a.model, a.prompt, dev)
  emit(name="text_encoder", tokens=int(len(ids)), ms=round(te_ms, 2))
  ck = E.Checkpoint(a.model)
  cfg = ck.cfg
  cp = E.caption_params(ck, dev)
  prep_cap = jax.jit(lambda p, f: Z.prepare_caption(p, f, cfg))
  cap = jax.block_until_ready(prep_cap(cp, feats))
  emit(name="caption", caption_tokens=int(cap.shape[0]), ms=round(best_ms(lambda: prep_cap(cp, feats)), 2))
  del cp
  noise = {s: E.initial_noise(a.seed, size_of(s)[1] // 8, size_of(s)[0] // 8) for s in sizes + extra}
  sig = Z.sigmas(a.steps)
  ts = Z.model_times(sig)

  def run_sampling(name, s, step):
    lats = []
    lat, times = E.sample(step, noise[s], a.steps,
                          on_step=lambda i, l, o: lats.append(np.asarray(l)))
    np.save(os.path.join(a.out, f"{name}_{s}_latents.npy"), np.stack(lats))
    return lat, times, np.stack(lats)

  # ---- XLA bf16 baseline
  ref_lats, ref_out0 = {}, {}
  if not a.skip_xla:
    p = jax.device_put(ck.all(), dev)
    mk = E.xla_stepper(p, cfg)
    for s in sizes:
      step = mk(cap)
      lat0 = jnp.asarray(noise[s])
      ref_out0[s] = np.asarray(step(lat0, ts[0]), np.float32)
      np.save(os.path.join(a.out, f"xla_{s}_out0.npy"), ref_out0[s])
      ms = best_ms(lambda: step(lat0, ts[0]))
      lat, times, lats = run_sampling("xla", s, step)
      ref_lats[s] = lats
      emit(name=f"xla.{s}", step_ms=round(ms, 2), sampling_ms=[round(t, 1) for t in times])
    del p, mk, step
    gc.collect()
  else:
    for s in sizes:
      f0, fl = (os.path.join(a.out, f"xla_{s}_{x}.npy") for x in ("out0", "latents"))
      if os.path.exists(f0) and os.path.exists(fl):
        ref_out0[s], ref_lats[s] = np.load(f0), np.load(fl)

  # ---- TUDA (the engine's own W8A8, and / or a ConvRot file's int8 weights)
  variants = ([] if a.skip_own else [("tuda", None, a.build)]) + \
      ([("convrot", a.convrot, a.convrot_build or a.build)] if a.convrot else [])
  finals, loaded = {}, None
  for vname, vpath, bdir in variants:
    if loaded != bdir:
      exe = None
      gc.collect()
      build = json.load(open(os.path.join(bdir, "zimage_build.json")))
      t0 = time.perf_counter()
      exe = E.load_program(os.path.join(bdir, "zimage_step.stablehlo.mlir"), dev)
      emit(name="compile", build=os.path.basename(os.path.normpath(bdir)),
           rot=build.get("rot", 0), s=round(time.perf_counter() - t0, 1))
      loaded = bdir
    t0 = time.perf_counter()
    cache = os.path.join(a.pack_cache, vname) if a.pack_cache else None
    if cache and os.path.exists(os.path.join(cache, "packed.json")):
      m = E.load_packed(cache, dev)
    else:
      m = E.pack_model(ck, build, dev, E.ConvRotWeights(vpath) if vpath else None)
      if cache:
        E.save_packed(m, cache)
    emit(name=f"pack.{vname}", s=round(time.perf_counter() - t0, 1),
         int8_gb=round(sum(x.nbytes for blk in m["blocks"] for x in blk.values()) / 1e9, 2))
    for s in sizes + extra:
      w, h = size_of(s)
      step, inp, vecs, prep = E.tuda_stepper(m, cfg, build, cap, h // 16, w // 16, exe, dev)
      lat0 = jnp.asarray(noise[s])
      vec, a_final = vecs(m, jnp.float32(ts[0]))
      args = inp.args(prep(lat0), vec, a_final)
      rows = E.call_program(exe, args)
      math = E.tuda_math_step(args, cfg.n_heads, cfg.n_refiner, build["ff13_block"])
      out0 = np.asarray(inp.model_out(rows), np.float32)
      chk = dict(name=f"check.{vname}.{s}", n=inp.n, n_img=inp.n_img,
                 graph_vs_math=rel(np.asarray(rows[:inp.n_img, :64], np.float32),
                                   np.asarray(math[:, :64], np.float32)),
                 graph_finite=bool(np.all(np.isfinite(out0))))
      if s in ref_out0:
        chk["graph_vs_bf16"] = rel(out0, ref_out0[s])
        chk["math_vs_bf16"] = rel(np.asarray(inp.model_out(
            jnp.pad(math, ((0, inp.S - math.shape[0]), (0, 0)))), np.float32), ref_out0[s])
      emit(**chk)
      del math
      graph_ms = best_ms(lambda: E.call_program(exe, args))
      cond_ms = best_ms(lambda: vecs(m, jnp.float32(ts[0])))
      step_ms = best_ms(lambda: step(lat0, ts[0]))
      lat, times, lats = run_sampling(vname, s, step)
      rec = dict(name=f"{vname}.{s}", graph_ms=round(graph_ms, 2), cond_ms=round(cond_ms, 3),
                 step_ms=round(step_ms, 2), sampling_ms=[round(t, 1) for t in times])
      if s in ref_lats:
        rec["latent_rel_err"] = [round(rel(x, y), 5) for x, y in zip(lats, ref_lats[s])]
      emit(**rec)
      finals[s] = lat
    del m
    gc.collect()
  del exe
  gc.collect()

  # ---- VAE
  vcfg = Z.load_config(a.model, "vae")
  vp = Z.load_safetensors(os.path.join(a.model, "vae"), dtype=Z.BF, prefix="decoder.",
                          strip="decoder.", device=dev)
  dec = jax.jit(lambda p, z: Z.vae_decode(p, z, vcfg))
  for s in sizes + extra:
    imgs = {}
    for name in ("xla", "tuda", "convrot"):
      path = os.path.join(a.out, f"{name}_{s}_latents.npy")
      if not os.path.exists(path):
        continue
      z = jnp.asarray(np.load(path)[-1])
      imgs[name] = Z.to_uint8(np.asarray(dec(vp, z)))
      Image.fromarray(imgs[name]).save(os.path.join(a.out, f"{name}_{s}.png"))
    z = jnp.asarray(finals[s])
    rec = dict(name=f"vae.{s}", ms=round(best_ms(lambda: dec(vp, z), n=1), 1))
    for name in ("tuda", "convrot"):
      if name in imgs and "xla" in imgs:
        rec[f"psnr_{name}_vs_xla"] = round(psnr(imgs[name], imgs["xla"]), 2)
    emit(**rec)
  print("done", flush=True)


if __name__ == "__main__":
  main()
