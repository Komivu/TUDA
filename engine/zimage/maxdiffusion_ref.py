"""Times maxdiffusion's Z-Image-Turbo DiT on this TPU and compares its
samples with compare.py's XLA bf16 run: the same prompt, noise (torch's or
numpy's, whichever the reference latents come from), sigmas and step count.

  python maxdiffusion_ref.py --md MAXDIFFUSION_CHECKOUT --model Z-Image-Turbo
      --ref COMPARE_OUT_DIR --out OUT_DIR [--attention tokamax_flash]

Run it with maxdiffusion's own environment (its
dependencies/requirements/base_requirements/requirements.txt; tensorflow is
not needed). Writes OUT_DIR/results.jsonl (load, text encoder, compile and
per-size step records with the per-step latent error and the image PSNR
against the reference) and maxdiffusion_<size>.png.
"""
import argparse, json, os, sys, time
import numpy as np

PROMPT = ('A red fox sitting in a snowy birch forest at sunrise, soft golden light, '
          'a wooden sign beside it that reads "TUDA", photorealistic')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--model", required=True)
  ap.add_argument("--ref", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--md", required=True, help="maxdiffusion checkout")
  ap.add_argument("--attention", default="tokamax_flash")
  ap.add_argument("--sizes", default="1024x1024,512x512")
  ap.add_argument("--steps", type=int, default=8)
  ap.add_argument("--seed", type=int, default=42)
  ap.add_argument("--prompt", default=PROMPT)
  ap.add_argument("--extra", default="", help="comma-separated key=value config overrides")
  a = ap.parse_args()
  os.makedirs(a.out, exist_ok=True)
  sys.path.insert(0, os.path.join(a.md, "src"))
  import jax, jax.numpy as jnp, torch
  from jax.sharding import Mesh
  from PIL import Image
  from maxdiffusion import pyconfig
  from maxdiffusion.max_utils import create_device_mesh
  from maxdiffusion.pipelines.z_image import z_image_pipeline as P

  dev = str(jax.devices()[0].device_kind)
  def rec(**k):
    k["device"] = dev
    k["engine"] = "maxdiffusion"
    print(json.dumps(k), flush=True)
    with open(os.path.join(a.out, "results.jsonl"), "a") as f:
      f.write(json.dumps(k) + "\n")

  prompt = a.prompt
  argv = [None, os.path.join(a.md, "src/maxdiffusion/configs/base_zimage_turbo.yml"),
          f"pretrained_model_name_or_path={a.model}", f"attention={a.attention}",
          "output_dir=" + a.out, "jax_cache_dir=" + os.path.join(a.out, "jaxcache")]
  argv += [x for x in a.extra.split(",") if x]
  pyconfig.initialize(argv)
  cfg = pyconfig.config
  import gc
  from flax import nnx
  from maxdiffusion.checkpointing import z_image_checkpointer as ZC
  mesh = Mesh(create_device_mesh(cfg), cfg.mesh_axes)
  ck = ZC.ZImageCheckpointer(cfg, mesh)
  mid = a.model
  hbm = lambda: round(jax.devices()[0].memory_stats().get("bytes_in_use", 0) / 2**30, 2)

  # maxdiffusion's load_pipeline puts the bf16 DiT (12.3 GB) and Qwen3-4B (8 GB)
  # on the chip together, which a 16 GB v5e can't hold: run the text encoder
  # alone first, keep its output, free it, then load the DiT and the VAE.
  t0 = time.perf_counter()
  gd, st, rs, sh = ck.build_text_encoder(ZC.AutoConfig.from_pretrained(mid, subfolder="text_encoder").to_dict())
  params = ZC.load_qwen3_weights(ZC._text_encoder_dir(mid), st.to_pure_dict(), target_shardings=sh)
  te = ZC._fill(gd, st, rs, params)
  del params, st
  tok = ZC.AutoTokenizer.from_pretrained(mid, subfolder="tokenizer", use_fast=True)
  rec(name="load_text_encoder", s=round(time.perf_counter() - t0, 1), hbm_gb=hbm())
  tsplit = nnx.split(te, nnx.Param, ...)

  def encode():
    chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    ids = tok([chat], padding="max_length", max_length=512, truncation=True, return_tensors="np")
    with mesh:
      e = P.encode_step(*tsplit, jnp.asarray(ids["input_ids"], jnp.int32),
                        jnp.asarray(ids["attention_mask"], jnp.int32))
    m = np.asarray(ids["attention_mask"]).astype(bool)[0]
    return np.asarray(e[0].astype(jnp.float32))[m]

  encode()
  t0 = time.perf_counter()
  emb_np = encode()
  rec(name="text_encoder", ms=round((time.perf_counter() - t0) * 1e3, 2), tokens=int(emb_np.shape[0]))
  del te, tsplit, gd, rs, sh
  gc.collect()
  jax.clear_caches()
  gc.collect()
  rec(name="freed_text_encoder", hbm_gb=hbm())

  t0 = time.perf_counter()
  transformer = ZC.create_z_image_transformer(mid, cfg, mesh)
  raw = ck._raw_vae_config(mid)
  vae, _, vsh = ck.build_vae(ZC._vae_constructor_kwargs(raw))
  _, vae_params = ZC.FlaxAutoencoderKL.from_pretrained(mid, subfolder="vae", from_pt=True,
                                                       use_safetensors=True, dtype=cfg.weights_dtype)
  vae_params = ck._place(vae_params, vsh)
  shift = raw.get("shift_factor", ZC._DEFAULT_VAE_SHIFT_FACTOR)
  rec(name="load_dit_vae", s=round(time.perf_counter() - t0, 1), hbm_gb=hbm(), attention=a.attention)
  dtype = jnp.bfloat16
  emb = [jnp.asarray(emb_np, dtype)]
  graphdef, state, rest = nnx.split(transformer, nnx.Param, ...)
  rules = cfg.logical_axis_rules
  decode = jax.jit(lambda p, l: vae.apply({"params": p}, l / vae.config.scaling_factor + shift,
                                          deterministic=True, method=vae.decode).sample)

  def sigmas(n, shift=3.0):
    s = np.linspace(1.0, 1.0 / n, n, dtype=np.float32)
    s = (shift * s / (1 + (shift - 1) * s)).astype(np.float32)
    return np.concatenate([s, np.zeros(1, np.float32)])
  sig = sigmas(a.steps)

  def psnr(x, y):
    m = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)
    return 10 * np.log10(255.0 ** 2 / max(m, 1e-12))

  for s in a.sizes.split(","):
    W, H = map(int, s.split("x"))
    g = torch.Generator("cpu").manual_seed(a.seed)
    cands = {"torch": torch.randn((1, 16, H // 8, W // 8), generator=g, dtype=torch.float32).numpy(),
             "numpy": np.random.default_rng(a.seed).standard_normal((16, H // 8, W // 8)).astype(np.float32)[None]}
    # the engine draws torch's noise when torch is installed and numpy's otherwise:
    # take the one the reference's first latent comes from
    noise = "torch"
    ref = os.path.join(a.ref, f"xla_{s}_latents.npy")
    if os.path.exists(ref):
      r0 = np.load(ref)[0].reshape(-1)
      cos = {k: float(np.dot(v.reshape(-1), r0) / np.linalg.norm(v) / np.linalg.norm(r0)) for k, v in cands.items()}
      noise = max(cos, key=cos.get)
      print("noise", cos, flush=True)
    lat0 = cands[noise]

    def run(record):
      lat = jnp.asarray(lat0)
      lats, times = [], []
      with mesh, P.nn_partitioning.axis_rules(rules):
        for i in range(a.steps):
          t1 = time.perf_counter()
          lat = P.denoise_step(graphdef, state, rest, lat, jnp.full((1,), 1.0 - sig[i], jnp.float32),
                               emb, jnp.float32(sig[i + 1] - sig[i]), dtype)
          lat.block_until_ready()
          times.append((time.perf_counter() - t1) * 1e3)
          if record:
            lats.append(np.asarray(lat[0]))
      return lat, lats, times

    t0 = time.perf_counter()
    run(False)
    rec(name="compile", size=s, s=round(time.perf_counter() - t0, 1))
    lat, lats, times = run(True)
    t0 = time.perf_counter()
    for _ in range(3):
      l2, _, _ = run(False)
    total = (time.perf_counter() - t0) / 3 * 1e3
    r = dict(name="step", size=s, noise=noise, step_ms=round(float(np.median(times)), 2),
             denoise_ms=round(total, 1), steps=a.steps)
    ref = os.path.join(a.ref, f"xla_{s}_latents.npy")
    if os.path.exists(ref):
      rl = np.load(ref)
      ml = np.stack(lats)
      if rl.shape[-3:] != ml.shape[-3:]:
        ml = ml.reshape(rl.shape)
      err = [float(np.linalg.norm(ml[i] - rl[i]) / np.linalg.norm(rl[i])) for i in range(min(len(rl), len(ml)))]
      r["latent_rel_err_vs_xla"] = [round(e, 4) for e in err]
    with mesh, P.nn_partitioning.axis_rules(rules):
      img = decode(vae_params, lat.astype(dtype))
    img = np.asarray((img.transpose(0, 2, 3, 1) / 2 + 0.5).clip(0, 1) * 255, dtype=np.uint8)[0]
    Image.fromarray(img).save(os.path.join(a.out, f"maxdiffusion_{s}.png"))
    np.save(os.path.join(a.out, f"maxdiffusion_{s}_latents.npy"), np.stack(lats))
    refimg = os.path.join(a.ref, f"xla_{s}.png")
    if os.path.exists(refimg):
      r["psnr_vs_xla"] = round(psnr(img, np.asarray(Image.open(refimg).convert("RGB"))), 2)
    rec(**r)


if __name__ == "__main__":
  main()
