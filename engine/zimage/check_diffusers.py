"""zimage_ref.py against diffusers / transformers on CPU, small random models.

Checks the DiT (ZImageTransformer2DModel), the text encoder (Qwen3Model,
hidden_states[-2]), the VAE decoder (AutoencoderKL with Flux's layout) and
the sampler (FlowMatchEulerDiscreteScheduler as ZImagePipeline sets it up),
each with the same random weights on both sides: in f32 to show the two
compute the same function, and the DiT also in bf16 to show the roundings
agree. Needs torch, diffusers and transformers.
  python3 check_diffusers.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import jax  # noqa: E402

jax.config.update("jax_platforms", "cpu")
import jax.numpy as jnp  # noqa: E402
import torch  # noqa: E402

import zimage_ref as zr  # noqa: E402


def to_jax(sd, dtype):
    return {k: jnp.asarray(v.detach().float().numpy(), dtype) for k, v in sd.items()}


def rel(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


FAILED = []


def report(name, err, tol):
    ok = err <= tol
    print(f"{name:40s} rel err {err:.2e}  (tol {tol:.0e})  {'ok' if ok else 'FAIL'}")
    if not ok:
        FAILED.append(name)


def check_dit():
    from diffusers import ZImageTransformer2DModel

    torch.manual_seed(0)
    cfg_d = dict(all_patch_size=[2], all_f_patch_size=[1], in_channels=16, dim=256, n_layers=2,
                 n_refiner_layers=1, n_heads=2, n_kv_heads=2, norm_eps=1e-5, qk_norm=True,
                 cap_feat_dim=64, rope_theta=256.0, t_scale=1000.0, axes_dims=[32, 48, 48],
                 axes_lens=[128, 64, 64])
    m = ZImageTransformer2DModel(**cfg_d).eval()
    with torch.no_grad():  # the defaults leave these zero; make them count
        for name, prm in m.named_parameters():
            if "pad_token" in name or "norm" in name:
                prm.copy_(torch.randn_like(prm) * 0.5 + (1.0 if "norm" in name else 0.0))
    lat = torch.randn(16, 16, 16)
    cap = torch.randn(20, 64)
    t = 0.3
    for dtype, tdt, tol in ((jnp.float32, torch.float32, 1e-4), (zr.BF, torch.bfloat16, 3e-2)):
        mm = m.to(tdt)
        with torch.no_grad():
            ref = mm([lat.to(tdt)[:, None]], torch.tensor([t], dtype=torch.float32),
                     [cap.to(tdt)], return_dict=False)[0][0][:, 0]
        cfg = zr.DitConfig(cfg_d)
        cfg.dtype = dtype
        p = to_jax(mm.state_dict(), dtype)
        c = zr.prepare_caption(p, jnp.asarray(cap.numpy()), cfg)
        out = zr.dit_forward(p, cfg, jnp.asarray(lat.numpy()), t, c)
        report(f"DiT forward ({jnp.dtype(dtype).name})", rel(out.astype(jnp.float32), ref.float().numpy()), tol)


def check_text_encoder():
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(1)
    hc = dict(hidden_size=128, intermediate_size=256, num_hidden_layers=3, num_attention_heads=4,
              num_key_value_heads=2, head_dim=32, vocab_size=1000, rms_norm_eps=1e-6,
              rope_theta=1000000.0, max_position_embeddings=512)
    m = Qwen3Model(Qwen3Config(**hc)).eval()
    with torch.no_grad():
        for name, prm in m.named_parameters():
            if "norm" in name:
                prm.copy_(torch.randn_like(prm) * 0.3 + 1.0)
    ids = torch.randint(0, 1000, (1, 37))
    with torch.no_grad():
        ref = m(input_ids=ids, output_hidden_states=True).hidden_states[-2][0]
    p = to_jax(m.state_dict(), jnp.float32)
    out = zr.text_encode(p, zr.Qwen3Config(hc), ids[0].numpy())
    report("text encoder hidden_states[-2] (f32)", rel(out, ref.numpy()), 1e-4)
    # Right padding to a fixed length (as the pipeline tokenizes) keeps the
    # real tokens' states: the reason text_encode runs unpadded.
    pad = torch.cat([ids, torch.zeros(1, 11, dtype=ids.dtype)], 1)
    mask = torch.cat([torch.ones(1, 37), torch.zeros(1, 11)], 1).bool()
    with torch.no_grad():
        refp = m(input_ids=pad, attention_mask=mask, output_hidden_states=True).hidden_states[-2][0][:37]
    report("  same, right-padded in transformers", rel(out, refp.numpy()), 1e-4)


def check_vae():
    from diffusers import AutoencoderKL

    torch.manual_seed(2)
    vc = dict(in_channels=3, out_channels=3, latent_channels=16, block_out_channels=[32, 64],
              down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2,
              layers_per_block=1, norm_num_groups=32, act_fn="silu", use_quant_conv=False,
              use_post_quant_conv=False, scaling_factor=0.3611, shift_factor=0.1159,
              mid_block_add_attention=True)
    m = AutoencoderKL(**vc).eval()
    z = torch.randn(1, 16, 8, 8)
    with torch.no_grad():
        ref = m.decode(z / vc["scaling_factor"] + vc["shift_factor"], return_dict=False)[0][0]
    p = zr.sub(to_jax(m.state_dict(), jnp.float32), "decoder.")
    out = zr.vae_decode(p, jnp.asarray(z[0].numpy()), vc)
    report("VAE decode (f32)", rel(out, ref.numpy()), 1e-4)


def check_sampler():
    from diffusers import FlowMatchEulerDiscreteScheduler

    n = 9
    s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0, use_dynamic_shifting=False)
    s.set_timesteps(n, sigmas=torch.linspace(1.0, 1 / n, n).tolist(), mu=1.0)
    sig = zr.sigmas(n)
    report("sampler sigmas", rel(sig[:-1], s.sigmas.numpy()[:-1]) + abs(float(s.sigmas[-1])), 1e-7)
    ts = s.timesteps
    t_in = ((1000 - ts) / 1000).numpy()
    report("sampler model times", rel(zr.model_times(sig), t_in), 1e-7)
    s.set_begin_index(0)
    x = torch.randn(1, 16, 4, 4)
    xs = x.clone()
    xj = jnp.asarray(x.numpy())
    for i, t in enumerate(ts):
        out = torch.randn_like(x)
        xs = s.step(-out, t, xs, return_dict=False)[0]
        xj = zr.euler_step(xj, jnp.asarray(out.numpy()), sig[i], sig[i + 1])
    report("sampler 9 Euler steps", rel(xj, xs.numpy()), 1e-6)


if __name__ == "__main__":
    check_sampler()
    check_text_encoder()
    check_vae()
    check_dit()
    if FAILED:
        print("FAILED:", ", ".join(FAILED))
        sys.exit(1)
    print("all match")
