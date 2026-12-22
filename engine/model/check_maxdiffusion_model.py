# Checks reference_model.wan_model against maxdiffusion's own WanModel (same
# weights, dot-product attention, text k / v cached with compute_kv_cache),
# so that the TUDA model is compared with the model maxdiffusion really runs.
# Small sizes; CPU is enough.
#
#   PYTHONPATH=<maxdiffusion>/src python check_maxdiffusion_model.py
#
# Also prints how far the TUDA model's math (W8A8 ConvRot, tuda_model) is from
# maxdiffusion's bf16 output.
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference_model as RM  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "block"))
from check_maxdiffusion import MAP as BLOCK_MAP  # noqa: E402

SHARED_MAP = {
    "patch.w": ("patch_embedding", "kernel"), "patch.b": ("patch_embedding", "bias"),
    "t1.w": ("condition_embedder", "time_embedder", "linear_1", "kernel"),
    "t1.b": ("condition_embedder", "time_embedder", "linear_1", "bias"),
    "t2.w": ("condition_embedder", "time_embedder", "linear_2", "kernel"),
    "t2.b": ("condition_embedder", "time_embedder", "linear_2", "bias"),
    "tp.w": ("condition_embedder", "time_proj", "kernel"),
    "tp.b": ("condition_embedder", "time_proj", "bias"),
    "txt1.w": ("condition_embedder", "text_embedder", "linear_1", "kernel"),
    "txt1.b": ("condition_embedder", "text_embedder", "linear_1", "bias"),
    "txt2.w": ("condition_embedder", "text_embedder", "linear_2", "kernel"),
    "txt2.b": ("condition_embedder", "text_embedder", "linear_2", "bias"),
    "out.w": ("proj_out", "kernel"), "out.b": ("proj_out", "bias"),
    "sst": ("scale_shift_table",),
}


def maxdiffusion_model(cfg, attention="dot_product", overrides=(), init=True):
  """maxdiffusion's WanModel with the arguments its Wan pipeline passes
  (base_wan_14b.yml plus `overrides`) and cfg's sizes. Returns (model, ctx);
  ctx() gives the mesh and axis rules to run it under. init=False builds it
  abstractly (nnx.eval_shape), for load to fill in."""
  from flax import nnx
  from flax.linen import partitioning as nn_partitioning
  from jax.sharding import Mesh
  from maxdiffusion import pyconfig
  from maxdiffusion.max_utils import create_device_mesh, get_flash_block_sizes, get_precision
  from maxdiffusion.models.wan.transformers.transformer_wan import WanModel
  from maxdiffusion.utils import wan_runtime_options
  import maxdiffusion
  path = os.path.join(os.path.dirname(maxdiffusion.__file__), "configs", "base_wan_14b.yml")
  pyconfig.initialize([None, path, f"attention={attention}", *overrides], unittest=True)
  config = pyconfig.config
  mesh = Mesh(create_device_mesh(config), config.mesh_axes)
  ctx = lambda: (mesh, nn_partitioning.axis_rules(config.logical_axis_rules))
  attention_config = {
      "use_base2_exp": config.use_base2_exp,
      "use_experimental_scheduler": config.use_experimental_scheduler,
      "use_k_centering": getattr(config, "use_k_centering", "auto"),
      "use_fused_rope_kernel": getattr(config, "use_fused_rope_kernel", False),
      "fused_rope_block_s": getattr(config, "fused_rope_block_s", 1024),
      "fused_rope_head_block": getattr(config, "fused_rope_head_block", -1),
      **wan_runtime_options.attention_config_entries(config),
  }
  make = lambda: WanModel(
      rngs=nnx.Rngs(0), patch_size=cfg["patch"], num_attention_heads=cfg["H"],
      attention_head_dim=RM.D, in_channels=cfg["cin"], out_channels=cfg["cin"],
      text_dim=cfg["text_dim"], freq_dim=cfg["freq_dim"], ffn_dim=cfg["F"],
      num_layers=cfg["layers"], cross_attn_norm=True, qk_norm="rms_norm_across_heads",
      eps=1e-6, rope_max_seq_len=1024, flash_min_seq_length=config.flash_min_seq_length,
      flash_block_sizes=get_flash_block_sizes(config), mesh=mesh, dtype=jnp.bfloat16,
      weights_dtype=jnp.bfloat16, precision=get_precision(config), attention=attention,
      remat_policy=config.remat_policy, mask_padding_tokens=config.mask_padding_tokens,
      scan_layers=True, attention_config=attention_config)
  m, rules = ctx()
  with m, rules:
    model = make() if init else nnx.eval_shape(make)
  return model, ctx


def _paths(p):
  for k, path in SHARED_MAP.items():
    yield p["shared"][k], path
  for k, path in BLOCK_MAP.items():
    yield p["layers"][k], ("blocks",) + path


def load(model, p):
  """Copies p into the model's parameters (cast to each parameter's dtype);
  the model may be abstract (maxdiffusion_model(..., init=False))."""
  from flax import nnx
  st = nnx.state(model)
  for val, path in _paths(p):
    node = st
    for part in path:
      node = node[part]
    cur = node.get_value()  # a ShapeDtypeStruct when built with init=False
    assert cur.shape == val.shape, (path, cur.shape, val.shape)
    node.set_value(val.astype(cur.dtype))
  nnx.update(model, st)


def md_step_fn(model, ctxf):
  """jit-able (graphdef, state, kv_cache) and step(st, latent, t, ctx, kv)."""
  from flax import nnx
  gd, st = nnx.split(model)

  def kv_fn(st, e):
    m, rules = ctxf()
    with m, rules:
      return nnx.merge(gd, st).compute_kv_cache(e)[0]

  def step(st, lat, t, e, kv):
    m, rules = ctxf()
    with m, rules:
      return nnx.merge(gd, st)(lat, t, e, kv_cache=kv)
  return gd, st, jax.jit(kv_fn), jax.jit(step)


def err(a, b):
  a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
  return float(np.linalg.norm(a - b) / np.linalg.norm(b)), float(np.max(np.abs(a - b)))


def main():
  cfg = RM.SMALL
  T, Hh, W = 2, 16, 16
  key = jax.random.PRNGKey(0)
  p = RM.make_params(key, cfg)
  lat, ctx, t = RM.make_inputs(key, cfg, T, Hh, W, text_len=64)

  model, ctxf = maxdiffusion_model(cfg)
  load(model, p)
  gd, st, kv_fn, step = md_step_fn(model, ctxf)
  md_kv = kv_fn(st, ctx)
  md = step(st, lat, t, ctx, md_kv)

  kv = RM.text_kv_all(p, ctx)
  (mk, mv), = md_kv.values()
  e_kv = max(err(kv[0], mk)[0], err(kv[1], mv)[0])
  print(f"text k / v vs compute_kv_cache: rel {e_kv:.2e}")
  freqs = RM.rope_freqs_3d(T, Hh // 2, W // 2)
  from maxdiffusion.models.wan.transformers.transformer_wan import WanRotaryPosEmbed
  md_freqs = WanRotaryPosEmbed(RM.D, cfg["patch"], 1024)(jnp.zeros((1, T, Hh, W, 1)))
  e_rope = float(jnp.max(jnp.abs(freqs - md_freqs)))
  print(f"rope_freqs_3d vs WanRotaryPosEmbed: max |diff| {e_rope:.2e}")
  ours = jax.jit(lambda p, lat, t, kv, f: RM.wan_model(p, lat, t, kv, f, cfg))(p, lat, t, kv, freqs)
  rel, mx = err(ours, md)
  print(f"wan_model vs maxdiffusion WanModel: rel {rel:.2e} max {mx:.3g}")

  tok = RM.patchify(lat)
  out = jax.jit(lambda *a: RM.tuda_model(*a, H=cfg["H"]))(*RM.graph_inputs(p, tok, t, kv, freqs, cfg))
  rel2, _ = err(RM.unpatchify(out, cfg["cin"], T, Hh, W), md)
  print(f"tuda_model (W8A8 ConvRot) vs maxdiffusion bf16: rel {rel2:.2e}")
  ok = e_kv < 1e-2 and e_rope < 1e-5 and rel < 1e-2 and rel2 < 8e-2
  print("OK" if ok else "FAIL")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
