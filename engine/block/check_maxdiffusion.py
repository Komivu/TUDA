# Checks reference.wan_block against maxdiffusion's own WanTransformerBlock
# (same weights, dot-product attention), so that the TUDA block is compared
# with the layer maxdiffusion really runs. Small sizes; CPU is enough.
#
#   PYTHONPATH=<maxdiffusion>/src python check_maxdiffusion.py [--size small|full]
#
# Also prints how far the TUDA block's math (W8A8 ConvRot, reference.tuda_block)
# is from the bf16 block.
import argparse
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reference as R  # noqa: E402

MAP = {
    "a1.q.w": ("attn1", "query", "kernel"), "a1.q.b": ("attn1", "query", "bias"),
    "a1.k.w": ("attn1", "key", "kernel"), "a1.k.b": ("attn1", "key", "bias"),
    "a1.v.w": ("attn1", "value", "kernel"), "a1.v.b": ("attn1", "value", "bias"),
    "a1.o.w": ("attn1", "proj_attn", "kernel"), "a1.o.b": ("attn1", "proj_attn", "bias"),
    "a1.nq": ("attn1", "norm_q", "scale"), "a1.nk": ("attn1", "norm_k", "scale"),
    "a2.q.w": ("attn2", "query", "kernel"), "a2.q.b": ("attn2", "query", "bias"),
    "a2.k.w": ("attn2", "key", "kernel"), "a2.k.b": ("attn2", "key", "bias"),
    "a2.v.w": ("attn2", "value", "kernel"), "a2.v.b": ("attn2", "value", "bias"),
    "a2.o.w": ("attn2", "proj_attn", "kernel"), "a2.o.b": ("attn2", "proj_attn", "bias"),
    "a2.nq": ("attn2", "norm_q", "scale"), "a2.nk": ("attn2", "norm_k", "scale"),
    "n2.w": ("norm2", "layer_norm", "scale"), "n2.b": ("norm2", "layer_norm", "bias"),
    "ff1.w": ("ffn", "act_fn", "proj", "kernel"), "ff1.b": ("ffn", "act_fn", "proj", "bias"),
    "ff2.w": ("ffn", "proj_out", "kernel"), "ff2.b": ("ffn", "proj_out", "bias"),
    "table": ("adaln_scale_shift_table",),
}


def maxdiffusion_block(C, F, H, attention="dot_product", overrides=()):
  """maxdiffusion's WanTransformerBlock, built with the arguments its Wan
  pipeline passes (base_wan_14b.yml plus `overrides`, e.g.
  "flash_block_sizes={...}"). Returns (block, ctx) where ctx() gives the mesh
  and the axis rules to run it under."""
  from flax import nnx
  from flax.linen import partitioning as nn_partitioning
  from jax.sharding import Mesh
  from maxdiffusion import pyconfig
  from maxdiffusion.max_utils import create_device_mesh, get_flash_block_sizes, get_precision
  from maxdiffusion.models.wan.transformers.transformer_wan import WanTransformerBlock
  from maxdiffusion.utils import wan_runtime_options
  import maxdiffusion
  cfg = os.path.join(os.path.dirname(maxdiffusion.__file__), "configs", "base_wan_14b.yml")
  pyconfig.initialize([None, cfg, f"attention={attention}", *overrides], unittest=True)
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
  m, rules = ctx()
  with m, rules:
    block = WanTransformerBlock(
        rngs=nnx.Rngs(0), dim=C, ffn_dim=F, num_heads=H, qk_norm="rms_norm_across_heads",
        cross_attn_norm=True, eps=1e-6, flash_min_seq_length=config.flash_min_seq_length,
        flash_block_sizes=get_flash_block_sizes(config), mesh=mesh, dtype=jnp.bfloat16,
        weights_dtype=jnp.bfloat16, precision=get_precision(config), attention=attention,
        mask_padding_tokens=config.mask_padding_tokens, attention_config=attention_config)
  return block, ctx


def load(block, p):
  from flax import nnx
  st = nnx.state(block)
  for k, path in MAP.items():
    node = st
    for part in path:
      node = node[part]
    assert node[...].shape == p[k].shape, (k, node[...].shape, p[k].shape)
    node.set_value(p[k].astype(node[...].dtype))
  nnx.update(block, st)


def err(a, b):
  a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
  return float(np.linalg.norm(a - b) / np.linalg.norm(b)), float(np.max(np.abs(a - b)))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--size", choices=["small", "full"], default="small")
  args = ap.parse_args()
  if args.size == "small":
    C, F, S, L = 512, 1024, 256, 64
  else:
    C, F, S, L = 3072, 12288, 4096, 512
  H = C // R.D
  p = R.make_params(0, C, F)
  x, ctx_tokens, temb = R.make_inputs(0, S, L, C)
  freqs = R.rope_freqs_1d(S)

  block, ctx = maxdiffusion_block(C, F, H)
  load(block, p)
  m, rules = ctx()
  with m, rules:
    md = jax.jit(lambda x, e, t, f: block(x, e, t, f))(x, ctx_tokens, temb, freqs)
  kv = R.text_kv(p, ctx_tokens)
  ours = jax.jit(lambda x, kv, t, f: R.wan_block(p, x, kv, t, f, H))(x, kv, temb, freqs)
  rel, mx = err(ours, md)
  print(f"wan_block vs maxdiffusion WanTransformerBlock: rel {rel:.2e} max {mx:.3g}")

  q = R.quantize(p)
  args_ = R.graph_inputs(p, q, x, kv, temb, freqs)
  tb = jax.jit(lambda *a: R.tuda_block(*a, H=H))(*args_)
  rel2, mx2 = err(tb, md[0])
  print(f"tuda_block (W8A8 ConvRot) vs maxdiffusion bf16: rel {rel2:.2e} max {mx2:.3g}")
  # Same comparison for the block's update alone (out - x), which is what the
  # quantization error is relative to.
  d_md = np.asarray(md[0], np.float32) - np.asarray(x[0], np.float32)
  d_tb = np.asarray(tb, np.float32) - np.asarray(x[0], np.float32)
  print(f"  block update (out - x): rel {err(d_tb, d_md)[0]:.2e}")
  ok = rel < 1e-2 and rel2 < 5e-2
  print("OK" if ok else "FAIL")
  return 0 if ok else 1


if __name__ == "__main__":
  sys.exit(main())
