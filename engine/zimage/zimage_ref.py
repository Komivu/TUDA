"""Z-Image-Turbo (Tongyi-MAI/Z-Image-Turbo, Apache-2.0) in plain JAX.

Everything the image pipeline needs besides the tokenizer, written to compute
what diffusers' ZImagePipeline computes in bf16:

  * the text encoder (Qwen3-4B, hidden_states[-2]),
  * the DiT (ZImageTransformer2DModel): patch embedding, 2 noise refiner
    blocks, 2 context refiner blocks, 30 single-stream blocks, final layer,
  * the flow-matching Euler sampler (FlowMatchEulerDiscreteScheduler, shift 3),
  * the VAE decoder (Flux's AutoencoderKL, 16 latent channels),
  * loading all of it from the checkpoint's safetensors files.

The TUDA engine (engine.py) reuses the text encoder, sampler and VAE from
here and replaces the DiT; this module's DiT is the XLA bf16 baseline it is
compared with and the reference it is checked against. check_diffusers.py
checks every part against diffusers / transformers on CPU.

All functions take parameter dicts keyed by the checkpoint's own tensor
names (prefix stripped), values jax arrays.
"""

import json
import math
import os

import numpy as np

import jax
import jax.numpy as jnp

BF = jnp.bfloat16
F32 = jnp.float32

# ---------------------------------------------------------------------------
# Common layers, each as torch computes it in bf16.


def linear(x, w, b=None):
    """nn.Linear: y = x @ w.T (+ b), f32 accumulation, result in x's dtype."""
    y = jax.lax.dot_general(x, w, (((x.ndim - 1,), (1,)), ((), ())),
                            preferred_element_type=F32)
    if b is not None:
        y = y + b.astype(F32)
    return y.astype(x.dtype)


def rms_norm(x, w, eps):
    """diffusers RMSNorm: normalised in f32, rounded to the weight's dtype,
    times the weight."""
    xf = x.astype(F32)
    h = xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps)
    return h.astype(w.dtype) * w


def layer_norm(x, eps):
    """nn.LayerNorm without affine parameters, computed in f32."""
    xf = x.astype(F32)
    mu = jnp.mean(xf, -1, keepdims=True)
    d = xf - mu
    return (d * jax.lax.rsqrt(jnp.mean(d * d, -1, keepdims=True) + eps)).astype(x.dtype)


def silu(x):
    xf = x.astype(F32)
    return (xf * jax.nn.sigmoid(xf)).astype(x.dtype)


def attention(q, k, v, mask=None):
    """Non-causal SDPA over [S, H, D] (scores and softmax in f32)."""
    d = q.shape[-1]
    s = jnp.einsum("qhd,khd->hqk", q, k, preferred_element_type=F32) / math.sqrt(d)
    if mask is not None:
        s = jnp.where(mask, s, -jnp.inf)
    p = jax.nn.softmax(s, axis=-1)
    o = jnp.einsum("hqk,khd->qhd", p.astype(v.dtype), v, preferred_element_type=F32)
    return o.astype(q.dtype)


# ---------------------------------------------------------------------------
# The DiT.

ADALN_DIM = 256
SEQ_MULTI_OF = 32


class DitConfig:
    def __init__(self, d):
        self.dim = d["dim"]
        self.n_heads = d["n_heads"]
        self.head_dim = self.dim // self.n_heads
        self.n_layers = d["n_layers"]
        self.n_refiner = d["n_refiner_layers"]
        self.in_channels = d["in_channels"]
        self.cap_feat_dim = d["cap_feat_dim"]
        self.axes_dims = list(d["axes_dims"])
        self.rope_theta = float(d["rope_theta"])
        self.t_scale = float(d["t_scale"])
        self.eps = float(d["norm_eps"])
        self.patch = d["all_patch_size"][0]
        self.ffn = int(self.dim / 3 * 8)
        assert d["all_f_patch_size"][0] == 1 and d["n_kv_heads"] == d["n_heads"]
        assert sum(self.axes_dims) == self.head_dim
        self.dtype = BF  # activations and weights; F32 for exact checks


def rope_tables(pos, axes_dims, theta):
    """cos, sin [N, head_dim / 2] (f32) for integer positions pos [N, 3], as
    RopeEmbedder: per axis, angle = pos * theta^(-2j / d) in f64, rounded
    to f32, then the f32 cos / sin of that angle."""
    angles = []
    for a, d in enumerate(axes_dims):
        freqs = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / d))
        angles.append(np.outer(pos[:, a].astype(np.float64), freqs).astype(np.float32))
    ang = np.concatenate(angles, -1)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def positions(h_tokens, w_tokens, cap_len_padded):
    """Rope positions of the image tokens (row-major h, w) and of the padded
    caption, as ZImageTransformer2DModel.patchify_and_embed numbers them:
    caption token i at (1 + i, 0, 0), image token (h, w) at (Lp + 1, h, w)."""
    hh, ww = np.meshgrid(np.arange(h_tokens), np.arange(w_tokens), indexing="ij")
    img = np.stack([np.full(hh.size, cap_len_padded + 1), hh.ravel(), ww.ravel()], -1)
    cap = np.stack([1 + np.arange(cap_len_padded), np.zeros(cap_len_padded, np.int64),
                    np.zeros(cap_len_padded, np.int64)], -1)
    return img, cap


def apply_rope(x, cos, sin):
    """x [S, H, D]; rotates adjacent pairs (torch.view_as_complex), in f32."""
    s, h, d = x.shape
    xf = x.astype(F32).reshape(s, h, d // 2, 2)
    a, b = xf[..., 0], xf[..., 1]
    c, sn = cos[:, None, :], sin[:, None, :]
    out = jnp.stack([a * c - b * sn, a * sn + b * c], -1).reshape(s, h, d)
    return out.astype(x.dtype)


def self_attention(p, x, cos, sin, cfg, mask=None):
    s = x.shape[0]
    shp = (s, cfg.n_heads, cfg.head_dim)
    q = linear(x, p["attention.to_q.weight"]).reshape(shp)
    k = linear(x, p["attention.to_k.weight"]).reshape(shp)
    v = linear(x, p["attention.to_v.weight"]).reshape(shp)
    q = rms_norm(q, p["attention.norm_q.weight"], 1e-5)
    k = rms_norm(k, p["attention.norm_k.weight"], 1e-5)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    o = attention(q, k, v, mask).reshape(s, cfg.dim)
    return linear(o, p["attention.to_out.0.weight"])


def block_modulation(p, adaln):
    """The four per-token-constant vectors of a modulated block from the
    time embedding: (1 + scale_msa, tanh(gate_msa), 1 + scale_mlp,
    tanh(gate_mlp)), each [dim] in bf16."""
    mod = linear(adaln[None], p["adaLN_modulation.0.weight"], p["adaLN_modulation.0.bias"])[0]
    s_msa, g_msa, s_mlp, g_mlp = jnp.split(mod, 4)
    one = jnp.ones((), mod.dtype)
    return one + s_msa, jnp.tanh(g_msa), one + s_mlp, jnp.tanh(g_mlp)


def block(p, x, cos, sin, cfg, mod=None, mask=None):
    """ZImageTransformerBlock; mod = block_modulation(...) or None."""
    eps = cfg.eps
    a = rms_norm(x, p["attention_norm1.weight"], eps)
    if mod is not None:
        a = a * mod[0]
    o = rms_norm(self_attention(p, a, cos, sin, cfg, mask), p["attention_norm2.weight"], eps)
    x = x + (mod[1] * o if mod is not None else o)
    f = rms_norm(x, p["ffn_norm1.weight"], eps)
    if mod is not None:
        f = f * mod[2]
    h = silu(linear(f, p["feed_forward.w1.weight"])) * linear(f, p["feed_forward.w3.weight"])
    f = rms_norm(linear(h, p["feed_forward.w2.weight"]), p["ffn_norm2.weight"], eps)
    return x + (mod[3] * f if mod is not None else f)


def timestep_embedding(t, dim=ADALN_DIM, max_period=10000.0):
    half = dim // 2
    freqs = jnp.exp(-math.log(max_period) * jnp.arange(half, dtype=F32) / half)
    args = jnp.asarray(t, F32).reshape(-1)[:, None] * freqs[None]
    return jnp.concatenate([jnp.cos(args), jnp.sin(args)], -1)


def time_embed(p, t, cfg):
    """adaln_input [256] (bf16) for model time t = 1 - sigma."""
    f = timestep_embedding(t * cfg.t_scale).astype(cfg.dtype)
    h = silu(linear(f, p["t_embedder.mlp.0.weight"], p["t_embedder.mlp.0.bias"]))
    return linear(h, p["t_embedder.mlp.2.weight"], p["t_embedder.mlp.2.bias"])[0]


def sub(p, prefix):
    n = len(prefix)
    return {k[n:]: v for k, v in p.items() if k.startswith(prefix)}


def patchify(lat, patch):
    """[C, H, W] -> [H/p * W/p, p*p*C], (ph, pw, c) order within a patch."""
    c, h, w = lat.shape
    x = lat.reshape(c, h // patch, patch, w // patch, patch)
    return x.transpose(1, 3, 2, 4, 0).reshape((h // patch) * (w // patch), patch * patch * c)


def unpatchify(x, c, h, w, patch):
    x = x.reshape(h // patch, w // patch, patch, patch, c)
    return x.transpose(4, 0, 2, 1, 3).reshape(c, h, w)


def padded_cap_len(n):
    return n + (-n) % SEQ_MULTI_OF


def prepare_caption(p, cap_feats, cfg):
    """Per prompt: embed the text features, pad them to a multiple of 32
    with cap_pad_token, run the two context refiner blocks. Returns the
    refined caption [Lp, dim] (bf16)."""
    n = cap_feats.shape[0]
    lp = padded_cap_len(n)
    c = rms_norm(cap_feats.astype(cfg.dtype), p["cap_embedder.0.weight"], cfg.eps)
    c = linear(c, p["cap_embedder.1.weight"], p["cap_embedder.1.bias"])
    c = jnp.concatenate([c, jnp.broadcast_to(p["cap_pad_token"].astype(cfg.dtype), (lp - n, cfg.dim))], 0)
    _, cpos = positions(1, 1, lp)
    cos, sin = rope_tables(cpos, cfg.axes_dims, cfg.rope_theta)
    for i in range(cfg.n_refiner):
        c = block(sub(p, f"context_refiner.{i}."), c, cos, sin, cfg)
    return c


def dit_forward(p, cfg, latent, t, cap):
    """One transformer forward: latent [C, H, W] (any float dtype; cast to
    bf16 as the pipeline does), model time t (scalar, = 1 - sigma), cap the
    output of prepare_caption. Returns the model output [C, H, W] (bf16); the
    pipeline's velocity is its negation."""
    c, h, w = latent.shape
    pt = cfg.patch
    ht, wt = h // pt, w // pt
    lp = cap.shape[0]
    ipos, cpos = positions(ht, wt, lp)
    pos = np.concatenate([ipos, cpos], 0)
    cos, sin = rope_tables(pos, cfg.axes_dims, cfg.rope_theta)
    ni = ht * wt
    assert ni % SEQ_MULTI_OF == 0
    adaln = time_embed(p, t, cfg)
    x = linear(patchify(latent.astype(cfg.dtype), pt), p["all_x_embedder.2-1.weight"],
               p["all_x_embedder.2-1.bias"])
    for i in range(cfg.n_refiner):
        q = sub(p, f"noise_refiner.{i}.")
        x = block(q, x, cos[:ni], sin[:ni], cfg, block_modulation(q, adaln))
    u = jnp.concatenate([x, cap], 0)
    for i in range(cfg.n_layers):
        q = sub(p, f"layers.{i}.")
        u = block(q, u, cos, sin, cfg, block_modulation(q, adaln))
    fl = sub(p, "all_final_layer.2-1.")
    scale = jnp.ones((), cfg.dtype) + linear(silu(adaln)[None], fl["adaLN_modulation.1.weight"],
                                       fl["adaLN_modulation.1.bias"])[0]
    out = linear(layer_norm(u[:ni], 1e-6) * scale, fl["linear.weight"], fl["linear.bias"])
    return unpatchify(out, c, h, w, pt)


# ---------------------------------------------------------------------------
# Sampler: FlowMatchEulerDiscreteScheduler(shift=3.0) with the pipeline's
# default sigmas linspace(1, 1/n, n).


def sigmas(num_steps, shift=3.0):
    s = np.linspace(1.0, 1.0 / num_steps, num_steps, dtype=np.float32)
    s = (shift * s / (1 + (shift - 1) * s)).astype(np.float32)
    return np.concatenate([s, np.zeros(1, np.float32)])


def model_times(sig):
    """The t each forward gets: (1000 - 1000 sigma) / 1000, in f32."""
    ts = (sig[:-1] * np.float32(1000)).astype(np.float32)
    return ((np.float32(1000) - ts) / np.float32(1000)).astype(np.float32)


def euler_step(latents, model_out, sigma, sigma_next):
    """latents f32; model_out the transformer output (velocity = -out)."""
    v = -model_out.astype(F32)
    return latents + (np.float32(sigma_next) - np.float32(sigma)) * v


# ---------------------------------------------------------------------------
# Text encoder: Qwen3 (transformers Qwen3Model), returns hidden_states[-2].


class Qwen3Config:
    def __init__(self, d):
        self.hidden = d["hidden_size"]
        self.n_layers = d["num_hidden_layers"]
        self.n_heads = d["num_attention_heads"]
        self.n_kv = d["num_key_value_heads"]
        self.head_dim = d.get("head_dim") or self.hidden // self.n_heads
        self.eps = d["rms_norm_eps"]
        self.theta = d["rope_theta"]


def qwen_rms(x, w, eps):
    xf = x.astype(F32)
    h = xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps)
    return w * h.astype(x.dtype)


def qwen_rotate(x, cos, sin):  # rotate_half form, cos / sin [S, D] in x's dtype
    h = x.shape[-1] // 2
    rot = jnp.concatenate([-x[..., h:], x[..., :h]], -1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


def text_encode(p, cfg, ids, n_layers=None):
    """Hidden state after the first n_layers decoder layers (default all but
    the last: the pipeline's hidden_states[-2]) for token ids [L], causal,
    no padding. p: Qwen3Model weights (names without a 'model.' prefix)."""
    n_layers = cfg.n_layers - 1 if n_layers is None else n_layers
    ids = jnp.asarray(ids)
    L = ids.shape[0]
    x = p["embed_tokens.weight"][ids]
    inv = 1.0 / (cfg.theta ** (np.arange(0, cfg.head_dim, 2, dtype=np.float32) / cfg.head_dim))
    ang = np.outer(np.arange(L, dtype=np.float32), inv).astype(np.float32)
    ang = np.concatenate([ang, ang], -1)
    cos, sin = jnp.asarray(np.cos(ang)).astype(x.dtype), jnp.asarray(np.sin(ang)).astype(x.dtype)
    causal = jnp.tril(jnp.ones((L, L), bool))[None]
    rep = cfg.n_heads // cfg.n_kv
    for i in range(n_layers):
        q_ = sub(p, f"layers.{i}.")
        h = qwen_rms(x, q_["input_layernorm.weight"], cfg.eps)
        q = linear(h, q_["self_attn.q_proj.weight"]).reshape(L, cfg.n_heads, cfg.head_dim)
        k = linear(h, q_["self_attn.k_proj.weight"]).reshape(L, cfg.n_kv, cfg.head_dim)
        v = linear(h, q_["self_attn.v_proj.weight"]).reshape(L, cfg.n_kv, cfg.head_dim)
        q = qwen_rotate(qwen_rms(q, q_["self_attn.q_norm.weight"], cfg.eps), cos, sin)
        k = qwen_rotate(qwen_rms(k, q_["self_attn.k_norm.weight"], cfg.eps), cos, sin)
        k, v = jnp.repeat(k, rep, axis=1), jnp.repeat(v, rep, axis=1)
        o = attention(q, k, v, causal).reshape(L, cfg.n_heads * cfg.head_dim)
        x = x + linear(o, q_["self_attn.o_proj.weight"])
        h = qwen_rms(x, q_["post_attention_layernorm.weight"], cfg.eps)
        g = silu(linear(h, q_["mlp.gate_proj.weight"])) * linear(h, q_["mlp.up_proj.weight"])
        x = x + linear(g, q_["mlp.down_proj.weight"])
    return x


def prompt_ids(tokenizer, prompt, max_len=512):
    """Token ids as ZImagePipeline._encode_prompt makes them (chat template,
    thinking on, truncated at max_len); padding is not needed (right
    padding under a causal mask does not change the kept tokens)."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
    return np.asarray(tokenizer(text, truncation=True, max_length=max_len)["input_ids"], np.int32)


# ---------------------------------------------------------------------------
# VAE decoder (diffusers AutoencoderKL.decode, no post_quant_conv), NHWC.


def conv(x, w, b, stride=1):
    """x [H, W, Cin]; w torch layout [Cout, Cin, kh, kw]."""
    k = w.shape[-1]
    y = jax.lax.conv_general_dilated(x[None], w.transpose(2, 3, 1, 0), (stride, stride),
                                     [(k // 2, k // 2)] * 2,
                                     dimension_numbers=("NHWC", "HWIO", "NHWC"),
                                     preferred_element_type=F32)[0]
    return (y + b.astype(F32)).astype(x.dtype)


def group_norm(x, w, b, groups=32, eps=1e-6):
    h, wd, c = x.shape
    xf = x.astype(F32).reshape(h * wd, groups, c // groups)
    mu = xf.mean((0, 2), keepdims=True)
    var = ((xf - mu) ** 2).mean((0, 2), keepdims=True)
    y = ((xf - mu) * jax.lax.rsqrt(var + eps)).reshape(h, wd, c)
    return (y * w.astype(F32) + b.astype(F32)).astype(x.dtype)


def resnet(p, x):
    h = conv(silu(group_norm(x, p["norm1.weight"], p["norm1.bias"])), p["conv1.weight"], p["conv1.bias"])
    h = conv(silu(group_norm(h, p["norm2.weight"], p["norm2.bias"])), p["conv2.weight"], p["conv2.bias"])
    if "conv_shortcut.weight" in p:
        x = conv(x, p["conv_shortcut.weight"], p["conv_shortcut.bias"])
    return x + h


def vae_attention(p, x):
    h, w, c = x.shape
    n = group_norm(x, p["group_norm.weight"], p["group_norm.bias"]).reshape(h * w, c)
    q = linear(n, p["to_q.weight"], p["to_q.bias"])[:, None]
    k = linear(n, p["to_k.weight"], p["to_k.bias"])[:, None]
    v = linear(n, p["to_v.weight"], p["to_v.bias"])[:, None]
    o = linear(attention(q, k, v)[:, 0], p["to_out.0.weight"], p["to_out.0.bias"])
    return x + o.reshape(h, w, c)


def vae_decode(p, z, vae_cfg):
    """z [16, h, w] the sampler's latent; returns the image [3, 8h, 8w] in
    [-1, 1] (f32). p: the decoder's weights (names without 'decoder.')."""
    dt = p["conv_in.weight"].dtype
    z = z.astype(F32) / vae_cfg["scaling_factor"] + vae_cfg["shift_factor"]
    x = conv(z.transpose(1, 2, 0).astype(dt), p["conv_in.weight"], p["conv_in.bias"])
    x = resnet(sub(p, "mid_block.resnets.0."), x)
    x = vae_attention(sub(p, "mid_block.attentions.0."), x)
    x = resnet(sub(p, "mid_block.resnets.1."), x)
    nb = len(vae_cfg["block_out_channels"])
    for i in range(nb):
        for j in range(vae_cfg["layers_per_block"] + 1):
            x = resnet(sub(p, f"up_blocks.{i}.resnets.{j}."), x)
        if i < nb - 1:
            x = jnp.repeat(jnp.repeat(x, 2, 0), 2, 1)
            x = conv(x, p[f"up_blocks.{i}.upsamplers.0.conv.weight"],
                     p[f"up_blocks.{i}.upsamplers.0.conv.bias"])
    x = silu(group_norm(x, p["conv_norm_out.weight"], p["conv_norm_out.bias"]))
    x = conv(x, p["conv_out.weight"], p["conv_out.bias"])
    return x.astype(F32).transpose(2, 0, 1)


def to_uint8(img):
    """[3, H, W] in [-1, 1] -> [H, W, 3] uint8 (VaeImageProcessor.postprocess)."""
    x = np.clip(np.asarray(img, np.float32) / 2 + 0.5, 0, 1)
    return (x.transpose(1, 2, 0) * 255).round().astype(np.uint8)


# ---------------------------------------------------------------------------
# Loading the checkpoint (a local snapshot of Tongyi-MAI/Z-Image-Turbo).


_ST_DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "I8": "int8",
              "I32": "int32", "I64": "int64", "U8": "uint8", "BOOL": "bool"}


def read_safetensors(path):
    """{name: numpy array (memory-mapped)} of one .safetensors file; bf16
    comes back as ml_dtypes.bfloat16."""
    import ml_dtypes

    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in header.items():
        if k == "__metadata__":
            continue
        dt = _ST_DTYPES[v["dtype"]]
        dt = ml_dtypes.bfloat16 if dt == "bfloat16" else np.dtype(dt)
        a, b = v["data_offsets"]
        out[k] = mm[8 + n + a:8 + n + b].view(dt).reshape(v["shape"])
    return out


_NP_TO_ST_DTYPE = {v: k for k, v in _ST_DTYPES.items()}


def write_safetensors(path, tensors, metadata=None):
    """Write {name: array} as a standard .safetensors file using only stdlib + numpy."""
    import struct

    header = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    arrays = []
    offset = 0
    for k, v in tensors.items():
        a = np.ascontiguousarray(np.asarray(v))
        dt_name = str(a.dtype)
        st_dt = _NP_TO_ST_DTYPE.get(dt_name)
        if st_dt is None:
            raise ValueError(f"unsupported safetensors dtype {dt_name!r} for {k}")
        raw = a.view(np.uint16) if dt_name == "bfloat16" else a
        nbytes = raw.nbytes
        header[k] = {"dtype": st_dt, "shape": list(a.shape),
                     "data_offsets": [offset, offset + nbytes]}
        arrays.append(raw)
        offset += nbytes
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hb)) % 8
    if pad:
        hb += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for raw in arrays:
            f.write(raw.tobytes())


def load_safetensors(folder, dtype=BF, prefix="", strip="", keep=None, device=None):
    """All tensors of a (sharded) safetensors folder whose names start with
    prefix, renamed without `strip`, converted to dtype one at a time.
    keep(name) -> bool filters further."""
    files = sorted(f for f in os.listdir(folder) if f.endswith(".safetensors"))
    out = {}
    for f in files:
        for k, a in read_safetensors(os.path.join(folder, f)).items():
            if not k.startswith(prefix) or (keep and not keep(k)):
                continue
            arr = jnp.asarray(np.asarray(a), dtype=dtype)
            if device is not None:
                arr = jax.device_put(arr, device)
            out[k[len(strip):] if k.startswith(strip) else k] = arr
    return out


def load_config(folder, sub_dir):
    with open(os.path.join(folder, sub_dir, "config.json")) as f:
        return json.load(f)
