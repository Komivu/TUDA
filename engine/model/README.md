# The whole Wan model in TUDA, one denoising step, against maxdiffusion

The DiT block of `../block` stacked into a whole video diffusion
transformer: patch embedding, 30 blocks, output head, as one XLA program of
393 TUDA kernel calls strung together with `tuda::runtime::Graph`, timed on
one TPU v5e chip against maxdiffusion's `WanModel` for one denoising step.

## Which model

maxdiffusion runs Wan 2.1 / 2.2 14B, but 14B does not fit one v5e chip (16
GB of HBM): its weights are 28 GB in bf16 and still 14 GB in int8. The model
here is the transformer of **Wan2.2 TI2V-5B** (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`,
`transformer/config.json`): 30 blocks of 24 heads x 128 (C = 3072), MLP
14336, 48 latent channels in and out, 1 x 2 x 2 patches, 4096-wide text
embeddings, `rms_norm_across_heads` q / k norm. maxdiffusion has no config
file for it, but its `WanModel` class takes these sizes, and that is what
it is compared with. Its weights are 9.8 GB in bf16 and 4.4 GB as W8A8, so
both sides fit. The weights are random (fixed seed); speed does not depend
on them.

The step: a 48 x 4 x 64 x 64 latent (4 latent frames of 64 x 64, 4096
tokens), 512 text tokens, one timestep, batch 1. As in maxdiffusion's
pipeline, the text embedding and every block's cross-attention k / v are
computed once per prompt and cached (`compute_kv_cache`, 3.8 ms), so
neither side counts them; no VAE, no text encoder, no sampling loop.

| file | |
|---|---|
| `build_model.sh` | the block's 11 kernels (MLP 14336) plus `gemm_patch` and `gemm_head`, a header each |
| `wan_model_graph.cpp` | the graph: patch embedding, `--layers` blocks of 13 calls, head; one program (`wan_model.stablehlo.mlir`) |
| `reference_model.py` | the model in JAX: bf16 as maxdiffusion computes it, and the TUDA graph's math kernel by kernel |
| `check_maxdiffusion_model.py` | `reference_model.py` against maxdiffusion's own `WanModel`, same weights (CPU, small sizes) |
| `bench_model.py` | the TPU run; `results_v5e.jsonl` is its output below |

## How the model maps to the graph

Everything per token stays token-major `[S, C]`, as in the block. The
latent goes in and comes out as `[S, 256]`: each row one 1 x 2 x 2 patch,
its 192 values zero-padded to 256 lanes, so the patch embedding (a
convolution with stride = kernel in maxdiffusion) and the output projection
are two more W8A8 ConvRot GEMMs. Patchify / unpatchify is one transpose on
each side.

What depends only on the timestep, the time embedding and each block's six
adaLN vectors (and the head's two), is a few matrix-vector products: it is
computed per step in a small XLA function next to the graph (`cond`, 0.6 ms)
and passed in, like the RoPE tables. So the graph's arguments are the
latent, the tables, the cached text k / v and the weights; 943 arrays.

```
x = gemm_patch(latent)                  # [S, 256] -> [S, C]
for each of the 30 blocks:
  x = the block's 13 calls (../block)   # adaLN vectors and text k / v per block
out = gemm_head(ln_mod(x, 1 + scale, shift))   # [S, C] -> [S, 256]
```

## Reproducing

```sh
ninja -C build wan_model_graph       # runs build_model.sh into build/engine/model
build/engine/wan_model_graph -o build/engine/model/wan_model.stablehlo.mlir
# CPU: the reference against maxdiffusion's WanModel (maxdiffusion's src on PYTHONPATH)
python3 engine/model/check_maxdiffusion_model.py
# TPU host, jax 0.12.1 + maxdiffusion's requirements:
python3 engine/model/bench_model.py build/engine/model results.jsonl
```

`bench_model.py` builds the bf16 weights once on the chip and gives the
same arrays to maxdiffusion (its model is built abstractly and filled in),
then quantizes them block by block for TUDA and frees the bf16 copy (peak
14.3 GiB). Like the block's bench it writes one JSON line per measurement
and skips the ones already in the file. Times are the best of 3 x 5 steps
(kernels alone: 3 x 20), wall clock.

On CPU, `wan_model` agrees with maxdiffusion's `WanModel` to 0.4% and the
W8A8 math to 1.5% (2 blocks, C = 512); `ctest` runs the reference's
self-test and checks the graph's wiring for 2 blocks.

## Results (TPU v5e-1, jax 0.12.1, libtpu 0.0.53.3, December 2026)

One denoising step, latent in, velocity out:

| | ms | vs maxdiffusion bf16 | error of the velocity |
|---|---:|---:|---:|
| **TUDA graph, W8A8 ConvRot** (`tuda_step`) | **167.6** | **1.58x** | 2.6% |
| maxdiffusion, qwix int8 | 207.7 | 1.28x | 3.6% |
| maxdiffusion, bf16 (flash blocks 2048 x 1024 x 512) | 265.5 | 1 | (baseline) |

The error is the relative L2 error against maxdiffusion bf16. The TUDA
graph alone is 167.2 ms; the 0.4 ms more of `tuda_step` is `cond` and the
patchify / unpatchify. Flash blocks
1024 x 1024 x 512 give maxdiffusion 265.9 ms. The int8 row is maxdiffusion's
own quantization path (qwix rules on every `dot_general` / `einsum` /
convolution, as its Wan pipeline sets them for `quantization: int8`).

Where the time goes, per block:

| | TUDA | maxdiffusion bf16 | maxdiffusion int8 |
|---|---:|---:|---:|
| one block | 5.56 ms | 8.84 ms | 6.91 ms |
| everything else (patch embedding, time embedding, head) | 0.4 ms | 0.33 ms | |

(The per-block numbers are the step minus the rest, over 30; maxdiffusion's
"everything else" is its step with `skip_blocks` and the blocks' cached
residual.) TUDA's block 0, each kernel timed alone on the inputs the graph
gives it (5.98 ms together; in the graph they take 5.56 ms):

| kernel | ms | | kernel | ms |
|---|---:|---|---|---:|
| `gemm_ff2` (14336 -> 3072, gated residual) | 1.25 | | `gemm_o2` | 0.31 |
| `attn_self` (4096 x 4096) | 1.24 | | `gemm_q2` | 0.28 |
| `gemm_ff1` (3072 -> 14336, GELU) | 1.08 | | `attn_cross` (512 text tokens) | 0.18 |
| `gemm_qkv` (3072 -> 9216) | 0.68 | | `qk_norm_rope` | 0.19 |
| `gemm_o` (gated residual) | 0.31 | | `ln_mod` x 3, `rms_norm` | 0.45 |

The six GEMMs are two thirds of a block (3.9 ms), the two attentions a
quarter (1.4 ms), norms and RoPE the rest (0.6 ms). Patch embedding and
head are 0.12 and 0.24 ms.

The MLP GEMMs at the new width were tuned with `tuda-tune` (`tune/tpu_v5e.json`):
`gemm_ff1` is fastest at 2048 x 1024 rows x columns (1.010 ms, the build's
1024 x 1024 is 1.010 too) and `gemm_ff2` at the block's own choice, 512 x 512
with the whole K = 14336 per step and two weight buffers (1.241 ms), so the
build keeps the block's sizes.

Errors: each kernel is within 0.3% of `reference_model`'s version of it on
the same inputs, but over 30 blocks the graph's output drifts 2.4% from the
reference run kernel by kernel in XLA (`err_vs_reference`): the two compute
the same W8A8 math with different bf16 roundings, and with random weights
the difference grows through the blocks. Both end up equally far from
maxdiffusion bf16 (2.6%), and closer to it than maxdiffusion's own int8
(3.6%).

`build_model.sh` now supports `TUDA_DEVICE=v5e|v6e` (auto-selecting `v6e` when
`TUDA_TUNE_DEVICE="TPU v6 lite"`), selecting v6e block presets for `build_block.sh`
plus `GP_BM=2048` / `GH_BM=2048` for `gemm_patch` and `gemm_head`. The full
393-call `TUDA_DEVICE=v6e` Wan2.2 TI2V-5B graph lowers and parses cleanly as
StableHLO; v6e hardware timing is pending a live Trillium host.
