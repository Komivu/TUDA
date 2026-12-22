# Z-Image-Turbo with the DiT in TUDA

A small text-to-image engine for
[Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
(Apache-2.0; a 6B single-stream DiT, 8 sampling steps, no CFG) on one TPU.
The denoising step, the part that runs 8 times per image, is one TUDA
program; the text encoder, the caption refiner and the VAE run once per image
and stay in JAX.

```
prompt -> Qwen3-4B (JAX)            -> caption features       once
       -> caption embedder + 2 context refiner blocks (XLA)   once
noise  -> 8 x [ DiT step (TUDA, W8A8) ; flow-matching Euler ]
       -> Flux VAE decoder (JAX)    -> image
```

## Files

| file | what |
| --- | --- |
| `zimage_ref.py` | the whole model in plain JAX (DiT, Qwen3 text encoder, VAE, sampler, safetensors loader); the reference |
| `check_diffusers.py` | `zimage_ref` against diffusers / transformers on the CPU (real weights; DiT f32 7e-7, text encoder 4e-7, VAE 1e-6, sampler exact) |
| `zimage_kernels.cpp` | the step's new kernels: `rms_mod`, `res_norm_mod`, `res_norm`, `qk_headnorm_rope`, `merge_rows` |
| `build_zimage.sh` | compiles them plus `ln_mod`, `attn` (flash attention with a run-time KV length) and six W8A8 GEMMs from `../` |
| `zimage_graph.cpp` | the step as one TUDA graph (262 custom calls, or 198 with `ZI_FUSE_RES=1`) |
| `zimage_host.cpp` | pure-C++ multi-step Z-Image CLI over `libtpu.so` (zero Python/JAX; reads/writes `.safetensors`, fuses timestep MLP, adaLN folding, and donated-buffer FlowMatch Euler step into `@zimage_denoise_step`) |
| `engine.py` | weight quantization and packing (`--save-safetensors PATH` for `zimage_host`), prompt to image, `tuda_math_step` (the graph's math in XLA) |
| `kernels_cpu.py`, `check_engine.py` | CPU tests (ctest): the kernels through the Mosaic interpreter, the packing and argument list against the reference DiT |
| `compare.py`, `diffusers_ref.py` | the TPU run: TUDA against the XLA bf16 DiT (and diffusers on the CPU) |
| `maxdiffusion_ref.py` | on the TPU, in maxdiffusion's environment: its Z-Image-Turbo DiT on compare.py's noise and sigmas, timed and compared with the XLA bf16 run |

## The step

One graph per step, for every image size: the two token counts (`n` image
plus caption tokens, `n_img` image tokens) are run-time arguments, every
kernel's grid is `?` with a leading `s32[]` extent `ceil(count / rows)`, and
the buffers are sized for a 4608-token bucket (1024 x 1024 with up to 512
caption tokens; 1280 x 768 and 512 x 512 use the same program). Rows past the
count are never computed.

```
x = gemm_embed(latent patches)                         n_img rows
2 noise refiner blocks                                 n_img rows
x = merge_rows(x, caption)                             n rows
30 main blocks                                         n rows
ln_mod, gemm_head                                      n_img rows
```

A block is `rms_mod -> gemm_qkv -> qk_headnorm_rope -> attn -> gemm_o ->
res_norm_mod -> gemm_ff13 (SwiGLU epilogue) -> gemm_ff2 -> res_norm_mod` (the
next block's input norm fused into this block's last residual). Every linear
layer is a W8A8 ConvRot GEMM: a 256-wide Hadamard rotation, int8 activations
with per-token scales, int8 weights with per-channel scales. The time
embedding and adaLN modulation depend only on the step, so the host folds
them into four per-block vectors (`a1 = norm1 * (1 + scale_msa)`,
`gw1 = tanh(gate_msa) * norm2`, and the same for the MLP) and the kernels
take those. The SwiGLU is the GEMM's epilogue (`GM_EPI=3`): w1 and w3 are
interleaved per output block so one tile holds both halves.

## Running it

Build (`ninja -C build zimage_graph`, which runs `build_zimage.sh`), then
`zimage_graph -o build/engine/zimage/zimage_step.stablehlo.mlir`. On a
TPU host, with this directory, `test/tpu/requirements.txt` and that build
directory together in BUNDLE (after installing `test/tpu/requirements.txt` plus
`numpy ml_dtypes pillow safetensors transformers huggingface_hub jinja2`):

```
python3 BUNDLE/compare.py --model Z-Image-Turbo --build BUNDLE/build --out OUT
python3 engine.py --model Z-Image-Turbo --build BUNDLE/build \
    --prompt "..." --out fox.png [--size 1024x1024] [--backend xla]
```

For `--convrot`, build a second directory with the 256-wide rotation
(`ZI_ROT=0 sh engine/zimage/build_zimage.sh DIR`, then `zimage_graph`
built against DIR) and pass it as `--build` (engine.py) or
`--convrot-build` (compare.py).

## Results (TPU v5e-1, jax 0.12.2.dev, libtpu 0.0.55, December 2026)

Prompt: a red fox in a snowy birch forest beside a wooden sign that reads
"TUDA" (39 tokens), seed 42, 8 steps. Top row 1024 x 1024 (shown at half
size), bottom row 512 x 512; left to right: XLA bf16 DiT, TUDA with the
engine's own W8A8, TUDA with Comfy-Org's int8 ConvRot weights.

![fox](results_v5e.jpg)

The table below records the initial build with uniform `1536`-row GEMM blocks
and `ZI_ROT=0` (see the multi-workload tuning subsection below for the current
defaults).

DiT step time (the other parts are the same for all three: text encoder
10.5 ms per prompt, VAE 97 ms at 1024 x 1024, 22 ms at 512 x 512):

| size (tokens) | XLA bf16 | TUDA graph | TUDA step | speed-up |
| --- | --- | --- | --- | --- |
| 1024 x 1024 (4096 + 64) | 855 ms | 271 ms | 272 ms | 3.1x |
| 1280 x 768 (3840 + 64) | | 266 ms | 266 ms | |
| 512 x 512 (1024 + 64) | 93 ms | 80 ms | 81 ms | 1.15x |

"TUDA step" is what the sampler sees: the graph plus the per-step vectors
(time embedding and the folded adaLN, one jitted call, 0.8 ms) and
patchify. The first run had 42 to 48 ms more per step from slicing those
vectors per block on the host; they are now separate outputs of the jitted
call. The graph is the same compiled program for all three sizes, and its
GEMMs run 1536-row blocks, so 1280 x 768 (3904 rows, 3 blocks) costs about
what 1024 x 1024 (4160 rows, 3 blocks) does, and 512 x 512 (1088 rows) runs
one whole 1536-row block: smaller blocks or a second, smaller bucket would
help there.
HBM holds 12.3 GB of bf16 weights for the XLA DiT and 5.7 GB of int8 for
TUDA; the 8-step image at 1024 x 1024 takes 2.2 s of DiT against 6.8 s.

Quality against the XLA bf16 DiT (same noise, text encoder, sampler, VAE):

| | first step, model output rel. err | final latent rel. err | image PSNR |
| --- | --- | --- | --- |
| own W8A8, 1024 x 1024 | 5.8e-2 | 0.146 | 28.7 dB |
| ConvRot, 1024 x 1024 | 8.2e-2 | 0.174 | 27.1 dB |
| own W8A8, 512 x 512 | 6.7e-2 | 0.557 | 16.4 dB |
| ConvRot, 512 x 512 | 3.6e-2 | 0.144 | 28.7 dB |

All four images are clean and spell the sign right. At 512 x 512 the
engine's own quantization (plain amax per channel) moves the trajectory
enough to change the composition (the sign moves), while the ConvRot file
(per-layer clipping chosen by MSE) stays with the bf16 image; at 1024 x 1024
both stay close. The graph against `tuda_math_step` (the same arithmetic in
XLA) is 2.3e-3 after the two refiners and one block and 4 to 6e-2 after all
32: bf16 rounding differences that grow with depth, the same size as the
quantization error, with no wiring error (a wrong row order or rotation gives
O(1), see `check_engine.py`).

### Against maxdiffusion

Of the TPU serving frameworks checked in December 2026, only maxdiffusion
(AI-Hypercomputer, commit 1845c06) runs Z-Image-Turbo: sglang-jax's diffusion
models are Wan 2.1 / 2.2 and FLUX.1-dev, vLLM's TPU backend has no image models, and vllm-omni, which has Z-Image,
has no TPU platform. Its `base_zimage_turbo.yml` runs bf16 weights and
activations with tokamax flash attention and scanned layers. Its
`load_pipeline` puts the bf16 DiT (12.3 GB) and Qwen3-4B (8 GB) on the chip
together, more than a v5e's 16 GB, so `maxdiffusion_ref.py` runs its text
encoder first, frees it, and then loads its DiT and VAE. Same v5e-1, jax
0.12.1, same noise, sigmas and prompt:

| size | maxdiffusion bf16 | TUDA ConvRot | speed-up | maxdiffusion vs XLA bf16: final latent, PSNR |
| --- | --- | --- | --- | --- |
| 1024 x 1024 | 445 ms (8 steps 3.56 s) | 272 ms (2.18 s) | 1.64x | 0.137, 29.6 dB |
| 512 x 512 | 103 ms (0.83 s) | 81 ms (0.65 s) | 1.28x | 0.303, 21.7 dB |

At 512 x 512 the two bf16 implementations differ by more than the ConvRot
int8 graph differs from either XLA run (0.144, 28.7 dB): this size's
8-step trajectory amplifies any rounding change, so the int8 error is within
what bf16 implementations already disagree by. maxdiffusion's text encoder
takes 27 ms per prompt because it pads the prompt to 512 tokens. This
engine's `zimage_ref.text_encode` runs the prompt's own 39 tokens in 10.5 ms,
close to reading the 8 GB of weights once at the v5e's 819 GB/s; padded to 512
it takes 25.7 ms, the same as maxdiffusion. (An earlier figure of 191 ms came
from timing one call; the engine now reports the median of five.)

### Butterfly rotation (`ZI_ROT=1`, the default)

`compiler/tuda-evolve` found that the 256-wide Sylvester rotation in
`w8a8_convrot_gemm_kernel.cpp` runs faster as two 128 x 128 matmuls and an
add/subtract (`GM_ROT=1`; H256 = [[H128, H128], [H128, -H128]] / 16), with the
same bits. `build_zimage.sh` builds all six GEMMs that way unless `ZI_ROT=0`.
Against a `ZI_ROT=0` build on the same v5e-1, the same packed weights, alternating rounds
(`results_rot_v5e.jsonl`):

| GEMM (K -> N) | 1024 x 1024 (4160 rows) | 512 x 512 (1088 rows) |
| --- | --- | --- |
| qkv (3840 -> 11520) | 1.162 -> 1.135 ms (-2.3%) | 0.420 -> 0.412 (-2.1%) |
| o (3840 -> 3840) | 0.465 -> 0.438 (-5.8%) | 0.185 -> 0.176 (-4.8%) |
| ff13 (3840 -> 2 x 10240, SwiGLU) | 2.312 -> 2.279 (-1.4%) | 0.813 -> 0.802 (-1.4%) |
| ff2 (10240 -> 3840) | 1.259 -> 1.171 (-7.0%) | 0.448 -> 0.420 (-6.3%) |
| embed, head | within noise | within noise |

The whole step (`compare.py`, own W8A8 weights): 1024 x 1024 271.8 -> 266.4
ms (-2.0%, 8 steps 2.18 -> 2.14 s), 512 x 512 81.1 -> 79.2 ms (-2.4%). Every
step's latent and both images are identical to the 256-wide build, and
against the XLA bf16 DiT it gives the numbers in the quality table above
(first step 5.8e-2 / 6.7e-2, final latent 0.146 / 0.557, PSNR 28.7 / 16.4
dB). That comparison needs `torch` in the venv: `initial_noise` falls back to
numpy noise without it, and the saved XLA run used torch's.

The gain is the rotation's share of each GEMM, so it is largest where K is
large and N small (ff2) and small where the int8 matmul dominates (ff13). It
holds only for the Sylvester matrix: `--convrot` uses the regular-Hadamard
rotation, so it needs a `ZI_ROT=0` build (`engine.py` refuses a butterfly
build there, and `compare.py --convrot` takes that build as
`--convrot-build`). The ConvRot timings in this README are 256-wide.

### Multi-workload tuning (the current defaults)

`build_zimage.sh` now defaults to the configuration found by
`compiler/tuda-tune/auto_tune.py` using `compiler/tuda-tune/specs/zimage.json`
(`--workload` across `n = 4160` and `n = 1088` with interleaved finals;
`TUDA_TUNE_DB` and `TUDA_TUNE_DEVICE` are also supported):

- `ZI_BS=256`, `FA_BK=1152`
- `GQ_BM=384, GQ_BN=1280`, `GO_BM=1152, GO_BN=1280`
- `GF_BM=384, GF_BN=2048` (`gemm_ff13`: `2.28 -> 1.83 ms` at 4160 rows, `0.80 -> 0.53 ms` at 1088 rows)
- `G2_BM=384, G2_BN=384, G2_NBUF=2` (`gemm_ff2`: `1.17 -> 1.07 ms` at 4160 rows, `0.42 -> 0.31 ms` at 1088 rows)

With `ZI_ROT=1` on the same v5e-1, the full 32-layer step runs in:

| size (tokens) | TUDA step | vs XLA bf16 (855 / 93 ms) | vs maxdiffusion bf16 (445 / 103 ms) |
| --- | ---: | ---: | ---: |
| 1024 x 1024 (4096 + 64) | **247.7 ms** | **3.45x** | **1.80x** |
| 512 x 512 (1024 + 64) | **61.1 ms** | **1.52x** | **1.69x** |

Outputs are bitwise identical (`exact=True`) to the 1536-row `ZI_ROT=1` build,
and PJRT/XLA graph compile time drops from `13.4 s` to **`4.1 s`** (`3.3x` faster).

### The ConvRot int8 checkpoint

`Comfy-Org/z_image_turbo`, `split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors`
(6.2 GB, sha256 be517ebd...358635, the model's Apache-2.0 license) stores
each block's linear layers as `weight` int8 [N, K] with `weight_scale` f32
[N, 1], format tag `{"format": "int8_tensorwise", "convrot": true,
"convrot_groupsize": 256}`: the engine's own layout. The rotation differs:
each 256-group of K is multiplied by the 4th Kronecker power of the regular
Hadamard matrix [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] / 16 (found by
least squares against the original weights: every sign matches), not the
Sylvester one. The graph takes the rotation as an argument, so
`engine.py --convrot FILE` passes that matrix and loads the file's int8
weights as they are (the patch embedding and head, kept f32 in the file, are
quantized with the same rotation). It also reads 6.2 GB instead of the
24.6 GB f32 checkpoint.

### Streamed residual-RMSNorm fusion (`ZI_FUSE_RES=1`) and `zimage_host`

`ZI_FUSE_RES=1 sh engine/zimage/build_zimage.sh DIR` builds
`gemm_o_res_mod`, `gemm_ff2_res_mod`, and `gemm_ff2_res` from
`../w8a8_convrot_gemm_kernel.cpp` (`GM_ZIMAGE_RES=1|2`, defaults `GO_BM=384,
GO_BN=640, GO_NBUF=2` and `G2_BM=384, G2_BN=384, G2_NBUF=2`), fusing the sandwich
RMSNorm + residual and next-block norm modulation directly into the GEMMs'
epilogue with the exact `bf16` rounding order. The graph keeps the same input
signature and drops from `262` custom calls to **`198`** (`zimage_graph_fused`,
verified numerically in `test_tuda_evolve.py::test_zimage_res_fusion_sim`).

For zero-Python / zero-JAX inference of the DiT denoising loop, export packed
weights with `engine.py --save-safetensors packed.safetensors` (uses the
dependency-free `zimage_ref.write_safetensors`) and run `zimage_host` (or
`zimage_host_fused`):

```sh
build/engine/zimage_host --weights packed.safetensors --out latent.safetensors \
    [--inputs cond.safetensors] [--plugin /path/to/libtpu.so] [--cache DIR] \
    [--size 1024x1024] [--steps 8] [--seed 42]
```

`zimage_host` computes the sinusoidal timestep embedding, 2-layer MLP, batched
adaLN folding, all TUDA kernels, and the donated-buffer in-place FlowMatch
Euler update (`tf.aliasing_output = 0`, valid 64 patch columns sliced and
`64..255` zero-padded) inside one `@zimage_denoise_step` StableHLO executable
cached with `CompileCached`. The Qwen3 text encoder and Flux VAE remain
external.

Measured on TPU v5e-1 (`libtpu_lts_20261215_a_RC01`, full 32-block 6B model,
`5.93 GB` `packed.safetensors`, `GO_BN=640` chosen from fused microbench where
`gemm_o_res_mod` beat unfused `gemm_o + res_norm_mod` by `+6.7%` at 4160 rows and
`+23.4%` at 1088 rows, and `gemm_ff2_res_mod` beat unfused by `+2.8%` / `+6.1%`):

| runner (32 blocks, TPU v5e-1) | calls | compile | cache load | 1024×1024 | 512×512 | 4-step vs JAX `rel_l2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `zimage_graph` (interleaved) | 262 | 3.51 s | — | 243.55 ms | 60.73 ms | baseline |
| `zimage_graph_fused` (`GO_BN=1280`) | 198 | 3.11 s | — | 243.06 ms | 59.55 ms | `4.0e-2` / `5.1e-2` (1-step) |
| `zimage_graph_fused` (`GO_BN=640`) | 198 | 3.16 s | — | **241.44 ms** | **58.97 ms** | `4.0e-2` / `5.0e-2` (1-step) |
| `zimage_host` (pure C++, 8-step med.) | 262 | 4.32 s | 55–60 ms | 243.29 ms | 60.60 ms | `1.07e-2` / `1.11e-2` |
| `zimage_host_fused` (pure C++, 8-step med.) | 198 | 3.92 s | 52–53 ms | **241.67 ms** | **59.38 ms** | `1.07e-2` (1024) |

Every pure-C++ run confirmed `donated=yes same_memory=yes` on step 0 and reused
a single cached executable across `512×512` and `1024×1024`. (A pre-existing
input-order bug swapping `w2, s2` and `w13, s13` in `zimage_graph.cpp` relative
to `engine.LAYER_NAMES` was also fixed.)

`build_zimage.sh` now supports `TUDA_DEVICE=v5e|v6e` (auto-selecting `v6e` when
`TUDA_TUNE_DEVICE="TPU v6 lite"`), `FA_T` / `FA_ONES` / `FA_NKC` passthrough
for `attn` (hardware-verified with NaN-poisoned tail rows on TPU v5e-1:
`err_4160 = 1.72e-4 .. 1.87e-4`, `err_1088 = 2.57e-4 .. 3.10e-4`, with
`FA_T=1, FA_NKC=2` lowering `n=1088` latency from `0.465` to `0.448 ms`), and
`tuda-cc --tune-default` fallbacks for `TUDA_TUNE_DB`. All `TUDA_DEVICE=v6e`
variants (`zimage_graph` 262 calls, `TUDA_TUNE_DB=tune/tpu_v6e.json`,
`zimage_graph_fused` 198 calls, `zimage_host`, `zimage_host_fused`) lower and
parse cleanly as StableHLO; v6e hardware re-tuning/timing is pending a live
Trillium host.
