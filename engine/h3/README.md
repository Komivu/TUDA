# MiniMax H3 Inference Engine on TUDA

An example application. It is not part of the compiler or the SDK, and nothing in them
depends on it.

Standalone inference for the MiniMax H3 diffusion transformer on one TPU, for
ComfyUI's pruned INT8 ConvRot checkpoints. "Swap" in class names, function
names and help texts is this project's name for the reference-to-video task (Ref2VA).

> **Model license.** TUDA contains no H3 weights, and its Apache-2.0 license does
> not cover them. They are under the
> [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
> As of 2026-12-22 that license **excludes the European Union, the United Kingdom,
> South Korea and the United States**, also for using outputs, and it has extra
> terms for commercial products. Read it before you download or run the model.

## Architecture Highlights

- **Asymmetric widths**: residual stream `C = 5376` (`21 * 256`), attention
  inner width `A = 56 * 128 = 7168` (`28 * 256`), `qkv = 21504`, SwiGLU MLP
  `F = 14336` (`2 * F = 28672`), `50` DiT blocks + `2` token-refiner blocks.
- **Per-token multi-modality AdaLN**: `3` modalities (`video=0`, `text=1`,
  `audio=2`) × `4` unique timesteps (`[t_vid, t_aud, t_cond_vid, t_cond_aud]`)
  = `12` modulation rows per block, raw gates (no `tanh`), RMSNorm `eps = 1e-5`.
- **Partial 3-axis split-half RoPE**: `rotary_dim = 96` out of `128`
  (`[0:48]` paired with `[48:96]`, `[96:128]` passed through untouched).
- **ComfyUI INT8 ConvRot checkpoints**: uses the regular 256-wide Hadamard
  (`GM_ROT=0`), pruned `adaln_t_table` (`[1025, 8]`), `[Q_all, K_all, V_all]`,
  and `[gate, up]` interleaved by `ff13_block` for `GM_EPI=3` SwiGLU.
- **Single-chip HBM streaming (zero-Python C++ or Python)**: primary executable
  is a bucketed `@h3_block` (`1024`, `oct8`, `oct16` row policies) executed 50
  times with `--resident` blocks pinned in HBM (default `0` on v5e-1) and
  overlapped `pread()` and batched device uploads (avoiding random 4 KB mmap
  page-fault stalls on slow overlayfs / network disks). `tuda-engine h3` reads
  raw ComfyUI checkpoints directly (interleaving `fc1` on the fly) as well as
  pre-packed `.safetensors`, and runs **device-side routed attention** (proxy
  aggregation + top-k route table construction inside StableHLO with zero host
  round-trip). Multi-block `@h3_step` is available via `--graph-kind step --layers N`.

## Files

| File | Description |
|---|---|
| `routing.h` | StableHLO route selection and 64-key summaries, with Q/K/V masked before pooling and dot products |
| `routing_test.cpp`, `routing_test.py` | CPU XLA test of the actual router, independent of libtpu |
| `h3_kernels.cpp` | `h3_rms_mod`, `h3_gated_res_mod`, `h3_gated_res`, `h3_qk_norm_rope` |
| `build_h3.sh` | Compiles all 9 H3 block kernels via `engine/resolve_config.py --target h3` |
| `h3_ref.py` | Pure-NumPy H3 Swap config, safetensors pread/mmap reader & writer, geometry, RoPE, reference math |
| `engine.py` | Optional Python/JAX driver (`TudaH3Blocks`, `TudaH3SwapEngine`, `--save-safetensors`, `--smoke`, `--replay-dump`) |
| `check_h3.py` | Pure-NumPy CPU test suite (header detect, RoPE, modulation, parity, swap anchors) |
| `kernels_cpu.py` | Mosaic simulator CPU test for `h3_kernels.cpp` (when MLIR/ClangIR enabled) |

## Quick Usage

The weights are `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`
(21 GB) from [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3).
No input file is published and no converter is included: build `inputs.safetensors`
from the [input contract](#input-contract). The smoke runs in step 3 and
[`test/tpu/h3_smoke.py`](../../test/tpu/h3_smoke.py) need neither file.

```sh
# 1. Compile a standalone bundle ahead of time (optional: --jit builds on demand)
H3_SELF_ATTN=routed sh engine/h3/build_h3.sh build/h3_bundle
build/engine/tuda-engine h3 --bundle build/h3_bundle --self-attn routed --print-mlir

# 2. Pure-C++ zero-Python deployment on TPU (direct raw ComfyUI checkpoint,
#    varlen / dense / device-side routed attention, async pread streaming)
TUDA_PJRT_PLUGIN=/path/to/libtpu.so build/engine/tuda-engine h3 \
  --bundle build/h3_bundle --weights minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --inputs inputs.safetensors --out out.safetensors \
  --self-attn routed --kv-ratio 0.33 --resident 0

# 3. CPU reference tests & smoke run (NumPy only)
python3 engine/h3/check_h3.py
python3 engine/h3/engine.py --smoke --backend numpy --steps 3

# 4. Optional Python driver (supports varlen, dense, and device-side routed attention)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 JAX_PLATFORMS=tpu python3 engine/h3/engine.py \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --inputs inputs.safetensors --out out.safetensors --attention routed
```

### Input contract

The C++ denoiser expects a pruned checkpoint with `adaln_t_table` and
precomputed `refined_text`. It outputs updated latent rows, not encoded media.
Use one bucket for the whole packed sequence. Provide `token_tags`, distinct
in-range `text_positions` and `video_positions`, `video_rows` and one
`video_update_mask` entry per video row. Include the corresponding three audio
arrays together if there is audio. Supply either `position_ids` (three values
per token) or `cos_t` and `sin_t` (128 per token). For a custom routing policy,
`protected_kv` must contain one flag per compiled KV tile. The default protects
non-video tokens and the live tail; pass the explicit flags for still references.

`--graph-kind step` is for graph inspection and benchmarking. By default, weight
streaming runs the one-block graph repeatedly. Python's routed policy can keep dense edge
layers and fall back to varlen on short sequences; the C++ routed bundle uses
the selected kernel for every layer. Match these settings before comparing
quality. `--backend xla` in the Python CLI is for the unquantized smoke
reference, not a checkpoint runner.

### Grouping resident layers

The C++ engine runs the block stack as an [execution plan](../../docs/tuda-plan.md).

For C++ weight inference, `--resident R --group-layers G` compiles a graph
for G consecutive resident blocks. This is different from benchmarking the
whole step graph: the working set of resident weights is still R blocks.
For example, 50 layers with `--resident 20 --group-layers 4` use 5 grouped
launches plus 30 streamed launches per step, instead of 50. A partial
resident group also uses the single-block graph. All blocks in a group keep
their distinct weights and the output of each block feeds the next.

The default G=1 preserves the old schedule. A larger G must fit in the
resident prefix. Larger graphs can increase compile time, temporary memory,
and cache size. A fully streamed run has no resident layers to group.
`--inflight N` (default 1) queues up to N dependent dispatches without a host
wait in between. It also applies to streamed layers, and N queued blocks plus
the prefetched blocks then hold their weights in HBM. Outputs are unchanged.
`test/tpu/h3_smoke.py` checks grouping for G=2 and queues of 2, resident and
streamed, against the single-block baseline, including a warm
executable-cache load.

`--tune-plan` in place of `--out` measures group sizes and queue depths on the
first step's inputs and prints the comparison as JSON. On the full
checkpoint neither grouping nor queueing changed the time by more than 5%.

### Loading streamed layers in parallel

`--prefetch N` (default 4) reads and uploads N streamed blocks at once. At 4096
rows a block takes far longer to load than to run, so this is the setting that
matters. Ref2VA INT8 checkpoint, 3776 live rows, varlen, v5e-1, 2026-12-22, full
denoising steps with the weights in the page cache:

| `--resident` | `--prefetch` | Step | 50-block stack | Peak HBM |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 3.26 s | 3.11 s | 0.46 GiB |
| 0 | 4 | **2.17 s** | 2.02 s | 1.55 GiB |
| 20 | 1 | 2.25 s | 2.10 s | 7.71 GiB |
| 20 | 4 | **1.54 s** | 1.39 s | 8.79 GiB |
| 34 | 1 | 1.61 s | 1.46 s | 12.8 GiB |
| 34 | 4 | **1.18 s** | 1.03 s | 13.9 GiB |

All rows produce the same output bytes. Each unit of prefetch costs one block
(about 0.37 GiB) of HBM and one host staging buffer. If `--resident` already
fills the device, lower one of the two; `--prefetch 1` is the earlier schedule.
At 32768 rows the attention dominates and prefetching gains nothing. The inputs
were noise latents and random prompt embeddings, so this says nothing about
output quality.

## Performance on Google TPU v5e-1

**Historical results.** The routing graph has since changed to mask unused
rows before building proxies. The CPU regression checks the router, not device
performance. Remeasure before extrapolating to a new release. Routed attention
is approximate and should be evaluated against dense attention for quality.
The inputs are not published, and no record says which checkpoint file was used.

The "JAX port" numbers come from an unpublished H3 port to `sglang-jax`. The
upstream project has no H3 model, so you cannot reproduce them from public code.

Measured on a single **TPU v5e-1** (`libtpu 0.0.55`, `tune/tpu_v5e.json`, `ff13_block=256`).

### Tuned Kernel Highlights (`tune/tpu_v5e.json`)

Search again with `python3 compiler/tuda-tune/auto_tune.py build engine/h3/tune.json -o DIR`, then
`auto_tune.py run DIR --db DB` on the TPU.

| Kernel | Shape / Mode | Tuned Config | Latency | Throughput |
|---|---|---|---:|---:|
| `gemm_qkv` | `4096×5376 · 5376×21504` | `BM=1024, BN=1024, KC=5376, NBUF=0` | **2.56 ms** | ~368 TOPS |
| `gemm_o` | `4096×7168 · 7168×5376` | `BM=1024, BN=768, KC=7168, NBUF=3` | **0.98 ms** | ~323 TOPS |
| `gemm_ff13` (SwiGLU, `EPI=3`) | `4096×5376 · 5376×28672` | `BM=1024, BN=256, KC=5376, NBUF=4` | **3.57 ms** | ~354 TOPS |
| `gemm_ff2` | `4096×14336 · 14336×5376` | `BM=512, BN=384, KC=14336, NBUF=3` | **1.93 ms** | ~328 TOPS |
| `varlen_flash_attention` (`H=56`) | `S=4096` / `S=32768` | `BQ=2048, BK=512, EXP2=0, ONES=0` | **4.08 ms** / **207.4 ms** | — |
| `routed_flash_attention` (`H=56, ratio=0.33`) | `S=4096` / `S=32768` | `BQ=2048, BK=512, EXP2=1, ONES=0` | **2.37 ms** / **69.1 ms** | — |
| `h3_rms_mod` | `S=4096, C=5376, H=56` | `H3_BS=256` | **0.50 ms** | — |

### Pure-C++ `tuda-engine h3 --bench` (per block, HBM-resident, median of 5)

In `routed` mode, sub-block affinity pooling, top-k route compaction, and 64-key
weighted proxy summaries all execute on-device inside StableHLO right after
`h3_qk_norm_rope` (zero host round-trip).

| Bucket `S` (live tokens) | `varlen` | `dense` | `routed` (`ratio=0.33`, device-side) | JAX port (unpublished) |
|---|---:|---:|---:|---:|
| `4,096` (`1,120`) | **6.37 ms** | — | — | — |
| `4,096` (`4,096`) | **15.04 ms** | **14.14 ms** | **15.28 ms** | — |
| `32,768` (`32,024`) | **292.79 ms** (1.13×) | **263.27 ms** (1.26×) | **170.05 ms** (**1.95×**) | 332.04 ms |
| `49,152` (`48,421`) | **592.46 ms** (1.04×) | **525.92 ms** (1.18×) | **352.60 ms** (**1.76×**) | 618.87 ms |
| `73,728` (`72,288`) | **1,223.65 ms** (1.01×) | — | **623.96 ms** (**1.99×**) | 1,241.8 ms |

At `S=73,728` (`H=56`), `resolve_config.py` and `tuda-engine` account for
libtpu's `(8, 128)` tile padding on 3D `SmemRef[H, NQ, NK]` and automatically
select `RFA_BQ=3072, RFA_BK=1024` (688 KB padded SMEM).

### Fewer heads per routed call

`H3_ROUTE_HEADS=14 H3_SELF_ATTN=routed sh engine/h3/build_h3.sh OUT` builds the
routed kernel for 14 heads, and the block graph calls it once per head group. The
route table in SMEM shrinks with the head count. With all 56 heads, buckets from
81,920 rows need a 4096-row query tile, which the compiler rejects. The default is
all heads, and only `build_h3.sh` bundles support the setting, not the C++
`--jit` path. Real weights, block 25, routed, v5e-1, libtpu 0.0.55, 2026-12-22:

| Live rows | 56 heads per call | 14 heads per call |
|---:|---:|---:|
| 38,867 | 289.5 ms | **262.5 ms** |
| 52,382 | 470.6 ms | **409.1 ms** |
| 72,288 | 735.4 ms | **670.1 ms** |

### 50-Block Single-Chip HBM Streaming (21 GB Raw INT8 ConvRot Checkpoint)

#### Pure-C++ Zero-Python `tuda-engine h3` (direct raw checkpoint, parallel `pread()` + `FromHostBatch` + reusable staging buffer)

| Workload | Mode | 50-block stack | Per block | Full step (incl. host edge proj) | Cache load |
|---|---|---:|---:|---:|---:|
| `S=4,096` (`1,085` live) | `varlen`, `resident=20` | **1,824 ms** | **36.5 ms/blk** | **1,885 ms** | 29.5 ms |
| `S=4,096` (`1,085` live) | `varlen`, `resident=0` | **2,961 ms** | **59.2 ms/blk** | **3,023 ms** | 29.8 ms |
| `S=4,096` (`1,085` live) | `routed`, `resident=0` | **2,948 ms** | **59.0 ms/blk** | **3,012 ms** | 36.6 ms |
| `S=32,768` (`29,969` live) | `varlen`, `resident=0` | **13.30 s** | **265.9 ms/blk** | **15.29 s** | 32.6 ms |
| `S=32,768` (`29,969` live) | `routed`, `resident=0` | **8.70 s** | **174.0 ms/blk** | **10.74 s** | 46.8 ms |

At `S=32,768` `routed` (`resident=0`), the 21 GB raw checkpoint run delivered a **1.53×** 50-block stack speedup (**1.42×**
full-step speedup) over `varlen` with bitwise-exact parity across overlap and
non-overlap execution.

#### Python `engine.py` Steady-State RAM-Cached Streaming (`S=4,096`, `1,120` live, `varlen`)

| Mode | Steady 50-block | Per block | vs JAX port, eager |
|---|---:|---:|---:|
| `resident=20` | **1,169.8 ms** | **23.40 ms/blk** | **3.43×** |
| `resident=0` (2-worker async prefetch) | **1,544.2 ms** | **30.88 ms/blk** | **2.60×** |
| JAX port (unpublished), eager | 4,013.2 ms | 80.3 ms/blk | 1.00× |
