# Example engines: DiT kernels and models

Whole models built from TUDA kernels, to show how and to test the compiler on real
work. They are examples and not part of the [SDK](../README.md#what-is-in-this-repository).
Build `tuda-engine` with the [host build](../docs/building.md#host-build-runtime-packer-engines).
Model weights are not included and have their own licenses.

| Model | Workload, one chip | TPU v5e | TPU v6e | Baseline |
| --- | --- | ---: | ---: | --- |
| [Wan DiT block](block/README.md), W8A8 | 4096 tokens | 5.09 ms (fused), 5.14 ms | 2.16 ms | maxdiffusion, v5e: 8.76 ms bf16, 6.20 ms int8; v6e: 3.51 ms, 2.78 ms |
| [Wan2.2 TI2V-5B](model/README.md), W8A8 | one denoising step | 167.6 ms | – | maxdiffusion: 265.5 ms bf16, 207.7 ms int8 |
| [Z-Image-Turbo](zimage/README.md), W8A8 | one step at 1024² / 512² | 241.7 / 59.4 ms | – | bf16: maxdiffusion 445 / 103 ms, XLA 855 / 93 ms |
| [MiniMax H3](h3/README.md), INT8 | one step, 1,085 tokens, all layers streamed | 2.17 s | – | none; 3.26 s when loading one layer at a time |

**These are older measurements**, not of the current revision, and the baselines use
other precisions. Wan ran with random weights and without text encoder, sampler and VAE.
The W8A8 images of Z-Image reach 28.7 dB PSNR against bf16 at 1024², but only 16.4 dB at
512², where the composition changes. There are no raw logs for the Wan block at 5.09 and
5.14 ms, the Z-Image steps and H3.

# DiT kernels on a TPU v5e and a v6e

Three kernels that a diffusion transformer block (MOSS-Image and other DiTs
with 24 heads of 128) spends most of its time in, written in TUDA and timed
on one TPU v5e chip against the Pallas kernels that JAX projects ship; the
same on a v6e (Trillium) at the end.

The unified standalone C++17 binary **`tuda-engine`** ([tuda_engine.cpp](tuda_engine.cpp))
runs `zimage`, `dit-block`, `wan`, `h3`, and standalone `attn` (`--kind dense|int8|int8_pv|varlen|routed|nabla|dual-cross|rope-half`)
from either a precompiled `--bundle DIR` (zero compiler/Python dependencies at
runtime) or dynamic `--jit` compilation with `tune_db` lookup and optional
`--autotune miss`. `dit-block` and `wan` also accept `--self-attn dense|varlen`
and `--dual-cross` (plus `--img-len` / `--max-seqs`). See also
[resolve_config.py](resolve_config.py) and [jit.py](jit.py) (`compile_attention_kernel`).

| file | kernel |
|---|---|
| `flash_attention_dit_kernel.cpp` | non-causal flash attention, bf16, head dim 128 |
| `int8_flash_attention_kernel.cpp` | INT8 flash attention (`IFA_QPV=0` INT8 QK + BF16 PV, `IFA_QPV=1` INT8 QK + zero-point-compensated INT8 PV, `IFA_LIVE=1` tail masking, `IFA_DYN=1` dynamic grid) plus `int8_quantize_rows` |
| `varlen_flash_attention_kernel.cpp` | packed variable-length flash attention (`cu_seqlens`, `num_seqs`, optional `VFA_CAUSAL=1`, double-buffered KV DMAs, unaligned sequence boundary masking) |
| `routed_flash_attention_kernel.cpp` | routed sparse flash attention with compact `[H, NQ, NK]` SMEM route table, double-buffered KV DMAs, and unified proxy softmax (`RFA_PROXY=1`) |
| `dit_attention_aux_kernel.cpp` | `rope_half` half-split RoPE (tables reused across heads) and `dual_cross_attention` fused text + image cross-attention |
| `nabla_flash_attention_kernel.cpp` | NABLA dynamic block-sparse flash attention (`head_dim=64/128/256`) with compact `[B, H, NB, NB]` SMEM route table and double-buffered KV DMAs |
| `w8a8_convrot_gemm_kernel.cpp` | W8A8 GEMM with ConvRot: a 256-wide Hadamard rotation of the activations, per-token int8 activations, per-channel int8 weights, int8 x int8 -> int32 on the MXU |
| `fused_ops_kernel.cpp` | `qk_rmsnorm_rope`: RMSNorm over the hidden size, rotary embedding and the `[S, H*D] -> [H, S, D]` transpose in one pass; `residual_adaln`: gated residual add and the adaLN modulation of the next LayerNorm |

`engine/bench/compare_sglang_jax.py` times these kernels next to other
implementations. Upstream `sglang-jax` provides a baseline for the varlen suite
only, and dense is compared with `jax.nn.dot_product_attention`. The INT8, routed,
NABLA, dual cross-attention and half-split RoPE baselines come from an unpublished
branch; without it the script times TUDA alone and says so. The tuning search spaces live in
`compiler/tuda-tune/specs/fa_advanced.json`.

`block/` strings these kernels (with bias, GELU and gated-residual
epilogues on the GEMM) and a few small ones into a whole transformer block,
13 kernels in one `tuda::runtime::Graph` program: 5.14 ms on the v5e (5.09 ms
with `DB_FUSE_Q2_RMS=1`; 5.28 ms before the butterfly rotation and whole-tile
norm/RoPE) against 8.76 ms for maxdiffusion's `WanTransformerBlock` in bf16 and
6.20 ms with its qwix int8 (block/README.md). `model/` stacks 30 such blocks with the patch
embedding and output head into the whole Wan2.2 TI2V-5B transformer, 393
kernels in one program: one denoising step in 167.6 ms against 265.5 ms for
maxdiffusion's `WanModel` in bf16 and 207.7 ms in int8 (model/README.md).
`zimage/` is a small text-to-image engine for Z-Image-Turbo (6B, Apache-2.0)
with the whole denoising step as one TUDA program (262 kernels, run-time
token counts, a SwiGLU epilogue on the GEMM): 248 ms per step at
1024 x 1024 and 61 ms at 512 x 512 on the v5e with the engine's own W8A8
weights, against 855 ms and 93 ms for the bf16 DiT in XLA. ComfyUI's int8 ConvRot
checkpoint needs the slower 256-wide rotation; it ran in 272 ms and 81 ms
(zimage/README.md).
`h3/` is a standalone MiniMax H3 inference engine (`tuda-engine h3` and
`engine/h3/engine.py`) with asymmetric widths (`C=5376`, `A=56*128=7168`,
`F=14336`), 12-row multi-modality AdaLN, partial split-half RoPE
(`rotary_dim=96`), regular-Hadamard ConvRot weights (`GM_ROT=0`), and
pluggable `varlen`/`routed`/`dense` self-attention (h3/README.md).

## Online tuning

The C++ engine has three JIT policies. `off` ignores the DB, `db` (default)
uses matches and falls back to presets, and `miss` runs the Python tuner on
the target for missing searchable configurations. For example, from a full
compiler build on a **v5e TPU VM** with [the TPU dependencies](../test/tpu/requirements.txt):

```sh
mkdir -p build/local-tuning
build/engine/tuda-engine attn --kind dense --bucket 4096 --heads 24 \
  --jit --device v5e --tune-device 'TPU v5 lite' --autotune miss \
  --tune-db build/local-tuning/my-v5e.json --cache build/local-tuning \
  --bench --plugin /path/to/libtpu.so
```

This performs real device work. Use a dedicated writable DB. Without a path,
`miss` uses `jit_tune_db.json` in the JIT cache. Set `TUDA_PYTHON` to the
interpreter containing JAX if it is not `python3`. AOT `--bundle` requires
neither the tuner nor the compiler. `--bench` measures synthetic inputs;
`--weights` inference is a separate action.

Problem defines are fixed. Search knobs and their derived grid extents are
fallbacks, not explicit `-D` overrides. Rebuild old bundles and remeasure
specialized attention entries: previous random integer inputs were not valid
sequence offsets or route indices. The tuner now uses monotonic packed
lengths and sorted, approximately half-density sparse routes. For a static-head
varlen problem, `--workload 'packed:3001,1=3'` on **build** measures three
sequences with 3001 active rows. Change the operand shapes to explore a
different blocked ABI (routed/NABLA or INT8 QPV). FF13 weights and scales must
use the selected output interleave block. Do not reuse a packed checkpoint
with a different `ff13_block`.

The tuning check compares candidates against a reference **configuration**;
it does not certify model quality. Confirm winners against independent math
and benchmark again with representative requests. Historical timings below
are not a validation of the new search inputs.

## Reproducing

```sh
ninja -C build
engine/bench/build_tuda.sh /tmp/dit          # every block size timed below
# on the TPU host, with sgl-project/sglang-jax, AI-Hypercomputer/maxdiffusion and
# openxla/tokamax checked out in REF (the commits measured below were not recorded):
python3 engine/bench/bench_fa.py    /tmp/dit/fa    REF fa.json
python3 engine/bench/bench_gemm.py  /tmp/dit/gemm  REF gemm.json
python3 engine/bench/bench_fused.py /tmp/dit/fused REF fused.json
```

`tune/tpu_v5e.json` was made with `compiler/tuda-tune/tuda_tune.py` as the main
README describes (build, run on the TPU, pick); `tuda-cc --tune-db
tune/tpu_v5e.json --tune-device 'TPU v5 lite'` compiles these kernels with the
tuned blocks. The graph build scripts (`block/build_block.sh`,
`zimage/build_zimage.sh`) also accept `TUDA_TUNE_DB` and `TUDA_TUNE_DEVICE`
(using `--tune-kernel` for renamed graph kernels), and
`compiler/tuda-tune/auto_tune.py` drives multi-kernel tuning end to end from
`compiler/tuda-tune/specs/`.

The scripts load the TUDA StableHLO files straight into the PJRT client, sweep
the block sizes of every implementation, check each result against an f32
reference and keep the best of 3 x 30 runs (wall clock, inputs passed as jit
arguments so nothing is constant-folded). tokamax is loaded from its source
files (its package imports need qwix, jaxtyping and einshape); sglang-jax's
quantized matmul has no tuned block sizes for v5e, so its block sizes are
swept too.

## Results (TPU v5e-1, jax 0.11.2, libtpu 0.0.50, December 2026)

Peaks for reference: bf16 197 TF/s, int8 394 TOPS, HBM 819 GB/s.

### Flash attention, B=1, H=24, D=128, bf16

| implementation | S=4096 | S=4608 |
|---|---|---|
| **TUDA** | **1.31 ms, 157 TF/s** (2048 x 1024) | **1.66 ms, 157 TF/s** (1536 x 1536) |
| tokamax splash | 1.34 ms (1024 x 2048) | 1.68 ms (1536 x 1536) |
| maxdiffusion custom splash | 1.39 ms (2048 x 1024) | 1.71 ms (2304 x 1536) |
| jax splash attention | 1.40 ms | 1.79 ms |
| jax Pallas flash_attention | 1.42 ms | 1.87 ms |
| sglang-jax flash attention (its own tuned blocks) | 1.59 ms | 2.01 ms |
| XLA (`jax.nn.dot_product_attention`) | 11.7 ms | 15.1 ms |

Block sizes are q x kv; every implementation was swept over the sizes that
divide S. Max abs error against f32 is 8e-4 for TUDA (1.7e-3 to 2.4e-3 for
maxdiffusion, which works in base 2).

### W8A8 ConvRot GEMM, M=4096 tokens

Time for the whole layer: rotation, activation quantization, int8 GEMM,
dequantization to bf16.

| implementation | 4096x3072 · 3072x3072 | 4096x3072 · 3072x12288 | 4096x12288 · 12288x3072 |
|---|---|---|---|
| **TUDA**, tuned by tuda-tune | **0.281 ms, 275 TOPS** | **0.876 ms, 353 TOPS** | **1.069 ms, 289 TOPS** |
| TUDA, hand-picked blocks | 0.280 ms | 0.878 ms | 1.141 ms |
| Pallas, same algorithm | 0.280 ms | 0.878 ms | 1.121 ms |
| sglang-jax quantized matmul + XLA rotation | 0.327 ms | 0.925 ms | 1.401 ms |
| XLA, ConvRot | 0.351 ms | 0.947 ms | 1.664 ms |
| XLA, W8A8 without rotation | 0.301 ms | 0.897 ms | 1.075 ms |
| XLA, bf16 | 0.412 ms | 1.629 ms | 1.620 ms |

TUDA's output is bit-identical to the XLA ConvRot version (it rounds to even,
like `jnp.round`). With outlier channels in the activations the rotation
brings the relative error from 7.7% (plain W8A8) to 1.3%; sglang-jax's
kernel quantizes in its own way and lands at 2.0%. On the 12288-deep shape
the tuned kernel is 5% ahead of Pallas: it takes the whole K in one chunk
(`GM_KC=12288`, which fits clang's vector size limit only with 512-wide
blocks) and streams the weights with its own DMA loop (`GM_NBUF`, below).

### Tuning (`tune/tpu_v5e.json`)

Both kernels declare their block sizes with `TUDA_TUNABLE` (and the GEMM its
K chunk and weight buffering), and `compiler/tuda-tune` timed every valid
combination on the v5e: 16 and 35 for flash attention, 123, 159 and 95 for the
three GEMM shapes (20 more failed in the TPU compiler with RESOURCE_EXHAUSTED,
and tuda-cc already rejects tiles over clang's vector size limit). Every GEMM
candidate gave a bit-identical result, and every flash attention candidate
matched within 1e-3. All five problems took 28 minutes on one VM, most of it
the XLA compile of large GEMM tiles.

| problem | tuned | time | hand-picked before | source default |
|---|---|---|---|---|
| flash attention S=4096 | 2048 x 1024 | 1.313 ms | 1.313 ms (2048 x 1024) | 1.516 ms |
| flash attention S=4608 | 2304 x 1536 | 1.652 ms | 1.664 ms (1536 x 1536) | does not divide |
| GEMM 3072 · 3072 | 1024 x 512, buffered 2 | 0.281 ms | 0.280 ms | 0.314 ms |
| GEMM 3072 · 12288 | 1024 x 1024 | 0.876 ms | 0.878 ms | 0.930 ms |
| GEMM 12288 · 3072 | 512 x 512, K 12288, buffered 2 | 1.069 ms | 1.141 ms (512 x 1024, K 6144) | 1.220 ms |

On four problems the tuner lands where the earlier hand sweep did (within
measurement noise); on the 12288-deep GEMM it is 6% faster. `GM_NBUF` (0 = a `tuda::Window` on the weights,
double-buffered by Mosaic like a Pallas `BlockSpec`; 2 to 4 = the kernel
DMAs weight blocks into that many VMEM buffers itself, a deeper pipeline than
Pallas `pl.Buffered` allows in a `pallas_call`) shows that depth does not
matter here: 2, 3 and 4 buffers are within 0.2% on every shape. What helps on
the 12288-deep shape is the manual loop itself, 7% faster than the `Window`
form at the same blocks; on the 12288-wide shape the `Window` form is 2% ahead.

### Fused element-wise ops, S=4096, hidden 3072

| op | TUDA | other | XLA |
|---|---|---|---|
| q and k RMSNorm + RoPE + head transpose | 175 µs, 586 GB/s | maxdiffusion `fused_rmsnorm_rope_pallas` 172 µs, 597 GB/s | 971 µs |
| gated residual + adaLN | 157 µs, 639 GB/s | Pallas 158 µs | 153 µs, 660 GB/s |

Both are memory bound; TUDA reaches 72–78% of HBM bandwidth, within 2% of
the hand-written Pallas kernels. XLA fuses the residual + adaLN pattern on
its own, but not the RMSNorm + RoPE + transpose.

## On a TPU v6e (v6e-1, jax 0.12.1, libtpu 0.0.53.3, December 2026)

The same benchmarks on one v6e chip (`device_kind` "TPU v6 lite"; peaks
918 TF/s bf16, 1836 TOPS int8, 1640 GB/s HBM), with the kernels tuned there
into `tune/tpu_v6e.json` (`--tune-device 'TPU v6 lite'`), the same seven
problems as `tune/tpu_v5e.json`. Nothing in the kernels needed changing for
the v6e; one tunable was added for it (`FA_EXP2`, below). Every candidate
of every problem matched its reference, as on the v5e. With libtpu 0.0.55
(`test/tpu/requirements.txt`) the tuned and v5e choices of all seven
problems and the whole block time within 1% of the numbers below, with the
same errors.

### Tuning (`tune/tpu_v6e.json`), and the v5e choices on the v6e

| problem | tuned on the v6e | time | v5e choice, on the v6e | source default |
|---|---|---|---|---|
| flash attention S=4096 | 2048 x 2048, exp2 | 0.667 ms | 0.722 ms (2048 x 1024), +8% | 1.042 ms |
| flash attention S=4608 | 2304 x 1536, exp2 | 0.832 ms | 0.877 ms (same blocks), +5% | does not divide |
| GEMM 3072 · 3072 | 2048 x 512, buffered 2 | 0.091 ms | 0.103 ms (1024 x 512), +13% | 0.155 ms |
| GEMM 3072 · 12288 | 2048 x 512, buffered 3 | 0.234 ms | 0.266 ms (1024 x 1024), +14% | 0.405 ms |
| GEMM 12288 · 3072 | 512 x 512, K 12288, buffered 4 | 0.384 ms | 0.414 ms (buffered 2), +8% | 0.515 ms |
| GEMM 3072 · 14336 (Wan2.2 TI2V-5B MLP) | 2048 x 512, buffered 3 | 0.266 ms | 0.266 ms (2048 x 1024), same | 0.462 ms |
| GEMM 14336 · 3072 | 512 x 512, K 14336, buffered 3 | 0.448 ms | 0.475 ms (buffered 2), +6% | does not divide |

Per-device tuning pays on the v6e: the v5e's choices, all of them valid
there, are up to 14% slower than the v6e's own (level on one of the seven
problems), and the source defaults 1.3x to 1.7x. On the 3072-deep GEMMs the
v6e wants 2048-row blocks where the v5e took 1024, and on the 12288- and
14336-deep ones the weight buffer depth, which made no difference on the
v5e, is worth 6% to 8% (3 or 4 buffers against 2). The only failures were 21
GEMM tiles with 2048 rows and 1792 to 3072 columns, out of scoped VMEM in
the TPU compiler. The GEMM problems were timed at the current kernel
source, with the block lists the Wan2.2 model work widened (the results of
an earlier run at the narrower lists carried over).

`FA_EXP2=1` takes exp2 in place of exp, with log2(e) folded into the scale
of q, as maxdiffusion's splash kernel does. On the v6e it is 5% faster at
the tuned blocks (S=4096: 0.705 -> 0.667 ms) with the error unchanged
(8e-4); the tuner picks it for both lengths. The v5e entries, measured
before it existed, keep exp (the default).

Three additional flash-attention tunables (`FA_T`, `FA_ONES`, `FA_NKC`, all
off/1 by default, in both `flash_attention_dit_kernel.cpp` and
`block/dit_block_kernels.cpp`) target wider 256×256 MXUs (Trillium v6e): `FA_T=1` computes `s^T = k q^T` with
sublane softmax reductions, `FA_ONES=1` appends 128 columns of ones to `v` to
compute the softmax row sum inside `p @ v`, and `FA_NKC=n` splits each KV block
into `n` online-softmax chunks. All 48 static and NaN-masked dynamic
combinations were hardware-verified on TPU v5e-1 (`libtpu_lts_20261215_a_RC01`,
`max_abs = 1.32e-4 .. 3.10e-4` vs fp32); on v5e's 128×128 MXU the default
`FA_T=0, FA_ONES=0, FA_NKC=1` remains fastest (`1.242 ms` @ S=4096, `1.637 ms`
@ S=4608, flat Wan `attn_self` `1.243 ms`, dynamic Z-Image `attn` `2.205 ms` at
4160 rows), while `FA_ONES=1` costs +32% (doubles `p @ v` tiles on 128-wide
MXUs). On the v6e the tuner picks
`FA_ONES=1`: 0.546 ms at S=4096 and 0.705 ms at S=4608, against 0.668 and 0.833 ms
without it (`tune/tpu_v6e.json`, 2026-12-20). The v6e tables in this file are from an
earlier run without it.

The graph build scripts (`block/build_block.sh`, `model/build_model.sh`,
`zimage/build_zimage.sh`) also accept `TUDA_DEVICE=v5e|v6e` (auto-selecting
`v6e` when `TUDA_TUNE_DEVICE="TPU v6 lite"`) and pass per-kernel fallback
tiles via `tuda-cc --tune-default KEY=VAL` so `--tune-db` works cleanly even
when auxiliary shapes (e.g. `gemm_qkv` `N=9216`, `gemm_embed`, `gemm_head`)
are absent from the DB.

### Flash attention, B=1, H=24, D=128, bf16

| implementation | S=4096 | S=4608 |
|---|---|---|
| maxdiffusion custom splash | **0.633 ms, 326 TF/s** (2048 x 2048 x 1024) | **0.781 ms, 334 TF/s** (2304 x 2304 x 1152) |
| **TUDA**, exp2 | 0.666 ms, 309 TF/s (2048 x 2048) | 0.831 ms, 314 TF/s (2304 x 1536) |
| TUDA, exp | 0.705 ms (2048 x 2048) | 0.875 ms (2304 x 1536) |
| tokamax splash | 0.716 ms | 0.950 ms |
| jax splash attention | 0.719 ms | 0.907 ms |
| jax Pallas flash_attention | 0.760 ms | 0.982 ms |
| sglang-jax flash attention (its own tuned blocks) | 0.929 ms | 1.152 ms |
| XLA (`jax.nn.dot_product_attention`) | 2.67 ms | 8.54 ms |

On the v5e TUDA was first; on the v6e maxdiffusion's kernel was 5% (S=4096)
and 6% (S=4608) ahead of it in this run, before `FA_ONES`, and TUDA was ahead of
the rest. The two have not been compared again since. maxdiffusion's
error is 1.7e-3 to 2.4e-3 against f32, TUDA's 8e-4.

### W8A8 ConvRot GEMM, M=4096 tokens

| implementation | 3072 · 3072 | 3072 · 12288 | 12288 · 3072 |
|---|---|---|---|
| **TUDA**, tuned by tuda-tune | **0.091 ms, 850 TOPS** | **0.234 ms, 1321 TOPS** | **0.384 ms, 806 TOPS** |
| TUDA, the v5e hand-picked blocks | 0.114 ms | 0.266 ms | 0.482 ms |
| Pallas, same algorithm | 0.114 ms | 0.266 ms | 0.471 ms |
| sglang-jax quantized matmul + XLA rotation | 0.121 ms | 0.262 ms | 0.630 ms |
| XLA, ConvRot | 0.134 ms | 0.284 ms | 0.615 ms |
| XLA, W8A8 without rotation | 0.100 ms | 0.234 ms | 0.317 ms |
| sglang-jax quantized matmul alone, without rotation | 0.098 ms | 0.250 ms | 0.354 ms |
| XLA, bf16 | 0.107 ms | 0.391 ms | 0.392 ms |

With the rotation TUDA is fastest on every shape, 1.2x to 1.6x ahead of
the XLA ConvRot layer. On the 12288-deep shape the int8 GEMM alone, without
the rotation and the activation quantization, is faster still (0.317 ms in
XLA, 0.354 ms in sglang-jax); on the v5e TUDA's whole layer was as fast as XLA's bare
int8 GEMM there.

### Fused element-wise ops, S=4096, hidden 3072

| op | TUDA | other | XLA |
|---|---|---|---|
| q and k RMSNorm + RoPE + head transpose | 115 µs, 891 GB/s | maxdiffusion `fused_rmsnorm_rope_pallas` 100 µs (fused mode), 113 µs (exact mode) | 532 µs |
| gated residual + adaLN | 81 µs, 1237 GB/s | Pallas 81 µs | 75 µs, 1349 GB/s |

The residual + adaLN kernel is as fast as the Pallas one (75% of HBM
bandwidth); the RMSNorm + RoPE kernel matches maxdiffusion's exact mode
and is 15% behind its faster mode.

