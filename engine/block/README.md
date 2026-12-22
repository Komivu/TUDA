# A whole DiT block in TUDA, against maxdiffusion

One transformer block of a diffusion transformer as one XLA program of 13
TUDA kernels, strung together with `tuda::runtime::Graph`, timed on one TPU
v5e chip (and one v6e, at the end) against the same layer in maxdiffusion.

The block is maxdiffusion's `WanTransformerBlock` (self-attention with
RMSNorm over all heads and RoPE on q and k, text cross-attention, GELU MLP,
adaLN modulation from a `[1, 6, C]` table plus the timestep embedding) at
24 heads of 128 (C = 3072), MLP 12288, 4096 image tokens and 512 text
tokens. As in maxdiffusion's inference, the text k / v of the
cross-attention are computed once per prompt and cached, so neither side
counts them.

| file | |
|---|---|
| `dit_block_kernels.cpp` | `ln_mod` (LayerNorm + scale / shift), `qk_norm_rope`, `rms_norm`, `flash_attention_flat` (attention on the `[S, H*D]` layout) |
| `../w8a8_convrot_gemm_kernel.cpp` | the linear layers: W8A8 with ConvRot, plus a bias and a GELU or gated-residual epilogue (`-DGM_BIAS`, `-DGM_EPI`) |
| `build_block.sh` | compiles the 11 kernel variants with `tuda-cc`, a header each; supports `TUDA_TUNE_DB` / `TUDA_TUNE_DEVICE` and optional `DB_FUSE_Q2_RMS=1` (fuses `gemm_q2 + rms_norm` into streamed `gemm_q2_rms`) |
| `dit_block_graph.cpp` | the graph: 13 calls (12 with `DB_FUSE_Q2_RMS=1`), one program (`dit_block.stablehlo.mlir`) |
| `reference.py` | the block in JAX: bf16 as maxdiffusion computes it, and the TUDA kernels' own math, kernel by kernel |
| `check_maxdiffusion.py` | `reference.py` against maxdiffusion's own module, same weights (CPU) |
| `bench_block.py` | the TPU run; `results_v5e.jsonl` is its output below, `results_v6e.jsonl` and `results_v6e_v5e_tuning.jsonl` the v6e runs |
| `attn_dyn_cpu.py`, `bench_dynamic.py` | the run-time token count variant (`DB_DYN=1`, one program for every n up to S): its attention mask on the CPU, and compile / first call / steady time on a TPU (`results_dynamic_v5e.jsonl`); see [docs/dynamic_shapes.md](../../docs/dynamic_shapes.md) |

## How the block maps to kernels

Every activation stays token-major `[S, C]`, the layout the linear layers
read and write, so the block has no head transposes: the attention reads
one head as a `[rows, 128]` column block of the matrix (index maps with an
offset, `TUDA_INDEX_MAP`) and writes its output the same way. q, k and v
come from one fused GEMM (`N = 3C`), and the attention reads v straight out
of that matrix. Residual adds, gates and the GELU run in the GEMMs'
epilogues.

```
m1  = ln_mod(x, 1 + scale_msa, shift_msa)
qkv = gemm_qkv(m1)                      # [S, 3C]
q,k = qk_norm_rope(qkv)                 # RMSNorm over C, RoPE
a   = attn_self(q, k, qkv)              # v = column blocks 48..71 of qkv
h1  = gemm_o(a) * gate_msa + x
n2  = ln_mod(h1, norm2 weight, bias)
q2  = rms_norm(gemm_q2(n2))
a2  = attn_cross(q2, k_text, v_text)    # cached text k / v, one kv block
h2  = gemm_o2(a2) + h1
m3  = ln_mod(h2, 1 + c_scale, c_shift)
u   = gemm_ff1(m3)                      # GELU (tanh) in the epilogue
out = gemm_ff2(u) * c_gate + h2
```

## Reproducing

```sh
ninja -C build dit_block_graph       # runs build_block.sh into build/engine/block
build/engine/dit_block_graph -o build/engine/block/dit_block.stablehlo.mlir
# CPU: the reference against maxdiffusion's module (maxdiffusion's src on PYTHONPATH)
python3 engine/block/check_maxdiffusion.py
# TPU host, jax 0.12.1 + maxdiffusion's requirements:
python3 engine/block/bench_block.py build/engine/block results.jsonl
```

`bench_block.py` writes one JSON line per measurement as soon as it has it
and skips the ones already in the file, so a run that loses its TPU can be
restarted. Times are the best of 3 x 20 runs, wall clock, inputs passed as
arguments.

## Results (TPU v5e-1, jax 0.12.1, libtpu 0.0.53.3, December 2026)

The tables below record the initial `GM_ROT=0` run (`results_v5e.jsonl`).

| | ms | vs maxdiffusion bf16 | error of the block's update |
|---|---:|---:|---:|
| **TUDA graph, W8A8 ConvRot** | **5.28** | **1.66x** | 2.5% |
| maxdiffusion, qwix int8 | 6.20 | 1.41x | 4.7% |
| maxdiffusion, bf16 (flash blocks 2048 x 1024 x 512) | 8.76 | 1 | (baseline) |
| plain XLA bf16, dot-product attention | 20.1 | 0.44x | 0.6% |

The error is the relative L2 error of `out - x` against maxdiffusion bf16,
on random weights and hidden states with 16 large channels. maxdiffusion's
default flash blocks (512) give 9.09 ms; 2048 x 2048 x 1024 runs out of
scoped VMEM. The int8 row is maxdiffusion's own quantization path
(`use_qwix_quantization`, `quantization: int8`: qwix rules on every
`dot_general` / `einsum`; the Pallas flash attention stays bf16).

By branch (TUDA: the kernels timed one at a time; maxdiffusion: the branch
jitted on its own with the block's submodules):

| branch | TUDA ms | maxdiffusion bf16 ms |
|---|---:|---:|
| self-attention (norm, QKV, QK norm + RoPE, attention, out + residual) | 2.52 | 3.46 |
| cross-attention (norm, Q, norm, attention, out + residual) | 0.98 | 1.43 |
| MLP (norm, up + GELU, down + residual) | 2.11 | 3.45 |
| sum | 5.61 | 8.34 |
| whole block, one program | 5.28 | 8.76 |

Per TUDA kernel (alone; `err` against `reference.py`'s version of that
kernel on the same inputs):

| # | kernel | ms | err |
|---|---|---:|---:|
| 0 | ln_mod | 0.094 | 7e-6 |
| 1 | gemm_qkv 3072 -> 9216 | 0.686 | 0 |
| 2 | qk_norm_rope | 0.187 | 2.8e-3 |
| 3 | attn_self, 4096 x 4096 | 1.241 | 1.4e-3 |
| 4 | gemm_o + gated residual | 0.314 | 6.6e-4 |
| 5 | ln_mod | 0.093 | 2.7e-4 |
| 6 | gemm_q2 | 0.285 | 0 |
| 7 | rms_norm | 0.103 | 4.8e-4 |
| 8 | attn_cross, 4096 x 512 | 0.185 | 4.1e-3 |
| 9 | gemm_o2 + residual | 0.314 | 5.5e-4 |
| 10 | ln_mod | 0.095 | 2.9e-4 |
| 11 | gemm_ff1 3072 -> 12288 + GELU | 0.939 | 3.1e-3 |
| 12 | gemm_ff2 12288 -> 3072 + gated residual | 1.078 | 7.8e-4 |

The graph runs in 0.33 ms less than its kernels one by one: the calls go
back to back in one program, with no host dispatch between them. Against
reference.py's whole block the graph's output differs by 0.5% (bf16
rounding inside the kernels, mostly the attention's). The epilogues cost
little: the GELU adds 0.06 ms to the up projection (0.876 ms bare, tuned),
the gated residual 0.01 to 0.03 ms. The self-attention in the `[S, H*D]`
layout takes 1.24 ms. `flash_attention_dit` in the `[H, S, D]` layout takes the
same on a recent libtpu (1.242 ms, ../README.md), so leaving out the transposes
costs nothing.

Current `build_block.sh` defaults on the v5e enable the Sylvester butterfly
rotation (`GM_ROT=1`), loop-free whole-tile `qk_norm_rope` and `rms_norm`,
`GO_NBUF=3`, and `G2_BN=256`. On the same v5e-1 input in alternating rounds,
this lowers the 13-call block from **5.28 ms to 5.14 ms** (bitwise equal to the
`GM_ROT=0` build, 1.70x faster than maxdiffusion bf16). Setting
`DB_FUSE_Q2_RMS=1` fuses `gemm_q2` and `rms_norm` into a streamed 12-call
graph at **5.09 ms** (1.72x).

## Results on a TPU v6e (v6e-1, jax 0.12.1, libtpu 0.0.53.3, December 2026)

The same block on one TPU v6e (Trillium) chip, built with the v6e tuning
(`tune/tpu_v6e.json`, ../README.md) and, for comparison, with the v5e block
sizes above unchanged:

```sh
GQ_BM=2048 GQ_BN=512 GQ_NBUF=3 GO_BM=2048 GO_BN=512 GO_NBUF=2 \
G1_BM=2048 G1_BN=512 G1_NBUF=3 G2_BM=512 G2_BN=512 G2_NBUF=4 \
FA_BQ=2048 FA_BK=2048 FA_EXP2=1 engine/block/build_block.sh OUT
```

(`gemm_qkv`, 3072 -> 9216, takes the sizes tuned for 3072 -> 12288; `FA_EXP2`
is the base-2 softmax, ../flash_attention_dit_kernel.cpp.)

| | ms | vs maxdiffusion bf16 | error of the block's update |
|---|---:|---:|---:|
| **TUDA graph, v6e tuning** | **2.16** | **1.62x** | 2.5% |
| TUDA graph, v5e block sizes | 2.27 | 1.55x | 2.5% |
| maxdiffusion, qwix int8 | 2.78 | 1.26x | 4.7% |
| maxdiffusion, bf16 (flash blocks 2048 x 2048 x 1024) | 3.51 | 1 | (baseline) |
| plain XLA bf16, dot-product attention | 6.65 | 0.53x | 0.6% |

The v6e runs this block 2.4x as fast as the v5e for TUDA (5.28 -> 2.16 ms)
and 2.5x for maxdiffusion bf16 (8.76 -> 3.51 ms). maxdiffusion's default flash blocks
(512) give 4.01 ms; 2048 x 2048 x 1024, out of scoped VMEM on the v5e,
fits on the v6e and is its fastest. Tuning for the v6e is worth 5% on the
whole block: the v5e sizes run every GEMM and the self-attention 2% to 13%
slower than the v6e ones (table below).

By branch (as above):

| branch | TUDA ms | maxdiffusion bf16 ms |
|---|---:|---:|
| self-attention | 1.22 | 1.55 |
| cross-attention | 0.51 | 0.49 |
| MLP | 0.79 | 0.97 |
| sum | 2.52 | 3.01 |
| whole block, one program | 2.16 | 3.51 |

Per TUDA kernel, alone:

| # | kernel | v6e tuning ms | v5e sizes ms | err |
|---|---|---:|---:|---:|
| 0 | ln_mod | 0.083 | 0.088 | 7e-6 |
| 1 | gemm_qkv 3072 -> 9216 | 0.195 | 0.221 | 0 |
| 2 | qk_norm_rope | 0.148 | 0.149 | 2.8e-3 |
| 3 | attn_self, 4096 x 4096 | 0.674 | 0.731 | 1.4e-3 |
| 4 | gemm_o + gated residual | 0.117 | 0.122 | 6.6e-4 |
| 5 | ln_mod | 0.106 | 0.081 | 2.6e-4 |
| 6 | gemm_q2 | 0.095 | 0.106 | 0 |
| 7 | rms_norm | 0.083 | 0.082 | 4.9e-4 |
| 8 | attn_cross, 4096 x 512 | 0.109 | 0.108 | 4.1e-3 |
| 9 | gemm_o2 + residual | 0.118 | 0.125 | 5.4e-4 |
| 10 | ln_mod | 0.085 | 0.080 | 2.9e-4 |
| 11 | gemm_ff1 3072 -> 12288 + GELU | 0.317 | 0.325 | 3.1e-3 |
| 12 | gemm_ff2 12288 -> 3072 + gated residual | 0.389 | 0.412 | 7.8e-4 |

`build_block.sh` now supports `TUDA_DEVICE=v6e` (auto-selected when
`TUDA_TUNE_DEVICE="TPU v6 lite"`), defaulting to the v6e tiles above plus
`FA_T`, `FA_ONES`, and `FA_NKC` passthrough for `attn_self` (all three default
to `0`/`0`/`1`). It also uses `tuda-cc --tune-default` so partial tune DBs
(`tune/tpu_v6e.json` without `gemm_qkv` `N=9216`) fall back cleanly to the
device preset without suppressing DB lookup for other shapes. Both
`DB_FUSE_Q2_RMS=0/1` and `TUDA_TUNE_DB=tune/tpu_v6e.json` builds are verified
to lower and parse cleanly as StableHLO; v6e hardware re-timing is pending a
live Trillium host.

The norms move by 20 µs from run to run (a kernel this short is mostly
the call's own overhead when timed alone); in the graph, which has none of
that, the block runs 0.36 ms under the sum of its kernels. Every kernel
gives the same error as on the v5e.

