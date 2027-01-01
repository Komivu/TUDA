# Running TUDA kernels on a real TPU

## Single-chip smoke tests

From the repository root on a TPU VM after the **full** compiler build, with
[the pinned Python dependencies](requirements.txt) installed:

```sh
export TUDA_PJRT_PLUGIN="$(python3 -c 'import pathlib, libtpu; print(pathlib.Path(libtpu.__file__).with_name("libtpu.so"))')"
test/tpu/smoke.sh build
JAX_PLATFORMS=tpu python3 engine/h3/routing_test.py build/engine/tuda_h3_routing_test --platform tpu
python3 test/tpu/h3_smoke.py
python3 test/tpu/h3_smoke.py --sparse
```

Run tests **sequentially** with exclusive access to the device. The native
smoke test compiles and runs hello, a two-input DMA pipeline and a standalone
serialized Mosaic body, then exercises graph donation and the disk cache.
The router checks clean versus poisoned tails at 3025 and 3072 live rows.
The H3 test uses a synthetic two-block model, three denoising steps and no
downloaded weights. It compares active video and audio rows to NumPy, checks
frozen conditioning rows, and compares streamed, resident, grouped and queued
results byte for byte. The larger case uses 1828 live rows in a 2048-row bucket with 256-row
attention tiles. It exercises sparse proxies, not just a single protected tile.
It is **not** a validation of full-model generation quality.

To measure grouping separately from the smoke test, run
`python3 test/tpu/h3_sweep.py --out build/h3-sweep.json`. This uses four
synthetic resident layers and tests groups 1, 2, 4 for both varlen and
routed attention. It selects on median full-step time after warmup, then
evaluates the frozen choice in a reverse sweep with cached executables.
Stack time and compilation/loading are reported separately. A case that fails
its checks is recorded and the others still run. To compare queue depths and
streamed weights as well, use [`--tune-plan`](../../docs/tuda-plan.md#tuning). For
independent requests and dense chains see [dispatch tuning](../../engine/bench/dispatch.md).

## What libtpu makes of a kernel

libtpu writes its intermediate code to files, also when it compiles
[offline for a v5e](../fuzz/README.md#the-optimizer) on a machine without a TPU:

```sh
export LIBTPU_INIT_ARGS="--xla_mosaic_dump_to=/tmp/mosaic --xla_jf_dump_to=/tmp/llo"
```

The first directory gets the Mosaic module after every pass, down to LLO. The second
gets LLO after every pass of the backend, a set of numbered files per module. The files
named after the custom call (`name.1`) are the kernel's. Both directories must exist.

## Pallas comparisons

These scripts can run without a local TUDA build. Copy the source tree and
`build/test/difftest` (including `*.tuda.stablehlo.mlir` from the compiler
CTest suite) from the build machine. For a single-process numerical run:

```sh
JAX_PLATFORMS=tpu python3 -I test/tpu/tpu_validate.py --tuda build/test/difftest \
  --timing 0 --json results.json $(cat test/tpu/kernels.txt)
```

Use `run_all.sh` below for isolated runs with profiling. Always inspect the
per-kernel results: an unsupported Pallas baseline or failed compilation is
recorded as a result, not a fatal exit for the rest of the suite.

* `tpu_validate.py variant[:kernel]...` lowers the Pallas entry of
  `test/difftest/pallas_kernels.py` (or `pallas_prims.py`) with jax, compiles
  it, then lowers it again and replaces the `backend_config` of that
  `tpu_custom_call` with TUDA's, so both executables get the same wrapper and
  the same inputs. It checks that TUDA's body is in the compiled HLO, compares
  the outputs bit for bit, and takes each kernel's device time from a
  `jax.profiler` trace (custom-call ops on the TPU plane; 30 runs per pass,
  Pallas, TUDA, Pallas). `speed_vs_pallas` is Pallas time / TUDA time.
* `tuda_only.py prim_...` is for primitives whose Pallas kernel can't be built
  on this chip or jax: it compiles TUDA's StableHLO module directly through
  the PJRT client and compares with plain XLA. For conv/conv1d it uses
  the TPU default precision, reporting CPU f32 error separately when enabled.
* `run_all.sh kernels.txt OUTDIR [PYTHON]` runs `tpu_validate.py` once per
  kernel; `summarize.py OUTDIR` prints the result.

## Reading results

Use a **new output directory** when changing harness or build: `run_all.sh`
resumes by skipping existing files. Version 2 records `numerically_equal`
(same shape and dtype, paired NaNs equal) and `bitwise_equal` (same shape,
dtype and bytes, including zero signs and NaN payloads). A missing output or
changed tree is an error. `summarize.py` treats unversioned equality reports
as numerical only. Speed ratios use numerically matching results.

## SDK of 0.2.0-alpha.1 (2027-01-01 UTC)

The archive that CI packed at commit `e3f5cbc`, unpacked on a Colab v5e-1 with Ubuntu 24.04 and
libtpu 0.0.55. `scripts/check_sdk.sh` passed: the SDK compiled two examples on the machine and
`hello_tpu` ran on the chip. Kernels built with this SDK passed
[the TorchTPU validation](../../interop/torchtpu/README.md#reproduce) without JAX, including
`torch.compile`, the gradients of causal attention and the FF2 example
([log](../../interop/torchtpu/results/sdk-v5e-20270101.jsonl)). Attention took 1.239 ms against
1.302 ms for PyTorch's own, as on 2026-12-30. It was not repeated on a v6e.

## TPU v6e (2026-12-31 UTC)

[Measurements and exclusions](results_v6e_20261231.json) on a single Colab v6e-1 with
libtpu 0.0.55, at commit `e0e27d9`. Same suites, seeds and versions as the v5e run below.

| Suite | Result |
| --- | --- |
| Pallas comparison, level 2, 182 cases | **173 byte-identical**, 2 different, 7 without a Pallas baseline |
| Optimizer regressions, level 0 against 2 | 11 of 11 equal on the TPU and in the simulator |
| Random kernels, level 0 against 2 | **520 of 520** pairs byte-identical (160 mixed, 100 grid, 80 DMA, 180 window) |
| [C++ subset](../frontend/cxx) against the host compiler | at each of levels 0 and 2: 216 kernels ran and matched, 25 were rejected as expected, 60 random ones matched |
| [Plain kernels](plain/README.md) and [engine kernels](optimizer/engine_kernels.sh) | 14 of 14 within tolerance, 13 of 13 pairs byte-identical between levels |

* The two that differ are `log2` (2.4e-7) and `logistic` (6.0e-8). With the formula
  that TUDA uses written out in Pallas, both are byte-identical.
* No Pallas baseline: `conv` and `conv1d`, which need a newer libtpu in this JAX and
  match XLA on the device byte for byte; two FP4 conversions and `vmem_shared`, which
  the v6e rejects from TUDA as well; `mxu_fifo` and `mxu_fifo_reuse`.
* The two FIFO kernels push 128 × 128 matrices, and the v6e accepts only 256 × 256.
  Versions of that size match Pallas. They do not count towards the 173.
* The engine kernels ran 0.98 to 1.10 times as fast at level 2 as at level 0. The exceptions
  were two `rmsnorm_rope` block sizes, at 1.17 and 1.71 times.

## Compiler and TorchTPU review (2026-12-30 UTC)

[Measurements and exclusions](results_v5e_20261230.json) on a single Colab
v5e-1 with libtpu 0.0.55. These were development runs, not a release or
multi-device validation.

* At **level 2**, all 184 differential-test wrappers built. The 182 cases
  in `kernels.txt` gave **176 byte-identical** results, the same one-ULP
  `prim_log2` difference and the same five missing Pallas baselines as below.
  Both convolutions separately matched XLA on the TPU. The final compiler
  produced byte-identical wrappers for all 184 after the loop alignment fix.
* [Optimizer regressions](../fuzz/README.md#hardware-regressions): 11/11
  matched across levels 0 and 2 on TPU and separately in the simulator. Both
  TPU levels also matched the simulator on the five integer-only cases.
  The original seven cases gave five byte mismatches and two optimized-only
  compile failures before the fixes. The other four were found during review.
* The four sweeps below gave **520/520** byte-identical pairs. 432 had
  different Mosaic IR. The last two rows use 32 MiB at **both** levels;
  at the default 16 MiB even level 0 ran out of VMEM on three cases. These
  ranges include four regression cases; do not add the totals.
* All [14 plain kernels](plain/README.md) passed the reference tolerances;
  their levels 0 and 2 and [13 engine pairs](optimizer/engine_kernels.sh)
  were byte-identical. The engine check compares levels, not model quality.
* Separate wheel tests: [TorchTPU replay, gradients, benchmarks and limits](../../interop/torchtpu/README.md).

| `opt_fuzz.py gen` family | First seed | Count | VMEM MiB | Different IR |
| --- | ---: | ---: | ---: | ---: |
| default (mixed) | 401000 | 160 | 16 | 134 |
| `--kind grid` | 602400 | 100 | 16 | 84 |
| `--kind dma` | 505400 | 80 | 32 | 75 |
| `--kind window` | 610000 | 180 | 32 | 139 |

Use `gen --all --no-sim --seed S --count N --out DIR`, adding the family
and `--vmem-limit-bytes 33554432` where indicated, then `tpu DIR --strict`.
Omit `--all` in a fresh directory to select changed IR only. The sweeps used
JAX/jaxlib 0.12.1. For the Pallas comparison, use the pinned JAX source and
the [optimized rebuild script](optimizer/rebuild_difftest.py) with level 2
after running the full compiler CTests.

## Release check (2026-12-22)

[Machine-readable results, including all 182 cases](results_v5e_20261222.json).
One Colab TPU v5e-1, libtpu 0.0.55, jaxlib 0.12.1, JAX e3ce09b,
TUDA Mosaic v15, Pallas override v20. This run uses the v2 comparator.
The 182 entries in `kernels.txt` include 142 single primitives. No distributed
execution or full-model image/video quality evaluation is implied.

| Result | Count | Detail |
|---|---:|---|
| Byte-identical to Pallas | 176 | All 40 non-primitive cases and 136 primitives |
| Different | 1 | `prim_log2`: max absolute error 4.77e-7, reference scale 10.14 |
| Pallas baseline unavailable | 2 | `prim_conv`, `prim_conv1d`: this JAX requires libtpu ≥ 0.1.0 |
| Pallas baseline unavailable | 3 | Two FP4 conversions and `prim_vmem_shared` failed to compile on v5e |

The two convolutions separately matched **device XLA** byte for byte, not CPU
f32. These checks do not count as Pallas matches. To reproduce:

```sh
JAX_PLATFORMS=tpu,cpu python3 -I test/tpu/tuda_only.py --tuda build/test/difftest \
  --json conv.json prim_conv prim_conv1d
```

The native smoke tests passed: two-input pipeline with 3/2 input slots, raw
Mosaic payload, graph cache reload, and in-place accumulation with donation.
The H3 router passed the padding test on the TPU. For two synthetic H3 blocks
and three steps, audio and video results were byte-identical between streamed
and resident weights in both attention modes. Maximum relative L2 error over
the active audio/video comparisons vs the corresponding NumPy implementation
was 0.00141 (44/256 rows) and 0.00125 (1828/2048 rows).
Dense, varlen and routed attention at S=256, H=2 each completed a fresh
online search followed by a PJRT cache hit with the tuner disabled. A
4096-row, 4-head routed search was also exercised.

The Linux full build registered 432 CTests. 429 passed initially. All three
remaining convolution lowering tests (including the negative padding test)
passed with a separate **CPU-only** JAX environment. On a TPU VM, setting
`JAX_PLATFORMS=cpu` alone does not hide the installed libtpu version from
Pallas. Use [the CPU environment](../difftest/README.md) for IR comparisons
and a separate [TPU environment](requirements.txt) for device execution.

## Historical results (TPU v5e, one chip, 2026-12-18)

These measurements used the legacy numerical comparator, not the v2 byte
comparison. The count below has not been remeasured with v2.

### libtpu 0.0.55

The environment in `requirements.txt`: jax at TUDA's pinned commit, jaxlib
0.12.1, libtpu 0.0.55, Mosaic version 15 for TUDA. This jax asks Mosaic for
version 22 on libtpu 0.0.55, which jaxlib 0.12.1 can't write, so
`tpu_validate.py` lowers the Pallas side at version 20 (`ir_version_override`),
which 0.0.55 also reads.

* 176 of the 182 kernels give output numerically equal to Pallas: the 173 below,
  and now also the f16 ones (`copy_f16`, `cvt_f16_f32`, `cvt_f32_f16`), which
  0.0.53.3 rejected for Pallas and TUDA alike. Device time TUDA vs Pallas:
  median ratio 0.999 for the 38 kernels above 1 µs, 0.96 to 1.01 (the lowest
  is `vector_add`, 1.24 vs 1.18 µs; `debug_print` takes 0.4 ms printing on
  the host and varies more).
* `log2` (one ULP), `conv` and `conv1d` (no Pallas kernel in this jax), the
  fp4 conversions and `vmem_shared` are as with 0.0.53.3 below.
* The i1 flags that 0.0.53.3 and 0.0.54 compute wrongly come out right
  without `--i1-as-i32`: the reduced case from the bug report, the four fuzz
  seeds that showed it (test/fuzz/README.md) and 1,200 new fuzz kernels.
* Speed is the same as with 0.0.53.3 and 0.0.54: the tuned `engine`
  configurations (flash attention at S=4096 and 4608, the three GEMM shapes;
  every candidate of `compiler/tuda-tune`'s search, two rounds per version) are
  within 0.1% per candidate, and the whole DiT block (`engine/block`,
  `tuda_graph`) runs in 5.27 ms on all three.

### libtpu 0.0.53.3

jax at TUDA's pinned commit (0.12.2.dev20261217+e3ce09b32, jaxlib 0.12.1,
libtpu 0.0.53.3), Mosaic version 15:

* 173 of the 182 kernels in `kernels.txt` are accepted by libtpu and give
  output numerically equal to Pallas: all 40 non-primitive kernels (flash
  attention fwd/bwd and its variants, splash attention fwd/bwd, paged and
  ragged paged attention, megablox gmm/tgmm, matmul, philox, threefry, the
  DMA, scalar-prefetch and control-flow examples) and 133 of the 142
  primitives. Device time TUDA vs Pallas: median ratio 0.99, 0.98 to 1.02
  for kernels above 1 µs (e.g. flash attention 18.32 vs 18.34 µs, splash
  forward 15.39 vs 15.40 µs, ragged paged attention 6.05 vs 6.03 µs);
  sub-microsecond primitives vary by a few percent run to run.
* `log2` differs by one ULP in some elements: TUDA emits jax's forward-compatible
  form `log(x) * log2(e)` (numerically equal to a Pallas kernel written that way on
  the chip), while Pallas compiling for the attached TPU emits `math.log2`.
* `conv` and `conv1d`: this jax refuses the Pallas kernels ("Requires libtpu >=
  0.1.0"); libtpu 0.0.53.3 accepts TUDA's, and the output is numerically equal to
  XLA's own convolution at default precision.
* f16 (`copy_f16`, `cvt_f16_f32`, `cvt_f32_f16`) and fp4 conversion
  (`cvt_e2m1_f32`, `cvt_f32_e2m1`): rejected by libtpu on v5e for Pallas and
  TUDA alike ("Invalid vector type for load", "Conversion to 4-bit not
  supported before TPUv7"). `copy_e2m1` (no conversion) runs and is exact.
* `vmem_shared`: rejected for Pallas and TUDA alike on v5e.
* The C++ host examples (`tuda_vector_add_host` with the StableHLO module,
  `tuda_vector_add_desc_host` with a grid of 4) pass against the real
  `libtpu.so`, without Python.
* `tuda_graph_host` (examples/graph) builds one program from two kernels,
  `matmul_bf16` (bf16 256x512 @ 512x256) feeding `add_256` (f32 256x256), with
  `tuda::runtime::Graph`. Its output is numerically equal to running the two
  kernels as separate programs and to the CPU (small integer inputs, so the
  sums are exact). With `--cache DIR`, the first run compiles and stores the
  executable (169 ms, 110 KB file) and the second loads it (3 ms). libtpu
  0.0.53.3 alone, installed with pip; no jax.
  The same program then runs `acc += matmul_bf16(a, b)` in place:
  `accumulate` (TUDA_KERNEL `alias=0:0`) writes into its first operand and
  the graph donates `acc` (`Graph::Output(v, acc)`). After the run the `acc`
  buffer is deleted, the result sits at the same device address, and the
  values are numerically equal to the CPU. `accumulate` as its own program (input
  not donated) leaves the caller's buffer unchanged.

With the jax that Colab ships (0.11.2, libtpu 0.0.50) 162 kernels are numerically
equal; splash attention fails there because that jax's splash wrapper passes a
different operand list than the pinned jax TUDA was diffed against.

Not run: `all_gather` (needs 4 chips, see [parallel strategies](../../examples/parallel/README.md)) and any TPU generation other than v5e.
`core_map` lowered for two TensorCores runs and matches Pallas, but v5e has one
TensorCore, so the split across two cores isn't exercised.
