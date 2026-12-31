# TUDA

**A standalone C++17 compiler and runtime for Google Cloud TPU kernels.**

Write a tiled kernel with C++ loops and branches. `tuda-cc` lowers the device
code through ClangIR and MLIR to OpenXLA Mosaic, then packages it as a
StableHLO custom call. Run a prebuilt bundle from a C++ process with
`libtpu.so` — no Python, JAX or LLVM installation on the serving host.

[Build](#build--install) · [Examples](examples/hello_tpu/README.md) ·
[Kernel API](docs/conventions.md) · [Benchmarks](#performance-on-google-cloud-tpu) ·
[Changes](CHANGELOG.md) · [Apache-2.0](LICENSE)

```cpp
#include <tuda/tuda.h>

// An 8x128 f32 block in VMEM; grid step i operates on block (i, 0).
using Rows = tuda::Window<tuda::VmemRef<float, 8, 128>, tuda::i, 0>;

TUDA_GLOBAL(tuda::grid<4>, tuda::semantics<tuda::parallel>)
void vector_add(Rows x, Rows y, Rows z) {
  z.store(x.load() + y.load());
}
```

With a **full compiler build**, the [single-source example](examples/hello_tpu/hello_tpu.cpp)
puts operand and result shapes, the kernel and `main()` in one file. The output
is a host executable; PJRT performs final device compilation on the TPU host:

```sh
build/compiler/tuda-cc/tuda-cc examples/hello_tpu/hello_tpu.cpp -o hello_tpu
TUDA_PJRT_PLUGIN=/path/to/libtpu.so ./hello_tpu
```

> **Status: experimental.** Targets v5e and v6e. The standalone executor uses
> one device. Multi-chip lowering examples are not hardware-validated. A
> [level 2 single-chip v5e run](test/tpu/README.md#compiler-and-torchtpu-review-2026-12-30-utc) found
> **176/182 byte-identical** to Pallas, one numerical difference and five
> unavailable Pallas baselines. This suite does not cover every engine kernel.

## Architecture & Pipeline

```text
C++17 kernel
  ──clang++ -fclangir -emit-cir──▶ ClangIR (CIR)
  ──tpu-opt --tuda-to-mosaic─────▶ Mosaic TPU MLIR (verified by OpenXLA tpu dialect)
                                   (tuda-cc --kernel-opt N rewrites it here)
  ──--emit-mosaic-bytecode───────▶ mosaic-serde MLIR bytecode (tpu_custom_call body)
  ──tuda-pack────────────────────▶ StableHLO module (stablehlo.custom_call @tpu_custom_call)
  ──tuda_pjrt (PJRT C API)───────▶ dlopen(libtpu.so) → compile / cache / execute on TPU
```

| Layer | Directory | Role |
| --- | --- | --- |
| Frontend & Ops | `include/tuda/` | `VmemRef` / `SmemRef` / `Tile`, `TUDA_GLOBAL` / `TUDA_KERNEL`, fluent `Ref`/`Window`/`DmaSemArray`, `<tuda/ops/ops.h>` (`silu`, `swiglu`, `rms_norm`, `layer_norm`, `adaln_modulate`, `flash_attn_step_scratch`, `int8_qk_scores`, `rope_*`), `tuda::intrin`. |
| Compiler | `compiler/` | `lib/Transforms/` (ClangIR → SCF → Mosaic), `tpu-opt`, the device-code optimizer (`Opt*.cpp`), relocatable `tuda-cc` driver (`--link`, `--host`, `--kernel-opt N`, `--tune-db v5e\|v6e`, `--i1-as-i32`). |
| Mosaic Dialect | `third_party/mosaic/` | Real OpenXLA `xla/mosaic` dialect built via CMake (provides verification & `mosaic-serde`). |
| Runtime | `runtime/` | Zero-LLVM C++17 `libtuda_runtime.a`: `tuda_pack`, `tuda_pjrt`, `tuda_graph`, `tuda_plan`, `safetensors`, `JitCompiler`, `BucketedProgram`. |
| Inference Engine | `engine/` | Standalone `tuda-engine` (`zimage`, `dit-block`, `wan`, `h3`, `attn`), `--bundle` AOT or `--jit` execution, dense / INT8 / varlen / routed / NABLA / dual-cross FlashAttention, W8A8 ConvRot GEMM, fused DiT ops. |
| PyTorch interop | `interop/torchtpu/` | `tuda_torch.py`: public `jax_op` adapter and experimental direct StableHLO import; attention gradients and W8A8 FF2 examples. |
| Tuning & Evolution | `compiler/tuda-tune/`, `compiler/tuda-evolve/` | `TUDA_TUNABLE` sweep & tournament runner (`tuda_tune.py`, `auto_tune.py`), CPU Mosaic simulator + cost-model evolution loop (`tuda_evolve.py`), checked-in DBs in `tune/`. |

Stage contracts: [docs/conventions.md](docs/conventions.md) · Optimizer: [docs/optimizer.md](docs/optimizer.md) · ClangIR notes: [docs/cir-findings.md](docs/cir-findings.md) · Dynamic shapes: [docs/dynamic_shapes.md](docs/dynamic_shapes.md) · Execution plans: [docs/tuda-plan.md](docs/tuda-plan.md).

## Pipelines and remote copies

Two inputs can use different prefetch depths. This kernel streams five pairs
of 8-row tiles through three X slots, two Y slots and two output slots:

```cpp
#include <tuda/tuda.h>
using Matrix = tuda::AnyRef<float, 40, 128>;
TUDA_GLOBAL(tuda::no_grid)
void zip_add(Matrix x, Matrix y, Matrix out) {
  tuda::emit_pipeline<5, 8, 3, 2>(x, y, out, [](auto a, auto b) { return a + b; });
}
```

`RemoteDma` lets a kernel wait for source reuse separately from destination
readiness. See the [semantics and constraints](docs/conventions.md#dma-completion-and-two-input-pipelines).
These features borrow ideas from [TorchTPU Kiln](https://github.com/google-pytorch/torch_tpu/tree/main/csrc/internal/mosaic/kiln)
without depending on it.

## Use from PyTorch

A compiled kernel can be registered as a PyTorch operator through TorchTPU's
public `torch.tpu.pallas.jax_op`, without changing TorchTPU:

```python
import torch, torch_tpu, tuda_torch
attention = tuda_torch.torch_op("flash_attention_dit.stablehlo.mlir")
out = attention(q, k, v)  # tensors on device="tpu"
```

For a serving environment **without JAX**, use
`torch_op(path, backend="stablehlo")`. This opt-in path uses a **private**
TorchTPU registry. Both paths ran on one v5e-1 in eager mode and under
`torch.compile(fullgraph=True, backend="tpu")`, including hand-written
causal attention gradients. See [setup, tests and W8A8 results](interop/torchtpu/README.md)
and [what is still open](docs/torchtpu.md). TUDA is an independent project. It is
not an official TorchTPU integration, and not affiliated with or endorsed by Google.

## Performance on Google Cloud TPU

These are historical measurements, not results from the current revision.
Compare like-for-like rows: quantization, fusion and sparse
attention change the workload. See each model page for inputs and precision.
The repository has raw logs for only part of the model table: not for the
5.09 / 5.14 ms Wan block, the 241.7 / 59.4 ms Z-Image steps or the H3 stacks. For the
kernel table it keeps TUDA's best attention and GEMM times (`tune/*.json`) only.

Peaks for context: **v5e-1** (bf16 197 TF/s, int8 394 TOPS, HBM 819 GB/s) · **v6e-1 Trillium** (bf16 918 TF/s, int8 1836 TOPS, HBM 1640 GB/s). Full tables and reproduction scripts: [engine/README.md](engine/README.md), [engine/block/README.md](engine/block/README.md), [engine/model/README.md](engine/model/README.md), [engine/zimage/README.md](engine/zimage/README.md), [engine/h3/README.md](engine/h3/README.md).

### Key Kernels

| Kernel | Shape | TPU v5e-1 | TPU v6e-1 (Trillium) | Baseline |
| --- | --- | ---: | ---: | --- |
| FlashAttention (bf16, H=24, D=128) | S=4096 | **1.31 ms** (157 TF/s) | **0.666 ms** (309 TF/s); 0.546 ms with `FA_ONES=1` | v5e: 1.34 ms tokamax / 1.42 ms Pallas / 1.59 ms sglang-jax; v6e: 0.633 ms maxdiffusion |
| W8A8 ConvRot GEMM | 4096×3072 · 3072×12288 | **0.876 ms** (353 TOPS) | **0.234 ms** (1321 TOPS) | v5e: 0.878 ms Pallas / 0.925 ms sglang-jax / 1.629 ms XLA bf16; v6e: 0.262 ms sglang-jax / 0.266 ms Pallas / 0.391 ms XLA bf16 |
| W8A8 ConvRot GEMM | 4096×12288 · 12288×3072 | **1.069 ms** (289 TOPS) | **0.384 ms** (806 TOPS) | v5e: 1.121 ms Pallas / 1.664 ms XLA ConvRot; v6e: 0.392 ms XLA bf16 / 0.471 ms Pallas / 0.615 ms XLA ConvRot |
| Fused QK RMSNorm + RoPE + Transpose | S=4096, C=3072 | **175 µs** (586 GB/s) | **115 µs** (891 GB/s) | v5e: 172 µs maxdiffusion / 971 µs XLA; v6e: 100 µs maxdiffusion fused, 113 µs exact / 532 µs XLA |
| Gated Residual + adaLN | S=4096, C=3072 | **157 µs** (639 GB/s) | **81 µs** (1237 GB/s) | v5e: 153 µs XLA / 158 µs Pallas; v6e: 75 µs XLA / 81 µs Pallas |

The 0.546 ms on the v6e comes from a later tuning run (`tune/tpu_v6e.json`), not from
the side-by-side comparison with maxdiffusion. The v5e column used libtpu 0.0.50. Newer builds run the attention kernel in about
1.25 ms; the other projects were not all remeasured with them. The GEMM times
include the ConvRot rotation. Plain W8A8 in XLA, without it, takes 0.897 / 1.075 ms
on the v5e and 0.234 / 0.317 ms on the v6e for the two shapes, at a larger
quantization error when activations have outliers.

### Model components and denoising steps

All TUDA rows here run W8A8; the baselines say what they run. Wan uses fixed-seed
random weights and excludes text encoding, sampling and VAE. Z-Image times **one
DiT step**, not an entire image. Its W8A8 images measure 28.7 dB PSNR (1024×1024)
and 16.4 dB (512×512) against bf16; at the smaller size the composition changes.
H3 routed attention is approximate; its timings predate the padding fix. See [Wan measurements](engine/model/results_v5e.jsonl)
and [Z-Image quality comparisons](engine/zimage/README.md).
For current single-chip correctness checks, including the synthetic H3
denoiser, see [the validation record](test/tpu/results_v5e_20261222.json).

| Model | Workload | TPU v5e-1 | TPU v6e-1 | Baseline |
| --- | --- | ---: | ---: | --- |
| Wan DiT Block (W8A8, 12–13 calls) | S=4096 | **5.09 ms** (fused) / **5.14 ms** | **2.16 ms** | v5e: 8.76 ms bf16 / 6.20 ms int8 (maxdiffusion); v6e: 3.51 ms bf16 / 2.78 ms int8 |
| Wan2.2 TI2V-5B (W8A8, 30 blocks, 393 calls) | 1 denoising step | **167.6 ms** | — | 265.5 ms bf16 / 207.7 ms int8 (maxdiffusion) |
| Z-Image-Turbo 6B (W8A8, pure C++ `zimage_host_fused`, 198 calls) | 1024×1024 / 512×512 | **241.7 ms** / **59.4 ms** | — | 445 ms / 103 ms (maxdiffusion bf16); 855 ms / 93 ms (XLA bf16) |
| [MiniMax H3](engine/h3/README.md), 50 blocks, raw INT8, C++ | S=4096, 1085 live, varlen, 20 resident | **1.824 s** stack / 1.885 s step | — | 2.961 s stack with no resident layers |
| MiniMax H3, 50 blocks, raw INT8, C++ | S=32768, 29969 live, none resident | **8.70 s** routed stack / 10.74 s step | — | 13.30 s varlen stack / 15.29 s step |

Pure-C++ `zimage_host` / `zimage_host_fused` load a single `5.93 GB` `.safetensors` file, fold timestep MLP + adaLN + donated-buffer FlowMatch Euler updates into one executable, hit the disk executable cache in **`52–60 ms`**, and share one compiled program across `512×512` and `1024×1024`.

## Build & Install

### Part 1 — Runtime, packer and host checks

Use CMake ≥ 3.20, Ninja and a C++17 compiler (Clang recommended). No TPU or
LLVM development libraries required. This builds the driver, **not** the
ClangIR compiler or `tpu-opt`. Python, NumPy and CPU JAX enable extra tests;
see [release verification](docs/release.md).

```sh
cmake -S . -B build-host -G Ninja
cmake --build build-host
ctest --test-dir build-host --output-on-failure
```

### Part 2 — Full compiler (Linux x86-64)

Run these commands from the repo root. Use Clang, lld, Ninja, CMake ≥ 3.31
and Python 3. Use `scripts/difftest_env.sh` and set `TUDA_DIFFTEST_PYTHON` if
you want the optional Pallas lowering tests. A system Clang without CIR
cannot replace the pinned compiler.

```sh
scripts/fetch_deps.sh deps                               # pinned llvm-project + sparse xla
scripts/build_llvm.sh deps/llvm-project deps/llvm-build  # needs CMake >= 3.31 (~3.5 h on 4 cores)

cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang \
  -DTUDA_ENABLE_MLIR=ON \
  -DMLIR_DIR=$PWD/deps/llvm-build/lib/cmake/mlir \
  -DClang_DIR=$PWD/deps/llvm-build/lib/cmake/clang \
  -DTUDA_XLA_SOURCE_DIR=$PWD/deps/xla \
  -DTUDA_CLANGIR_CXX=$PWD/deps/llvm-build/bin/clang++ \
  -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld
ninja -C build && ctest --test-dir build --output-on-failure
```

There is no public prebuilt LLVM archive yet, so the first build takes hours.
[Release verification](docs/release.md#prebuilt-llvm) describes how to reuse one.

For minimal Linux containers, install `zlib1g-dev libzstd-dev liblzma-dev libxml2-dev`. For TPU execution (`test/tpu`, `tuda_tune.py run`, engine benchmarks), install [test/tpu/requirements.txt](test/tpu/requirements.txt) (`jaxlib==0.12.1`, `libtpu==0.0.55`; older libtpu `<= 0.0.54` needs `tuda-cc --i1-as-i32`).

### Relocatable SDK & AOT deployment

```sh
cmake --install build --prefix /opt/tuda
# Add -DTUDA_INSTALL_CLANG_TOOLCHAIN=ON to bundle ClangIR clang++ and its builtin headers.
```

Downstream CMake projects use `find_package(TUDA REQUIRED)` and link `TUDA::runtime`. For AOT inference, ship `tuda-engine`, a precompiled `--bundle` directory and
matching `.safetensors` inputs/weights to a TPU host with `libtpu.so`.
Model JIT needs the TUDA sources (`--repo-root`) and the full toolchain.
Online tuning also requires Python, JAX and the target device.

## Compile, Graph Assembly & Dynamic Bucketing

**Single kernel (`tuda-cc`)** — emit StableHLO + typed C++ host header (`tuda_kernels::call::NAME`):

```sh
build/compiler/tuda-cc/tuda-cc examples/vector_add/vector_add_kernel.cpp \
  --operand 'f32[32,128]' --operand 'f32[32,128]' --result 'f32[32,128]' \
  -o vector_add.stablehlo.mlir --header vector_add.tuda.h
```

Repeat `-k NAME` to compile multiple kernels in one invocation; pass `--emit cir|mosaic|bytecode` to stop early.

**[Device optimization](docs/optimizer.md)** — `--kernel-opt 2` rewrites loops,
overlaps blocking copies and merges grid steps. Level 0 is the default.
Use `--merge-steps 1` to keep the grid or `--fast-math` to allow rounding changes.
See [v5e benchmarks for 14 kernels](test/tpu/plain/README.md).

**Multi-kernel StableHLO graphs (`tuda::runtime::Graph`)** — fuse sequences of TUDA kernels into one PJRT executable with intermediate tensors kept in HBM, buffer donation (`alias=0:0` / `g.Output(v, reuse)` -> `tf.aliasing_output`), and disk executable caching (`Client::CompileCached`):

```cpp
tuda::runtime::Graph g("matmul_add");
auto a = g.Input(tuda_kernels::matmul_bf16.operands[0]);
auto b = g.Input(tuda_kernels::matmul_bf16.operands[1]);
auto r = g.Input(tuda_kernels::add_256.operands[1]);
auto c = tuda_kernels::call::matmul_bf16(g, a, b);
g.Output(tuda_kernels::call::add_256(g, c, r));
auto exe = client.CompileCached(g.ToStableHlo(), "/tmp/tuda-cache");
```

**Dynamic bucketed shapes (`grid=?`)** — compile once per bucket capacity `S` and pass live length `n <= S` at runtime (`Graph::CeilDiv`, `tuda/runtime/buckets.h`), masking padding rows in attention ([docs/dynamic_shapes.md](docs/dynamic_shapes.md)).

### Asynchronous host dispatch

Use `ExecuteAsync` for independent requests. Combine small dependent kernels in
a `Graph`, or queue them: `TakeOutputs()` returns the output handles before the
execution completes, and a later submission may use them.

```cpp
auto first = exe.ExecuteAsync({&a, &b});
auto second = exe.ExecuteAsync({&c, &d});
// Prepare other work while the TPU runs.
auto results1 = first.Wait();
auto results2 = second.Wait();
```

`Wait()` consumes the execution and returns the same outputs as `Execute()`.
It reports completion errors. Dropping a live handle waits and discards the
result, so keep it alive to overlap work. Never resubmit a donated buffer.

### Execution plans

`tuda::plan` separates the stages of a model from their schedule: how many
stages share an executable, how many dispatches are queued, and which weights
stay in HBM or are prefetched. It shares executables between equal segments and
frees buffers after their last use. `tuda-engine --tune-plan`
compares schedules on the attached device, checks that outputs are identical,
and remeasures its choice. It changes no default.

On a v5e-1, eight dependent attention calls ran 2.0× (S=2048) to 7.1× (S=256)
faster than with a host wait after each call. At S=2048 a queue alone gives the
whole gain, at S=256 one graph gives most of it, and at S=512 and S=1024 a short
queue of small graphs is fastest. On the real 50-layer H3 checkpoint loading the
streamed weights dominates instead: loading four blocks at once, now the default,
cut a 4096-row step from 3.26 s to 2.17 s. See the [plan API, measurements and limits](docs/tuda-plan.md),
[dispatch benchmarks](engine/bench/dispatch.md) and
[H3 grouping and queueing](engine/h3/README.md#grouping-resident-layers).

## Autotuning (`tuda-tune`) & Kernel Evolution (`tuda-evolve`)

Declare tunable tiles and validity constraints right in C++ (`include/tuda/tune.h`):

```cpp
TUDA_TUNABLE(FA_BQ, 256, 512, 768, 1024, 1536, 2048, 2304);
TUDA_TUNABLE(FA_BK, 256, 512, 768, 1024, 1536, 2048, 2304);
TUDA_TUNE_REQUIRE(FA_S % FA_BQ == 0 && FA_S % FA_BK == 0);
TUDA_TUNE_SET(FA_NQ, FA_S / FA_BQ);
TUDA_TUNE_SET(FA_NK, FA_S / FA_BK);
```

- **`compiler/tuda-tune/tuda_tune.py`** splits search into `build` (CPU compilation), `run` (crash-resumable TPU timing with `--sync`, `--workload` dynamic-shape weights, and alternating `--finals` tournament rounds), and `pick` (writes `tune/tpu_v5e.json` / `tune/tpu_v6e.json`). Without a TPU, `estimate --device v5e --db DB` chooses by a cost model instead: on kernels like those it was fitted on, 0 to 8% slower than the best configuration on a v5e, where the defaults in the sources are 7 to 59% slower ([details](compiler/tuda-evolve/README.md#calibrating-the-estimate)). `auto_tune.py` drives entire model specs in `compiler/tuda-tune/specs/`.
- **`tuda-cc --tune-db tune/tpu_v5e.json --tune-device 'TPU v5 lite'`** automatically applies tuned parameters (use `--tune-kernel NAME` when renaming a kernel in a graph). On v6e, v5e tile choices run up to 14% slower than v6e's own DB.
- **`compiler/tuda-evolve/`** wraps `tuda-tune` with structural kernel evolution: CPU lint, full knob compilation, Mosaic simulator verification, calibrated cost-model gating, and interleaved TPU judging against an independent XLA reference ([compiler/tuda-evolve/README.md](compiler/tuda-evolve/README.md)).

### Tuning and cache compatibility

`--autotune db` reads an existing DB. `--autotune miss` searches on the
attached device when needed and persists winners. Use a writable, per-device
DB, not the shipped presets. Fixed fused epilogues and shared-grid companions
reuse their resolved configuration. See [engine configuration](engine/README.md#online-tuning).
Rebuild older bundles after upgrading. JIT keys now track transitive includes
and toolchain changes; generated `--write-config` manifests can contain local
paths.

## Verification

- [Host CI](.github/workflows/ci.yml) checks the frontend, installed SDK, mock
  PJRT, tuning, and CPU references. The Linux JAX job also executes the H3
  routing graph with poisoned padding. Lit, ClangIR, simulation and
  [Pallas IR comparisons](test/difftest/README.md) need the full compiler. They
  are run by hand, or with the manual job in the same workflow.
- [TPU validation](test/tpu/README.md) compares the same wrapper and inputs
  with each kernel body. The harness distinguishes numerical equality
  from byte identity. [Fuzz tests](test/fuzz/README.md) compare host C++
  against the interpreter and TPU, and optimized kernels against
  unoptimized ones; see the documented open cases.
- [TorchTPU validation](interop/torchtpu/README.md#reproduce) separates
  CPU export/contract checks from on-device forward, backward and timing.

## Current C++ Subset Limitations

A kernel has no stack, heap or call stack: every call is inlined and every local
becomes registers. Within that, ordinary C++17 works.
[test/frontend/cxx](test/frontend/cxx) holds one small kernel per feature, each
compared with the host compiler, and one per limit with its error message
(`unsupported.cpp`).

- Control flow: `if`, `for`, range-based `for`, `while`, `do`, `break`,
  `continue`, `switch` (shared labels and fall-through), `goto` (also into nested
  blocks and out of `tuda::run_scoped`) and early `return`. Not: `goto` into a
  `switch` case or a `for` condition or step, statements of a `switch` outside
  its cases, `for` loops with destructors in the header, exceptions.
- Locals: numbers, Tiles and refs, structs and classes (members, inheritance,
  operators, destructors), C arrays, `std::array`, `std::pair`, `std::tuple`,
  references and pointers into locals, lambdas. Not: bit-fields, variable-length
  arrays, arrays above 8192 elements.
- An array index may be a run-time value. A loop with a constant trip count is
  unrolled when its variable indexes an array (up to 1024 iterations and about
  16,000 operations); otherwise the access compares the index with every element
  it can reach. That is fine for small tables and slow for large ones, and more
  than 1024 elements are an error: pass such a table as an operand.
- Constants: `constexpr` and `const` tables, also of structs and of pointers to
  other tables. Not: globals or `static` locals that change.
- Scalars: the TPU computes on 32-bit integers and floats. `short` and `char`
  become 32-bit integers and 64-bit integers pairs of them, with the results C++
  gives; a 64-bit operation costs several instructions, and a division whose
  operands do not fit in 32 bits a loop of 64 steps. There is no `double`: one
  operation on floats that is rounded to float at once works (`x * 0.5`), any
  other is an error (write `0.1f`).
- Math: `std::` and `tuda::` functions with a TPU instruction. `exp`, `log`,
  `pow`, `sin`, division and `sqrt` round as the TPU does, not as the host. `fmod`,
  `asin`, `acos`, `sinh`, `cosh`, `log10` and a few others are errors that name a
  replacement.
- Tiles: the operators, `?:`, `t[k]` to read or assign one element (`k` counts row
  by row), `__builtin_convertvector` and `__builtin_elementwise_*`. Not `++t`; write
  `t += 1`.
- Calls: any function defined in the same translation unit. Not: recursion,
  virtual calls, and function pointers that are only known at run time.
- Grid annotation arguments must use the supported literal spellings.

## License

TUDA is distributed under the [Apache License 2.0](LICENSE). Parts are based on
JAX, OpenXLA and SGLang code under the same license; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights and libtpu are not
included and have their own terms. The [MiniMax H3 license](engine/h3/README.md)
excludes the EU, the UK, South Korea and the USA.
