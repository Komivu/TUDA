# TUDA kernels in PyTorch on TPU

Compile once on a Linux build host; ship the resulting StableHLO file and
`tuda_torch.py`. Neither adapter needs TUDA, LLVM or a second PJRT client on the
serving host. They use the same serialized Mosaic kernel, not an approximation
written in Python.

| `torch_op(..., backend=...)` | What enters TorchTPU | Dependency |
| --- | --- | --- |
| `"jax"` (default) | Public `torch.tpu.pallas.jax_op` wrapping a JAX FFI call | JAX; TorchTPU 0.3.0 warns this API is experimental |
| `"stablehlo"` (opt-in) | Original `tuda-pack` module via the private MLIR registry, plus a PyTorch custom op and fake implementation | No JAX; tied to TorchTPU internals. No automatic fallback |

## First operator

With `tuda-cc` from the [SDK](../../README.md#install), in the repository root:

```sh
tuda-cc examples/vector_add/vector_add_kernel.cpp \
  --operand 'f32[32,128]' --operand 'f32[32,128]' --result 'f32[32,128]' \
  --kernel-opt 2 -o add.mlir
```

On the TPU host, make the module importable with
`export PYTHONPATH="$PWD/interop/torchtpu:$PYTHONPATH"` or use
`<SDK>/share/tuda/python` from a CMake install. In a fresh Python 3.13 environment:

```sh
python -m pip install 'torch==2.15.0+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install 'torch_tpu==0.3.0' 'libtpu==0.0.55' numpy
# Only for backend="jax":
python -m pip install 'jax==0.12.2' 'jaxlib==0.12.2'
```

```python
import torch, torch_tpu, tuda_torch

add = tuda_torch.torch_op("add.mlir", backend="stablehlo")
x = torch.ones((32, 128), dtype=torch.float32, device="tpu")
y = add(x, x)
torch.testing.assert_close(y.cpu(), torch.full((32, 128), 2.0))
```

Register **before** tracing. `torch_op` names the operator after the kernel, the
adapter and a hash of the module, e.g. `tuda::vector_add__stablehlo_3c7b…`. To load
an exported graph in a new process, register the same module with the same adapter first.

### Names of your own

If you pass a name, it must change whenever the kernel does, **also between processes**:
`torch.compile` keeps an on-disk graph cache that goes by the operator name. We registered
an addition under a fixed name, then a subtraction under the same name in the next
process. Eager mode subtracted, but the compiled function still added, without an
error, on all 4096 elements and with both adapters
([log](results/graph-cache-v6e-20261231.jsonl)). Use
`kernel.versioned_name("ops::gemm_up", backend=...)`, or give every build its own
`TORCHINDUCTOR_CACHE_DIR`, set before PyTorch is imported. The hash does not cover
Python code around the operator, such as a backward function.

## Contract

* Use trusted, unmodified single-call output from `tuda-cc` or `tuda-pack`.
  The adapter checks the wrapper, not the safety or semantics of the bytecode.
  It is not a general MLIR parser: do not pass a graph or reprint the module.
* Inputs are tensors on one TPU, with fixed shapes, dtypes and row-major layouts.
  Use `dynamic=False` for `torch.compile`. Select another specialization or a
  PyTorch implementation for other shapes. No implicit reshape or precision cast.
* The operator is functional. Aliases, side effects and collectives are not
  supported. A single result is a tensor; several are returned as a tuple.
* TUDA does not derive gradients. `register_backward(op, backward)` saves the
  inputs and outputs; `backward(inputs, outputs, grads)` returns one gradient or
  `None` per input. See the causal attention example in [validate.py](validate.py).

## Reproduce

```sh
# Linux compiler host; Python stdlib only. Drop --bench on both build and run
# for vector add and causal attention only.
python interop/torchtpu/validate.py build /tmp/kernels --bench
# Linux host with the matching wheels; no device needed:
python interop/torchtpu/validate.py check /tmp/kernels --backend stablehlo
JAX_PLATFORMS=cpu python interop/torchtpu/validate.py check /tmp/kernels --backend jax
# TPU host. Run each in its own process:
python interop/torchtpu/validate.py run /tmp/kernels --backend stablehlo --bench
python interop/torchtpu/validate.py run /tmp/kernels --backend jax --bench
```

`check` runs fake tensors and strict `torch.export`. The JAX route additionally
runs the TorchTPU **static** verifier. Neither validates Mosaic arithmetic.
`run` checks two distinct add inputs and a replay, then the causal forward and
three hand-written gradients against CPU float64 autograd. The benchmark reports
first-call wall time separately from interleaved, synchronized chains. Its p95
is across chain averages, **not** single-request p95 or pure device time.
See [integration notes](../../docs/torchtpu.md) for the upstream boundary.

To compare tiles, build a second set from a tuning database and time both in one process:

```sh
python interop/torchtpu/validate.py build /tmp/tuned --bench --tune-db v6e
python interop/torchtpu/compare.py /tmp/kernels /tmp/tuned --backend jax
```

## Results

Milliseconds per call, one chip, `torch.compile`, public adapter. The tiles are those of
each chip. Medians include dispatch. An attention sample is 20 dependent calls, an FF2
sample one synchronized call.

| | v5e, TUDA | v5e, baseline | v6e, TUDA | v6e, baseline |
| --- | ---: | ---: | ---: | ---: |
| Attention, bf16, 24 heads, 4096 tokens; baseline SDPA | 1.241 | 1.303 | 0.546 | 0.679 |
| FF2, W8A8 ConvRot, 4096 × 12288 → 3072; baseline the same math in XLA | 1.417 | 3.539 | 0.652 | 1.576 |

The v6e numbers come from a paired run with rotating order, the v5e numbers from two
separate scripts. Details follow for each chip.

## Colab v6e-1 validation, 2026-12-31 UTC

Commit `e0e27d9`, Python 3.13, torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.55, JAX
0.12.2 only for the JAX process. Both sets of modules were compiled with `tuda-cc` on
the same machine: one with the tiles of the v5e, one with those in `tune/tpu_v6e.json`.
That file was not searched again.
[Modules](results/build-v6e-20261231.jsonl) · [Samples](results/paired-v6e-20261231.jsonl).

| Process / operator | v5e tiles p50 | v6e tiles p50 / p95 | Baseline p50 | Against baseline |
| --- | ---: | ---: | ---: | ---: |
| Direct / attention | 0.709 | 0.544 / 0.545 | SDPA 0.677 | 1.25× |
| Public / attention | 0.711 | 0.546 / 0.548 | SDPA 0.679 | 1.24× |
| Direct / FF2 | 0.608 | 0.590 / 0.609 | – | – |
| Public / FF2 | 0.678 | 0.652 / 0.678 | XLA 1.576 | 2.42× |

* With the v5e's tiles, attention is **slower** than SDPA on a v6e. Choose tiles per chip.
* Attention uses 2048 × 2048 tiles with `FA_ONES=1` on the v6e. Relative L2 against float64
  on 32 query rows per head: 0.00281 (v6e tiles), 0.00285 (v5e tiles), 0.00228 (SDPA). The two
  TUDA builds differ from each other by 0.0039, so changing tiles changes the rounding.
* FF2 uses `GM_NBUF=4` instead of 2. Both builds and XLA gave the same bytes, and the
  first 32 rows equal the CPU reference.
* Each operator gave the same bytes in eager mode and under `torch.compile`. Causal
  attention with its handwritten gradients passed: the largest relative L2 error was 0.381%.
* These runs showed the reused graph described under [names](#names-of-your-own). The
  numbers above were measured with names that contain the hash.

`compare.py` is a tidied version of the script that made these samples. In the
log, `baseline` means the v5e tiles and `tuned` the v6e tiles.

## Colab v5e-1 validation, 2026-12-30 UTC

Python 3.13, torch 2.15.0+cpu, torch_tpu 0.3.0, libtpu 0.0.55,
JAX/jaxlib 0.12.2 **only** for the JAX process. No TorchTPU patches.
[Build log](results/build-v5e-20261230.jsonl) ·
[Export checks](results/static-v5e-20261230.jsonl) ·
[Run log](results/v5e-20261230.jsonl) · [FF2 log](results/ff2-v5e-20261230.jsonl).

* Both adapters passed add/replay and strict full-graph compilation.
  Direct import also ran in a venv without JAX. Meta tensors and strict
  export passed for all eight artifacts. The public route passed TorchTPU's
  static contract and lowering checks.
* Causal attention, f32, Q `[2,2,256,128]`, K/V `[2,2,512,128]`, scale 1:
  relative L2 errors against float64 were 0.249% for the output and
  0.381%, 0.379%, 0.271% for dQ/dK/dV. These numbers agree across adapters
  and eager/fullgraph. This tests the handwritten derivatives of the first
  output, not differentiation of the two saved statistics.
* Non-causal attention, bf16 `[1,24,4096,128]`, TUDA tiles 2048 × 1024:
  relative L2 against float64 on 32 query rows per head was 0.00284 for
  TUDA and 0.00229 for SDPA. Medians in ms per call over 21 interleaved
  rounds of 20 dependent calls:

| Process | TUDA eager | SDPA eager | TUDA compiled | SDPA compiled |
| --- | ---: | ---: | ---: | ---: |
| Direct StableHLO | 1.238 | 1.323 | 1.238 | 1.301 |
| Public JAX | 1.244 | 1.326 | 1.241 | 1.303 |

The direct route removes a dependency, not a large fraction of attention
execution time. For the f32 streaming gate `[32768,512]`, level 2 reduced
the direct operator from 0.521 to 0.322 ms with identical output bytes.
That is a comparison with level 0 **of the same build**. Stock compiled
PyTorch took 0.318 ms. These numbers do not establish a general advantage.

### FF2: matched W8A8 and a row-count fallback

[convrot.py](convrot.py) is a small inference-only `nn.Module`. Use the
`ff2.mlir` built by `validate.py build --bench`:

```sh
python interop/torchtpu/convrot.py /tmp/kernels/ff2.mlir --backend stablehlo
python interop/torchtpu/convrot.py /tmp/kernels/ff2.mlir --backend jax --xla
```

4096 × 12288 by 3072 × 12288 (transposed), synthetic prepacked int8 weights
and f32 column scales. Both TUDA and the XLA baseline rotate groups of 256
with a normalized Sylvester matrix, quantize each row to int8, accumulate
in int32, dequantize and return bf16. TUDA uses BM=BN=512, KC=12288, two
weight buffers and a 100 MiB VMEM limit. XLA is the JAX expression in the
example, via the same public `jax_op` path, not a tuned Pallas kernel or the
best possible XLA implementation. No packing or host transfers are timed.

| Process / operator | Eager p50 / p95, ms | Compiled p50 / p95, ms |
| --- | ---: | ---: |
| Direct / TUDA | 1.471 / 1.564 | 1.480 / 1.529 |
| Public / TUDA | 1.490 / 1.577 | 1.417 / 1.457 |
| Public / XLA | 3.859 / 3.902 | 3.539 / 3.587 |

Here each sample is **one** synchronized call, 41 interleaved samples per
variant after warm-up. First calls in the log include initialization and
compilation and can reuse caches. The allocator's peak delta was 24 MiB
(the output), not total HBM or VMEM usage. On these inputs the first 32
rows agreed numerically with the CPU quantized reference; the full XLA
and TUDA outputs also had zero relative L2. This is not a comparison
with the original unquantized weights or a model quality measurement.

With a different row count the example uses TorchTPU operations. This
0.3.0 wheel rejected `aten::_int_mm`. The fallback therefore computes exact
integer partial sums in chunks of 1024 with bf16 inputs and f32 accumulation
and sums the chunks in int32. The 32-row fallback matched the CPU reference
in both modes; it is not the performance baseline in the table.

### Reusing the backend compilation cache

In a separate direct-import FF2 run, the first synchronized eager call took
2925 ms with empty caches, then 17.1 and 17.4 ms in two fresh Python processes.
TorchTPU logged 43, 0 and 0 compilations across those processes, respectively,
including the fallback. This is **not** model load time: inputs, imports and
registration precede the timer. The first call to the compiled wrapper still
took 268–280 ms. [Cache run log](results/cache-v5e-20261230.jsonl).

```sh
# Use fresh names for the experiment and reuse those names between processes.
export TORCH_TPU_TIER2_COMPILATION_CACHE="tuda-ff2-$$"
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="$(mktemp -d)"
for run in 1 2 3; do
  python interop/torchtpu/convrot.py /tmp/kernels/ff2.mlir --backend stablehlo --rounds 21
done
```

These settings are experimental. Use a private directory on a trusted host.
This cache belongs to TorchTPU, not TUDA's standalone PJRT runtime. Do not
ship cache entries with the StableHLO modules.

## Earlier measurements

TPU v5e-1, 2026-12-22, torch 2.15.0, torch_tpu 0.3.0, jax 0.12.2, libtpu 0.0.55.
Median of 9 interleaved rounds of dependent calls (40 for attention, 20 for the
feed-forward).

Attention, bf16, 24 heads, 4096 tokens, head size 128, eager:

| Implementation | Time | Relative L2 error against float64 |
| --- | ---: | ---: |
| **TUDA** (2048 x 1024) | **1.256 ms** | 0.0029 |
| `scaled_dot_product_attention` | 1.332 ms | 0.0023 |
| Tokamax 0.0.12 splash, best of four block sizes (1024 x 2048) | 1.364 ms | 0.0040 |

This table was measured with jax 0.12.1, since Tokamax did not import with
0.12.2. Its kernel was called without the transposes of its public API, but it
takes the softmax scale as a separate multiply. A fifth block size ran out of
memory.

Feed-forward `nn.Module` (LayerNorm, 3072 -> 12288, GELU, 12288 -> 3072, 4096
tokens):

| Linear layers | eager | `torch.compile` | Relative L2 error of the update |
| --- | ---: | ---: | ---: |
| **TUDA W8A8 ConvRot** | **2.52 ms** | **2.47 ms** | 0.018 |
| `nn.Linear`, bf16 | 4.70 ms | 3.82 ms | 0.005 |

Errors are against float32 with random weights, so they say nothing about model
quality. The 3072 -> 12288 kernel matched the NumPy int8 reference exactly on the
64 rows checked.

Backward pass of causal attention (f32, 2 x 2 x 256 queries, 512 keys): the
output and the gradients of q, k and v are bit-identical to `jax.vjp` of the
Pallas operator, and within 0.5% of float64 autograd on the CPU.

Not tested in this run: v6e, several chips, aliasing kernels (rejected by `load`) and a
whole model.

`test_tuda_torch.py PATH/TO/tuda-pack` checks the exported module without a TPU.
