# TorchTPU interoperability

TUDA is an independent project. Nothing here is a supported PyTorch backend, a
Google endorsement or a claim of parity with Kiln.

There are two routes from a compiled TUDA kernel into TorchTPU:

| Route | Status |
| --- | --- |
| `torch.tpu.pallas.jax_op`, a public Python interface that TorchTPU marks as experimental at run time | **Works.** Measured on one v5e-1 on 2026-12-22: [adapter, setup and results](../interop/torchtpu/README.md) |
| `BuildMosaicCustomCall`, an internal C++ helper | Proposal, not tried. The rest of this page describes it. |

Use the first one. The second would avoid JAX in the PyTorch process, but it
depends on an interface that still changes and supports a single result.

## The C++ route: boundary

TorchTPU's [documented custom kernel options](https://github.com/google-pytorch/torch_tpu/blob/main/docs/custom_kernels.md)
are distinct from its internal C++ [Kiln](https://github.com/google-pytorch/torch_tpu/tree/main/csrc/internal/mosaic/kiln)
builder. Kiln traces C++ callbacks to construct Mosaic. TUDA instead compiles a
subset of C++ through ClangIR. Both can produce a serialized Mosaic kernel.
Use that artifact as the boundary; the TorchTPU process need not link a second
LLVM, ClangIR, or TUDA's PJRT runtime.

The candidate consumer is the **experimental** C++ helper
[`BuildMosaicCustomCall`](https://github.com/google-pytorch/torch_tpu/blob/e022828744241003900b15ce43c24332b757609b/csrc/experimental/precompiled_kernels/mosaic_custom_call.h).
It accepts serialized Mosaic, parameter and result XLA shapes, metadata routing
and optional single-result aliasing. It returns an HLO module, not a PyTorch
operator. This is not a public extension ABI. Recheck the helper and
[its tests](https://github.com/google-pytorch/torch_tpu/blob/e022828744241003900b15ce43c24332b757609b/csrc/experimental/precompiled_kernels/mosaic_custom_call_test.cc)
against the consumer revision.

## First fixture: one stateless kernel

From a full TUDA compiler build on Linux:

```sh
mkdir -p build/interop
build/compiler/tuda-cc/tuda-cc examples/vector_add/vector_add_kernel.cpp \
  -k vector_add --emit bytecode --mosaic-version 15 -o build/interop/add.mosaic.bc
build/runtime/tuda-pack --kernel-name vector_add --body build/interop/add.mosaic.bc \
  --mosaic-version 15 --operand 'f32[32,128]' --operand 'f32[32,128]' \
  --result 'f32[32,128]' -o build/interop/add.stablehlo.mlir
ctest --test-dir build -R '^tuda-cc.vector_add.same_as_tools$' --no-tests=error
```

Only `add.mosaic.bc` is the payload. Do not pass StableHLO text, a Base64
string, unversioned Mosaic IR or a PJRT executable. The second command creates
an independent TUDA wrapper for comparison. The CTest checks TUDA's packaging,
not TorchTPU execution. The [v5e smoke run](../test/tpu/README.md#release-check-2026-12-22)
verified the raw bytecode using TUDA's own C++ consumer only.

In a TorchTPU checkout, build a test alongside the helper. Supply the binary
bytes with their full length, two `F32[32,128]` parameters and one same-shaped
result (minor-to-major layout `{1,0}`), `operand_to_metadata={-1,-1}`, no
alias and no operand transform. Follow the helper's requirement to compile
the scheduled module with HLO passes disabled. Verify the consumer's libtpu
accepts the chosen serde version before extending the experiment. Exercise two
distinct inputs, then the first again; compare every element against PyTorch
and a TUDA execution. An unsupported version should fail explicitly.

## What would warrant upstream adoption?

1. Report the fixture result, **including failures**, with TUDA and TorchTPU
   revisions, TPU generation, libtpu build, dtype, shape and layout. For the
   C++ route no such measurement exists yet.
2. Benchmark one useful supported workload, e.g. W8A8 ConvRot FF2, with the
   same math, packing, precision, shape and VMEM budget. Compare matched tiles
   and separately tuned tiles. Separate artifact generation, cold backend
   compile, warm cache load, device execution and end-to-end p50/p95 latency.
   Include numerical error, memory use and a fallback for unsupported shapes.
3. Discuss the smallest maintainable consumer-side change with maintainers
   before proposing code. Follow [TorchTPU's contribution process](https://github.com/google-pytorch/torch_tpu/blob/main/CONTRIBUTING.md)
   (issue first for nontrivial changes, CLA, focused tests and review).
   A useful first outcome is a reproducible interoperability test, not
   replacing Kiln or adding a full toolchain to TorchTPU's build.
