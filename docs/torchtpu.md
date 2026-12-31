# TorchTPU interoperability

TUDA is an independent project. Nothing here is a supported PyTorch backend, a
Google endorsement or a claim of parity with Kiln.

Two routes work today without a TorchTPU fork. A third is a possible C++
experiment, not a requirement for either Python adapter.

| Entry point | Artifact | Status |
| --- | --- | --- |
| `torch.tpu.pallas.jax_op` | JAX FFI export of the same backend config | **Default**, public API; the 0.3.0 wheel warns it is experimental |
| `tpu_torch_pallas.register_custom_kernel` | The complete, unchanged StableHLO module | **Opt-in** `backend="stablehlo"`, private API; no JAX needed |
| `BuildMosaicCustomCall` | Raw serialized Mosaic | Private C++ helper, not exercised here |

[Run the examples and benchmarks](../interop/torchtpu/README.md). The two
adapters were measured with the **0.3.0 wheel**, not a source build from
`main`. For the source-level review, see TorchTPU at
[`a178ed5`](https://github.com/google-pytorch/torch_tpu/tree/a178ed5d35d2e6fada086dcd065a26f75e39052e):
the [Python binding](https://github.com/google-pytorch/torch_tpu/blob/a178ed5d35d2e6fada086dcd065a26f75e39052e/csrc/internal/pallas/pallas_py.cc)
takes a name, key, serialized module and output descriptors. The
[registry](https://github.com/google-pytorch/torch_tpu/blob/a178ed5d35d2e6fada086dcd065a26f75e39052e/csrc/ops/custom_kernels.cc)
parses the module, specializes the function and imports it into the graph.
This is not the precompiled-kernel C++ helper below.

TUDA hashes the original module for the registry key, creates output descriptors
once on the meta device, and registers a functional `torch.library.custom_op`
with a fake implementation. Input and output types, order, layouts, aliases and
effects matter: extracting only the body from an arbitrary graph would silently
drop its other operations. The reader is deliberately restricted to the
single-call format emitted by the packer. Do not use it to vet untrusted code.

## Smallest upstream proposal

**Suggested issue title:** Support importing static, functional StableHLO custom
kernels without a JAX dependency.

* **User problem:** a kernel already compiled to a single StableHLO `@main`
  currently needs another JAX export to use the documented path, or a private
  registry binding. The latter works in TorchTPU 0.3.0 but is not an API contract.
* **Ask:** would maintainers accept a small public adapter over the existing
  registry, taking a trusted module, operator name and fixed tensor specs?
  Keep TUDA, other producers and their toolchains out of TorchTPU. Validate the
  real module signature on import, not by copying TUDA's text reader.
* **First tests:** an upstream-owned fixture with two inputs, a second fixture
  with multiple results, A/B/A replay, dtype/shape errors, name/key collisions,
  fake tensors, export, full-graph compile, and a registered backward. Start
  with one device and no effects, donation, collectives or dynamic dimensions.
* **Evidence:** [reproducer](../interop/torchtpu/validate.py) and
  [same-math W8A8 comparison](../interop/torchtpu/convrot.py). A successful
  static verifier run does not verify the opaque Mosaic program, and timings on
  one shape do not justify replacing Kiln or the stock attention implementation.

This is a discussion draft, not a filed issue or an upstream commitment. Follow
[TorchTPU's contribution process](https://github.com/google-pytorch/torch_tpu/blob/main/CONTRIBUTING.md)
before proposing nontrivial changes. In particular, agree on a use case and
owner first. If the registry is not intended for external consumers, the public
`jax_op` adapter remains usable independently.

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

### C++ fixture: one stateless kernel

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

For this C++ helper only, `add.mosaic.bc` is the payload. Do not pass StableHLO text, a Base64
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

Before proposing this lower-level route, record the exact consumer revision,
serde compatibility and failures. Separate artifact generation, cold compilation,
warm cache loads, device time and end-to-end latency. A benchmark of the Python
registry is not evidence that the HLO helper works.
