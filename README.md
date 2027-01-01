# TUDA

**Write TPU kernels in C++17. Run them from C++ or PyTorch.**

[![CI](https://github.com/Komivu/TUDA/actions/workflows/ci.yml/badge.svg)](https://github.com/Komivu/TUDA/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

TUDA is a compiler and runtime for Google Cloud TPU kernels. You write the loop over
blocks of an array, as you would in CUDA C++, and `tuda-cc` turns it into a file that
any TPU host can run. That host needs `libtpu.so`, but no compiler, and for C++
programs no Python or JAX.

> **Status: alpha**, for developers who want to try it. Tested on one TPU v5e chip and
> one v6e chip. [What is tested, and known limits](docs/compatibility.md).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.svg">
  <img src="docs/images/overview-light.svg" alt="A C++17 kernel is compiled by tuda-cc through ClangIR, Mosaic MLIR and an optional optimizer into a StableHLO file, which runs on a TPU from a C++ program or from PyTorch. tuda-tune measures tile sizes on the TPU.">
</picture>

1. **Write** a kernel that handles one block. The grid says how many blocks there are.
2. **Compile** it on any Linux machine. ClangIR parses real C++, and TUDA lowers it to
   Mosaic, the kernel language inside OpenXLA that JAX's Pallas also uses.
3. **Run** the file on a TPU. `libtpu` does the final compilation there.

## Install

Download the SDK for Linux x86-64 (Ubuntu 24.04 or newer) from
[Releases](https://github.com/Komivu/TUDA/releases). It contains everything up to step 3.

```sh
sudo apt install libstdc++-14-dev binutils      # to link host programs
tar -xf tuda-sdk-0.2.0-alpha.1-linux-x86_64.tar.xz
export PATH="$PWD/tuda-sdk-0.2.0-alpha.1-linux-x86_64/bin:$PATH"
tuda-cc --version
```

To change the compiler or use another platform, [build from source](docs/building.md).

## Your first kernel

```cpp
#include <tuda/tuda.h>

// A block of 8 x 128 floats. Grid step i works on block i.
using Rows = tuda::Window<tuda::VmemRef<float, 8, 128>, tuda::i, 0>;

TUDA_GLOBAL(tuda::grid<4>, tuda::semantics<tuda::parallel>)
void vector_add(Rows x, Rows y, Rows z) {
  z.store(x.load() + y.load());
}
```

Four steps of 8 rows cover arrays of 32 × 128. Save it as `add.cpp`, then compile it
for these shapes:

```sh
tuda-cc add.cpp --kernel-opt 2 -o add.mlir \
  --operand 'f32[32,128]' --operand 'f32[32,128]' --result 'f32[32,128]'
```

### Run it from PyTorch

Copy `add.mlir` and the SDK's `share/tuda/python/tuda_torch.py` to a TPU VM with
[TorchTPU](interop/torchtpu/README.md#first-operator):

```python
import torch, torch_tpu, tuda_torch

add = tuda_torch.torch_op("add.mlir", backend="stablehlo")   # no JAX needed
x = torch.ones((32, 128), device="tpu")
print(add(x, x))
```

It works in eager mode and under `torch.compile`, and
[takes a backward function](interop/torchtpu/README.md#contract) for training. The
`stablehlo` route uses a private TorchTPU interface; the default goes through the
public `jax_op` and needs JAX.

### Run it from C++

[hello_tpu.cpp](examples/hello_tpu/hello_tpu.cpp) has the kernel and `main()` in one file:

```sh
tuda-cc hello_tpu.cpp -o hello_tpu
TUDA_PJRT_PLUGIN=/path/to/libtpu.so ./hello_tpu      # on the TPU VM
```

The [runtime](docs/runtime.md) also joins several kernels into one program, caches
compiled programs on disk and queues work asynchronously.

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/performance-dark.svg">
  <img src="docs/images/performance-light.svg" alt="Milliseconds per call from PyTorch. Attention: 1.24 against 1.30 on a v5e, 0.55 against 0.68 on a v6e. INT8 matrix product: 1.42 against 3.54 on a v5e, 0.65 against 1.58 on a v6e.">
</picture>

Single chip, `torch.compile`, through the public adapter; v5e on 2026-12-30, v6e on
2026-12-31. Times include dispatch. These are two kernels where tuning pays, with
tiles chosen for each chip: attention built with the v5e's tiles took 0.71 ms on the
v6e, slower than PyTorch's own 0.68 ms. The matrix product includes TUDA's ConvRot
rotation, and the baseline is the same math written in JAX, not the best possible XLA
version. [Method, accuracy and raw data](interop/torchtpu/README.md#results).

For a broader picture, see [14 plainly written kernels](test/tpu/plain/README.md). They
run as fast as the same kernels in Pallas, or faster where the optimizer below applies.
Eleven beat XLA without a custom kernel, one is level and two are slower.

### The optimizer

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/optimizer-dark.svg">
  <img src="docs/images/optimizer-light.svg" alt="As written, each block is copied in, computed and copied out before the next starts. With --kernel-opt 2 these steps overlap between neighbouring blocks, and the output stays the same.">
</picture>

`--kernel-opt 2` overlaps copies with computation, merges small grid steps and moves
work out of loops. Kernels that wait for their copies gain the most, already tuned ones
little. The 14 kernels above ran between 1× and 3.6× as fast on a v5e. It is off by default.
[What it does](docs/optimizer.md).

`tuda-tune` searches for the best block sizes on a real chip, and `--tune-db v5e` or
`v6e` applies the settings that ship with the SDK. [Tuning](docs/tuning.md).

## What is in this repository

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/layers-dark.svg">
  <img src="docs/images/layers-light.svg" alt="The SDK contains the compiler, the kernel headers, the runtime, the tuner and the PyTorch adapter. Small kernels and the Z-Image, Wan and MiniMax H3 engines are examples that use it.">
</picture>

The model engines show how to build a whole model from TUDA kernels. They are
examples, not part of the SDK, and model weights have licenses of their own:
[Z-Image](engine/zimage/README.md), [Wan2.2](engine/model/README.md) and
[MiniMax H3](engine/h3/README.md), whose license excludes several countries.

## Documentation

| To | Read |
| --- | --- |
| see what C++ a kernel can use | [C++ in kernels](docs/cpp-subset.md) |
| learn the kernel API in depth | [Conventions](docs/conventions.md), [examples](examples) |
| call kernels from PyTorch | [PyTorch on TPU](interop/torchtpu/README.md) |
| split work over several chips | [Parallel strategies](examples/parallel/README.md) |
| call kernels from C++ | [Runtime](docs/runtime.md), [dynamic shapes](docs/dynamic_shapes.md), [execution plans](docs/tuda-plan.md) |
| make a kernel faster | [Optimizer](docs/optimizer.md), [tuning](docs/tuning.md), [automatic search](compiler/tuda-evolve/README.md) |
| check versions and limits | [Compatibility](docs/compatibility.md), [changes](CHANGELOG.md) |
| work on TUDA | [Building](docs/building.md), [contributing](CONTRIBUTING.md), [releasing](docs/release.md) |
| see how it is tested | [On a TPU](test/tpu/README.md), [against Pallas](test/difftest/README.md), [fuzzing](test/fuzz/README.md) |

## License

[Apache License 2.0](LICENSE). Parts are based on JAX, OpenXLA and SGLang code under the
same license, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). TUDA is an independent
project, not affiliated with or endorsed by Google.
