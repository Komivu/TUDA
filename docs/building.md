# Building from source

The [released SDK](../README.md#install) is enough to write and run kernels. Build
from source to change the compiler, to use the example engines or on another platform.

## Host build: runtime, packer, engines

CMake ≥ 3.20, Ninja and a C++17 compiler (Clang recommended), on Linux or macOS. It
takes under a minute and builds everything except the device compiler:
`tuda-cc` is there but cannot compile kernels.

```sh
cmake -S . -B build-host -G Ninja
cmake --build build-host
ctest --test-dir build-host --output-on-failure
```

Python, NumPy and CPU JAX enable extra tests, see [release checks](release.md).

## Full compiler (Linux x86-64)

Clang, lld, Ninja, CMake ≥ 3.31 and Python 3, and on minimal containers
`zlib1g-dev`. The compiler builds against one pinned LLVM commit; a system Clang
cannot replace it.

```sh
scripts/fetch_deps.sh deps                               # pinned llvm-project + sparse xla
scripts/build_llvm.sh deps/llvm-project deps/llvm-build  # about 3.5 h on 4 cores

cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_C_COMPILER=clang \
  -DTUDA_ENABLE_MLIR=ON \
  -DMLIR_DIR=$PWD/deps/llvm-build/lib/cmake/mlir \
  -DClang_DIR=$PWD/deps/llvm-build/lib/cmake/clang \
  -DTUDA_XLA_SOURCE_DIR=$PWD/deps/xla \
  -DTUDA_CLANGIR_CXX=$PWD/deps/llvm-build/bin/clang++ \
  -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld
ninja -C build && ctest --test-dir build --output-on-failure
```

For the optional comparison with Pallas, run `scripts/difftest_env.sh` and set
`TUDA_DIFFTEST_PYTHON`.

## Installing

```sh
cmake --install build --prefix /opt/tuda
```

| Option | Default | Effect on the installation |
| --- | --- | --- |
| `TUDA_INSTALL_CLANG_TOOLCHAIN` | `OFF` | adds the ClangIR `clang++` and its headers, so that `tuda-cc` works on its own |
| `TUDA_INSTALL_ENGINE` | `ON` | adds `tuda-engine`, the runner of the [example models](../engine/README.md) |

`scripts/package_sdk.sh` makes the release archive from a build with the first `ON`
and the second `OFF`.
