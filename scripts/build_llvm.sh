#!/usr/bin/env bash
# Build Clang (with ClangIR) + MLIR from the pinned llvm-project checkout.
#   scripts/build_llvm.sh <llvm-project src> <build dir>
# Needs CMake >= 3.31, Ninja, a C++17 compiler and lld. On 4 cores this is a
# few hours; only the X86 backend is built.
set -euo pipefail
SRC=${1:?llvm-project source dir}
BUILD=${2:?build dir}
cmake -G Ninja -S "$SRC/llvm" -B "$BUILD" \
  -DLLVM_ENABLE_PROJECTS="clang;mlir" -DCLANG_ENABLE_CIR=ON \
  -DLLVM_TARGETS_TO_BUILD=X86 -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_USE_LINKER=lld \
  -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF -DMLIR_INCLUDE_TESTS=OFF -DCLANG_INCLUDE_TESTS=OFF \
  -DLLVM_PARALLEL_LINK_JOBS=2 -DLLVM_INSTALL_UTILS=ON \
  -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF
ninja -C "$BUILD" clang mlir-opt mlir-tblgen mlir-translate FileCheck count not
