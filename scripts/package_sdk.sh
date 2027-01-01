#!/usr/bin/env bash
# Pack an SDK archive from a full compiler build:
#   scripts/package_sdk.sh [BUILD] [DEPS] [OUT]   (default: build deps dist)
#
# Configure BUILD with -DTUDA_INSTALL_CLANG_TOOLCHAIN=ON -DTUDA_INSTALL_ENGINE=OFF.
# DEPS is the directory that scripts/fetch_deps.sh filled. The SDK holds the
# compiler, the runtime, the tuner and the PyTorch adapter. The example model
# engines (engine/), libtpu and model weights are not part of it.
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD=${1:-build}
DEPS=${2:-deps}
OUT=${3:-dist}

VERSION=$("$BUILD/compiler/tuda-cc/tuda-cc" --version | cut -d' ' -f2)
NAME=tuda-sdk-$VERSION-linux-x86_64
ROOT=$OUT/$NAME
rm -rf "$ROOT"
mkdir -p "$OUT"
cmake --install "$BUILD" --prefix "$PWD/$ROOT" --strip
for f in bin/clang++ bin/tpu-opt bin/tuda-cc bin/tuda-pack lib/libtuda_runtime.a; do
  [ -e "$ROOT/$f" ] || { echo "missing $f: not a full SDK build" >&2; exit 1; }
done
[ ! -e "$ROOT/bin/tuda-engine" ] || { echo "configure with -DTUDA_INSTALL_ENGINE=OFF" >&2; exit 1; }

# The licenses of everything that is linked in or bundled.
license() { mkdir -p "$ROOT/share/licenses/$1" && cp "$2" "$ROOT/share/licenses/$1/"; }
license llvm "$DEPS/llvm-project/llvm/LICENSE.TXT"
license mlir "$DEPS/llvm-project/mlir/LICENSE.TXT"
license clang "$DEPS/llvm-project/clang/LICENSE.TXT"
license xla "$DEPS/xla/LICENSE"
license abseil "$BUILD/_deps/absl-src/LICENSE"

mkdir -p "$ROOT/share/tuda/examples"
cp examples/hello_tpu/hello_tpu.cpp examples/vector_add/vector_add_kernel.cpp "$ROOT/share/tuda/examples/"
cat > "$ROOT/README.md" <<EOF
# TUDA SDK $VERSION (Linux x86-64)

Built from https://github.com/Komivu/TUDA at $(git rev-parse HEAD 2>/dev/null || echo unknown).
Needs glibc 2.39 or newer (Ubuntu 24.04), and a C++ standard library to link host
programs (\`apt install libstdc++-14-dev binutils\`). No libtpu is included.

    bin/tuda-cc share/tuda/examples/hello_tpu.cpp -o hello_tpu
    TUDA_PJRT_PLUGIN=/path/to/libtpu.so ./hello_tpu        # on a TPU VM

    bin/tuda-cc share/tuda/examples/vector_add_kernel.cpp --kernel-opt 2 \\
      --operand 'f32[32,128]' --operand 'f32[32,128]' --result 'f32[32,128]' -o add.mlir
    PYTHONPATH=share/tuda/python python3 -c 'import tuda_torch; print(tuda_torch.load("add.mlir"))'

Third-party licenses are in share/licenses.
EOF

tar -C "$OUT" --owner=0 --group=0 -cJf "$OUT/$NAME.tar.xz" "$NAME"
rm -rf "$ROOT"
(cd "$OUT" && sha256sum "$NAME.tar.xz" > SHA256SUMS)
ls -l "$OUT"
