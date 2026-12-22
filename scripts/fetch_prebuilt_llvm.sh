#!/usr/bin/env bash
# Use a prebuilt LLVM/Clang(ClangIR)/MLIR build tree at the pinned commit
# instead of scripts/build_llvm.sh (about 3 hours on 4 cores).
#
#   scripts/fetch_prebuilt_llvm.sh <URL or local .tar.xz> [DEST]   (DEST default: ./deps)
#
# An x86_64 Linux archive matching the pinned LLVM/ClangIR commit (~300 MB):
#   tuda-llvm-5bef2bfb-clangir-mlir-x86_64-linux.tar.xz
# Pass a download URL (e.g. a release asset or presigned URL) or local path.
#
# It holds llvm-build/ (bin, static libs, CMake packages, generated headers; no
# object files) and the llvm/, mlir/, clang/, cmake/, third-party/ source
# headers of llvm-project/, i.e. what -DMLIR_DIR/-DClang_DIR need. It was built
# by scripts/build_llvm.sh on x86_64 Ubuntu 24.04 (clang 18, lld).
#
# The CMake files inside use absolute paths under /home/user/deps (where it was
# built). If DEST is elsewhere, this script points /home/user/deps at DEST with
# a symlink when it can, and otherwise tells you to.
# XLA sources still come from scripts/fetch_deps.sh (SKIP_LLVM=1 skips llvm).
set -euo pipefail
SRC=${1:?URL or path of tuda-llvm-*.tar.xz}
DEST=${2:-deps}
SHA256=1893ca2c2b63d94d1677024a6203a06defd9219ba73cf8672e632045a97aed4b
BUILT_AT=/home/user/deps
mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)
if [[ "$SRC" =~ ^https?:// ]]; then
  ARCHIVE="$DEST/.tuda-llvm.tar.xz"
  curl -fSL --retry 3 -o "$ARCHIVE" "$SRC"
else
  ARCHIVE="$SRC"
fi
echo "$SHA256  $ARCHIVE" | sha256sum -c -
tar -xJf "$ARCHIVE" -C "$DEST"
if [[ "$SRC" =~ ^https?:// ]]; then rm -f "$ARCHIVE"; fi
if [ "$DEST" != "$BUILT_AT" ]; then
  if [ -e "$BUILT_AT" ] || ! mkdir -p "$(dirname "$BUILT_AT")" 2>/dev/null ||
     ! ln -s "$DEST" "$BUILT_AT" 2>/dev/null; then
    echo "note: the CMake packages expect $BUILT_AT; make it point at $DEST" >&2
  fi
fi
"$DEST/llvm-build/bin/clang++" --version | head -1
echo "configure with -DMLIR_DIR=$BUILT_AT/llvm-build/lib/cmake/mlir -DClang_DIR=$BUILT_AT/llvm-build/lib/cmake/clang -DTUDA_CLANGIR_CXX=$BUILT_AT/llvm-build/bin/clang++"
