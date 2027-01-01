#!/usr/bin/env bash
# Fetch the pinned upstream sources TUDA builds against (see docs/conventions.md).
#   [SKIP_LLVM=1] scripts/fetch_deps.sh [DEST]   (default: ./deps)
set -euo pipefail
DEST=${1:-deps}
LLVM_COMMIT=5bef2bfb8e0bc2799ea59359996bc50a31260b4b
XLA_COMMIT=f762b64938710b36c6ce67538aeab68de4dbc1e8
mkdir -p "$DEST"

# SKIP_LLVM=1: only XLA (when llvm comes from scripts/fetch_prebuilt_llvm.sh).
if [ "${SKIP_LLVM:-0}" != 1 ]; then
  if [ ! -d "$DEST/llvm-project/.git" ]; then
    git init -q "$DEST/llvm-project"
    git -C "$DEST/llvm-project" remote add origin https://github.com/llvm/llvm-project.git
  fi
  git -C "$DEST/llvm-project" fetch -q --depth 1 origin "$LLVM_COMMIT"
  git -C "$DEST/llvm-project" checkout -q FETCH_HEAD
fi

# Only the Mosaic dialect and the PJRT C API are needed from XLA.
if [ ! -d "$DEST/xla/.git" ]; then
  git init -q "$DEST/xla"
  git -C "$DEST/xla" remote add origin https://github.com/openxla/xla.git
  git -C "$DEST/xla" sparse-checkout set --no-cone '/LICENSE' '/xla/mosaic/' '/xla/pjrt/c/'
fi
git -C "$DEST/xla" fetch -q --depth 1 --filter=blob:none origin "$XLA_COMMIT"
git -C "$DEST/xla" checkout -q FETCH_HEAD
[ "${SKIP_LLVM:-0}" = 1 ] || echo "llvm-project: $DEST/llvm-project @ $LLVM_COMMIT"
echo "xla:          $DEST/xla @ $XLA_COMMIT"
