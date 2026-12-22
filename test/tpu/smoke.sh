#!/usr/bin/env bash
# Run from the source root after a full build. Requires real single-chip PJRT.
set -euo pipefail
build=${1:-build}
: "${TUDA_PJRT_PLUGIN:?set TUDA_PJRT_PLUGIN to libtpu.so}"
cc="$build/compiler/tuda-cc/tuda-cc"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$cc" examples/hello_tpu/hello_tpu.cpp -o "$work/hello_tpu"
"$work/hello_tpu"
"$cc" examples/dma/zip_add_kernel.cpp -k zip_add \
  --operand 'f32[32,128]' --operand 'f32[32,128]' --result 'f32[32,128]' \
  -o "$work/zip_add.mlir"
"$build/examples/vector_add/tuda_vector_add_host" --stablehlo "$work/zip_add.mlir"
"$cc" examples/vector_add/vector_add_kernel.cpp -k vector_add \
  --emit bytecode -o "$work/vector_add.mosaic.bc"
"$build/examples/vector_add/tuda_vector_add_host" --mosaic "$work/vector_add.mosaic.bc"
"$build/compiler/tuda-cc/tuda_graph_host" --cache "$work/cache"
"$build/compiler/tuda-cc/tuda_graph_host" --cache "$work/cache"
