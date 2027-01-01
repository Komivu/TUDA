#!/usr/bin/env bash
# Check an unpacked SDK as a user would use it, without the source tree:
#   scripts/check_sdk.sh SDK_DIR [PJRT_PLUGIN]
# PJRT_PLUGIN is libtpu.so on a TPU VM, or the mock plugin of a host build.
set -euo pipefail
SDK=$(cd "${1:?SDK directory}" && pwd)
PLUGIN=${2:-}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

"$SDK/bin/tuda-cc" --version
missing=$(ldd "$SDK/bin/clang++" "$SDK/bin/tpu-opt" "$SDK/bin/tuda-cc" | grep 'not found' || true)
[ -z "$missing" ] || { echo "missing shared libraries:" >&2; echo "$missing" >&2; exit 1; }

# A kernel file, with the host header and the optimizer.
"$SDK/bin/tuda-cc" "$SDK/share/tuda/examples/vector_add_kernel.cpp" --kernel-opt 2 \
  --operand 'f32[32,128]' --operand 'f32[32,128]' --result 'f32[32,128]' \
  -o "$TMP/add.mlir" --header "$TMP/add.h"
grep -q 'stablehlo.custom_call @tpu_custom_call' "$TMP/add.mlir"

# One file with the kernel and main(), linked with the bundled runtime.
"$SDK/bin/tuda-cc" "$SDK/share/tuda/examples/hello_tpu.cpp" -o "$TMP/hello"
if [ -n "$PLUGIN" ]; then
  TUDA_PJRT_PLUGIN=$(realpath "$PLUGIN") "$TMP/hello" | tee "$TMP/hello.log"
  grep -q 'PASS: hello_tpu' "$TMP/hello.log"
fi
echo "PASS: SDK"
