#!/usr/bin/env bash
# Run tpu_validate.py on every kernel listed in a file (one "variant:kernel"
# per line), one process per kernel so a crash or hang only loses that kernel.
#
#   test/tpu/run_all.sh LIST OUTDIR [PYTHON]
#
# Run from the TUDA source root, with build/test/difftest holding the
# *.tuda.stablehlo.mlir files (copied from a build machine is fine).
# kernels.txt lists every forward kernel of the difftests that runs on one chip.
set -u
list=$1 out=$2 py=${3:-python3}
mkdir -p "$out"
while read -r k; do
  [ -z "$k" ] && continue
  f=$out/${k//:/__}.json
  [ -s "$f" ] && continue
  echo "=== $k"
  timeout 600 "$py" -I test/tpu/tpu_validate.py --tuda build/test/difftest --json "$f" "$k"
  rc=$?
  [ "$rc" = 0 ] || echo "[{\"variant\": \"${k%%:*}\", \"kernel\": \"${k#*:}\", \"process_exit\": $rc}]" > "$f"
done < "$list"
echo ALL_DONE
