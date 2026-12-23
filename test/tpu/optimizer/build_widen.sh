#!/bin/bash
# build_widen.sh OUTDIR < LINES: builds kernels of widen.cpp (in parallel) for
# variants.py. A line is
#   GROUP VARIANT KERNEL TYPE M N [tuda-cc args]
# e.g. "light c008 chunk_light f32 256 512 -DKC=8 -DKREP=256", or with
# "--kernel-opt 2" in the args. It writes OUTDIR/GROUP__VARIANT.mlir.
D=$(cd "$(dirname "$0")" && pwd)
export OUT=$1 SRC=$D/widen.cpp INC=$D/../../../include
export CC=${TUDA_CC:-$D/../../../build/compiler/tuda-cc/tuda-cc}
mkdir -p "$OUT"
one() {
  set -- $1; local g=$1 v=$2 k=$3 ty=$4 m=$5 n=$6 t f=; shift 6
  case $ty in
    f32) t=float;; bf16) t=tuda::bf16;; s32) t=int32_t f=-DKINT;; s8) t=int8_t f="-DKINT -DKBYTES";;
  esac
  local a="$ty[$((m * 4)),$n]"
  $CC $SRC -I $INC -k $k -DKT=$t $f -DKM=$m -DKN=$n -DTUDA_MAX_BLOCK_BYTES=104857600 \
    -Xpack --vmem-limit-bytes -Xpack 104857600 --operand $a --operand $a --result $a "$@" \
    -o $OUT/${g}__$v.mlir 2> $OUT/${g}__$v.err ||
    echo "FAIL $g $v $(grep -m1 error $OUT/${g}__$v.err | head -c 200)"
}
export -f one
tr '\n' '\0' | xargs -0 -P "$(nproc)" -I{} bash -c 'one "{}"'
