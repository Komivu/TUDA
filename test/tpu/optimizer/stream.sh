#!/bin/bash
# stream.sh OUTDIR "BLOCK_ROWS..." "WORK..." [tuda-cc args]: stream.cpp kernels as
# <kernel>_m<rows>_w<work>.mlir. DEPTHS="1,1 2,1 ..." adds the naive kernel after
# the async DMA pass with those (ahead, behind) as a<ahead>b<behind>.
OUT=$1; ROWS=$2; WORK=$3; shift 3; mkdir -p $OUT
CC=${TUDA_CC:-build/compiler/tuda-cc/tuda-cc}; HERE=$(dirname "$0"); T='f32[65536,256]'
one() {  # OUT_NAME KERNEL ROWS WORK
  f=$OUT/$1_m$3_w$4; shift
  $CC $HERE/stream.cpp -k $1 -DST_M=$2 -DST_W=$3 -DST_G=$((65536 / $2)) --operand $T --operand $T \
    --result $T $EXTRA -o $f.mlir 2> $f.err || { echo FAIL $f; grep -m1 error $f.err; }
}
export -f one; export OUT CC HERE T EXTRA="$*"
{ for m in $ROWS; do for w in $WORK; do
    for k in ${KERNELS-naive split pipe2 pipe3 pipe4 window}; do echo "one $k $k $m $w"; done
    for d in $DEPTHS; do
      echo "DMA_OPTS='ahead=${d%,*} behind=${d#*,}' EXTRA='$* --tpu-opt $HERE/dma_opt.sh' one a${d%,*}b${d#*,} naive $m $w"
    done
  done; done; } | xargs -d '\n' -P 20 -I{} bash -c "{}"
