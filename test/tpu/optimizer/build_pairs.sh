#!/bin/bash
# build_pairs.sh SRC.cpp OUTDIR [tuda-cc args]: every kernel of SRC to OUTDIR/<name>.mlir
SRC=$1; OUT=$2; shift 2; mkdir -p $OUT
CC=${TUDA_CC:-build/compiler/tuda-cc/tuda-cc}
T=${TYPE:-f32[2048,256]}   # of both operands and the result
grep -oE '[a-z0-9_]+__(naive|opt)' $SRC | sort -u | xargs -P 16 -I{} sh -c "$CC $SRC -k {} --operand '$T' --operand '$T' --result '$T' $* -o $OUT/{}.mlir 2>$OUT/{}.err || echo FAIL {}: \$(grep -m1 error $OUT/{}.err | head -c 200)" | sort | head -8
ls $OUT/*.mlir | wc -l
