#!/bin/sh
# Compiles every kernel of the whole Wan model graph (wan_model_graph.cpp)
# with tuda-cc into one directory, a header each:
#   the block's 11 kernels (../block/build_block.sh, here with the model's
#   MLP width, DB_F, default 14336 for Wan2.2 TI2V-5B), plus
#   gemm_patch   the patch embedding, [S, P] -> [S, C]  (P = 256: the 192
#                values of a 1 x 2 x 2 x 48 patch, zero-padded to 256 lanes)
#   gemm_head    the output projection, [S, C] -> [S, P]
#   engine/model/build_model.sh OUT_DIR
# Run from the repository root after `ninja -C build`. Block sizes come from
# the environment like build_block.sh's (GP_* for the patch embedding, GH_*
# for the head).
set -e
OUT=${1:?usage: build_model.sh OUT_DIR}
DEV=${TUDA_DEVICE:-}
if [ -z "$DEV" ] && [ "${TUDA_TUNE_DEVICE:-}" = "TPU v6 lite" ]; then DEV=v6e; fi
DEV=${DEV:-v5e}
ROT=${GM_ROT:-1}
TUDA_DEVICE=$DEV GM_ROT=$ROT DB_F=${DB_F:-14336} sh engine/block/build_block.sh "$OUT"
CC=${TUDA_CC:-build/compiler/tuda-cc/tuda-cc}
GEMM=engine/w8a8_convrot_gemm_kernel.cpp
VMEM="-Xpack --vmem-limit-bytes -Xpack 104857600"
S=${DB_S:-4096} H=${DB_H:-24} P=${DB_P:-256}
C=$((H * 128))

g() { # NAME K N BM BN
  name=$1 K=$2 N=$3 bm=$4 bn=$5
  $CC $GEMM -I include $VMEM -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_NAME=$name \
    -DGM_M=$S -DGM_K=$K -DGM_N=$N -DGM_BM=$bm -DGM_BN=$bn -DGM_NM=$((S / bm)) \
    -DGM_NN=$((N / bn)) -DGM_KC=$K -DGM_NBUF=0 -DGM_BIAS=1 -DGM_EPI=0 -DGM_ROT=$ROT -k $name \
    --operand "bf16[$S,$K]" --operand "s8[$N,$K]" --operand "f32[1,$N]" \
    --operand "bf16[256,256]" --operand "f32[1,$N]" --result "bf16[$S,$N]" \
    -o "$OUT/$name.stablehlo.mlir" --header "$OUT/$name.tuda.h"
}
if [ "$DEV" = "v6e" ]; then
  g gemm_patch $P $C ${GP_BM:-2048} ${GP_BN:-1024}
  g gemm_head $C $P ${GH_BM:-2048} ${GH_BN:-$P}
else
  g gemm_patch $P $C ${GP_BM:-1024} ${GP_BN:-1024}
  g gemm_head $C $P ${GH_BM:-1024} ${GH_BN:-$P}
fi
echo "built 13 kernels in $OUT"
