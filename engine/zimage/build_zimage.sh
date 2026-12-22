#!/bin/sh
# Compiles every kernel of the Z-Image denoising step (zimage_graph.cpp) with
# tuda-cc into one directory using engine/resolve_config.py as the single
# source of truth for compile tiles, graph grid extents (zimage_rows.h), and
# FF13 weight packing (zimage_build.json).
set -e
OUT=${1:?usage: build_zimage.sh OUT_DIR}
CC=${TUDA_CC:-build/compiler/tuda-cc/tuda-cc}
PY=${PYTHON3:-python3}
SRC=engine/zimage/zimage_kernels.cpp
BLK=engine/block/dit_block_kernels.cpp
GEMM=engine/w8a8_convrot_gemm_kernel.cpp
mkdir -p "$OUT"

"$PY" engine/resolve_config.py --target zimage --out "$OUT"
. "$OUT/resolved.sh"

E="--operand s32[]"
k() { # NAME SOURCE DEFINES/ARGS...
  name=$1 src=$2; shift 2
  "$CC" "$src" -I include "$@" \
    -Xpack --vmem-limit-bytes -Xpack 104857600 \
    --write-config "$OUT/$name.cfg.json" \
    -o "$OUT/$name.stablehlo.mlir" --header "$OUT/$name.tuda.h"
}

zi="-DZI_S=$S -DZI_H=$H -DZI_BS=$BS -DZI_NS=$((S / BS))"
k rms_mod "$SRC" $zi -k rms_mod $E --operand "bf16[$S,$C]" --operand "f32[1,$C]" \
  --result "bf16[$S,$C]"
if [ "$FUSE_RES" != 1 ]; then
  k res_norm_mod "$SRC" $zi -k res_norm_mod $E --operand "bf16[$S,$C]" --operand "bf16[$S,$C]" \
    --operand "f32[1,$C]" --operand "f32[1,$C]" --result "bf16[$S,$C]" --result "bf16[$S,$C]"
  k res_norm "$SRC" $zi -k res_norm $E --operand "bf16[$S,$C]" --operand "bf16[$S,$C]" \
    --operand "f32[1,$C]" --result "bf16[$S,$C]"
fi
k qk_headnorm_rope "$SRC" $zi -k qk_headnorm_rope $E --operand "bf16[$S,$Q]" \
  --operand "bf16[$S,$Q]" --operand "f32[1,128]" --operand "f32[1,128]" \
  --operand "f32[$S,128]" --operand "f32[$S,128]" --result "bf16[$S,$C]" --result "bf16[$S,$C]"
k merge_rows "$SRC" $zi -k merge_rows $E --operand "s32[1]" --operand "bf16[$S,$C]" \
  --operand "bf16[$S,$C]" --result "bf16[$S,$C]"

db="-DDB_S=$S -DDB_H=$H -DDB_BS=$BS -DDB_NS=$((S / BS)) -DDB_DYN=1"
fa="-DFA_EXP2=$FA_EXP2 -DFA_SKV=$S -DFA_BQ=$FA_BQ -DFA_BK=$FA_BK -DFA_NQ=$((S / FA_BQ)) -DFA_NK=$((S / FA_BK)) -DFA_T=$FA_T -DFA_ONES=$FA_ONES -DFA_NKC=$FA_NKC"
k ln_mod "$BLK" $db $fa -k ln_mod $E --operand "bf16[$S,$C]" --operand "f32[1,$C]" \
  --operand "f32[1,$C]" --result "bf16[$S,$C]"
k attn "$BLK" $db $fa -DFA_KV_DYN=1 -DFA_NAME=attn -DFA_VOFF=$((2 * H)) -k attn \
  $E --operand "s32[]" --operand "s32[1]" --operand "bf16[$S,$C]" --operand "bf16[$S,$C]" \
  --operand "bf16[$S,$Q]" --result "bf16[$S,$C]"

g() { # NAME K N EPI BIAS BM BN KC NBUF
  name=$1 K=$2 N=$3 epi=$4 bias=$5 bm=$6 bn=$7 kc=$8 nb=$9
  NO=$N; [ "$epi" = 3 ] && NO=$((N / 2))
  extra=""; [ "$bias" = 1 ] && extra="--operand f32[1,$N]"
  k "$name" "$GEMM" -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_NAME="$name" -DGM_DYN=1 \
    -DGM_M="$S" -DGM_K="$K" -DGM_N="$N" -DGM_BIAS="$bias" -DGM_EPI="$epi" -DGM_ROT="$ROT" \
    -DGM_BM="$bm" -DGM_BN="$bn" -DGM_NM=$((S / bm)) -DGM_NN=$((N / bn)) \
    -DGM_KC="$kc" -DGM_NBUF="$nb" -k "$name" $E \
    --operand "bf16[$S,$K]" --operand "s8[$N,$K]" --operand "f32[1,$N]" \
    --operand "bf16[256,256]" $extra --result "bf16[$S,$NO]"
}

g gemm_embed "$P" "$C" 0 1 "$GE_BM" "$GE_BN" "$GE_KC" "$GE_NBUF"
g gemm_qkv "$C" "$Q" 0 0 "$GQ_BM" "$GQ_BN" "$GQ_KC" "$GQ_NBUF"
g gemm_ff13 "$C" $((2 * F)) 3 0 "$GF_BM" "$GF_BN" "$GF_KC" "$GF_NBUF"
g gemm_head "$C" "$P" 0 1 "$GH_BM" "$GH_BN" "$GH_KC" "$GH_NBUF"
if [ "$FUSE_RES" = 1 ]; then
  k gemm_o_res_mod "$GEMM" -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_ZIMAGE_RES=2 \
    -DGM_RES_NAME=gemm_o_res_mod -DGM_DYN=1 -DGM_M="$S" -DGM_K="$C" -DGM_N="$C" \
    -DGM_BM="$GO_BM" -DGM_BN="$GO_BN" -DGM_NM=$((S / GO_BM)) -DGM_NN=$((C / GO_BN)) \
    -DGM_KC="$GO_KC" -DGM_NBUF="$GO_NBUF" -DGM_BIAS=0 -DGM_EPI=0 -DGM_ROT="$ROT" \
    -k gemm_o_res_mod $E \
    --operand "bf16[$S,$C]" --operand "s8[$C,$C]" --operand "f32[1,$C]" \
    --operand "bf16[256,256]" --operand "bf16[$S,$C]" --operand "f32[1,$C]" \
    --operand "f32[1,$C]" --result "bf16[$S,$C]" --result "bf16[$S,$C]"
  k gemm_ff2_res_mod "$GEMM" -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_ZIMAGE_RES=2 \
    -DGM_RES_NAME=gemm_ff2_res_mod -DGM_DYN=1 -DGM_M="$S" -DGM_K="$F" -DGM_N="$C" \
    -DGM_BM="$G2_BM" -DGM_BN="$G2_BN" -DGM_NM=$((S / G2_BM)) -DGM_NN=$((C / G2_BN)) \
    -DGM_KC="$G2_KC" -DGM_NBUF="$G2_NBUF" -DGM_BIAS=0 -DGM_EPI=0 -DGM_ROT="$ROT" \
    -k gemm_ff2_res_mod $E \
    --operand "bf16[$S,$F]" --operand "s8[$C,$F]" --operand "f32[1,$C]" \
    --operand "bf16[256,256]" --operand "bf16[$S,$C]" --operand "f32[1,$C]" \
    --operand "f32[1,$C]" --result "bf16[$S,$C]" --result "bf16[$S,$C]"
  k gemm_ff2_res "$GEMM" -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_ZIMAGE_RES=1 \
    -DGM_RES_NAME=gemm_ff2_res -DGM_DYN=1 -DGM_M="$S" -DGM_K="$F" -DGM_N="$C" \
    -DGM_BM="$G2_BM" -DGM_BN="$G2_BN" -DGM_NM=$((S / G2_BM)) -DGM_NN=$((C / G2_BN)) \
    -DGM_KC="$G2_KC" -DGM_NBUF="$G2_NBUF" -DGM_BIAS=0 -DGM_EPI=0 -DGM_ROT="$ROT" \
    -k gemm_ff2_res $E \
    --operand "bf16[$S,$F]" --operand "s8[$C,$F]" --operand "f32[1,$C]" \
    --operand "bf16[256,256]" --operand "bf16[$S,$C]" --operand "f32[1,$C]" \
    --result "bf16[$S,$C]"
  NK=12
else
  g gemm_o "$C" "$C" 0 0 "$GO_BM" "$GO_BN" "$GO_KC" "$GO_NBUF"
  g gemm_ff2 "$F" "$C" 0 0 "$G2_BM" "$G2_BN" "$G2_KC" "$G2_NBUF"
  NK=13
fi

"$PY" engine/resolve_config.py --verify-built "$OUT" >/dev/null
echo "built $NK kernels in $OUT"
