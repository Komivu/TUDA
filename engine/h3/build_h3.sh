#!/bin/sh
# Compiles every kernel of one MiniMax H3 Swap DiT block with tuda-cc into
# OUT_DIR using engine/resolve_config.py as the single source of truth for
# tiles, grid extents (h3_rows.h), and FF13 packing (h3_build.json).
set -e
OUT=${1:?usage: build_h3.sh OUT_DIR}
CC=${TUDA_CC:-build/compiler/tuda-cc/tuda-cc}
PY=${PYTHON3:-python3}
SRC=engine/h3/h3_kernels.cpp
BLK=engine/block/dit_block_kernels.cpp
VFA=engine/varlen_flash_attention_kernel.cpp
RFA=engine/routed_flash_attention_kernel.cpp
GEMM=engine/w8a8_convrot_gemm_kernel.cpp
mkdir -p "$OUT"

"$PY" engine/resolve_config.py --target h3 --out "$OUT"
. "$OUT/resolved.sh"

E="--operand s32[]"
k() { # NAME SOURCE DEFINES/ARGS...
  name=$1 src=$2; shift 2
  "$CC" "$src" -I include "$@" \
    -Xpack --vmem-limit-bytes -Xpack 104857600 \
    --write-config "$OUT/$name.cfg.json" \
    -o "$OUT/$name.stablehlo.mlir" --header "$OUT/$name.tuda.h"
}

h3d="-DTUDA_MAX_BLOCK_BYTES=104857600 -DH3_S=$S -DH3_C=$C -DH3_H=$H -DH3_BS=$BS -DH3_NS=$((S / BS)) -DH3_MOD_ROWS=$MOD_ROWS -DH3_ROT_DIM=$ROT_DIM -DH3_DYN=1"
k h3_rms_mod "$SRC" $h3d -k h3_rms_mod \
  $E --operand "bf16[$S,$C]" --operand "s32[$S,128]" --operand "f32[1,$C]" \
  --operand "f32[$MOD_ROWS,1,$C]" --operand "f32[$MOD_ROWS,1,$C]" \
  --result "bf16[$S,$C]"
k h3_gated_res_mod "$SRC" $h3d -k h3_gated_res_mod \
  $E --operand "bf16[$S,$C]" --operand "bf16[$S,$C]" --operand "s32[$S,128]" \
  --operand "f32[$MOD_ROWS,1,$C]" --operand "f32[1,$C]" \
  --operand "f32[$MOD_ROWS,1,$C]" --operand "f32[$MOD_ROWS,1,$C]" \
  --result "bf16[$S,$C]" --result "bf16[$S,$C]"
k h3_gated_res "$SRC" $h3d -k h3_gated_res \
  $E --operand "bf16[$S,$C]" --operand "bf16[$S,$C]" --operand "s32[$S,128]" \
  --operand "f32[$MOD_ROWS,1,$C]" --result "bf16[$S,$C]"
k h3_qk_norm_rope "$SRC" $h3d -k h3_qk_norm_rope \
  $E --operand "bf16[$S,$Q]" --operand "bf16[$S,$Q]" \
  --operand "f32[1,128]" --operand "f32[1,128]" \
  --operand "f32[$S,128]" --operand "f32[$S,128]" \
  --result "bf16[$S,$A]" --result "bf16[$S,$A]"

if [ "$SELF_ATTN" = "varlen" ]; then
  k attn_self "$VFA" -DVFA_NAME=attn_self -DVFA_CAP="$S" -DVFA_H="$H" \
    -DVFA_BQ="$FA_BQ" -DVFA_BK="$FA_BK" -DVFA_MAX_SEQS="$MAX_SEQS" \
    -DVFA_CAUSAL=0 -DVFA_DYN=0 -DVFA_EXP2="$FA_EXP2" -DVFA_ONES="$FA_ONES" \
    -DVFA_VOFF=$((2 * H)) -DVFA_V_HEADS=$((3 * H)) -k attn_self \
    --operand "s32[$((MAX_SEQS + 1))]" --operand "s32[1]" \
    --operand "bf16[$S,$A]" --operand "bf16[$S,$A]" --operand "bf16[$S,$Q]" \
    --result "bf16[$S,$A]"
elif [ "$SELF_ATTN" = "routed" ]; then
  NQ=$((S / FA_BQ))
  NK=$((S / FA_BK))
  SUB=$(( ((S / 64) + 127) / 128 * 128 ))
  k attn_self "$RFA" -DTUDA_MAX_SMEM_BYTES=786432 -DRFA_NAME=attn_self -DRFA_H="$RH" -DRFA_S="$S" \
    -DRFA_BQ="$FA_BQ" -DRFA_BK="$FA_BK" -DRFA_NQ="$NQ" -DRFA_NK="$NK" \
    -DRFA_GROUP=64 -DRFA_PROXY=1 -DRFA_LIVE=1 \
    -DRFA_EXP2="$FA_EXP2" -DRFA_ONES="$FA_ONES" -k attn_self \
    --operand "s32[$RH,$NQ]" --operand "s32[1]" --operand "s32[$RH,$NQ,$NK]" \
    --operand "bf16[$RH,$NQ,$FA_BQ,128]" --operand "bf16[$RH,$NK,$FA_BK,128]" \
    --operand "bf16[$RH,$NK,$FA_BK,128]" --operand "bf16[$RH,$SUB,128]" \
    --operand "bf16[$RH,$SUB,128]" --operand "f32[$RH,$NQ,1,$SUB]" \
    --result "bf16[$RH,$NQ,$FA_BQ,128]"
else
  k attn_self "$BLK" -DDB_S="$S" -DDB_H="$H" -DDB_BS="$BS" -DDB_NS=$((S / BS)) \
    -DDB_DYN=1 -DFA_KV_DYN=1 -DFA_NAME=attn_self -DFA_SKV="$S" -DFA_VOFF=$((2 * H)) \
    -DFA_BQ="$FA_BQ" -DFA_BK="$FA_BK" -DFA_NQ=$((S / FA_BQ)) -DFA_NK=$((S / FA_BK)) \
    -DFA_EXP2="$FA_EXP2" -DFA_T="$FA_T" -DFA_ONES="$FA_ONES" -DFA_NKC="$FA_NKC" \
    -k attn_self $E --operand "s32[]" --operand "s32[1]" \
    --operand "bf16[$S,$A]" --operand "bf16[$S,$A]" --operand "bf16[$S,$Q]" \
    --result "bf16[$S,$A]"
fi

g() { # NAME K N EPI BM BN KC NBUF
  name=$1 K=$2 N=$3 epi=$4 bm=$5 bn=$6 kc=$7 nb=$8
  NO=$N; [ "$epi" = 3 ] && NO=$((N / 2))
  k "$name" "$GEMM" -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_NAME="$name" -DGM_DYN=1 \
    -DGM_M="$S" -DGM_K="$K" -DGM_N="$N" -DGM_BIAS=0 -DGM_EPI="$epi" -DGM_ROT="$ROT" \
    -DGM_BM="$bm" -DGM_BN="$bn" -DGM_NM=$((S / bm)) -DGM_NN=$((N / bn)) \
    -DGM_KC="$kc" -DGM_NBUF="$nb" -k "$name" $E \
    --operand "bf16[$S,$K]" --operand "s8[$N,$K]" --operand "f32[1,$N]" \
    --operand "bf16[256,256]" --result "bf16[$S,$NO]"
}

g gemm_qkv "$C" "$Q" 0 "$GQ_BM" "$GQ_BN" "$GQ_KC" "$GQ_NBUF"
g gemm_o "$A" "$C" 0 "$GO_BM" "$GO_BN" "$GO_KC" "$GO_NBUF"
g gemm_ff13 "$C" $((2 * F)) 3 "$GF_BM" "$GF_BN" "$GF_KC" "$GF_NBUF"
g gemm_ff2 "$F" "$C" 0 "$G2_BM" "$G2_BN" "$G2_KC" "$G2_NBUF"

"$PY" engine/resolve_config.py --verify-built "$OUT" >/dev/null
echo "built 9 H3 kernels in $OUT"
