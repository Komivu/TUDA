#!/bin/sh
# Compiles every kernel of the DiT block graph (dit_block_graph.cpp) with
# tuda-cc into one directory using engine/resolve_config.py as the single
# source of truth for compile tiles and block_rows.h.
set -e
OUT=${1:?usage: build_block.sh OUT_DIR}
CC=${TUDA_CC:-build/compiler/tuda-cc/tuda-cc}
PY=${PYTHON3:-python3}
SRC=engine/block/dit_block_kernels.cpp
GEMM=engine/w8a8_convrot_gemm_kernel.cpp
mkdir -p "$OUT"

"$PY" engine/resolve_config.py --target dit_block --out "$OUT"
. "$OUT/resolved.sh"

if [ "$DYN" = 1 ]; then E="--operand s32[]" DD="-DDB_DYN=1"; else E="" DD=""; fi

k() { # NAME SOURCE DEFINES/ARGS...
  name=$1 src=$2; shift 2
  "$CC" "$src" -I include -DDB_S="$S" -DDB_H="$H" -DDB_BS="$BS" -DDB_NS=$((S / BS)) $DD "$@" \
    -Xpack --vmem-limit-bytes -Xpack 104857600 \
    --write-config "$OUT/$name.cfg.json" \
    -o "$OUT/$name.stablehlo.mlir" --header "$OUT/$name.tuda.h"
}

el="-DFA_BQ=$FA_BQ -DFA_BK=$FA_BK -DFA_NQ=$((S / FA_BQ)) -DFA_NK=$((S / FA_BK)) -DFA_EXP2=$FA_EXP2 -DFA_T=$FA_T -DFA_ONES=$FA_ONES -DFA_NKC=$FA_NKC"
k ln_mod "$SRC" $el -k ln_mod $E --operand "bf16[$S,$C]" --operand "f32[1,$C]" \
  --operand "f32[1,$C]" --result "bf16[$S,$C]"
k qk_norm_rope "$SRC" $el -k qk_norm_rope $E --operand "bf16[$S,$Q]" --operand "bf16[$S,$Q]" \
  --operand "f32[1,$C]" --operand "f32[1,$C]" --operand "bf16[$S,128]" \
  --operand "bf16[$S,128]" --result "bf16[$S,$C]" --result "bf16[$S,$C]"
k rms_norm "$SRC" $el -k rms_norm $E --operand "bf16[$S,$C]" --operand "f32[1,$C]" \
  --result "bf16[$S,$C]"

if [ "$DYN" = 1 ]; then SA="-DFA_KV_DYN=1 --operand s32[] --operand s32[] --operand s32[1]"; else SA=""; fi
k attn_self "$SRC" -DFA_NAME=attn_self -DFA_EXP2="$FA_EXP2" -DFA_T="$FA_T" -DFA_ONES="$FA_ONES" -DFA_NKC="$FA_NKC" \
  -DFA_SKV="$S" -DFA_BQ="$FA_BQ" -DFA_BK="$FA_BK" \
  -DFA_NQ=$((S / FA_BQ)) -DFA_NK=$((S / FA_BK)) -DFA_VOFF=$((2 * H)) -k attn_self $SA \
  --operand "bf16[$S,$C]" --operand "bf16[$S,$C]" --operand "bf16[$S,$Q]" --result "bf16[$S,$C]"
k attn_cross "$SRC" -DFA_NAME=attn_cross -DFA_EXP2="$FA_EXP2" -DFA_T="$FA_T" -DFA_ONES="$FA_ONES" -DFA_NKC="$FA_NKC" \
  -DFA_SKV="$L" -DFA_BQ="$FA2_BQ" -DFA_BK="$L" \
  -DFA_NQ=$((S / FA2_BQ)) -DFA_NK=1 -k attn_cross $E \
  --operand "bf16[$S,$C]" --operand "bf16[$L,$C]" --operand "bf16[$L,$C]" --result "bf16[$S,$C]"

g() { # NAME K N EPI BM BN KC NBUF
  name=$1 K=$2 N=$3 epi=$4 bm=$5 bn=$6 kc=$7 nb=$8
  extra=""
  [ "$epi" = 2 ] && extra="--operand bf16[$S,$N] --operand f32[1,$N]"
  k "$name" "$GEMM" -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_NAME="$name" -DGM_DYN="$DYN" \
    -DGM_M="$S" -DGM_K="$K" -DGM_N="$N" -DGM_BIAS=1 -DGM_EPI="$epi" -DGM_ROT="$ROT" \
    -DGM_BM="$bm" -DGM_BN="$bn" -DGM_NM=$((S / bm)) -DGM_NN=$((N / bn)) \
    -DGM_KC="$kc" -DGM_NBUF="$nb" -k "$name" $E \
    --operand "bf16[$S,$K]" --operand "s8[$N,$K]" --operand "f32[1,$N]" \
    --operand "bf16[256,256]" --operand "f32[1,$N]" $extra --result "bf16[$S,$N]"
}

g gemm_qkv "$C" "$Q" 0 "$GQ_BM" "$GQ_BN" "$GQ_KC" "$GQ_NBUF"
g gemm_o   "$C" "$C" 2 "$GO_BM" "$GO_BN" "$GO_KC" "$GO_NBUF"
g gemm_q2  "$C" "$C" 0 "$GQ2_BM" "$GQ2_BN" "$GQ2_KC" "$GQ2_NBUF"
g gemm_o2  "$C" "$C" 2 "$GO_BM" "$GO_BN" "$GO_KC" "$GO_NBUF"
g gemm_ff1 "$C" "$F" 1 "$G1_BM" "$G1_BN" "$G1_KC" "$G1_NBUF"
g gemm_ff2 "$F" "$C" 2 "$G2_BM" "$G2_BN" "$G2_KC" "$G2_NBUF"
if [ "$FUSE_Q2" = 1 ]; then
  k gemm_q2_rms "$GEMM" -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_NAME=gemm_q2_unused -DGM_Q2_RMS=1 \
    -DGM_DYN="$DYN" -DGM_M="$S" -DGM_K="$C" -DGM_N="$C" -DGM_BM="$GO_BM" -DGM_BN="$GO_BN" \
    -DGM_NM=$((S / GO_BM)) -DGM_NN=$((C / GO_BN)) -DGM_KC="$GO_KC" -DGM_NBUF="$GO_NBUF" \
    -DGM_BIAS=1 -DGM_EPI=0 -DGM_ROT="$ROT" -k gemm_q2_rms $E \
    --operand "bf16[$S,$C]" --operand "s8[$C,$C]" --operand "f32[1,$C]" \
    --operand "bf16[256,256]" --operand "f32[1,$C]" --operand "f32[1,$C]" --result "bf16[$S,$C]"
fi

"$PY" engine/resolve_config.py --verify-built "$OUT" >/dev/null
echo "built 11 kernels in $OUT"
