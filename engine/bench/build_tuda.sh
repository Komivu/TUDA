#!/bin/sh
# Builds every TUDA kernel configuration that the benchmarks in this
# directory time, as StableHLO files (one tpu_custom_call each).
#   engine/bench/build_tuda.sh OUT_DIR
# Run from the repository root after `ninja -C build`. Writes
#   OUT_DIR/fa/fa_S<S>_<BQ>x<BK>.stablehlo.mlir      (bench_fa.py)
#   OUT_DIR/gemm/gm_<M>_<K>_<N>_<BM>x<BN>[kc<KC>].stablehlo.mlir (bench_gemm.py)
#   OUT_DIR/fused/fo_<kernel>_<BS>.stablehlo.mlir    (bench_fused.py)
set -e
OUT=${1:?usage: build_tuda.sh OUT_DIR}
CC=build/compiler/tuda-cc/tuda-cc
VMEM="-Xpack --vmem-limit-bytes -Xpack 104857600"
mkdir -p "$OUT/fa" "$OUT/gemm" "$OUT/fused"

# Flash attention, B=1, H=24, D=128, bf16.
for S_CFGS in "4096 512x512 512x1024 1024x512 1024x1024 1024x2048 2048x1024 256x1024" \
              "4608 512x512 512x1536 1536x512 768x1536 1152x1536 1536x1536 512x2304 2304x512"; do
  set -- $S_CFGS; S=$1; shift
  for cfg in "$@"; do
    bq=${cfg%x*}; bk=${cfg#*x}
    $CC engine/flash_attention_dit_kernel.cpp -I include \
      -DFA_S=$S -DFA_BQ=$bq -DFA_BK=$bk -DFA_NQ=$((S / bq)) -DFA_NK=$((S / bk)) \
      -k flash_attention_dit \
      --operand "bf16[1,24,$S,128]" --operand "bf16[1,24,$S,128]" \
      --operand "bf16[1,24,$S,128]" --result "bf16[1,24,$S,128]" \
      $VMEM -o "$OUT/fa/fa_S${S}_${cfg}.stablehlo.mlir"
  done
done

# W8A8 ConvRot GEMM: block sizes that fit 100 MiB of VMEM, K in chunks of KC.
gemm() { # M K N BM BN KC SUFFIX
  M=$1 K=$2 N=$3 bm=$4 bn=$5 kc=$6
  $CC engine/w8a8_convrot_gemm_kernel.cpp -I include \
    -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_M=$M -DGM_K=$K -DGM_N=$N \
    -DGM_BM=$bm -DGM_BN=$bn -DGM_NM=$((M / bm)) -DGM_NN=$((N / bn)) -DGM_KC=$kc \
    -k w8a8_convrot_gemm --operand "bf16[$M,$K]" --operand "s8[$N,$K]" \
    --operand "f32[1,$N]" --operand 'bf16[256,256]' --result "bf16[$M,$N]" \
    $VMEM -o "$OUT/gemm/gm_${M}_${K}_${N}_${bm}x${bn}$7.stablehlo.mlir"
}
for shape in "4096 3072 3072" "4096 3072 12288" "4096 12288 3072"; do
  set -- $shape; M=$1 K=$2 N=$3
  for cfg in 256x1024 512x512 512x1024 1024x512 1024x1024 512x2048; do
    bm=${cfg%x*}; bn=${cfg#*x}
    need=$((2 * (bm * K * 2 + bn * K + bm * bn * 2) + bm * K * 5 + bm * 512))
    [ $need -gt 104857600 ] && continue
    [ $((N % bn)) -ne 0 ] && continue
    gemm $M $K $N $bm $bn 3072 ""
  done
done
for cfg in 512x512 512x1024; do  # K=12288: larger K chunks
  gemm 4096 12288 3072 ${cfg%x*} ${cfg#*x} 6144 kc6144
done

# Fused element-wise kernels, S=4096, 24 heads of 128.
for bs in 128 256 512; do
  $CC engine/fused_ops_kernel.cpp -I include -DFO_BS=$bs -DFO_NS=$((4096 / bs)) \
    -k qk_rmsnorm_rope --operand 'bf16[4096,3072]' --operand 'f32[1,3072]' \
    --operand 'bf16[4096,128]' --operand 'bf16[4096,128]' --result 'bf16[24,4096,128]' \
    $VMEM -o "$OUT/fused/fo_qk_rmsnorm_rope_$bs.stablehlo.mlir"
  $CC engine/fused_ops_kernel.cpp -I include -DFO_BS=$bs -DFO_NS=$((4096 / bs)) \
    -k residual_adaln --operand 'bf16[4096,3072]' --operand 'bf16[4096,3072]' \
    --operand 'f32[1,3072]' --operand 'f32[1,3072]' --operand 'f32[1,3072]' \
    --result 'bf16[4096,3072]' --result 'bf16[4096,3072]' \
    $VMEM -o "$OUT/fused/fo_residual_adaln_$bs.stablehlo.mlir"
done
ls "$OUT"/* | wc -l
