#!/bin/bash
# engine_kernels.sh OUT_DIR [tuda-cc args]: the engine's kernels at the block
# sizes tuned for a v5e, small enough to compile in a minute.
#   engine_kernels.sh /tmp/k0; engine_kernels.sh /tmp/k2 --kernel-opt 2
#   python3 test/tpu/optimizer/compare.py /tmp/k0 /tmp/k2      (on the TPU)
set -e
O=$1; shift; X="$*"; mkdir -p $O
CC=${TUDA_CC:-build/compiler/tuda-cc/tuda-cc}
V="-DTUDA_MAX_BLOCK_BYTES=104857600 -Xpack --vmem-limit-bytes -Xpack 104857600"
fa() { # S BQ BK extra-name extra-defines
  local a="bf16[1,24,$1,128]"
  echo "$CC engine/flash_attention_dit_kernel.cpp -k flash_attention_dit $V -DFA_B=1 -DFA_H=24 -DFA_S=$1 -DFA_BQ=$2 -DFA_BK=$3 -DFA_NQ=$(($1/$2)) -DFA_NK=$(($1/$3)) $5 $X --operand '$a' --operand '$a' --operand '$a' --result '$a' -o $O/fa_$1_$2x$3$4.mlir"
}
gm() { # K N BM BN KC NBUF
  echo "$CC engine/w8a8_convrot_gemm_kernel.cpp -k w8a8_convrot_gemm $V -DGM_M=4096 -DGM_K=$1 -DGM_N=$2 -DGM_BM=$3 -DGM_NM=$((4096/$3)) -DGM_BN=$4 -DGM_NN=$(($2/$4)) -DGM_KC=$5 -DGM_NBUF=$6 $X --operand 'bf16[4096,$1]' --operand 's8[$2,$1]' --operand 'f32[1,$2]' --operand 'bf16[256,256]' --result 'bf16[4096,$2]' -o $O/gemm_$1_$2_$3x$4_b$6.mlir"
}
fo() { # BS
  echo "$CC engine/fused_ops_kernel.cpp $V -DFO_BS=$1 -DFO_NS=$((4096/$1)) $X -k qk_rmsnorm_rope --operand 'bf16[4096,3072]' --operand 'f32[1,3072]' --operand 'bf16[4096,128]' --operand 'bf16[4096,128]' --result 'bf16[24,4096,128]' -o $O/rmsnorm_rope_$1.mlir"
  echo "$CC engine/fused_ops_kernel.cpp $V -DFO_BS=$1 -DFO_NS=$((4096/$1)) $X -k residual_adaln --operand 'bf16[4096,3072]' --operand 'bf16[4096,3072]' --operand 'f32[1,3072]' --operand 'f32[1,3072]' --operand 'f32[1,3072]' --result 'bf16[4096,3072]' --result 'bf16[4096,3072]' -o $O/residual_adaln_$1.mlir"
}
{
  fa 4096 2048 1024; fa 4096 512 512; fa 4608 2304 1536
  fa 4096 1024 1024 _exp2 -DFA_EXP2=1
  gm 3072 3072 1024 512 3072 2; gm 3072 12288 1024 1024 3072 0; gm 12288 3072 512 512 12288 2
  fo 128; fo 256; fo 512
} | xargs -d '\n' -P 10 -I{} bash -c '{}'
ls $O/*.mlir | wc -l
