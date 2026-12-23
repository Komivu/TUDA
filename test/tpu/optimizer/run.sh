#!/bin/bash
# run.sh OUT_DIR: pairs.cpp and naive.cpp at every level, timed on the TPU.
# Columns: 0naive and 1hand as written, 2naive and 3hand at --kernel-opt 2,
# 4fast the naive one with --fast-math as well. "(DIFF)" marks output bytes that
# differ from 0naive: expected of 1hand / 4fast where they round differently
# (mm_zero_acc, rsqrt), a bug anywhere else.
set -e
D=$(dirname "$0"); O=$1; rm -rf "$O"; mkdir -p "$O"
for f in pairs naive; do
  [ $f = naive ] && export TYPE='f32[32768,512]' || unset TYPE
  bash $D/build_pairs.sh $D/$f.cpp $O/$f.0 > /dev/null
  bash $D/build_pairs.sh $D/$f.cpp $O/$f.2 --kernel-opt 2 > /dev/null
  bash $D/build_pairs.sh $D/$f.cpp $O/$f.f --kernel-opt 2 --fast-math > /dev/null
  mkdir $O/$f
  for n in $O/$f.0/*__naive.mlir; do
    c=$(basename $n __naive.mlir)
    cp $n $O/$f/${c}__0naive.mlir
    cp $O/$f.0/${c}__opt.mlir $O/$f/${c}__1hand.mlir
    cp $O/$f.2/${c}__naive.mlir $O/$f/${c}__2naive.mlir
    cp $O/$f.2/${c}__opt.mlir $O/$f/${c}__3hand.mlir
    cp $O/$f.f/${c}__naive.mlir $O/$f/${c}__4fast.mlir
  done
  ${PYTHON:-python3} -W ignore $D/variants.py $O/$f || true
done
