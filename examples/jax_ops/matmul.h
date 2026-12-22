// Based on jax/experimental/pallas/ops/tpu/matmul.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2023 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.matmul.matmul_kernel with
// block_shape=(128, 128), block_k=256 on 512x512 operands: grid (4, 4, 2),
// k innermost and "arbitrary", an f32 VMEM accumulator zeroed at k == 0. As
// in Pallas the output block is written (cast to the output type) on every k
// step, not only the last.
#ifndef TUDA_EXAMPLES_JAX_OPS_MATMUL_H
#define TUDA_EXAMPLES_JAX_OPS_MATMUL_H
#include <tuda/tuda.h>

namespace jax_matmul {
using namespace tuda;
constexpr int L = 128, R = 128, BK = 256;

template <class T>
inline void matmul_kernel(Window<VmemRef<T, L, BK>, i, k> x,
                          Window<VmemRef<T, BK, R>, k, j> y,
                          Window<VmemRef<T, L, R>, i, j> o,
                          VmemRef<float, L, R> acc) {
  if (program_id<2>() == 0)
    acc.store(full<float, L, R>(0.0f));
  acc.store(acc.load() + matmul<L, BK, R>(x.load(), y.load()));
  o.store(astype<T>(acc.load()));
}
} // namespace jax_matmul
#endif
