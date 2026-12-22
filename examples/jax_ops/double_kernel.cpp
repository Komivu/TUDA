// Based on jax/experimental/pallas/ops/tpu/example_kernel.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2023 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.example_kernel.double: y = x * 2 on one
// 8x128 f32 block, no grid. Pallas: y_ref[:] = x_ref[:] * 2.
#include <tuda/tuda.h>

TUDA_GLOBAL(tuda::no_grid)
void double_kernel(tuda::VmemRef<float, 8, 128> x, tuda::VmemRef<float, 8, 128> y) {
  y.store(x.load() * 2.0f);
}
