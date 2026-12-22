// jax's Pallas TPU matmul on f32 operands; see matmul.h.
#include "matmul.h"

TUDA_GLOBAL(tuda::grid<4, 4, 2>,
            tuda::semantics<tuda::parallel, tuda::parallel, tuda::arbitrary>,
            tuda::scratch<1>)
void matmul_kernel(
    tuda::Window<tuda::VmemRef<float, jax_matmul::L, jax_matmul::BK>, tuda::i, tuda::k> x,
    tuda::Window<tuda::VmemRef<float, jax_matmul::BK, jax_matmul::R>, tuda::k, tuda::j> y,
    tuda::Window<tuda::VmemRef<float, jax_matmul::L, jax_matmul::R>, tuda::i, tuda::j> o,
    tuda::VmemRef<float, jax_matmul::L, jax_matmul::R> acc) {
  jax_matmul::matmul_kernel<float>(x, y, o, acc);
}
