# jax's own Pallas TPU kernels (jax.experimental.pallas.ops.tpu) written in
# TUDA. Syntax-check each with the host C++ compiler; test/difftest lowers them
# and compares with the op itself.
set(TUDA_JAX_OPS_KERNELS double_kernel matmul_f32_kernel matmul_bf16_kernel
    gmm_kernel tgmm_kernel philox_kernel
    threefry_kernel splash_kernel paged_attention_kernel
    ragged_paged_attention_kernel all_gather_kernel
    CACHE INTERNAL "")
foreach(_k IN LISTS TUDA_JAX_OPS_KERNELS)
  add_test(NAME frontend.example.jax_ops.${_k}
    COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
            -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
            ${CMAKE_CURRENT_SOURCE_DIR}/${_k}.cpp)
endforeach()
