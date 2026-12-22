# Syntax-check the flash attention kernels (f32 and bf16) with the host C++
# compiler (static_asserts, TUDA_KERNEL attribute validation). The difftest
# (test/difftest) lowers them and compares with jax's Pallas flash_attention.
foreach(_k flash_attention_kernel flash_attention_bf16_kernel
           flash_attention_causal_kernel flash_attention_bwd_kernel
           flash_attention_ab_kernel
           flash_attention_segment_ids_kernel)
  add_test(NAME frontend.example.${_k}
    COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
            -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
            ${CMAKE_CURRENT_SOURCE_DIR}/${_k}.cpp)
endforeach()
