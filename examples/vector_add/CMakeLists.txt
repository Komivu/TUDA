# --- frontend section ---
# Syntax-check the device kernels with the host C++ compiler (static_asserts,
# TUDA_KERNEL attribute validation). Producing CIR needs a ClangIR-enabled
# clang; see docs/cir-findings.md for the exact command line.
foreach(kernel vector_add_kernel matmul_kernel)
  add_test(NAME frontend.example.${kernel}
    COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
            -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
            ${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.cpp)
endforeach()
# --- end frontend section ---

# --- runtime section ---
# Host program: packs (or reads) the StableHLO tpu_custom_call module and runs
# it through PJRT. Tested here against the mock PJRT plugin (a test double) with
# placeholder body bytes; on a TPU VM run it with the real Mosaic bytecode from
# tpu-opt and libtpu.so (see host_main.cpp for plugin lookup).
add_executable(tuda_vector_add_host host_main.cpp)
target_link_libraries(tuda_vector_add_host PRIVATE tuda_pjrt tuda_pack)

set(_va_dir ${CMAKE_CURRENT_BINARY_DIR}/runtime_test)
file(MAKE_DIRECTORY ${_va_dir})
file(WRITE ${_va_dir}/vector_add.placeholder.bc "TUDA-PLACEHOLDER")

add_test(NAME runtime.example.vector_add.mosaic_mock
  COMMAND tuda_vector_add_host --mosaic ${_va_dir}/vector_add.placeholder.bc)
add_test(NAME runtime.example.vector_add.pack
  COMMAND tuda-pack --kernel-name vector_add --body ${_va_dir}/vector_add.placeholder.bc
          --mosaic-version 15 --operand f32[32,128] --operand f32[32,128] --result f32[32,128]
          -o ${_va_dir}/vector_add.stablehlo.mlir)
set_tests_properties(runtime.example.vector_add.pack PROPERTIES FIXTURES_SETUP va_stablehlo)
add_test(NAME runtime.example.vector_add.stablehlo_mock
  COMMAND tuda_vector_add_host --stablehlo ${_va_dir}/vector_add.stablehlo.mlir)
set_tests_properties(runtime.example.vector_add.stablehlo_mock PROPERTIES FIXTURES_REQUIRED va_stablehlo)
set_tests_properties(runtime.example.vector_add.mosaic_mock runtime.example.vector_add.stablehlo_mock
  PROPERTIES ENVIRONMENT "TUDA_PJRT_PLUGIN=$<TARGET_FILE:tuda_mock_pjrt_plugin>"
             PASS_REGULAR_EXPRESSION "PASS: vector_add")
# --- end runtime section ---
