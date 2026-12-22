# Syntax-check the scratch / run_scoped example kernels with the host C++
# compiler (static_asserts, TUDA_KERNEL attribute validation). The difftest
# (test/difftest) lowers them and compares with Pallas.
foreach(kernel matmul_acc_kernel scoped_kernel)
  add_test(NAME frontend.example.${kernel}
    COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
            -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
            ${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.cpp)
endforeach()
