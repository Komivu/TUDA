# Syntax-check the DMA example kernels with the host C++ compiler
# (static_asserts, TUDA_KERNEL attribute validation). The difftest
# (test/difftest) lowers them and compares with Pallas.
add_test(NAME frontend.example.dma_kernel
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
          ${CMAKE_CURRENT_SOURCE_DIR}/dma_kernel.cpp)

add_test(NAME frontend.example.zip_add
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
          ${CMAKE_CURRENT_SOURCE_DIR}/zip_add_kernel.cpp)
