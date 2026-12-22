# One small kernel per jax primitive (test/difftest compares each with
# pallas_prims.py). Syntax-check with the host C++ compiler.
add_test(NAME frontend.example.prims
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
          ${CMAKE_CURRENT_SOURCE_DIR}/prims_kernel.cpp)
