set(_hello_stub ${CMAKE_CURRENT_BINARY_DIR}/hello_tpu_stub.h)
file(WRITE ${_hello_stub}
"#pragma once\n"
"#include \"tuda/runtime/kernel_desc.h\"\n"
"namespace tuda_kernels {\n"
"inline constexpr tuda::runtime::TensorDesc _ops[] = {{\"f32\", 2, {32, 128}}, {\"f32\", 2, {32, 128}}};\n"
"inline constexpr tuda::runtime::TensorDesc _res[] = {{\"f32\", 2, {32, 128}}};\n"
"inline constexpr int64_t _grid[] = {4};\n"
"inline constexpr const char* _sem[] = {\"parallel\"};\n"
"inline constexpr tuda::runtime::KernelDesc vector_add{\"vector_add\", \"\", _ops, 2, _res, 1, _grid, 1, _sem, 0, 0};\n"
"}\n")
add_test(NAME frontend.example.hello_tpu
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include
          -I${PROJECT_SOURCE_DIR}/runtime/include
          -I${PROJECT_SOURCE_DIR}/third_party/pjrt
          -D__TUDA_HOST__=1 -include ${_hello_stub}
          -fsyntax-only ${CMAKE_CURRENT_SOURCE_DIR}/hello_tpu.cpp)
