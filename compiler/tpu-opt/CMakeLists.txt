include(${CMAKE_CURRENT_SOURCE_DIR}/../TudaCompilerDeps.cmake)

add_executable(tpu-opt tpu-opt.cpp)
target_link_libraries(tpu-opt PRIVATE tuda_compiler MLIROptLib)
