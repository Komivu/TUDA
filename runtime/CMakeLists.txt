# TUDA runtime: custom-call packer (tuda_pack, tuda-pack) and PJRT C API wrapper
# (tuda_pjrt). Plain C++17, no LLVM/MLIR/protobuf dependency.

# Vendored PJRT C API header (openxla/xla @ f762b64, xla/pjrt/c/pjrt_c_api.h).
add_library(tuda_pjrt_c_api INTERFACE)
target_include_directories(tuda_pjrt_c_api INTERFACE
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/third_party/pjrt>
  $<INSTALL_INTERFACE:include>)

add_library(tuda_pack STATIC
  src/pack/base64.cpp
  src/pack/backend_config.cpp
  src/pack/stablehlo_builder.cpp)
target_include_directories(tuda_pack PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_library(tuda_pjrt STATIC
  src/buckets.cpp
  src/compile_options.cpp
  src/jit.cpp
  src/pjrt.cpp
  src/safetensors.cpp)
target_include_directories(tuda_pjrt PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(tuda_pjrt PUBLIC tuda_pjrt_c_api ${CMAKE_DL_LIBS})

# Several kernels in one StableHLO program (text only; no PJRT needed).
add_library(tuda_graph STATIC src/graph.cpp src/plan.cpp)
target_include_directories(tuda_graph PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(tuda_graph PUBLIC tuda_pack)

# Runs and measures execution plans (tuda/runtime/plan.h) on a PJRT device.
find_package(Threads REQUIRED)
add_library(tuda_plan STATIC src/plan_executor.cpp src/plan_tuner.cpp)
target_include_directories(tuda_plan PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(tuda_plan PUBLIC tuda_graph tuda_pjrt Threads::Threads)

# Unified static runtime archive for SDK consumers and `tuda-cc --link`.
add_library(tuda_runtime STATIC
  src/pack/base64.cpp
  src/pack/backend_config.cpp
  src/pack/stablehlo_builder.cpp
  src/buckets.cpp
  src/compile_options.cpp
  src/jit.cpp
  src/pjrt.cpp
  src/safetensors.cpp
  src/graph.cpp
  src/plan.cpp
  src/plan_executor.cpp
  src/plan_tuner.cpp)
set_target_properties(tuda_runtime PROPERTIES OUTPUT_NAME tuda_runtime)
target_include_directories(tuda_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(tuda_runtime PUBLIC tuda_pjrt_c_api Threads::Threads ${CMAKE_DL_LIBS})

add_executable(tuda-pack tools/tuda-pack.cpp)
target_link_libraries(tuda-pack PRIVATE tuda_pack)

foreach(t tuda_pack tuda_pjrt tuda_graph tuda_plan tuda_runtime tuda-pack)
  target_compile_options(${t} PRIVATE -Wall -Wextra)
endforeach()

# ---------------------------------------------------------------- tests --
# Test double for libtpu.so: a PJRT plugin that adds two f32 arrays.
add_library(tuda_mock_pjrt_plugin MODULE test/mock_pjrt_plugin.cpp)
target_link_libraries(tuda_mock_pjrt_plugin PRIVATE tuda_pjrt_c_api)
set_target_properties(tuda_mock_pjrt_plugin PROPERTIES PREFIX "lib" OUTPUT_NAME "tuda_mock_pjrt")
set(TUDA_MOCK_PJRT_PLUGIN $<TARGET_FILE:tuda_mock_pjrt_plugin> CACHE INTERNAL "")

add_executable(tuda_runtime_test_pack test/test_pack.cpp)
target_link_libraries(tuda_runtime_test_pack PRIVATE tuda_pack)
add_test(NAME runtime.pack COMMAND tuda_runtime_test_pack)

add_executable(tuda_runtime_test_graph test/test_graph.cpp)
target_link_libraries(tuda_runtime_test_graph PRIVATE tuda_graph)
add_test(NAME runtime.graph COMMAND tuda_runtime_test_graph)

add_executable(tuda_runtime_test_compile_options test/test_compile_options.cpp)
target_link_libraries(tuda_runtime_test_compile_options PRIVATE tuda_pjrt)
add_test(NAME runtime.compile_options COMMAND tuda_runtime_test_compile_options)

add_executable(tuda_runtime_test_safetensors test/test_safetensors.cpp)
target_link_libraries(tuda_runtime_test_safetensors PRIVATE tuda_pjrt)
add_test(NAME runtime.safetensors COMMAND tuda_runtime_test_safetensors)

add_executable(tuda_runtime_test_jit test/test_jit.cpp)
target_link_libraries(tuda_runtime_test_jit PRIVATE tuda_pjrt tuda_pack)
target_compile_definitions(tuda_runtime_test_jit PRIVATE
  TUDA_MOCK_PJRT_PLUGIN="$<TARGET_FILE:tuda_mock_pjrt_plugin>")
add_dependencies(tuda_runtime_test_jit tuda_mock_pjrt_plugin)
add_test(NAME runtime.jit COMMAND tuda_runtime_test_jit)

add_executable(tuda_runtime_test_pjrt_mock test/test_runtime_mock.cpp)
target_link_libraries(tuda_runtime_test_pjrt_mock PRIVATE tuda_pjrt tuda_graph)
target_compile_definitions(tuda_runtime_test_pjrt_mock PRIVATE
  TUDA_MOCK_PJRT_PLUGIN="$<TARGET_FILE:tuda_mock_pjrt_plugin>")
add_dependencies(tuda_runtime_test_pjrt_mock tuda_mock_pjrt_plugin)
add_test(NAME runtime.pjrt_mock COMMAND tuda_runtime_test_pjrt_mock)

add_executable(tuda_runtime_test_plan test/test_plan.cpp)
target_link_libraries(tuda_runtime_test_plan PRIVATE tuda_plan)
target_compile_options(tuda_runtime_test_plan PRIVATE -Wall -Wextra)
target_compile_definitions(tuda_runtime_test_plan PRIVATE
  TUDA_MOCK_PJRT_PLUGIN="$<TARGET_FILE:tuda_mock_pjrt_plugin>")
add_dependencies(tuda_runtime_test_plan tuda_mock_pjrt_plugin)
add_test(NAME runtime.plan COMMAND tuda_runtime_test_plan)

# tuda-pack CLI: --help works and the packed text matches the library golden.
add_test(NAME runtime.tuda_pack_cli
  COMMAND ${CMAKE_COMMAND}
    -DTUDA_PACK=$<TARGET_FILE:tuda-pack>
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/tuda_pack_cli
    -P ${CMAKE_CURRENT_SOURCE_DIR}/test/tuda_pack_cli_test.cmake)
