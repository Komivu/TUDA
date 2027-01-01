cmake_minimum_required(VERSION 3.20)
project(TUDA VERSION 0.2.0 LANGUAGES C CXX)
# Release tags are v${TUDA_VERSION_STRING}; .github/workflows/release.yml checks it.
set(TUDA_VERSION_STRING "${PROJECT_VERSION}-alpha.1")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Part 1 (always): header-only frontend checks, the custom-call packer and the
# PJRT runtime. Plain C++17, no LLVM needed.
# Part 2 (TUDA_ENABLE_MLIR=ON): the Mosaic TPU dialect (built from openxla/xla
# sources) and the tpu-opt compiler. Needs an MLIR + ClangIR build:
#   -DMLIR_DIR=<llvm-build>/lib/cmake/mlir -DClang_DIR=<llvm-build>/lib/cmake/clang
#   -DTUDA_XLA_SOURCE_DIR=<xla checkout at the pinned commit>
option(TUDA_ENABLE_MLIR "Build the Mosaic dialect and tpu-opt (needs MLIR + ClangIR)" OFF)
set(TUDA_DIFFTEST_PYTHON "" CACHE FILEPATH
    "Python with jax (test/difftest/requirements.txt) for the Pallas difftest")

enable_testing()

add_subdirectory(runtime)
if(TUDA_ENABLE_MLIR)
  add_subdirectory(third_party/mosaic)
endif()
add_subdirectory(compiler)
add_subdirectory(test/frontend)
add_subdirectory(examples)
add_subdirectory(engine)

if(TUDA_ENABLE_MLIR)
  add_subdirectory(test/tpu-opt)
  add_subdirectory(test/difftest)
endif()

# ----------------------------------------------------------------- install --
# Produces a relocatable TUDA SDK prefix (e.g. `cmake --install build --prefix /opt/tuda`).
include(CMakePackageConfigHelpers)
option(TUDA_INSTALL_CLANG_TOOLCHAIN
       "Bundle ClangIR clang++ and its builtin headers on install" OFF)
option(TUDA_INSTALL_ENGINE
       "Install tuda-engine, the example model runner (engine/)" ON)

install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION share/licenses/TUDA)
install(DIRECTORY include/tuda DESTINATION include)
install(DIRECTORY runtime/include/tuda DESTINATION include)
install(DIRECTORY third_party/pjrt/xla DESTINATION include)

install(TARGETS tuda_pjrt_c_api tuda_pack tuda_pjrt tuda_graph tuda_plan tuda_runtime
  EXPORT TUDATargets
  ARCHIVE DESTINATION lib
  INCLUDES DESTINATION include)

install(EXPORT TUDATargets
  FILE TUDATargets.cmake
  NAMESPACE TUDA::
  DESTINATION lib/cmake/TUDA)

set(INCLUDE_INSTALL_DIR include)
set(BIN_INSTALL_DIR bin)
set(TUNE_INSTALL_DIR share/tuda/tune)
configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/TUDAConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/TUDAConfig.cmake
  INSTALL_DESTINATION lib/cmake/TUDA
  PATH_VARS INCLUDE_INSTALL_DIR BIN_INSTALL_DIR TUNE_INSTALL_DIR)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/TUDAConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/TUDAConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/TUDAConfigVersion.cmake
  DESTINATION lib/cmake/TUDA)

install(TARGETS tuda-cc tuda-pack RUNTIME DESTINATION bin)
if(TUDA_INSTALL_ENGINE)
  install(TARGETS tuda-engine RUNTIME DESTINATION bin)
endif()
if(TARGET tpu-opt)
  install(TARGETS tpu-opt RUNTIME DESTINATION bin)
endif()

install(PROGRAMS compiler/tuda-tune/tuda_tune.py DESTINATION bin RENAME tuda-tune)
install(FILES interop/torchtpu/tuda_torch.py DESTINATION share/tuda/python)
install(FILES tune/tpu_v5e.json tune/tpu_v6e.json DESTINATION share/tuda/tune)
install(FILES
  compiler/tuda-tune/tuda_tune.py
  compiler/tuda-tune/auto_tune.py
  DESTINATION share/tuda/tuda-tune)
install(DIRECTORY compiler/tuda-tune/specs DESTINATION share/tuda/tuda-tune)

if(TUDA_INSTALL_CLANG_TOOLCHAIN AND TUDA_CLANGIR_CXX AND EXISTS "${TUDA_CLANGIR_CXX}")
  execute_process(
    COMMAND ${TUDA_CLANGIR_CXX} -print-resource-dir
    OUTPUT_VARIABLE _tuda_clang_res_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _tuda_clang_res_rc)
  get_filename_component(_tuda_clang_real "${TUDA_CLANGIR_CXX}" REALPATH)
  install(PROGRAMS "${_tuda_clang_real}" DESTINATION bin RENAME clang++)
  if(_tuda_clang_res_rc EQUAL 0 AND EXISTS "${_tuda_clang_res_dir}/include")
    get_filename_component(_tuda_clang_ver "${_tuda_clang_res_dir}" NAME)
    install(DIRECTORY "${_tuda_clang_res_dir}/include"
            DESTINATION "lib/clang/${_tuda_clang_ver}")
  endif()
endif()

add_test(NAME sdk.install.cmake_consumer
  COMMAND ${CMAKE_COMMAND}
    -DBINARY_DIR=${CMAKE_BINARY_DIR}
    -DWORK_DIR=${CMAKE_BINARY_DIR}/sdk_install_test
    -DMOCK_PLUGIN=$<TARGET_FILE:tuda_mock_pjrt_plugin>
    -DENGINE=${TUDA_INSTALL_ENGINE}
    -DGENERATOR=${CMAKE_GENERATOR}
    -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/test_sdk_install.cmake)
set_tests_properties(sdk.install.cmake_consumer PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS: sdk.install.cmake_consumer")

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME interop.torchtpu
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/interop/torchtpu/test_tuda_torch.py
            $<TARGET_FILE:tuda-pack>)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
                  RESULT_VARIABLE _no_numpy OUTPUT_QUIET ERROR_QUIET)
  if(NOT _no_numpy)
    add_test(NAME tpu.output_metrics
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/tpu/test_output_metrics.py)
  endif()
endif()
