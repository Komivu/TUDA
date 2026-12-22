# Verifies an installed SDK's `tuda-cc` can compile a standalone single-file
# TPU C++ program with ZERO extra flags (just `tuda-cc hello_tpu.cpp -o hello_sdk`).
# Required -D variables: BINARY_DIR, WORK_DIR, HELLO_SRC, CLANGIR_CXX, MOCK_PLUGIN
set(SDK_DIR "${WORK_DIR}/sdk")
set(EXE "${WORK_DIR}/hello_sdk")
file(REMOVE_RECURSE "${WORK_DIR}")
file(MAKE_DIRECTORY "${WORK_DIR}")

execute_process(
  COMMAND ${CMAKE_COMMAND} --install "${BINARY_DIR}" --prefix "${SDK_DIR}"
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "cmake --install failed (${rc})")
endif()

# Stage ClangIR clang++ and its builtin resource headers into the test SDK
# prefix so `tuda-cc` runs completely self-contained with zero flags.
if(NOT EXISTS "${SDK_DIR}/bin/clang++")
  get_filename_component(_clang_real "${CLANGIR_CXX}" REALPATH)
  file(CREATE_LINK "${_clang_real}" "${SDK_DIR}/bin/clang++" SYMBOLIC)
  execute_process(
    COMMAND "${CLANGIR_CXX}" -print-resource-dir
    OUTPUT_VARIABLE _res_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _res_rc)
  if(_res_rc EQUAL 0 AND EXISTS "${_res_dir}/include")
    get_filename_component(_clang_ver "${_res_dir}" NAME)
    file(MAKE_DIRECTORY "${SDK_DIR}/lib/clang/${_clang_ver}")
    file(CREATE_LINK "${_res_dir}/include"
         "${SDK_DIR}/lib/clang/${_clang_ver}/include" SYMBOLIC)
  endif()
endif()

file(COPY_FILE "${HELLO_SRC}" "${WORK_DIR}/hello_tpu.cpp")

execute_process(
  COMMAND "${SDK_DIR}/bin/tuda-cc" "${WORK_DIR}/hello_tpu.cpp" -o "${EXE}"
  WORKING_DIRECTORY "${WORK_DIR}"
  OUTPUT_VARIABLE out ERROR_VARIABLE err
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "standalone SDK tuda-cc failed (${rc}):\n${out}\n${err}")
endif()

set(ENV{TUDA_PJRT_PLUGIN} "${MOCK_PLUGIN}")
execute_process(
  COMMAND "${EXE}"
  OUTPUT_VARIABLE out ERROR_VARIABLE err
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0 OR NOT out MATCHES "PASS: hello_tpu")
  message(FATAL_ERROR "hello_sdk failed (${rc}):\n${out}\n${err}")
endif()
message(STATUS "PASS: sdk.install.standalone_tuda_cc")
