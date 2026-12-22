# tpu-opt tests: lit + FileCheck (tpu-opt.lit) and an end-to-end CTest that
# runs the whole chain on examples/vector_add against the mock PJRT plugin.
include(${PROJECT_SOURCE_DIR}/compiler/TudaCompilerDeps.cmake)

set(TUDA_SOURCE_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
get_filename_component(TUDA_SOURCE_ROOT ${TUDA_SOURCE_ROOT} ABSOLUTE)
find_program(TUDA_LLVM_LIT NAMES llvm-lit lit HINTS ${LLVM_TOOLS_BINARY_DIR})
find_program(TUDA_FILECHECK NAMES FileCheck HINTS ${LLVM_TOOLS_BINARY_DIR})
find_program(TUDA_NOT NAMES not HINTS ${LLVM_TOOLS_BINARY_DIR})
find_package(Python3 COMPONENTS Interpreter)

if(TARGET TudaMosaicTPU)
  set(TUDA_LIT_HAVE_MOSAIC 1)
else()
  set(TUDA_LIT_HAVE_MOSAIC 0)
endif()
if(TUDA_CLANGIR_CXX)
  set(TUDA_LIT_CLANGIR_CXX ${TUDA_CLANGIR_CXX})
else()
  set(TUDA_LIT_CLANGIR_CXX "")
endif()

configure_file(lit.site.cfg.py.in ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py.in @ONLY)
file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
     INPUT ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py.in)

if(TUDA_LLVM_LIT AND TUDA_FILECHECK AND TUDA_NOT)
  # Run llvm-lit through Python: the script's shebang names the Python of the
  # machine that built LLVM, which a prebuilt tree may not have.
  add_test(NAME tpu-opt.lit
    COMMAND ${Python3_EXECUTABLE} ${TUDA_LLVM_LIT} -sv ${CMAKE_CURRENT_BINARY_DIR})
  set_tests_properties(tpu-opt.lit PROPERTIES TIMEOUT 600)
else()
  message(WARNING "TUDA: llvm-lit/FileCheck/not not found; tpu-opt lit tests disabled")
endif()

# End to end: CIR -> tpu-opt -> Mosaic bytecode -> tuda-pack -> StableHLO ->
# host program -> PJRT (mock plugin; libtpu.so on a TPU VM).
if(TARGET TudaMosaicTPU AND TARGET tuda-pack AND TARGET tuda_vector_add_host
   AND TARGET tuda_mock_pjrt_plugin)
  add_test(NAME tpu-opt.e2e.vector_add_mock
    COMMAND ${CMAKE_COMMAND}
      -DTPU_OPT=$<TARGET_FILE:tpu-opt>
      -DTUDA_PACK=$<TARGET_FILE:tuda-pack>
      -DHOST=$<TARGET_FILE:tuda_vector_add_host>
      -DPLUGIN=$<TARGET_FILE:tuda_mock_pjrt_plugin>
      -DCIR=${TUDA_SOURCE_ROOT}/examples/vector_add/vector_add.cir
      -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/e2e
      -P ${CMAKE_CURRENT_SOURCE_DIR}/e2e_vector_add.cmake)
else()
  message(STATUS "TUDA: tpu-opt e2e test needs TudaMosaicTPU (mosaic-serde); skipped")
endif()
