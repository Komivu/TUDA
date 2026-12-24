# Frontend tests: header-only checks run as compiler invocations under CTest.
#   ctest -R frontend
# Positive cases must compile; negative cases must fail with a given message.
# Work with Clang (primary) and GCC (Tiles become GCC generic vectors).

set(TUDA_FE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(TUDA_FE_FLAGS -std=c++17 -Wall -Wextra -Werror -I${PROJECT_SOURCE_DIR}/include)

add_test(NAME frontend.positive.device
  COMMAND ${CMAKE_CXX_COMPILER} ${TUDA_FE_FLAGS} -fsyntax-only
          ${TUDA_FE_DIR}/positive.cpp)
add_test(NAME frontend.positive.host
  COMMAND ${CMAKE_CXX_COMPILER} ${TUDA_FE_FLAGS} -DTUDA_HOST_COMPILE
          -fsyntax-only ${TUDA_FE_DIR}/positive.cpp)

add_test(NAME frontend.ops.device
  COMMAND ${CMAKE_CXX_COMPILER} ${TUDA_FE_FLAGS} -fsyntax-only
          ${TUDA_FE_DIR}/ops_smoke.cpp)
add_test(NAME frontend.ops.host
  COMMAND ${CMAKE_CXX_COMPILER} ${TUDA_FE_FLAGS} -DTUDA_HOST_COMPILE
          -fsyntax-only ${TUDA_FE_DIR}/ops_smoke.cpp)

# Execute the header's actual control flow with a deferred-copy DMA test double.
add_executable(tuda_pipeline_mock pipeline_mock.cpp)
target_include_directories(tuda_pipeline_mock PRIVATE ${PROJECT_SOURCE_DIR}/include)
# Large Tiles cross function boundaries in this one translation unit only.
target_compile_options(tuda_pipeline_mock PRIVATE -Wno-psabi)
add_test(NAME frontend.pipeline_mock COMMAND tuda_pipeline_mock)

# tuda_fe_negative(<case> <regex> [extra flags...])
function(tuda_fe_negative case regex)
  set(flags ${TUDA_FE_FLAGS} -DTUDA_NEG_${case} ${ARGN})
  string(REPLACE ";" "|" flags "${flags}")  # list-safe across -D
  add_test(NAME frontend.negative.${case}
    COMMAND ${CMAKE_COMMAND}
            -DCOMPILER=${CMAKE_CXX_COMPILER}
            -DSOURCE=${TUDA_FE_DIR}/negative.cpp
            "-DFLAGS=${flags}"
            "-DEXPECT=${regex}"
            -P ${TUDA_FE_DIR}/expect_compile_fail.cmake)
endfunction()

tuda_fe_negative(BLOCK_8x200_F32   "last dimension must be a multiple of 128")
tuda_fe_negative(BLOCK_12x128_F32  "second-to-last dimension must be a multiple of 8")
tuda_fe_negative(BLOCK_24x128_BF16 "sublane packing")
tuda_fe_negative(BLOCK_48x128_I8   "sublane packing")
tuda_fe_negative(WINDOW_BLOCK      "last dimension must be a multiple of 128")
tuda_fe_negative(ELEMENT_TYPE      "unsupported element type")
tuda_fe_negative(BLOCK_TOO_LARGE   "exceeds TUDA_MAX_BLOCK_BYTES")
tuda_fe_negative(TILE_SHAPE        "tile exceeds TUDA_MAX_BLOCK_BYTES")
tuda_fe_negative(SMEM_TYPE         "SmemRef element type must be 32-bit")
tuda_fe_negative(MATMUL_SHAPE      "matmul shape mismatch: lhs")
tuda_fe_negative(MATMUL_ACC        "matmul shape mismatch: acc")
tuda_fe_negative(PROGRAM_ID_DIM    "grid dimension must be 0..3")
tuda_fe_negative(HOST_INTRINSIC    "is a device intrinsic" -DTUDA_HOST_COMPILE)
tuda_fe_negative(KERNEL_NO_GRID    "TUDA_KERNEL: \"grid=...\" is required")
tuda_fe_negative(KERNEL_UNKNOWN_KEY "TUDA_KERNEL: unknown key")
tuda_fe_negative(KERNEL_SEMANTICS  "TUDA_KERNEL: semantics needs one of")
tuda_fe_negative(KERNEL_INDEX_MAP  "TUDA_KERNEL: index_map entries")
tuda_fe_negative(KERNEL_SCRATCH    "TUDA_KERNEL: scratch must be a non-negative integer")
tuda_fe_negative(KERNEL_ALIAS      "TUDA_KERNEL: alias must be IN:OUT pairs")
tuda_fe_negative(KERNEL_ALIAS_FORM "TUDA_KERNEL: alias must be IN:OUT pairs")
tuda_fe_negative(GLOBAL_ITEM       "TUDA_GLOBAL: arguments must be tuda::grid")
tuda_fe_negative(GLOBAL_LITERAL    "TUDA_GLOBAL: template arguments must be literals")
tuda_fe_negative(GLOBAL_ARITY      "TUDA_GLOBAL: wrong number of template arguments")
tuda_fe_negative(GLOBAL_NO_GRID    "TUDA_GLOBAL: \"grid=...\" is required")
tuda_fe_negative(GLOBAL_SEMANTICS  "TUDA_GLOBAL: semantics needs one of")
tuda_fe_negative(GLOBAL_ALIAS      "TUDA_GLOBAL: alias must be IN:OUT pairs")
tuda_fe_negative(GLOBAL_ZERO       "TUDA_GLOBAL: grid must be 1-4 positive extents")
tuda_fe_negative(KERNEL_OPERANDS   "TUDA_KERNEL: operands must be ';'-separated")
tuda_fe_negative(SCOPED_TYPE       "run_scoped / scoped_alloc buffers must be")
tuda_fe_negative(DMA_SHAPE         "DMA source and target must have the same element type and shape")
tuda_fe_negative(REMOTE_DMA_SHAPE  "DMA source and target must have the same element type and shape")
tuda_fe_negative(REMOTE_DMA_HOST   "remote_dma_wait_recv is a device intrinsic" -DTUDA_HOST_COMPILE)
tuda_fe_negative(DMA_SEM           "no matching function for call to 'dma_start'")
tuda_fe_negative(ZIP_DEPTH         "supports 2 to 7 buffers per input")
tuda_fe_negative(ZIP_GRID          "each input buffer count minus one")
tuda_fe_negative(SLICE_RANK        "give one index per dimension of the ref")
tuda_fe_negative(AT_RANK           "tuda::at needs a ref of rank >= 2")
tuda_fe_negative(PREFETCH_ATOM     "integers or pN.i. .N < prefetch.")
tuda_fe_negative(WINDOW_COUNT      "tuda::Window needs one index per dimension")
tuda_fe_negative(WINDOW_ATOM       "a tuda::Window index is tuda::i/j/k/l")
tuda_fe_negative(WINDOW_ANY        "tuda::Window wraps a VmemRef or SmemRef")
tuda_fe_negative(WINDOW_SCOPED     "buffer has no index map")
tuda_fe_negative(SLOAD_VMEM        "no matching function for call to 'sload'")
tuda_fe_negative(LOAD_INDEX_COUNT  "give one index per dimension of the ref")
tuda_fe_negative(WHOLE_BLOCK_ND    "needs every leading dim to be 1")
tuda_fe_negative(SCOPED_RETURN     "a run_scoped buffer cannot be returned")
tuda_fe_negative(TUNE_SET          "TUDA_TUNE_SET: NQ must equal 4096 / BQ")
tuda_fe_negative(TUNE_REQUIRE      "TUDA_TUNE_REQUIRE: 4096 % BQ == 0")
tuda_fe_negative(TUNE_VALUES       "TUDA_TUNABLE: BQ needs one or more integer values")

# Optional: emit CIR with a ClangIR-enabled clang and check the shape that
# tpu-opt relies on (docs/cir-findings.md). Enable with
#   -DTUDA_CLANGIR_CXX=<llvm-build>/bin/clang++
set(TUDA_CLANGIR_CXX "" CACHE FILEPATH "ClangIR-enabled clang++ for CIR tests")
# Canonical device compile flags (see docs/cir-findings.md for why each).
set(TUDA_CIR_FLAGS -std=c++17 -O0 -target x86_64-unknown-linux-gnu
    -fclangir -emit-cir -Xclang -fno-clangir-call-conv-lowering
    -ffp-contract=off -fno-math-errno -I${PROJECT_SOURCE_DIR}/include)
if(TUDA_CLANGIR_CXX)
  string(REPLACE ";" "|" cir_flags "${TUDA_CIR_FLAGS}")
  set(expect
    "cir.func [^\n]*@vector_add\\(%arg0: !rec_tuda3A3AWindow3Ctuda3A3AVmemRef3Cfloat2C_82C_1283E2C_tuda3A3AAxis3A3Ai2C_03E"
    "#cir.annotation<\"tpu_global\", \\[\"template:tuda::grid<4>, tuda::semantics<tuda::parallel>\"\\]>"
    "!cir.struct<\"tuda::Window<tuda::VmemRef<float, 8, 128>, tuda::Axis::i, 0>\""
    "cir.fadd %[0-9]+, %[0-9]+ : !cir.vector<1024 x !cir.float>"
    "cir.func private @_ZN4tuda6intrin4loadIfJLi8ELi128EETpTnDaJLNS_4AxisE0ELi0EEE[^\n]*#cir.annotation<\"tpu_op:load\">"
    "cir.func private @_ZN4tuda6intrin5storeIfJLi8ELi128EETpTnDaJLNS_4AxisE0ELi0EEE[^\n]*#cir.annotation<\"tpu_op:store\">")
  string(REPLACE ";" "@@" expect "${expect}")
  add_test(NAME frontend.cir.vector_add
    COMMAND ${CMAKE_COMMAND}
            -DCOMPILER=${TUDA_CLANGIR_CXX}
            -DSOURCE=${PROJECT_SOURCE_DIR}/examples/vector_add/vector_add_kernel.cpp
            -DOUT=${CMAKE_CURRENT_BINARY_DIR}/vector_add.cir
            "-DFLAGS=${cir_flags}" "-DEXPECT=${expect}"
            -P ${TUDA_FE_DIR}/check_cir.cmake)
  foreach(src ${TUDA_FE_DIR}/positive.cpp ${PROJECT_SOURCE_DIR}/examples/vector_add/matmul_kernel.cpp)
    get_filename_component(name ${src} NAME_WE)
    add_test(NAME frontend.cir.${name}
      COMMAND ${CMAKE_COMMAND}
              -DCOMPILER=${TUDA_CLANGIR_CXX}
              -DSOURCE=${src} -DOUT=${CMAKE_CURRENT_BINARY_DIR}/${name}.cir
              "-DFLAGS=${cir_flags}" "-DEXPECT=tpu_global@@tpu_op:matmul"
              -P ${TUDA_FE_DIR}/check_cir.cmake)
  endforeach()
endif()
