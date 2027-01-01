# tuda-cc: the whole chain (clang -fclangir -> tpu-opt -> tuda-pack) in one
# command, plus a host header with the kernel descriptor. Plain C++17; the
# tools it runs are found next to it, through flags / environment, or at the
# build-tree paths compiled in here.
add_executable(tuda-cc tuda-cc.cpp)
target_link_libraries(tuda-cc PRIVATE tuda_pack)
target_compile_options(tuda-cc PRIVATE -Wall -Wextra)
target_include_directories(tuda-cc PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_compile_definitions(tuda-cc PRIVATE
  TUDA_VERSION_STRING="${TUDA_VERSION_STRING}"
  TUDA_CC_DEFAULT_CLANG="${TUDA_CLANGIR_CXX}"
  TUDA_CC_DEFAULT_HOST_CXX="${CMAKE_CXX_COMPILER}"
  TUDA_CC_DEFAULT_PACK="$<TARGET_FILE:tuda-pack>"
  TUDA_CC_DEFAULT_INCLUDE="${PROJECT_SOURCE_DIR}/include"
  TUDA_CC_DEFAULT_RUNTIME_INCLUDE="${PROJECT_SOURCE_DIR}/runtime/include"
  TUDA_CC_DEFAULT_PJRT_INCLUDE="${PROJECT_SOURCE_DIR}/third_party/pjrt"
  TUDA_CC_DEFAULT_RUNTIME_LIB="$<TARGET_FILE:tuda_runtime>"
  TUDA_CC_DEFAULT_TUNE_DIR="${PROJECT_SOURCE_DIR}/tune")
if(TARGET tpu-opt)
  target_compile_definitions(tuda-cc PRIVATE
    TUDA_CC_DEFAULT_TPU_OPT="$<TARGET_FILE:tpu-opt>")
endif()

add_test(NAME tuda-cc.help COMMAND tuda-cc --help)
set_tests_properties(tuda-cc.help PROPERTIES PASS_REGULAR_EXPRESSION "Usage: tuda-cc")
add_test(NAME tuda-cc.version COMMAND tuda-cc --version)
set_tests_properties(tuda-cc.version PROPERTIES
  PASS_REGULAR_EXPRESSION "^tuda-cc ${TUDA_VERSION_STRING}\n")
# An ordinary compiler in place of ClangIR: the message must say what is missing.
add_test(NAME tuda-cc.error.no_clangir
  COMMAND tuda-cc ${PROJECT_SOURCE_DIR}/examples/vector_add/vector_add_kernel.cpp
          --clang ${CMAKE_CXX_COMPILER} --emit cir -o no_clangir.cir)
set_tests_properties(tuda-cc.error.no_clangir PROPERTIES
  PASS_REGULAR_EXPRESSION "has no ClangIR support")

if(NOT TARGET tpu-opt OR NOT TUDA_CLANGIR_CXX)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    add_test(NAME tuda-tune.cpu
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/tuda-tune/test_tuda_tune.py
              --cxx ${CMAKE_CXX_COMPILER})
    add_test(NAME tuda-jit.py.cpu
      COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/tuda-tune/test_jit_py.py
              --cxx ${CMAKE_CXX_COMPILER})
    execute_process(COMMAND ${Python3_EXECUTABLE} -I -c "import numpy"
                    RESULT_VARIABLE _tuda_evolve_no_numpy OUTPUT_QUIET ERROR_QUIET)
    if(_tuda_evolve_no_numpy EQUAL 0)
      add_test(NAME tuda-evolve.cpu
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/tuda-evolve/test_tuda_evolve.py)
    endif()
  endif()
  return()
endif()

# The whole chain on examples/vector_add: the same StableHLO as running the
# three tools by hand, and a host program built from the generated header that
# runs against the mock PJRT plugin.
set(_va ${PROJECT_SOURCE_DIR}/examples/vector_add)
set(_out ${CMAKE_CURRENT_BINARY_DIR}/vector_add)
add_custom_command(
  OUTPUT ${_out}/vector_add.tuda.h
  COMMAND ${CMAKE_COMMAND} -E make_directory ${_out}
  COMMAND tuda-cc ${_va}/vector_add_kernel.cpp
          --operand f32[32,128] --operand f32[32,128] --result f32[32,128]
          -o ${_out}/vector_add.stablehlo.mlir --header ${_out}/vector_add.tuda.h
  DEPENDS tuda-cc tpu-opt tuda-pack ${_va}/vector_add_kernel.cpp
  COMMENT "tuda-cc vector_add_kernel.cpp")
add_executable(tuda_vector_add_desc_host ${_va}/host_desc_main.cpp
               ${_out}/vector_add.tuda.h)
target_include_directories(tuda_vector_add_desc_host PRIVATE ${_out})
target_link_libraries(tuda_vector_add_desc_host PRIVATE tuda_pjrt)
target_compile_options(tuda_vector_add_desc_host PRIVATE -Wall -Wextra)
add_test(NAME tuda-cc.vector_add.host_mock COMMAND tuda_vector_add_desc_host)
set_tests_properties(tuda-cc.vector_add.host_mock PROPERTIES
  ENVIRONMENT "TUDA_PJRT_PLUGIN=$<TARGET_FILE:tuda_mock_pjrt_plugin>"
  PASS_REGULAR_EXPRESSION "PASS: vector_add grid 4 \\(parallel\\), 32x128 f32")

add_test(NAME tuda-cc.vector_add.same_as_tools
  COMMAND ${CMAKE_COMMAND}
    -DTUDA_CC=$<TARGET_FILE:tuda-cc> -DTPU_OPT=$<TARGET_FILE:tpu-opt>
    -DTUDA_PACK=$<TARGET_FILE:tuda-pack> -DCLANGIR_CXX=${TUDA_CLANGIR_CXX}
    -DINCLUDE_DIR=${PROJECT_SOURCE_DIR}/include -DSRC=${_va}/vector_add_kernel.cpp
    -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/same_as_tools
    -P ${CMAKE_CURRENT_SOURCE_DIR}/same_as_tools.cmake)

# Two kernels in one graph (examples/graph): matmul_bf16 feeding add_256.
set(_gr ${PROJECT_SOURCE_DIR}/examples/graph)
set(_gout ${CMAKE_CURRENT_BINARY_DIR}/graph)
add_custom_command(
  OUTPUT ${_gout}/matmul_bf16.tuda.h ${_gout}/add_256.tuda.h ${_gout}/accumulate.tuda.h
  COMMAND ${CMAKE_COMMAND} -E make_directory ${_gout}
  COMMAND tuda-cc ${_va}/matmul_kernel.cpp
          --operand bf16[256,512] --operand bf16[512,256] --result f32[256,256]
          -o ${_gout}/matmul_bf16.stablehlo.mlir --header ${_gout}/matmul_bf16.tuda.h
  COMMAND tuda-cc ${_gr}/add_kernel.cpp
          --operand f32[256,256] --operand f32[256,256] --result f32[256,256]
          -o ${_gout}/add_256.stablehlo.mlir --header ${_gout}/add_256.tuda.h
  COMMAND tuda-cc ${_gr}/accumulate_kernel.cpp
          --operand f32[256,256] --operand f32[256,256] --result f32[256,256]
          -o ${_gout}/accumulate.stablehlo.mlir --header ${_gout}/accumulate.tuda.h
  DEPENDS tuda-cc tpu-opt tuda-pack ${_va}/matmul_kernel.cpp ${_gr}/add_kernel.cpp
          ${_gr}/accumulate_kernel.cpp
  COMMENT "tuda-cc matmul_kernel.cpp add_kernel.cpp accumulate_kernel.cpp")
add_executable(tuda_graph_host ${_gr}/host_graph_main.cpp
               ${_gout}/matmul_bf16.tuda.h ${_gout}/add_256.tuda.h ${_gout}/accumulate.tuda.h)
target_include_directories(tuda_graph_host PRIVATE ${_gout})
target_link_libraries(tuda_graph_host PRIVATE tuda_pjrt tuda_graph)
target_compile_options(tuda_graph_host PRIVATE -Wall -Wextra)
# The graph text only: the mock plugin cannot run a matmul. Run the host on a
# TPU VM (test/tpu/README.md).
add_test(NAME tuda-cc.graph.print COMMAND tuda_graph_host --print)
set_tests_properties(tuda-cc.graph.print PROPERTIES PASS_REGULAR_EXPRESSION
  "%v0 = stablehlo.custom_call @tpu_custom_call\\(%arg0, %arg1\\)[^\n]*kernel_name = \"matmul_bf16\"[^\n]*\n *%v1 = stablehlo.custom_call @tpu_custom_call\\(%v0, %arg2\\)[^\n]*kernel_name = \"add_256\"")

# TUDA_KERNEL alias=0:0 reaches the custom call (and the header).
add_test(NAME tuda-cc.alias
  COMMAND ${CMAKE_COMMAND} -E cat ${_gout}/accumulate.stablehlo.mlir ${_gout}/accumulate.tuda.h)
set_tests_properties(tuda-cc.alias PROPERTIES PASS_REGULAR_EXPRESSION
  "output_operand_aliases = \\[#stablehlo.output_operand_alias<output_tuple_indices = \\[\\], operand_index = 0, operand_tuple_indices = \\[\\]>\\].*inline constexpr int aliases\\[\\] = {0, 0};.*accumulate_detail::aliases, 1}")

# The typed call functions of the header: names from the C++ signature,
# fallbacks, several results, type errors.
set(_tst ${CMAKE_CURRENT_SOURCE_DIR}/test)
add_custom_command(
  OUTPUT ${_gout}/two_out.tuda.h
  COMMAND tuda-cc ${_tst}/two_out_kernel.cpp
          --operand f32[8,128] --operand f32[8,128] --result f32[8,128] --result f32[8,128]
          -o ${_gout}/two_out.stablehlo.mlir --header ${_gout}/two_out.tuda.h
  DEPENDS tuda-cc tpu-opt tuda-pack ${_tst}/two_out_kernel.cpp
  COMMENT "tuda-cc two_out_kernel.cpp")
# Several kernels in one run: one header, one StableHLO file per kernel.
set(_ctl ${PROJECT_SOURCE_DIR}/examples/control/control_kernel.cpp)
add_custom_command(
  OUTPUT ${_gout}/control.tuda.h ${_gout}/control/while_acc.stablehlo.mlir
         ${_gout}/control/for_continue.stablehlo.mlir
  COMMAND tuda-cc ${_ctl}
          -k while_acc --operand f32[16,128] --result f32[16,128]
          -k for_continue --operand f32[16,128] --result f32[16,128]
          -o ${_gout}/control --header ${_gout}/control.tuda.h
  DEPENDS tuda-cc tpu-opt tuda-pack ${_ctl}
  COMMENT "tuda-cc control_kernel.cpp -k while_acc -k for_continue")
add_executable(tuda_cc_call_stub_test ${_tst}/call_stub_test.cpp
               ${_gout}/two_out.tuda.h ${_gout}/add_256.tuda.h ${_gout}/control.tuda.h)
target_include_directories(tuda_cc_call_stub_test PRIVATE ${_gout})
target_link_libraries(tuda_cc_call_stub_test PRIVATE tuda_graph)
target_compile_options(tuda_cc_call_stub_test PRIVATE -Wall -Wextra -Werror)
add_test(NAME tuda-cc.call_stubs COMMAND tuda_cc_call_stub_test)
set_tests_properties(tuda-cc.call_stubs PROPERTIES PASS_REGULAR_EXPRESSION "PASS: call stubs")
add_test(NAME tuda-cc.call_stubs.names
  COMMAND ${CMAKE_COMMAND} -E cat ${_gout}/two_out.tuda.h ${_gout}/add_256.tuda.h)
set_tests_properties(tuda-cc.call_stubs.names PROPERTIES PASS_REGULAR_EXPRESSION
  "std::array<tuda::runtime::Value, 2> two_out\\(tuda::runtime::Graph& graph, const tuda::runtime::Value& arg0, const tuda::runtime::Value& arg1\\).*tuda::runtime::Value add_256\\(tuda::runtime::Graph& graph, const tuda::runtime::Value& x, const tuda::runtime::Value& y\\)")

# A kernel with a run-time grid extent ("?"): the header names the leading
# s32[] operand grid<D> and the kernel parameters follow it.
set(_jo ${PROJECT_SOURCE_DIR}/examples/jax_ops)
add_custom_command(
  OUTPUT ${_gout}/gmm_dyn.tuda.h
  COMMAND tuda-cc ${_jo}/gmm_kernel.cpp
          --operand s32[] --operand s32[5] --operand s32[7] --operand s32[7] --operand s32[1]
          --operand bf16[512,256] --operand bf16[4,256,256] --result f32[512,256]
          -o ${_gout}/gmm_dyn.stablehlo.mlir --header ${_gout}/gmm_dyn.tuda.h
  DEPENDS tuda-cc tpu-opt tuda-pack ${_jo}/gmm_kernel.cpp
  COMMENT "tuda-cc gmm_kernel.cpp (run-time grid extent)")
add_custom_target(tuda_cc_gmm_dyn_header ALL DEPENDS ${_gout}/gmm_dyn.tuda.h)
add_test(NAME tuda-cc.call_stubs.grid_names
  COMMAND ${CMAKE_COMMAND} -E cat ${_gout}/gmm_dyn.tuda.h)
set_tests_properties(tuda-cc.call_stubs.grid_names PROPERTIES PASS_REGULAR_EXPRESSION
  "Value kernel\\(tuda::runtime::Graph& graph, const tuda::runtime::Value& grid1, const tuda::runtime::Value& offsets, const tuda::runtime::Value& gids, const tuda::runtime::Value& mtiles, const tuda::runtime::Value& arg4, const tuda::runtime::Value& lhs, const tuda::runtime::Value& rhs\\)")

# TUDA_GLOBAL(tuda::grid<...>, ...) and TUDA_KERNEL("grid=...", ...) give the
# same Mosaic; with operand and result types the same StableHLO and header.
set(_sp ${PROJECT_SOURCE_DIR}/test/frontend/spelling_kernels.cpp)
foreach(k vector_add accumulate prefetch_gather smem_scale whole_exp dynamic_steps)
  add_test(NAME tuda-cc.spelling.${k}
    COMMAND ${CMAKE_COMMAND} -DTUDA_CC=$<TARGET_FILE:tuda-cc> -DSRC=${_sp}
            -DKERNEL=${k} "-DARGS=--emit|mosaic"
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/spelling
            -P ${CMAKE_CURRENT_SOURCE_DIR}/same_spelling.cmake)
endforeach()
add_test(NAME tuda-cc.spelling.swap_add_stablehlo
  COMMAND ${CMAKE_COMMAND} -DTUDA_CC=$<TARGET_FILE:tuda-cc> -DSRC=${_sp}
          -DKERNEL=swap_add
          "-DARGS=--operand|f32[256,256]|--operand|f32[256,256]|--result|f32[256,256]|--result|f32[256,256]"
          -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/spelling
          -P ${CMAKE_CURRENT_SOURCE_DIR}/same_spelling.cmake)
set_tests_properties(tuda-cc.spelling.swap_add_stablehlo PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS: swap_add same output in both spellings")

add_test(NAME tuda-cc.multi_kernel.files
  COMMAND ${CMAKE_COMMAND} -E cat ${_gout}/control/while_acc.stablehlo.mlir
          ${_gout}/control/for_continue.stablehlo.mlir)
set_tests_properties(tuda-cc.multi_kernel.files PROPERTIES PASS_REGULAR_EXPRESSION
  "kernel_name = \"while_acc\".*kernel_name = \"for_continue\"")
add_test(NAME tuda-cc.error.multi_kernel_no_result
  COMMAND ${CMAKE_COMMAND} -E env sh -c
          "$<TARGET_FILE:tuda-cc> ${_ctl} -k while_acc --operand f32[16,128] --result f32[16,128] -k for_continue -o /dev/null 2>&1 || true")
set_tests_properties(tuda-cc.error.multi_kernel_no_result PROPERTIES
  PASS_REGULAR_EXPRESSION "--operand / --result .* after -k for_continue")

# Errors: several kernels and no -k; no --result.
add_test(NAME tuda-cc.error.several_kernels
  COMMAND tuda-cc ${PROJECT_SOURCE_DIR}/examples/control/control_kernel.cpp --emit mosaic
          -o ${CMAKE_CURRENT_BINARY_DIR}/unused.mlir)
set_tests_properties(tuda-cc.error.several_kernels PROPERTIES WILL_FAIL ON)
add_test(NAME tuda-cc.error.several_kernels_message
  COMMAND ${CMAKE_COMMAND} -E env sh -c
          "$<TARGET_FILE:tuda-cc> ${PROJECT_SOURCE_DIR}/examples/control/control_kernel.cpp --emit mosaic -o /dev/null 2>&1 || true")
set_tests_properties(tuda-cc.error.several_kernels_message PROPERTIES
  PASS_REGULAR_EXPRESSION "pick one with kernel=<name>: while_acc while_break for_continue")
add_test(NAME tuda-cc.error.no_result
  COMMAND ${CMAKE_COMMAND} -E env sh -c
          "$<TARGET_FILE:tuda-cc> ${_va}/vector_add_kernel.cpp 2>&1 || true")
set_tests_properties(tuda-cc.error.no_result PROPERTIES
  PASS_REGULAR_EXPRESSION "give the full-array types of the custom call with --operand / --result")

# Blocks smaller than a tile: fine when they are all of the array's dimension, or
# rows that divide the tile's (4 of 8 rows of t).
set(_narrow ${PROJECT_SOURCE_DIR}/test/frontend/narrow_blocks.cpp --operand f32[512,256])
add_test(NAME tuda-cc.narrow_blocks
  COMMAND tuda-cc ${_narrow} --operand s32[512,1] --operand f32[4,256] --result f32[512,1]
          -o ${CMAKE_CURRENT_BINARY_DIR}/narrow.mlir)
add_test(NAME tuda-cc.narrow_blocks.divisor
  COMMAND tuda-cc ${_narrow} --operand s32[512,1] --operand f32[8,256] --result f32[512,1]
          -o ${CMAKE_CURRENT_BINARY_DIR}/narrow_divisor.mlir)
add_test(NAME tuda-cc.error.narrow_blocks
  COMMAND tuda-cc ${_narrow} --operand s32[512,64] --operand f32[4,256] --result f32[512,1]
          --kernel-opt 2 -o ${CMAKE_CURRENT_BINARY_DIR}/unused.mlir)
set_tests_properties(tuda-cc.error.narrow_blocks PROPERTIES
  PASS_REGULAR_EXPRESSION "last dimension of the block of 'label' is 1 and that of its array 64")

set(_rows ${PROJECT_SOURCE_DIR}/test/frontend/narrow_rows.cpp)
add_test(NAME tuda-cc.narrow_blocks.one_row
  COMMAND tuda-cc ${_rows} -k copy_row --operand f32[32,256] --result f32[32,256]
          -o ${CMAKE_CURRENT_BINARY_DIR}/one_row.mlir)
add_test(NAME tuda-cc.error.narrow_blocks.partial_word
  COMMAND tuda-cc ${_rows} -k copy_pair --operand s8[2,32,256] --result s8[2,32,256]
          -o ${CMAKE_CURRENT_BINARY_DIR}/partial_word.mlir)
set_tests_properties(tuda-cc.error.narrow_blocks.partial_word PROPERTIES
  PASS_REGULAR_EXPRESSION "second-to-last dimension of the block of 'x' is 2 and that of its array 32")

# Single-file nvcc-style TPU C++ compilation, separate --host linking,
# --tune-db shorthand, and relocatable SDK `tuda-cc` execution.
add_test(NAME tuda-cc.hello_tpu.single_file
  COMMAND ${CMAKE_COMMAND} -E env sh -c
          "$<TARGET_FILE:tuda-cc> ${PROJECT_SOURCE_DIR}/examples/hello_tpu/hello_tpu.cpp -o ${CMAKE_CURRENT_BINARY_DIR}/hello_tpu_exe && TUDA_PJRT_PLUGIN=$<TARGET_FILE:tuda_mock_pjrt_plugin> ${CMAKE_CURRENT_BINARY_DIR}/hello_tpu_exe")
set_tests_properties(tuda-cc.hello_tpu.single_file PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS: hello_tpu vector_add 32x128 f32")

add_test(NAME tuda-cc.host_separate
  COMMAND ${CMAKE_COMMAND} -E env sh -c
          "$<TARGET_FILE:tuda-cc> ${_va}/vector_add_kernel.cpp ${_va}/host_desc_main.cpp --operand f32[32,128] --operand f32[32,128] --result f32[32,128] -o ${CMAKE_CURRENT_BINARY_DIR}/va_host_exe && TUDA_PJRT_PLUGIN=$<TARGET_FILE:tuda_mock_pjrt_plugin> ${CMAKE_CURRENT_BINARY_DIR}/va_host_exe")
set_tests_properties(tuda-cc.host_separate PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS: vector_add")

add_test(NAME tuda-cc.tune_shorthand
  COMMAND ${CMAKE_COMMAND} -E env sh -c
          "$<TARGET_FILE:tuda-cc> ${PROJECT_SOURCE_DIR}/engine/flash_attention_dit_kernel.cpp -k flash_attention_dit -DFA_B=1 -DFA_H=24 -DFA_S=4096 --operand bf16[1,24,4096,128] --operand bf16[1,24,4096,128] --operand bf16[1,24,4096,128] --result bf16[1,24,4096,128] -Xpack --vmem-limit-bytes -Xpack 104857600 --tune-db v6e -o ${CMAKE_CURRENT_BINARY_DIR}/fa_shorthand.stablehlo.mlir 2>&1")
set_tests_properties(tuda-cc.tune_shorthand PROPERTIES
  PASS_REGULAR_EXPRESSION "tuned for TPU v6 lite:.*FA_ONES=1")

add_test(NAME sdk.install.standalone_tuda_cc
  COMMAND ${CMAKE_COMMAND}
    -DBINARY_DIR=${CMAKE_BINARY_DIR}
    -DWORK_DIR=${CMAKE_BINARY_DIR}/sdk_standalone_test
    -DHELLO_SRC=${PROJECT_SOURCE_DIR}/examples/hello_tpu/hello_tpu.cpp
    -DCLANGIR_CXX=${TUDA_CLANGIR_CXX}
    -DMOCK_PLUGIN=$<TARGET_FILE:tuda_mock_pjrt_plugin>
    -P ${PROJECT_SOURCE_DIR}/cmake/test_sdk_standalone_tuda_cc.cmake)
set_tests_properties(sdk.install.standalone_tuda_cc PROPERTIES
  PASS_REGULAR_EXPRESSION "PASS: sdk.install.standalone_tuda_cc")

# Fuzz without a TPU: 30 random kernels built by tuda-cc, their Mosaic run by
# test/fuzz/mosaic_interp.py and compared with the host C++ build.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME tuda-cc.signature
    COMMAND ${Python3_EXECUTABLE} ${_tst}/signature.py $<TARGET_FILE:tuda-cc>)
  # tuda-tune (compiler/tuda-tune): the expression evaluator and enumeration, and
  # build / fake-TPU run / pick / tuda-cc --tune-db on a small kernel.
  add_test(NAME tuda-tune.cpu
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/tuda-tune/test_tuda_tune.py
            --tuda-cc $<TARGET_FILE:tuda-cc> --cxx ${CMAKE_CXX_COMPILER})
  set_tests_properties(tuda-tune.cpu PROPERTIES FAIL_REGULAR_EXPRESSION "skipped")
  add_test(NAME tuda-jit.py.cpu
    COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/test/tuda-tune/test_jit_py.py
            --tuda-cc $<TARGET_FILE:tuda-cc> --cxx ${CMAKE_CXX_COMPILER})
  set_tests_properties(tuda-jit.py.cpu PROPERTIES FAIL_REGULAR_EXPRESSION "skipped")
  add_executable(tuda_cc_jit_real_test ${_tst}/jit_real_test.cpp)
  target_link_libraries(tuda_cc_jit_real_test PRIVATE tuda_pjrt)
  target_compile_options(tuda_cc_jit_real_test PRIVATE -Wall -Wextra -Werror)
  add_test(NAME tuda-cc.jit.real
    COMMAND tuda_cc_jit_real_test $<TARGET_FILE:tuda-cc>
            ${_va}/vector_add_kernel.cpp ${PROJECT_SOURCE_DIR}/include)
  set_tests_properties(tuda-cc.jit.real PROPERTIES PASS_REGULAR_EXPRESSION "PASS: tuda-cc.jit.real")
  # Resolve a Python interpreter with numpy for tuda-evolve and fuzz tests,
  # falling back to TUDA_DIFFTEST_PYTHON when the system Python lacks numpy.
  set(_tuda_np_python "")
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
                  RESULT_VARIABLE _tuda_py_no_numpy OUTPUT_QUIET ERROR_QUIET)
  if(_tuda_py_no_numpy EQUAL 0)
    set(_tuda_np_python "${Python3_EXECUTABLE}")
  elseif(TUDA_DIFFTEST_PYTHON)
    execute_process(COMMAND ${TUDA_DIFFTEST_PYTHON} -c "import numpy"
                    RESULT_VARIABLE _tuda_dt_no_numpy OUTPUT_QUIET ERROR_QUIET)
    if(_tuda_dt_no_numpy EQUAL 0)
      set(_tuda_np_python "${TUDA_DIFFTEST_PYTHON}")
    endif()
  endif()
  # tuda-evolve (compiler/tuda-evolve): lint, estimator, the W8A8 GEMM seed and
  # four broken pipelines on the CPU Mosaic simulator, Z-Image residual fusion
  # on the CPU simulator, and one init / gate / pack / ingest round. Needs numpy.
  if(_tuda_np_python)
    add_test(NAME tuda-cc.ops.cpu
      COMMAND ${_tuda_np_python} ${PROJECT_SOURCE_DIR}/test/frontend/test_ops_cpu.py
              --tuda-cc $<TARGET_FILE:tuda-cc> --tpu-opt $<TARGET_FILE:tpu-opt>)
    set_tests_properties(tuda-cc.ops.cpu PROPERTIES
      PASS_REGULAR_EXPRESSION "PASS: tuda-cc.ops.cpu")
    add_test(NAME tuda-evolve.cpu
      COMMAND ${_tuda_np_python} ${PROJECT_SOURCE_DIR}/test/tuda-evolve/test_tuda_evolve.py
              --tuda-cc $<TARGET_FILE:tuda-cc> --tpu-opt $<TARGET_FILE:tpu-opt>
              --cxx ${CMAKE_CXX_COMPILER})
    set_tests_properties(tuda-evolve.cpu PROPERTIES FAIL_REGULAR_EXPRESSION "skipped"
                         TIMEOUT 300)
    add_test(NAME tuda-cc.fuzz.cpu
      COMMAND ${_tuda_np_python} ${PROJECT_SOURCE_DIR}/test/fuzz/fuzz_gen.py
              --out ${CMAKE_CURRENT_BINARY_DIR}/fuzz_cpu --count 30 --seed 0 --cpu
              --tuda-cc $<TARGET_FILE:tuda-cc> --cxx ${CMAKE_CXX_COMPILER})
    set_tests_properties(tuda-cc.fuzz.cpu PROPERTIES TIMEOUT 600)
    # Random kernels at --kernel-opt 0 and 2 must give the same bytes in
    # compiler/tuda-evolve/mosaic_sim.py.
    add_test(NAME tuda-cc.fuzz.optimizer
      COMMAND ${CMAKE_COMMAND} -E env TUDA_TPU_OPT=$<TARGET_FILE:tpu-opt>
              ${_tuda_np_python} ${PROJECT_SOURCE_DIR}/test/fuzz/opt_fuzz.py gen
              --out ${CMAKE_CURRENT_BINARY_DIR}/fuzz_opt --count 60 --seed 0 --jobs 4
              --tuda-cc $<TARGET_FILE:tuda-cc>)
    set_tests_properties(tuda-cc.fuzz.optimizer PROPERTIES TIMEOUT 600)
    add_test(NAME tuda-cc.fuzz.merge_steps
      COMMAND ${CMAKE_COMMAND} -E env TUDA_TPU_OPT=$<TARGET_FILE:tpu-opt>
              ${_tuda_np_python} ${PROJECT_SOURCE_DIR}/test/fuzz/opt_fuzz.py gen
              --out ${CMAKE_CURRENT_BINARY_DIR}/fuzz_grid --count 40 --seed 0 --jobs 4
              --kind grid --tuda-cc $<TARGET_FILE:tuda-cc>)
    set_tests_properties(tuda-cc.fuzz.merge_steps PROPERTIES TIMEOUT 600)
    # The C++ subset (test/frontend/cxx): every kernel built by tuda-cc and by
    # the host Clang gives the same bytes in the simulator, and what is not
    # supported is reported with the expected message. Then random kernels over
    # integers of every width, arrays, structs and pointers.
    set(_cxx ${PROJECT_SOURCE_DIR}/test/frontend/cxx)
    foreach(opt 0 2)
      add_test(NAME tuda-cc.cxx_subset.O${opt}
        COMMAND ${_tuda_np_python} ${_cxx}/cxx_subset.py --split --jobs 8 --opt ${opt}
                --tuda-cc $<TARGET_FILE:tuda-cc> --tpu-opt $<TARGET_FILE:tpu-opt>
                --cxx ${TUDA_CLANGIR_CXX} --out ${CMAKE_CURRENT_BINARY_DIR}/cxx_subset_O${opt})
      add_test(NAME tuda-cc.cxx_locals.O${opt}
        COMMAND ${_tuda_np_python} ${_cxx}/cxx_subset.py --split --jobs 8 --opt ${opt}
                --tuda-cc $<TARGET_FILE:tuda-cc> --tpu-opt $<TARGET_FILE:tpu-opt>
                --cxx ${TUDA_CLANGIR_CXX} --out ${CMAKE_CURRENT_BINARY_DIR}/cxx_locals_O${opt}
                --random ${opt}00:60)
      set_tests_properties(tuda-cc.cxx_subset.O${opt} tuda-cc.cxx_locals.O${opt}
        PROPERTIES PROCESSORS 8 TIMEOUT 900)
    endforeach()
  endif()
endif()
