# Unified standalone C++17 engine binary (works in both Part 1 and Part 2:
# loads precompiled --bundle dirs with zero compiler/Python dependencies, or
# compiles kernels on demand via tuda::runtime::JitCompiler with --jit).
add_executable(tuda-engine tuda_engine.cpp)
target_link_libraries(tuda-engine PRIVATE tuda_plan tuda_pjrt tuda_graph tuda_pack)
target_compile_options(tuda-engine PRIVATE -Wall -Wextra -Werror)
target_compile_definitions(tuda-engine PRIVATE
  TUDA_ENGINE_SOURCE_ROOT="${PROJECT_SOURCE_DIR}")
if(TARGET tuda-cc)
  target_compile_definitions(tuda-engine PRIVATE
    TUDA_ENGINE_DEFAULT_CC="$<TARGET_FILE:tuda-cc>")
endif()
add_test(NAME tuda-engine.help COMMAND tuda-engine --help)
set_tests_properties(tuda-engine.help PROPERTIES PASS_REGULAR_EXPRESSION "Usage: tuda-engine")
add_executable(tuda_dispatch_test bench/test_dispatch.cpp)
target_link_libraries(tuda_dispatch_test PRIVATE tuda_pjrt)
target_compile_options(tuda_dispatch_test PRIVATE -Wall -Wextra -Werror)
add_test(NAME tuda-engine.dispatch_window COMMAND tuda_dispatch_test)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME tuda-engine.tune_dispatch
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/bench/test_tune_dispatch.py
            $<TARGET_FILE:tuda-engine> $<TARGET_FILE:tuda-pack> $<TARGET_FILE:tuda_mock_pjrt_plugin>)
  add_test(NAME tuda-engine.bundle_mock
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_tuda_engine_mock.py
            $<TARGET_FILE:tuda-engine> $<TARGET_FILE:tuda-pack>
            $<TARGET_FILE:tuda_mock_pjrt_plugin>)
  set_tests_properties(tuda-engine.bundle_mock PROPERTIES PASS_REGULAR_EXPRESSION "PASS: tuda-engine.bundle_mock")
endif()

# DiT kernels (flash attention, W8A8 ConvRot GEMM, fused element-wise ops):
# syntax-check them with the host C++ compiler and lower each one with
# tuda-cc at its default shapes. bench/ times them on a TPU (see README.md).
foreach(_k flash_attention_dit_kernel w8a8_convrot_gemm_kernel
           fused_ops_kernel int8_flash_attention_kernel
           varlen_flash_attention_kernel routed_flash_attention_kernel
           dit_attention_aux_kernel nabla_flash_attention_kernel)
  add_test(NAME frontend.example.dit.${_k}
    COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
            -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
            ${CMAKE_CURRENT_SOURCE_DIR}/${_k}.cpp)
endforeach()
foreach(_v "int8_qpv1_live|int8_flash_attention_kernel.cpp|-DIFA_QPV=1|-DIFA_LIVE=1|-DIFA_DYN=1"
           "int8_center|int8_flash_attention_kernel.cpp|-DIFA_CENTER=1"
           "varlen_causal_dyn|varlen_flash_attention_kernel.cpp|-DVFA_CAUSAL=1|-DVFA_DYN=1"
           "routed_no_proxy|routed_flash_attention_kernel.cpp|-DRFA_PROXY=0"
           "aux_live_dyn_masked|dit_attention_aux_kernel.cpp|-DRA_NUM=1|-DRA_LIVE=1|-DRA_DYN=1|-DDCA_DYN=1|-DDCA_VALID1=300"
           "nabla_d64|nabla_flash_attention_kernel.cpp|-DNFA_D=64"
           "varlen_voff|varlen_flash_attention_kernel.cpp|-DVFA_NAME=attn_self|-DVFA_VOFF=48|-DVFA_V_HEADS=72")
  string(REPLACE "|" ";" _v "${_v}")
  list(POP_FRONT _v _name)
  list(POP_FRONT _v _src)
  add_test(NAME frontend.engine.${_name}
    COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
            -I${PROJECT_SOURCE_DIR}/include -fsyntax-only ${_v}
            ${CMAKE_CURRENT_SOURCE_DIR}/${_src})
endforeach()
add_test(NAME frontend.example.dit.w8a8_convrot_gemm_kernel.nbuf3
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only -DGM_NBUF=3
          ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp)
add_test(NAME frontend.example.dit.flash_attention_dit_kernel.fa_t_ones_nkc
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only -DFA_T=1 -DFA_ONES=1 -DFA_NKC=2
          ${CMAKE_CURRENT_SOURCE_DIR}/flash_attention_dit_kernel.cpp)

if(TUDA_ENABLE_MLIR AND TUDA_CLANGIR_CXX)
  set(_out ${CMAKE_CURRENT_BINARY_DIR})
  add_test(NAME tuda-cc.example.dit.flash_attention
    COMMAND $<TARGET_FILE:tuda-cc>
            ${CMAKE_CURRENT_SOURCE_DIR}/flash_attention_dit_kernel.cpp
            -k flash_attention_dit
            --operand bf16[1,24,4096,128] --operand bf16[1,24,4096,128]
            --operand bf16[1,24,4096,128] --result bf16[1,24,4096,128]
            -o ${_out}/flash_attention_dit.stablehlo.mlir)
  add_test(NAME tuda-cc.example.dit.w8a8_convrot_gemm
    COMMAND $<TARGET_FILE:tuda-cc>
            ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp
            -DTUDA_MAX_BLOCK_BYTES=104857600 -k w8a8_convrot_gemm
            --operand bf16[4096,3072] --operand s8[3072,3072]
            --operand f32[1,3072] --operand bf16[256,256] --result bf16[4096,3072]
            -Xpack --vmem-limit-bytes -Xpack 104857600
            -o ${_out}/w8a8_convrot_gemm.stablehlo.mlir)
  # The GEMM with a deeper weight pipeline (GM_NBUF buffers, manual DMA) at the
  # 12288 -> 3072 shape, where it is meant to help.
  foreach(_nb 2 3 4)
    add_test(NAME tuda-cc.example.dit.w8a8_convrot_gemm.nbuf${_nb}
      COMMAND $<TARGET_FILE:tuda-cc>
              ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp
              -DTUDA_MAX_BLOCK_BYTES=104857600 -k w8a8_convrot_gemm
              -DGM_K=12288 -DGM_N=3072 -DGM_BM=512 -DGM_NM=8 -DGM_BN=512 -DGM_NN=6
              -DGM_KC=6144 -DGM_NBUF=${_nb}
              --operand bf16[4096,12288] --operand s8[3072,12288]
              --operand f32[1,3072] --operand bf16[256,256] --result bf16[4096,3072]
              -Xpack --vmem-limit-bytes -Xpack 104857600 --emit mosaic
              -o ${_out}/w8a8_convrot_gemm_nbuf${_nb}.mosaic.mlir)
  endforeach()
  # The checked-in v5e tuning (tune/tpu_v5e.json) is found for the DiT shapes.
  add_test(NAME tuda-cc.example.dit.tuned_v5e
    COMMAND ${CMAKE_COMMAND} -E env sh -c
            "$<TARGET_FILE:tuda-cc> ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_M=4096 -DGM_K=12288 -DGM_N=3072 -k w8a8_convrot_gemm --operand bf16[4096,12288] --operand s8[3072,12288] --operand f32[1,3072] --operand bf16[256,256] --result bf16[4096,3072] -Xpack --vmem-limit-bytes -Xpack 104857600 --tune-db ${PROJECT_SOURCE_DIR}/tune/tpu_v5e.json --tune-device 'TPU v5 lite' -o ${_out}/w8a8_tuned.stablehlo.mlir 2>&1 && $<TARGET_FILE:tuda-cc> ${CMAKE_CURRENT_SOURCE_DIR}/flash_attention_dit_kernel.cpp -k flash_attention_dit -DFA_B=1 -DFA_H=24 -DFA_S=4608 --operand bf16[1,24,4608,128] --operand bf16[1,24,4608,128] --operand bf16[1,24,4608,128] --result bf16[1,24,4608,128] -Xpack --vmem-limit-bytes -Xpack 104857600 --tune-db ${PROJECT_SOURCE_DIR}/tune/tpu_v5e.json --tune-device 'TPU v5 lite' -o ${_out}/fa_tuned.stablehlo.mlir 2>&1")
  set_tests_properties(tuda-cc.example.dit.tuned_v5e PROPERTIES PASS_REGULAR_EXPRESSION
    "tuned for TPU v5 lite: GM_BM=512 GM_BN=512 GM_KC=12288 GM_NBUF=2 GM_NM=8 GM_NN=6.*tuned for TPU v5 lite: FA_BQ=2304 FA_BK=1536 FA_NQ=2 FA_NK=3")
  # The checked-in v6e tuning (tune/tpu_v6e.json) is found for the DiT shapes.
  add_test(NAME tuda-cc.example.dit.tuned_v6e
    COMMAND ${CMAKE_COMMAND} -E env sh -c
            "$<TARGET_FILE:tuda-cc> ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp -DTUDA_MAX_BLOCK_BYTES=104857600 -DGM_M=4096 -DGM_K=12288 -DGM_N=3072 -k w8a8_convrot_gemm --operand bf16[4096,12288] --operand s8[3072,12288] --operand f32[1,3072] --operand bf16[256,256] --result bf16[4096,3072] -Xpack --vmem-limit-bytes -Xpack 104857600 --tune-db ${PROJECT_SOURCE_DIR}/tune/tpu_v6e.json --tune-device 'TPU v6 lite' -o ${_out}/w8a8_tuned_v6e.stablehlo.mlir 2>&1 && $<TARGET_FILE:tuda-cc> ${CMAKE_CURRENT_SOURCE_DIR}/flash_attention_dit_kernel.cpp -k flash_attention_dit -DFA_B=1 -DFA_H=24 -DFA_S=4608 --operand bf16[1,24,4608,128] --operand bf16[1,24,4608,128] --operand bf16[1,24,4608,128] --result bf16[1,24,4608,128] -Xpack --vmem-limit-bytes -Xpack 104857600 --tune-db ${PROJECT_SOURCE_DIR}/tune/tpu_v6e.json --tune-device 'TPU v6 lite' -o ${_out}/fa_tuned_v6e.stablehlo.mlir 2>&1")
  set_tests_properties(tuda-cc.example.dit.tuned_v6e PROPERTIES PASS_REGULAR_EXPRESSION
    "tuned for TPU v6 lite: GM_BM=512 GM_BN=512 GM_KC=12288 GM_NBUF=4 GM_NM=8 GM_NN=6.*tuned for TPU v6 lite: FA_BQ=2304 FA_BK=1536 FA_EXP2=1 FA_T=0 FA_ONES=1 FA_NKC=1 FA_NQ=2 FA_NK=3")
  add_test(NAME tuda-cc.example.dit.fused_ops
    COMMAND $<TARGET_FILE:tuda-cc>
            ${CMAKE_CURRENT_SOURCE_DIR}/fused_ops_kernel.cpp
            -k qk_rmsnorm_rope
            --operand bf16[4096,3072] --operand f32[1,3072]
            --operand bf16[4096,128] --operand bf16[4096,128]
            --result bf16[24,4096,128]
            -k residual_adaln
            --operand bf16[4096,3072] --operand bf16[4096,3072]
            --operand f32[1,3072] --operand f32[1,3072] --operand f32[1,3072]
            --result bf16[4096,3072] --result bf16[4096,3072]
            -Xpack --vmem-limit-bytes -Xpack 104857600
            -o ${_out}/fused_ops)
endif()

# A whole DiT block (block/): the GEMM's bias / GELU / gated-residual
# epilogues and the block's other kernels syntax-checked; with the MLIR
# chain, build_block.sh compiles all 11 kernels and dit_block_graph strings
# the 13 calls into one program (the graph text is checked here; bench_block.py
# runs it on a TPU).
foreach(_v "nb0_bias_gelu|-DGM_BIAS=1|-DGM_EPI=1"
           "nb0_bias_res|-DGM_BIAS=1|-DGM_EPI=2"
           "nb2_bias_res|-DGM_BIAS=1|-DGM_EPI=2|-DGM_NBUF=2|-DGM_NAME=gemm_o"
           "nb0_swiglu|-DGM_EPI=3|-DGM_N=6144|-DGM_NN=12"
           "nb2_swiglu|-DGM_EPI=3|-DGM_NBUF=2|-DGM_N=6144|-DGM_NN=12")
  string(REPLACE "|" ";" _v "${_v}")
  list(POP_FRONT _v _name)
  add_test(NAME frontend.example.dit.w8a8_convrot_gemm_kernel.${_name}
    COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
            -I${PROJECT_SOURCE_DIR}/include -fsyntax-only ${_v}
            ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp)
endforeach()
add_test(NAME frontend.example.dit.zimage_kernels
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
          ${CMAKE_CURRENT_SOURCE_DIR}/zimage/zimage_kernels.cpp)
add_test(NAME frontend.example.dit.h3_kernels
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
          ${CMAKE_CURRENT_SOURCE_DIR}/h3/h3_kernels.cpp)
add_test(NAME frontend.example.dit.h3_kernels.asym_norope
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
          -DH3_S=256 -DH3_BS=128 -DH3_NS=2 -DH3_C=256 -DH3_H=3 -DH3_ROT_DIM=0
          ${CMAKE_CURRENT_SOURCE_DIR}/h3/h3_kernels.cpp)
if(Python3_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import numpy"
                  RESULT_VARIABLE _tuda_has_numpy OUTPUT_QUIET ERROR_QUIET)
  if(_tuda_has_numpy EQUAL 0)
    add_test(NAME engine.h3.check_cpu
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/h3/check_h3.py)
    set_tests_properties(engine.h3.check_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "PASS: engine.h3.check_cpu"
                         FAIL_REGULAR_EXPRESSION "FAIL")
  endif()
endif()
add_test(NAME frontend.example.dit.block_kernels
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only
          ${CMAKE_CURRENT_SOURCE_DIR}/block/dit_block_kernels.cpp)

# The DB_DYN variant (run-time token count, docs/dynamic_shapes.md).
add_test(NAME frontend.example.dit.block_kernels.dyn
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only -DDB_DYN=1 -DFA_KV_DYN=1
          ${CMAKE_CURRENT_SOURCE_DIR}/block/dit_block_kernels.cpp)
add_test(NAME frontend.example.dit.w8a8_convrot_gemm_kernel.dyn
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only -DGM_DYN=1 -DGM_NBUF=2
          -DGM_BIAS=1 -DGM_EPI=2 ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp)
add_test(NAME frontend.example.dit.w8a8_convrot_gemm_kernel.zimage_res_mod
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror
          -I${PROJECT_SOURCE_DIR}/include -fsyntax-only -DGM_DYN=1 -DGM_NBUF=2
          -DGM_ZIMAGE_RES=2 ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp)
if(TUDA_ENABLE_MLIR AND TUDA_CLANGIR_CXX)
  set(_bout ${CMAKE_CURRENT_BINARY_DIR}/block)
  set(_bk attn_cross attn_self gemm_ff1 gemm_ff2 gemm_o gemm_o2 gemm_q2 gemm_qkv
          ln_mod qk_norm_rope rms_norm)
  list(TRANSFORM _bk PREPEND ${_bout}/ OUTPUT_VARIABLE _bh)
  list(TRANSFORM _bh APPEND .tuda.h)
  add_custom_command(
    OUTPUT ${_bh}
    COMMAND ${CMAKE_COMMAND} -E env TUDA_CC=$<TARGET_FILE:tuda-cc>
            sh ${CMAKE_CURRENT_SOURCE_DIR}/block/build_block.sh ${_bout}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    DEPENDS tuda-cc tpu-opt tuda-pack ${CMAKE_CURRENT_SOURCE_DIR}/block/build_block.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/resolve_config.py
            ${CMAKE_CURRENT_SOURCE_DIR}/block/dit_block_kernels.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp
    COMMENT "build_block.sh: the DiT block's kernels")
  add_executable(dit_block_graph block/dit_block_graph.cpp ${_bh})
  target_include_directories(dit_block_graph PRIVATE ${_bout})
  target_link_libraries(dit_block_graph PRIVATE tuda_graph)
  target_compile_options(dit_block_graph PRIVATE -Wall -Wextra -Werror)
  # The 13 calls in order, each fed by the one before (no XLA ops between).
  add_test(NAME tuda-cc.example.dit.block_graph COMMAND dit_block_graph --print)
  set_tests_properties(tuda-cc.example.dit.block_graph PROPERTIES PASS_REGULAR_EXPRESSION
    "%v0 = [^\n]*kernel_name = \"ln_mod\"[^\n]*\n *%v1 = [^\n]*\\(%v0,[^\n]*kernel_name = \"gemm_qkv\"[^\n]*\n *%v2:2 = [^\n]*\\(%v1, %v1,[^\n]*kernel_name = \"qk_norm_rope\"[^\n]*\n *%v3 = [^\n]*\\(%v2#0, %v2#1, %v1\\)[^\n]*kernel_name = \"attn_self\"[^\n]*\n *%v4 = [^\n]*\\(%v3,[^\n]*%arg0, [^\n]*kernel_name = \"gemm_o\".*kernel_name = \"gemm_ff2\"[^\n]*\n *return %v12 ")
  # The same block with a run-time token count n <= 4096 (DB_DYN=1): grid
  # extents ceil(n / block rows) computed in the program, n to attn_self.
  set(_dout ${CMAKE_CURRENT_BINARY_DIR}/block_dyn)
  list(TRANSFORM _bk PREPEND ${_dout}/ OUTPUT_VARIABLE _dh)
  list(TRANSFORM _dh APPEND .tuda.h)
  add_custom_command(
    OUTPUT ${_dh}
    COMMAND ${CMAKE_COMMAND} -E env TUDA_CC=$<TARGET_FILE:tuda-cc> DB_DYN=1
            sh ${CMAKE_CURRENT_SOURCE_DIR}/block/build_block.sh ${_dout}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    DEPENDS tuda-cc tpu-opt tuda-pack ${CMAKE_CURRENT_SOURCE_DIR}/block/build_block.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/resolve_config.py
            ${CMAKE_CURRENT_SOURCE_DIR}/block/dit_block_kernels.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp
    COMMENT "build_block.sh: the DiT block's kernels, DB_DYN=1")
  add_executable(dit_block_graph_dyn block/dit_block_graph.cpp ${_dh})
  target_include_directories(dit_block_graph_dyn PRIVATE ${_dout})
  target_link_libraries(dit_block_graph_dyn PRIVATE tuda_graph)
  target_compile_options(dit_block_graph_dyn PRIVATE -Wall -Wextra -Werror)
  add_test(NAME tuda-cc.example.dit.block_graph_dyn COMMAND dit_block_graph_dyn --print)
  set_tests_properties(tuda-cc.example.dit.block_graph_dyn PROPERTIES PASS_REGULAR_EXPRESSION
    "@main\\(%arg0: tensor<i32>, %arg1: tensor<4096x3072xbf16>.*%s3 = stablehlo.divide %s1, %s2 : tensor<i32>.*%s16 = stablehlo.reshape %arg0 : \\(tensor<i32>\\) -> tensor<1xi32>.*%v0 = [^\n]*\\(%s3, %arg1,[^\n]*kernel_name = \"ln_mod\".*%v3 = [^\n]*\\(%s15, %s7, %s16, %v2#0, %v2#1, %v1\\)[^\n]*kernel_name = \"attn_self\".*return %v12 ")
  # Numerics without a TPU: the TUDA block's math (W8A8 ConvRot) stays close
  # to the bf16 block, at a small size.
  if(TUDA_DIFFTEST_PYTHON)
    add_test(NAME example.dit.block_reference
      COMMAND ${TUDA_DIFFTEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/block/reference.py --self-test)
    set_tests_properties(example.dit.block_reference PROPERTIES PASS_REGULAR_EXPRESSION "PASS")
    # The DB_DYN attention's mask without a TPU: its Mosaic run op by op on
    # the CPU for several token counts, rows >= n holding NaN.
    add_test(NAME tuda-cc.example.dit.attn_dyn_cpu
      COMMAND ${TUDA_DIFFTEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/block/attn_dyn_cpu.py
              --tuda-cc $<TARGET_FILE:tuda-cc> --tpu-opt $<TARGET_FILE:tpu-opt>)
    set_tests_properties(tuda-cc.example.dit.attn_dyn_cpu PROPERTIES PASS_REGULAR_EXPRESSION "PASS"
                         FAIL_REGULAR_EXPRESSION "FAIL")
  endif()

  # A whole Wan model (model/): patch embedding, the blocks, the output head,
  # one program (wan_model_graph; bench_model.py runs it on a TPU).
  set(_mout ${CMAKE_CURRENT_BINARY_DIR}/model)
  list(TRANSFORM _bk PREPEND ${_mout}/ OUTPUT_VARIABLE _mh)
  list(APPEND _mh ${_mout}/gemm_patch ${_mout}/gemm_head)
  list(TRANSFORM _mh APPEND .tuda.h)
  add_custom_command(
    OUTPUT ${_mh}
    COMMAND ${CMAKE_COMMAND} -E env TUDA_CC=$<TARGET_FILE:tuda-cc>
            sh ${CMAKE_CURRENT_SOURCE_DIR}/model/build_model.sh ${_mout}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    DEPENDS tuda-cc tpu-opt tuda-pack ${CMAKE_CURRENT_SOURCE_DIR}/model/build_model.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/block/build_block.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/block/dit_block_kernels.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp
    COMMENT "build_model.sh: the Wan model's kernels")
  add_executable(wan_model_graph model/wan_model_graph.cpp ${_mh})
  target_include_directories(wan_model_graph PRIVATE ${_mout})
  target_link_libraries(wan_model_graph PRIVATE tuda_graph)
  target_compile_options(wan_model_graph PRIVATE -Wall -Wextra -Werror)
  # Patch embedding, then block 0 starting from it, block 1 from block 0's
  # output, and the head on the last block's output.
  add_test(NAME tuda-cc.example.dit.model_graph COMMAND wan_model_graph --layers 2 --print)
  set_tests_properties(tuda-cc.example.dit.model_graph PROPERTIES PASS_REGULAR_EXPRESSION
    "%v0 = [^\n]*\\(%arg0, %arg5, %arg6, %arg3, %arg7\\)[^\n]*kernel_name = \"gemm_patch\"[^\n]*\n *%v1 = [^\n]*\\(%v0,[^\n]*kernel_name = \"ln_mod\".*%v13 = [^\n]*\\(%v12,[^\n]*%v10, [^\n]*kernel_name = \"gemm_ff2\"[^\n]*\n *%v14 = [^\n]*\\(%v13,[^\n]*kernel_name = \"ln_mod\".*%v26 = [^\n]*kernel_name = \"gemm_ff2\"[^\n]*\n *%v27 = [^\n]*\\(%v26, %arg8, %arg9\\)[^\n]*kernel_name = \"ln_mod\"[^\n]*\n *%v28 = [^\n]*\\(%v27,[^\n]*kernel_name = \"gemm_head\"[^\n]*\n *return %v28 ")
  # Z-Image-Turbo (zimage/): one denoising step with run-time token counts
  # (zimage_graph; engine.py generates images with it on a TPU).
  set(_zout ${CMAKE_CURRENT_BINARY_DIR}/zimage)
  set(_zk attn gemm_embed gemm_ff13 gemm_ff2 gemm_head gemm_o gemm_qkv ln_mod
          merge_rows qk_headnorm_rope res_norm res_norm_mod rms_mod)
  list(TRANSFORM _zk PREPEND ${_zout}/ OUTPUT_VARIABLE _zh)
  list(TRANSFORM _zh APPEND .tuda.h)
  add_custom_command(
    OUTPUT ${_zh} ${_zout}/zimage_rows.h
    COMMAND ${CMAKE_COMMAND} -E env TUDA_CC=$<TARGET_FILE:tuda-cc>
            sh ${CMAKE_CURRENT_SOURCE_DIR}/zimage/build_zimage.sh ${_zout}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    DEPENDS tuda-cc tpu-opt tuda-pack ${CMAKE_CURRENT_SOURCE_DIR}/zimage/build_zimage.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/resolve_config.py
            ${CMAKE_CURRENT_SOURCE_DIR}/zimage/zimage_kernels.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/block/dit_block_kernels.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp
    COMMENT "build_zimage.sh: the Z-Image step's kernels")
  add_executable(zimage_graph zimage/zimage_graph.cpp ${_zh} ${_zout}/zimage_rows.h)
  target_include_directories(zimage_graph PRIVATE ${_zout})
  target_link_libraries(zimage_graph PRIVATE tuda_graph)
  target_compile_options(zimage_graph PRIVATE -Wall -Wextra -Werror)
  # Two token counts in; the embedding over n_img rows, a refiner block on
  # n_img, merge_rows, a main block on n, the final layer and the head.
  add_test(NAME tuda-cc.example.dit.zimage_graph
    COMMAND zimage_graph --layers 1 --refiners 1 --print)
  set_tests_properties(tuda-cc.example.dit.zimage_graph PROPERTIES PASS_REGULAR_EXPRESSION
    "@main\\(%arg0: tensor<i32>, %arg1: tensor<i32>, %arg2: tensor<4608x256xbf16>.*kernel_name = \"gemm_embed\".*kernel_name = \"rms_mod\".*kernel_name = \"attn\".*kernel_name = \"res_norm\"[^_].*kernel_name = \"merge_rows\".*kernel_name = \"gemm_ff13\".*kernel_name = \"ln_mod\"[^\n]*\n *%v[0-9]+ = [^\n]*kernel_name = \"gemm_head\"[^\n]*\n *return ")

  # Fused residual-RMSNorm Z-Image graph (ZI_FUSE_RES=1): drops standalone
  # res_norm / res_norm_mod calls via streamed gemm_o_res_mod / gemm_ff2_res_mod.
  set(_zfout ${CMAKE_CURRENT_BINARY_DIR}/zimage_fused)
  set(_zfk attn gemm_embed gemm_ff13 gemm_ff2_res gemm_ff2_res_mod gemm_head
           gemm_o_res_mod gemm_qkv ln_mod merge_rows qk_headnorm_rope rms_mod)
  list(TRANSFORM _zfk PREPEND ${_zfout}/ OUTPUT_VARIABLE _zfh)
  list(TRANSFORM _zfh APPEND .tuda.h)
  add_custom_command(
    OUTPUT ${_zfh} ${_zfout}/zimage_rows.h
    COMMAND ${CMAKE_COMMAND} -E env TUDA_CC=$<TARGET_FILE:tuda-cc> ZI_FUSE_RES=1
            sh ${CMAKE_CURRENT_SOURCE_DIR}/zimage/build_zimage.sh ${_zfout}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    DEPENDS tuda-cc tpu-opt tuda-pack ${CMAKE_CURRENT_SOURCE_DIR}/zimage/build_zimage.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/resolve_config.py
            ${CMAKE_CURRENT_SOURCE_DIR}/zimage/zimage_kernels.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/block/dit_block_kernels.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp
    COMMENT "build_zimage.sh: the fused Z-Image step's kernels (ZI_FUSE_RES=1)")
  add_executable(zimage_graph_fused zimage/zimage_graph.cpp ${_zfh} ${_zfout}/zimage_rows.h)
  target_include_directories(zimage_graph_fused PRIVATE ${_zfout})
  target_link_libraries(zimage_graph_fused PRIVATE tuda_graph)
  target_compile_options(zimage_graph_fused PRIVATE -Wall -Wextra -Werror)
  add_test(NAME tuda-cc.example.dit.zimage_graph_fused
    COMMAND zimage_graph_fused --layers 2 --refiners 1 --print)
  set_tests_properties(tuda-cc.example.dit.zimage_graph_fused PROPERTIES PASS_REGULAR_EXPRESSION
    "kernel_name = \"gemm_o_res_mod\".*kernel_name = \"gemm_ff2_res\".*kernel_name = \"merge_rows\".*kernel_name = \"gemm_ff2_res_mod\".*kernel_name = \"gemm_head\"")

  # Pure-C++ multi-step Z-Image host runner (zero Python/JAX).
  add_executable(zimage_host zimage/zimage_host.cpp ${_zh} ${_zout}/zimage_rows.h)
  target_include_directories(zimage_host PRIVATE ${_zout})
  target_link_libraries(zimage_host PRIVATE tuda_pjrt tuda_graph)
  target_compile_options(zimage_host PRIVATE -Wall -Wextra -Werror)
  add_test(NAME tuda-cc.example.dit.zimage_host_graph
    COMMAND zimage_host --print-mlir --layers 1 --refiners 1 --t-hidden 1024)
  set_tests_properties(tuda-cc.example.dit.zimage_host_graph PROPERTIES PASS_REGULAR_EXPRESSION
    "module @zimage_denoise_step.*tf\\.aliasing_output = 0 : i32.*stablehlo\\.cosine.*stablehlo\\.dot_general.*kernel_name = \"gemm_head\".*stablehlo\\.negate")

  # Fused residual-RMSNorm variant of pure-C++ Z-Image host runner.
  add_executable(zimage_host_fused zimage/zimage_host.cpp ${_zfh} ${_zfout}/zimage_rows.h)
  target_include_directories(zimage_host_fused PRIVATE ${_zfout})
  target_link_libraries(zimage_host_fused PRIVATE tuda_pjrt tuda_graph)
  target_compile_options(zimage_host_fused PRIVATE -Wall -Wextra -Werror)
  add_test(NAME tuda-cc.example.dit.zimage_host_fused_graph
    COMMAND zimage_host_fused --print-mlir --layers 1 --refiners 1 --t-hidden 1024)
  set_tests_properties(tuda-cc.example.dit.zimage_host_fused_graph PROPERTIES PASS_REGULAR_EXPRESSION
    "module @zimage_denoise_step.*tf\\.aliasing_output = 0 : i32.*kernel_name = \"gemm_o_res_mod\".*stablehlo\\.negate")
  add_test(NAME tuda-cc.engine.tuda_engine_bundles
    COMMAND ${CMAKE_COMMAND} -E env sh -c
            "$<TARGET_FILE:tuda-engine> zimage --bundle ${_zfout} --print-mlir --layers 1 --refiners 1 --t-hidden 1024 | grep -q 'gemm_o_res_mod' && $<TARGET_FILE:tuda-engine> dit-block --bundle ${_dout} --print-mlir | grep -q 'dit_block_dyn' && $<TARGET_FILE:tuda-engine> wan --bundle ${_mout} --print-mlir --layers 2 | grep -q 'gemm_patch' && echo PASS: tuda_engine_bundles")
  set_tests_properties(tuda-cc.engine.tuda_engine_bundles PROPERTIES PASS_REGULAR_EXPRESSION "PASS: tuda_engine_bundles")
  add_test(NAME tuda-cc.engine.tuda_engine_jit
    COMMAND ${CMAKE_COMMAND} -E env sh -c
            "$<TARGET_FILE:tuda-engine> dit-block --jit --tuda-cc $<TARGET_FILE:tuda-cc> --device v6e --tune-db ${PROJECT_SOURCE_DIR}/tune/tpu_v6e.json --tune-device 'TPU v6 lite' --dyn --cache ${_out}/te_jit_cache --print-mlir | grep -q 'module @dit_block_dyn' && $<TARGET_FILE:tuda-engine> dit-block --jit --tuda-cc $<TARGET_FILE:tuda-cc> --device v6e --autotune off --self-attn varlen --dual-cross --cache ${_out}/te_jit_cache --print-mlir | grep -q 'varlen_flash_attention' && $<TARGET_FILE:tuda-engine> attn --jit --tuda-cc $<TARGET_FILE:tuda-cc> --kind nabla --head-dim 64 --bucket 512 --heads 2 --cache ${_out}/te_jit_cache --print-mlir | grep -q 'nabla_flash_attention' && echo PASS: tuda_engine_jit")
  set_tests_properties(tuda-cc.engine.tuda_engine_jit PROPERTIES PASS_REGULAR_EXPRESSION "PASS: tuda_engine_jit")
  # Default-shape StableHLO compilation tests for INT8, Varlen, Routed, Aux, and NABLA FA.
  add_test(NAME tuda-cc.engine.rope_half
    COMMAND $<TARGET_FILE:tuda-cc>
            ${CMAKE_CURRENT_SOURCE_DIR}/dit_attention_aux_kernel.cpp
            -k rope_half
            --operand f32[4096,128] --operand f32[4096,128]
            --operand bf16[24,4096,128] --operand bf16[24,4096,128]
            --result bf16[24,4096,128] --result bf16[24,4096,128]
            -Xpack --vmem-limit-bytes -Xpack 104857600
            -o ${_out}/rope_half.stablehlo.mlir)
  add_test(NAME tuda-cc.engine.dual_cross_attention
    COMMAND $<TARGET_FILE:tuda-cc>
            ${CMAKE_CURRENT_SOURCE_DIR}/dit_attention_aux_kernel.cpp
            -k dual_cross_attention
            --operand bf16[4096,3072]
            --operand bf16[24,512,128] --operand bf16[24,512,128]
            --operand bf16[24,256,128] --operand bf16[24,256,128]
            --result bf16[4096,3072]
            -Xpack --vmem-limit-bytes -Xpack 104857600
            -o ${_out}/dual_cross_attention.stablehlo.mlir)
  add_test(NAME tuda-cc.engine.nabla_flash_attention
    COMMAND $<TARGET_FILE:tuda-cc>
            ${CMAKE_CURRENT_SOURCE_DIR}/nabla_flash_attention_kernel.cpp
            -k nabla_flash_attention
            --operand s32[1,24,4] --operand s32[1,24,4,4]
            --operand bf16[1,24,4,1024,128] --operand bf16[1,24,4,1024,128]
            --operand bf16[1,24,4,1024,128]
            --result bf16[1,24,4,1024,128]
            -Xpack --vmem-limit-bytes -Xpack 104857600
            -o ${_out}/nabla_flash_attention.stablehlo.mlir)
  add_test(NAME tuda-cc.engine.int8_flash_attention
    COMMAND $<TARGET_FILE:tuda-cc>
            ${CMAKE_CURRENT_SOURCE_DIR}/int8_flash_attention_kernel.cpp
            -k int8_flash_attention
            --operand s8[24,4096,128] --operand s8[24,4096,128]
            --operand bf16[24,4096,128] --operand f32[24,1,4096]
            --operand f32[24,1,4096] --result bf16[24,4096,128]
            -Xpack --vmem-limit-bytes -Xpack 104857600
            -o ${_out}/int8_flash_attention.stablehlo.mlir)
  add_test(NAME tuda-cc.engine.varlen_flash_attention
    COMMAND $<TARGET_FILE:tuda-cc>
            ${CMAKE_CURRENT_SOURCE_DIR}/varlen_flash_attention_kernel.cpp
            -k varlen_flash_attention
            --operand s32[65] --operand s32[1]
            --operand bf16[4096,3072] --operand bf16[4096,3072]
            --operand bf16[4096,3072] --result bf16[4096,3072]
            -Xpack --vmem-limit-bytes -Xpack 104857600
            -o ${_out}/varlen_flash_attention.stablehlo.mlir)
  add_test(NAME tuda-cc.engine.routed_flash_attention
    COMMAND $<TARGET_FILE:tuda-cc>
            ${CMAKE_CURRENT_SOURCE_DIR}/routed_flash_attention_kernel.cpp
            -k routed_flash_attention
            --operand s32[24,4] --operand s32[1] --operand s32[24,4,4]
            --operand bf16[24,4,1024,128] --operand bf16[24,4,1024,128]
            --operand bf16[24,4,1024,128] --operand bf16[24,128,128]
            --operand bf16[24,128,128] --operand f32[24,4,1,128]
            --result bf16[24,4,1024,128]
            -Xpack --vmem-limit-bytes -Xpack 104857600
            -o ${_out}/routed_flash_attention.stablehlo.mlir)
  if(TUDA_DIFFTEST_PYTHON)
    add_test(NAME tuda-cc.engine.fa_advanced_cpu
      COMMAND ${TUDA_DIFFTEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/test_fa_advanced_cpu.py
              --tuda-cc $<TARGET_FILE:tuda-cc> --tpu-opt $<TARGET_FILE:tpu-opt>)
    set_tests_properties(tuda-cc.engine.fa_advanced_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "PASS: fa_advanced_cpu"
                         FAIL_REGULAR_EXPRESSION "FAIL")
  endif()
  if(TUDA_DIFFTEST_PYTHON)
    # The new kernels' arithmetic without a TPU: their Mosaic run op by op on
    # the CPU against numpy, at a small size with a run-time token count.
    add_test(NAME tuda-cc.example.dit.zimage_kernels_cpu
      COMMAND ${TUDA_DIFFTEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/zimage/kernels_cpu.py
              --tuda-cc $<TARGET_FILE:tuda-cc> --tpu-opt $<TARGET_FILE:tpu-opt>)
    set_tests_properties(tuda-cc.example.dit.zimage_kernels_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL")
    # engine.py's weight packing and argument list, through each kernel's
    # math in XLA, against the reference DiT (a small random model).
    add_test(NAME example.dit.zimage_engine_cpu
      COMMAND ${TUDA_DIFFTEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/zimage/check_engine.py)
    set_tests_properties(example.dit.zimage_engine_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL")
  endif()
  if(TUDA_DIFFTEST_PYTHON)
    add_test(NAME example.dit.model_reference
      COMMAND ${TUDA_DIFFTEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/model/reference_model.py --self-test)
    set_tests_properties(example.dit.model_reference PROPERTIES PASS_REGULAR_EXPRESSION "PASS")
  endif()

  # MiniMax H3 Swap (h3/): compile the block's 9 kernels at a small asymmetric
  # shape, verify @h3_block graph assembly, and run the Mosaic CPU simulator.
  set(_hout ${CMAKE_CURRENT_BINARY_DIR}/h3)
  set(_hk attn_self gemm_ff13 gemm_ff2 gemm_o gemm_qkv h3_gated_res
          h3_gated_res_mod h3_qk_norm_rope h3_rms_mod)
  list(TRANSFORM _hk PREPEND ${_hout}/ OUTPUT_VARIABLE _hh)
  list(TRANSFORM _hh APPEND .tuda.h)
  add_custom_command(
    OUTPUT ${_hh} ${_hout}/h3_rows.h ${_hout}/h3_build.json
    COMMAND ${CMAKE_COMMAND} -E env TUDA_CC=$<TARGET_FILE:tuda-cc>
            H3_S=512 H3_C=256 H3_H=2 H3_F=512
            sh ${CMAKE_CURRENT_SOURCE_DIR}/h3/build_h3.sh ${_hout}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    DEPENDS tuda-cc tpu-opt tuda-pack ${CMAKE_CURRENT_SOURCE_DIR}/h3/build_h3.sh
            ${CMAKE_CURRENT_SOURCE_DIR}/resolve_config.py
            ${CMAKE_CURRENT_SOURCE_DIR}/h3/h3_kernels.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/varlen_flash_attention_kernel.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/w8a8_convrot_gemm_kernel.cpp
    COMMENT "build_h3.sh: the H3 block's kernels (small asymmetric shape)")
  add_custom_target(h3_bundle_small ALL
    DEPENDS ${_hh} ${_hout}/h3_rows.h ${_hout}/h3_build.json)
  add_test(NAME tuda-cc.example.dit.h3_graph
    COMMAND ${CMAKE_COMMAND} -E env sh -c
            "$<TARGET_FILE:tuda-engine> h3 --bundle ${_hout} --print-mlir | grep -q 'module @h3_block' && echo PASS: h3_graph")
  set_tests_properties(tuda-cc.example.dit.h3_graph PROPERTIES PASS_REGULAR_EXPRESSION "PASS: h3_graph")
  if(TUDA_DIFFTEST_PYTHON)
    add_test(NAME tuda-cc.example.dit.h3_kernels_cpu
      COMMAND ${TUDA_DIFFTEST_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/h3/kernels_cpu.py
              --tuda-cc $<TARGET_FILE:tuda-cc> --tpu-opt $<TARGET_FILE:tpu-opt>)
    set_tests_properties(tuda-cc.example.dit.h3_kernels_cpu PROPERTIES
                         PASS_REGULAR_EXPRESSION "PASS" FAIL_REGULAR_EXPRESSION "FAIL")
  endif()
endif()

# StableHLO-only numerical regression. No ClangIR, model weights or TPU needed.
set(_routing_python "${TUDA_DIFFTEST_PYTHON}")
if(NOT _routing_python)
  set(_routing_python "${Python3_EXECUTABLE}")
endif()
if(_routing_python)
  execute_process(COMMAND ${_routing_python} -c "import jax"
                  RESULT_VARIABLE _has_jax OUTPUT_QUIET ERROR_QUIET)
  if(_has_jax EQUAL 0)
    add_executable(tuda_h3_routing_test h3/routing_test.cpp)
    target_link_libraries(tuda_h3_routing_test PRIVATE tuda_graph)
    add_test(NAME engine.h3.routing_cpu
      COMMAND ${_routing_python} ${CMAKE_CURRENT_SOURCE_DIR}/h3/routing_test.py
              $<TARGET_FILE:tuda_h3_routing_test>)
    set_tests_properties(engine.h3.routing_cpu PROPERTIES ENVIRONMENT "JAX_PLATFORMS=cpu")
  endif()
endif()
