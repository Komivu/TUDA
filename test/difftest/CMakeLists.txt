# Differential test without a TPU: the same kernel lowered by TUDA and
# by Pallas (jax at the pinned commit, CPU-only jaxlib) must produce the same
# tpu_custom_call up to cosmetic differences. See README.md here.
#
# Needs tpu-opt with the real Mosaic dialect, tuda-pack, and a Python with jax
# installed from requirements.txt (TUDA_DIFFTEST_PYTHON, default: Python3).
set(TUDA_SOURCE_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
get_filename_component(TUDA_SOURCE_ROOT ${TUDA_SOURCE_ROOT} ABSOLUTE)

if(NOT TUDA_DIFFTEST_PYTHON)
  find_package(Python3 COMPONENTS Interpreter)
  set(TUDA_DIFFTEST_PYTHON ${Python3_EXECUTABLE})
endif()
execute_process(
  COMMAND ${TUDA_DIFFTEST_PYTHON} -I -c
          "import jax, jax.experimental.pallas.tpu; print(jax.__version__)"
  RESULT_VARIABLE _jax_rc OUTPUT_VARIABLE _jax_version
  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT _jax_rc EQUAL 0)
  message(STATUS "TUDA: no jax in '${TUDA_DIFFTEST_PYTHON}'; Pallas difftest "
                 "skipped (pip install -r test/difftest/requirements.txt, then "
                 "-DTUDA_DIFFTEST_PYTHON=<that python>)")
  return()
endif()
if(NOT TARGET TudaMosaicTPU OR NOT TARGET tpu-opt OR NOT TARGET tuda-pack)
  message(STATUS "TUDA: Pallas difftest needs tpu-opt with TudaMosaicTPU; skipped")
  return()
endif()
message(STATUS "TUDA: Pallas difftest with jax ${_jax_version}")

set(_ex ${TUDA_SOURCE_ROOT}/examples/vector_add)
set(_sc ${TUDA_SOURCE_ROOT}/examples/scratch)
set(_dma ${TUDA_SOURCE_ROOT}/examples/dma)
set(_smem ${TUDA_SOURCE_ROOT}/examples/smem)
set(_dyn ${TUDA_SOURCE_ROOT}/examples/dynamic)
set(_ctl ${TUDA_SOURCE_ROOT}/examples/control)
set(_fa ${TUDA_SOURCE_ROOT}/examples/flash_attention)
set(_jmp ${TUDA_SOURCE_ROOT}/examples/jumps)
set(_jo ${TUDA_SOURCE_ROOT}/examples/jax_ops)
set(_pr ${TUDA_SOURCE_ROOT}/examples/prims)
set(_gr ${TUDA_SOURCE_ROOT}/examples/graph)

# The primitive cases are different entry points of one translation unit.
# Regenerate its CIR once per CTest invocation (including a filtered -R run).
# Keep per-kernel lowering, comparison and reports independent and parallel.
if(TUDA_CLANGIR_CXX)
  set(_prim_work ${CMAKE_CURRENT_BINARY_DIR}/shared-primitives)
  add_test(NAME difftest.cir.primitives
    COMMAND ${CMAKE_COMMAND} -DNAME=prims -DSRC=${_pr}/prims_kernel.cpp
            -DCLANGIR_CXX=${TUDA_CLANGIR_CXX} -DINCLUDE_DIR=${TUDA_SOURCE_ROOT}/include
            -DWORK_DIR=${_prim_work} -DGENERATE_CIR_ONLY=ON
            -P ${CMAKE_CURRENT_SOURCE_DIR}/difftest_kernel.cmake)
  set_tests_properties(difftest.cir.primitives PROPERTIES FIXTURES_SETUP prim_cir TIMEOUT 600)
endif()

# name | source | checked-in CIR | operands | results [| extra tuda-pack args]
# "name" is the kernel name in both modules, or <Pallas entry>:<kernel name>
# when the Pallas side is an existing op whose kernel name is not a good test
# name.
set(_kernels
  "vector_add@${_ex}/vector_add_kernel.cpp@${_ex}/vector_add.cir@f32[32,128]|f32[32,128]@f32[32,128]"
  # alias=0:0 lives in the custom call (output_operand_aliases); tuda-cc
  # passes it as --alias, tested in compiler/tuda-cc.
  "accumulate@${_gr}/accumulate_kernel.cpp@${_gr}/accumulate.cir@f32[256,256]|f32[256,256]@f32[256,256]@--alias|0:0"
  "matmul_bf16@${_ex}/matmul_kernel.cpp@${_ex}/matmul.cir@bf16[256,512]|bf16[512,256]@f32[256,256]"
  "matmul_acc@${_sc}/matmul_acc_kernel.cpp@${_sc}/matmul_acc.cir@bf16[256,512]|bf16[512,256]@f32[256,256]"
  "scoped@${_sc}/scoped_kernel.cpp@${_sc}/scoped.cir@f32[32,128]@f32[32,128]"
  "scoped_ret@${_sc}/scoped_kernel.cpp@${_sc}/scoped.cir@f32[32,128]@f32[32,128]"
  "dma_copy@${_dma}/dma_kernel.cpp@${_dma}/dma.cir@f32[32,128]@f32[32,128]"
  "dma_sync@${_dma}/dma_kernel.cpp@${_dma}/dma.cir@f32[8,128]@f32[8,128]"
  "dma_double_buffer@${_dma}/dma_kernel.cpp@${_dma}/dma.cir@f32[32,128]@f32[32,128]"
  "prefetch_gather@${_smem}/smem_kernel.cpp@${_smem}/smem.cir@s32[4]|f32[32,128]@f32[32,128]"
  "smem_scale@${_smem}/smem_kernel.cpp@${_smem}/smem.cir@f32[4]|f32[8,128]@f32[8,128]"
  "dyn_slice@${_dyn}/dynamic_kernel.cpp@${_dyn}/dynamic.cir@f32[32,128]@f32[48,128]"
  "nd_block@${_dyn}/dynamic_kernel.cpp@${_dyn}/dynamic.cir@f32[2,2,16,128]@f32[2,2,16,128]"
  "while_acc@${_ctl}/control_kernel.cpp@${_ctl}/control.cir@f32[16,128]@f32[16,128]"
  "while_break@${_ctl}/control_kernel.cpp@${_ctl}/control.cir@f32[16,128]@f32[16,128]"
  "for_continue@${_ctl}/control_kernel.cpp@${_ctl}/control.cir@f32[16,128]@f32[16,128]"
  "switch_chain@${_jmp}/jumps_kernel.cpp@${_jmp}/jumps.cir@f32[32,128]@f32[32,128]"
  "switch_fall@${_jmp}/jumps_kernel.cpp@${_jmp}/jumps.cir@f32[32,128]@f32[32,128]"
  "goto_out@${_jmp}/jumps_kernel.cpp@${_jmp}/jumps.cir@f32[32,128]@f32[32,128]"
  "early_return@${_jmp}/jumps_kernel.cpp@${_jmp}/jumps.cir@f32[32,128]@f32[32,128]"
  # Pallas' flash attention passes a cost_estimate (flops, transcendentals,
  # bytes accessed, remote bytes) computed from the reference attention.
  "flash_attention:_flash_attention_kernel@${_fa}/flash_attention_kernel.cpp@${_fa}/flash_attention.cir@f32[2,2,256,128]|f32[2,2,512,128]|f32[2,2,512,128]@f32[2,2,256,128]@--cost|269484032,524288,3145728,0"
  "flash_attention_bwd:_flash_attention_kernel@${_fa}/flash_attention_bwd_kernel.cpp@${_fa}/flash_attention_bwd.cir@f32[2,2,256,128]|f32[2,2,512,128]|f32[2,2,512,128]@f32[2,2,256,128]|f32[2,2,256,128]|f32[2,2,256,128]@--cost|270008320,524288,4194304,0"
  "flash_attention_bwd:_flash_attention_dkv_kernel@${_fa}/flash_attention_bwd_kernel.cpp@${_fa}/flash_attention_bwd.cir@f32[2,2,256,128]|f32[2,2,512,128]|f32[2,2,512,128]|f32[2,2,256,128]|f32[2,2,256,128]|f32[2,2,256,128]|f32[2,2,256,128]@f32[2,2,512,128]|f32[2,2,512,128]"
  "flash_attention_bwd:_flash_attention_dq_kernel@${_fa}/flash_attention_bwd_kernel.cpp@${_fa}/flash_attention_bwd.cir@f32[2,2,256,128]|f32[2,2,512,128]|f32[2,2,512,128]|f32[2,2,256,128]|f32[2,2,256,128]|f32[2,2,256,128]|f32[2,2,256,128]@f32[2,2,256,128]"
  "flash_attention_causal:_flash_attention_kernel@${_fa}/flash_attention_causal_kernel.cpp@${_fa}/flash_attention_causal.cir@f32[2,2,256,128]|f32[2,2,512,128]|f32[2,2,512,128]@f32[2,2,256,128]@--cost|270008320,524288,3145728,0"
  "flash_attention_bf16:_flash_attention_kernel@${_fa}/flash_attention_bf16_kernel.cpp@${_fa}/flash_attention_bf16.cir@bf16[2,2,256,128]|bf16[2,2,512,128]|bf16[2,2,512,128]@bf16[2,2,256,128]@--cost|269484032,524288,1572864,0"
  "flash_attention_ab:_flash_attention_kernel@${_fa}/flash_attention_ab_kernel.cpp@${_fa}/flash_attention_ab.cir@f32[2,2,256,128]|f32[2,2,512,128]|f32[2,2,512,128]|f32[2,2,256,512]@f32[2,2,256,128]@--cost|270008320,524288,5242880,0"
  "flash_attention_segment_ids:_flash_attention_kernel@${_fa}/flash_attention_segment_ids_kernel.cpp@${_fa}/flash_attention_segment_ids.cir@f32[2,2,256,128]|f32[2,2,512,128]|f32[2,2,512,128]|s32[2,256,128]|s32[2,8,512]@f32[2,2,256,128]@--cost|270008320,524288,3440640,0"
  # jax's own Pallas TPU ops (jax.experimental.pallas.ops.tpu), examples/jax_ops.
  "jax_double:double_kernel@${_jo}/double_kernel.cpp@${_jo}/double.cir@f32[8,128]@f32[8,128]"
  "jax_matmul:matmul_kernel@${_jo}/matmul_f32_kernel.cpp@${_jo}/matmul_f32.cir@f32[512,512]|f32[512,512]@f32[512,512]"
  "jax_matmul_bf16:matmul_kernel@${_jo}/matmul_bf16_kernel.cpp@${_jo}/matmul_bf16.cir@bf16[512,512]|bf16[512,512]@bf16[512,512]"
  "jax_gmm:kernel@${_jo}/gmm_kernel.cpp@${_jo}/gmm.cir@s32[]|s32[5]|s32[7]|s32[7]|s32[1]|bf16[512,256]|bf16[4,256,256]@f32[512,256]@--cost|67108864,0,1966080,0"
  "jax_tgmm:kernel@${_jo}/tgmm_kernel.cpp@${_jo}/tgmm.cir@s32[]|s32[5]|s32[7]|s32[7]|s32[1]|bf16[512,256]|bf16[512,256]@f32[4,256,256]@--cost|67108864,0,2097152,0"
  "jax_philox:kernel@${_jo}/philox_kernel.cpp@${_jo}/philox.cir@u32[1]|u32[1,2]@u32[256,256]"
  "jax_threefry:kernel@${_jo}/threefry_kernel.cpp@${_jo}/threefry.cir@u32[1,2]@u32[256,256]"
  "jax_splash:splash_mha_fwd_no_residuals@${_jo}/splash_kernel.cpp@${_jo}/splash.cir@s8[1,4,4]|s8[1,4,4]|f32[2,512,128]|f32[2,512,128]|f32[2,512,128]|s32[512,128]@f32[2,512,128]"
  "jax_paged_attention:paged_flash_attention_kernel_inline_seq_dim@${_jo}/paged_attention_kernel.cpp@${_jo}/paged_attention.cir@s32[4]|s32[64]|s32[1]|s32[1]|f32[4,8,1,128]|f32[2,64,16,128]|f32[2,64,16,128]@f32[4,8,1,128]|f32[4,8,1,1]|f32[4,8,1,1]"
  "jax_ragged_paged_attention:ragged_paged_attention_kernel@${_jo}/ragged_paged_attention_kernel.cpp@${_jo}/ragged_paged_attention.cir@s32[4]|s32[4,16]|s32[5]|s32[2]|s32[1]|bf16[64,8,128]|bf16[128,16,4,128]@bf16[64,8,128]"
  "jax_all_gather:ag_kernel@${_jo}/all_gather_kernel.cpp@${_jo}/all_gather.cir@f32[32,128]@f32[4,32,128]@--collective-id|0"
  "jax_splash_bwd:splash_mha_fwd_residuals@${_jo}/splash_kernel.cpp@${_jo}/splash.cir@s8[1,4,4]|s8[1,4,4]|f32[2,512,128]|f32[2,512,128]|f32[2,512,128]|s32[512,128]@f32[2,512,128]|f32[2,512,128]"
  "jax_splash_bwd:splash_mha_dq_no_residuals@${_jo}/splash_kernel.cpp@${_jo}/splash.cir@s8[1,4,4]|s8[1,4,4]|f32[2,512,128]|f32[2,512,128]|f32[2,512,128]|f32[2,1,512]|f32[2,512,128]|f32[2,1,512]|s32[512,128]@f32[2,512,128]"
  "jax_splash_bwd:splash_mha_dkv_no_residuals@${_jo}/splash_kernel.cpp@${_jo}/splash.cir@s8[1,4,4]|s8[1,4,4]|f32[2,512,128]|f32[2,512,128]|f32[2,512,128]|f32[2,8,512]|f32[2,512,128]|f32[2,8,512]|s32[8,512]@f32[2,512,128]|f32[2,512,128]")

# One small kernel per jax primitive: examples/prims/prims_kernel.cpp
# p_<name> against pallas_prims.py prim_<name>. name@operands@results.
set(_prims
  "reciprocal@f32[8,128]@f32[8,128]"
  "reciprocal_approx@f32[8,128]@f32[8,128]"
  "rsqrt@f32[8,128]@f32[8,128]"
  "logistic@f32[8,128]@f32[8,128]"
  "erf@f32[8,128]@f32[8,128]"
  "exp2@f32[8,128]@f32[8,128]"
  "log1p@f32[8,128]@f32[8,128]"
  "roll@f32[8,128]@f32[8,128]"
  "roll_sublane@f32[8,128]@f32[8,128]"
  "slice@f32[8,256]@f32[8,128]"
  "slice_rows@f32[16,128]@f32[8,128]"
  "concatenate@f32[8,128]|f32[8,128]@f32[8,256]"
  "concatenate_rows@f32[8,128]|f32[8,128]@f32[16,128]"
  "argmax@f32[8,128]@s32[8,128]"
  "argmin@f32[8,128]@s32[1,128]"
  "reduce_sum_rows@f32[8,128]@f32[1,128]"
  "reduce_max_rows@f32[8,128]@f32[1,128]"
  "reduce_min@f32[8,128]@f32[8,128]"
  "reduce_min_int@s32[8,128]@s32[8,128]"
  "reduce_sum_all@f32[8,128]@f32[1,128]"
  "abs@f32[8,128]@f32[8,128]"
  "ceil@f32[8,128]@f32[8,128]"
  "floor@f32[8,128]@f32[8,128]"
  "sin@f32[8,128]@f32[8,128]"
  "cos@f32[8,128]@f32[8,128]"
  "tan@f32[8,128]@f32[8,128]"
  "sqrt@f32[8,128]@f32[8,128]"
  "tanh@f32[8,128]@f32[8,128]"
  "neg@f32[8,128]@f32[8,128]"
  "square@f32[8,128]@f32[8,128]"
  "log2@f32[8,128]@f32[8,128]"
  "sign@f32[8,128]@f32[8,128]"
  "erf_inv@f32[8,128]@f32[8,128]"
  "one_minus_square@f32[8,128]@f32[8,128]"
  "round@f32[8,128]@f32[8,128]"
  "round_even@f32[8,128]@f32[8,128]"
  "integer_pow@f32[8,128]@f32[8,128]"
  "integer_pow_neg@f32[8,128]@f32[8,128]"
  "polynomial@f32[8,128]@f32[8,128]"
  "clamp@f32[8,128]@f32[8,128]"
  "is_finite@f32[8,128]@s32[8,128]"
  "atan2@f32[8,128]|f32[8,128]@f32[8,128]"
  "pow@f32[8,128]|f32[8,128]@f32[8,128]"
  "nextafter@f32[8,128]|f32[8,128]@f32[8,128]"
  "fmuladd@f32[8,128]|f32[8,128]|f32[8,128]@f32[8,128]"
  "abs_int@s32[8,128]@s32[8,128]"
  "neg_int@s32[8,128]@s32[8,128]"
  "square_int@s32[8,128]@s32[8,128]"
  "sign_int@s32[8,128]@s32[8,128]"
  "not@s32[8,128]@s32[8,128]"
  "shift_right_arithmetic@s32[8,128]@s32[8,128]"
  "clz@s32[8,128]@s32[8,128]"
  "population_count@s32[8,128]@s32[8,128]"
  "clamp_int@s32[8,128]@s32[8,128]"
  "mulhi@s32[8,128]|s32[8,128]@s32[8,128]"
  "mulhi_u@u32[8,128]|u32[8,128]@u32[8,128]"
  "pad@f32[8,128]@f32[8,256]"
  "pad_rows@f32[8,128]@f32[16,128]"
  "pad_both@f32[8,128]@f32[32,512]"
  "stack@f32[8,128]|f32[8,128]@f32[16,128]"
  "split@f32[8,256]@f32[8,128]|f32[8,128]"
  "tile@f32[8,128]@f32[8,256]"
  "tile_rows@f32[1,128]@f32[8,128]"
  "take_along@f32[8,128]|s32[8,128]@f32[8,128]"
  "dynamic_slice@f32[8,256]|s32[1,128]@f32[8,128]"
  "transpose@f32[128,256]@f32[256,128]"
  "broadcast_row@f32[1,128]@f32[8,128]"
  "reshape@f32[16,128]@f32[8,256]"
  "squeeze_expand@f32[8,128]@f32[8,128]"
  "reduce_max_rows_keep@f32[8,128]@f32[8,128]"
  "reduce_and@s32[8,128]@s32[8,128]"
  "reduce_or@s32[8,128]@s32[8,128]"
  "select_n@s32[8,128]|f32[8,128]|f32[8,128]@f32[8,128]"
  "where_scalar@f32[8,128]@f32[8,128]"
  "add_scalar@f32[8,128]@f32[8,128]"
  "convert_f32_s32@f32[8,128]@s32[8,128]"
  "convert_s32_f32@s32[8,128]@f32[8,128]"
  "convert_f32_bf16@f32[16,128]@bf16[16,128]"
  "convert_bf16_f32@bf16[16,128]@f32[16,128]"
  "bitcast_convert@f32[8,128]@s32[8,128]"
  "iota_lanes@@s32[8,128]"
  "dot_bf16@bf16[16,128]|bf16[128,128]@f32[16,128]"
  "dot_int8@s8[32,128]|s8[128,128]@s32[32,128]"
  "dot_tn@f32[128,128]|f32[128,128]@f32[128,128]"
  "dot_highest@f32[8,128]|f32[128,128]@f32[8,128]"
  "transpose_bf16@bf16[128,256]@bf16[256,128]"
  "convert_bf16_s32@bf16[16,128]@s32[16,128]"
  "convert_s8_s32@s8[32,128]@s32[32,128]"
  "convert_s32_s8@s32[32,128]@s8[32,128]"
  "convert_u32_f32@u32[8,128]@f32[8,128]"
  "convert_f32_u32@f32[8,128]@u32[8,128]"
  "convert_bool_f32@f32[8,128]@f32[8,128]"
  "reduce_precision@f32[8,128]@f32[8,128]"
  "stochastic_round@f32[8,128]|u32[8,128]@bf16[16,128]"
  "pack_elementwise@f32[8,128]|f32[8,128]@u32[8,128]"
  "unpack_elementwise@u32[8,128]@f32[8,128]"
  "delay@f32[8,128]@f32[8,128]"
  "multiple_of@f32[8,128]|s32[1,128]@f32[8,128]"
  "trace_value@f32[8,128]@f32[8,128]"
  "debug_print@f32[8,128]@f32[8,128]"
  "debug_print2@f32[8,128]|s32[8,128]@f32[8,128]"
  "debug_check@f32[8,128]@f32[8,128]"
  "unstack@f32[16,128]@f32[8,128]"
  "conv@f32[8,128]|f32[128,128]@f32[8,128]"
  "conv1d@f32[8,128]|f32[4,128,128]@f32[8,128]"
  "top_k4@f32[8,128]@f32[8,128]|s32[8,128]"
  "approx_top_k4@f32[8,128]@f32[8,128]|s32[8,128]"
  "top_k1@f32[8,128]@f32[8,128]|s32[8,128]"
  "prng@@s32[8,128]"
  "semaphore_read@f32[8,128]@f32[8,128]"
  "touch@f32[8,128]@f32[8,128]"
  "mxu_fifo@f32[8,128]|f32[128,128]@f32[8,128]"
  "mxu_fifo_reuse@f32[8,128]|f32[8,128]|f32[128,128]@f32[8,128]|f32[8,128]"
  "copy_f16@f16[16,128]@f16[16,128]"
  "cvt_f16_f32@f16[16,128]@f32[16,128]"
  "cvt_f32_f16@f32[16,128]@f16[16,128]"
  "copy_e4m3@f8e4m3fn[32,128]@f8e4m3fn[32,128]"
  "cvt_e4m3_f32@f8e4m3fn[32,128]@f32[32,128]"
  "cvt_f32_e4m3@f32[32,128]@f8e4m3fn[32,128]"
  "copy_e5m2@f8e5m2[32,128]@f8e5m2[32,128]"
  "cvt_e5m2_f32@f8e5m2[32,128]@f32[32,128]"
  "cvt_f32_e5m2@f32[32,128]@f8e5m2[32,128]"
  "copy_e2m1@f4e2m1fn[64,128]@f4e2m1fn[64,128]"
  "cvt_e2m1_f32@f4e2m1fn[64,128]@f32[64,128]"
  "cvt_f32_e2m1@f32[64,128]@f4e2m1fn[64,128]"
  "copy_i4@s4[64,128]@s4[64,128]"
  "cvt_i4_f32@s4[64,128]@f32[64,128]"
  "cvt_f32_i4@f32[64,128]@s4[64,128]"
  "sem_array@f32[8,128]@f32[8,128]"
  "dma_sem_2d@f32[8,128]@f32[8,128]"
  "vmem_shared@f32[8,128]@f32[8,128]"
  "strided_store@f32[8,128]@f32[16,128]"
  "empty_ref@f32[8,128]@f32[8,128]"
  "has_memory_space@f32[8,128]@f32[8,128]"
  "matmul_batched@f32[2,8,128]|f32[2,128,128]@f32[2,8,128]"
  "transpose3@f32[8,16,128]@f32[16,8,128]"
  "transpose3_minor@f32[2,128,256]@f32[2,256,128]"
  "broadcast3@f32[8,128]@f32[2,8,128]"
  "core_map@f32[16,128]@f32[16,128]"
  "core_map1@f32[8,128]@f32[8,128]"
  "emit_pipeline_b2@f32[32,128]@f32[32,128]"
  "emit_pipeline_b3@f32[32,128]@f32[32,128]")
foreach(p IN LISTS _prims)
  string(FIND "${p}" "@" at)
  string(SUBSTRING "${p}" 0 ${at} pname)
  math(EXPR at "${at} + 1")
  string(SUBSTRING "${p}" ${at} -1 pio)
  list(APPEND _kernels
    "prim_${pname}:p_${pname}@${_pr}/prims_kernel.cpp@${_pr}/prims.cir@${pio}")
endforeach()

# add_difftest(<test name> <entry> [<Pallas variant> <expected>]); <entry> is
# the first field of a _kernels line.
function(add_difftest test entry)
  foreach(k IN LISTS _kernels)
    string(REPLACE "@" ";" k "${k}")
    list(GET k 0 name)
    if(name STREQUAL entry)
      list(GET k 1 src)
      list(GET k 2 cir)
      list(GET k 3 operands)
      list(GET k 4 results)
      set(pack_args)
      list(LENGTH k nfields)
      if(nfields GREATER 5)
        list(GET k 5 pack_args)
      endif()
    endif()
  endforeach()
  if(NOT src)
    message(FATAL_ERROR "difftest: unknown kernel ${entry}")
  endif()
  set(kernel ${entry})
  set(extra)
  if(entry MATCHES "^([^:]+):(.+)$")
    set(kernel ${CMAKE_MATCH_2})
    set(extra -DPALLAS_NAME=${CMAKE_MATCH_1})
  endif()
  # One Pallas module can hold several kernels (a backward pass): those
  # entries are named <variant>.<kernel>.
  string(REGEX REPLACE ":.*" "" work_name "${entry}")
  if(work_name IN_LIST _shared_variants)
    set(work_name ${work_name}.${kernel})
  endif()
  set(work ${CMAKE_CURRENT_BINARY_DIR}/${work_name})
  if(ARGC GREATER 2)
    set(extra -DPALLAS_NAME=${ARGV2} "-DEXPECT_SEMANTIC=${ARGV3}")
    set(work ${CMAKE_CURRENT_BINARY_DIR}/negative/${ARGV2})
  endif()
  if(TUDA_CLANGIR_CXX AND src STREQUAL "${_pr}/prims_kernel.cpp")
    list(APPEND extra -DSHARED_CIR=${_prim_work}/prims.cir)
  endif()
  add_test(NAME ${test}
    COMMAND ${CMAKE_COMMAND}
      -DNAME=${kernel} -DSRC=${src} -DCIR=${cir}
      "-DCLANGIR_CXX=${TUDA_CLANGIR_CXX}"
      -DINCLUDE_DIR=${TUDA_SOURCE_ROOT}/include
      -DTPU_OPT=$<TARGET_FILE:tpu-opt> -DTUDA_PACK=$<TARGET_FILE:tuda-pack>
      -DPYTHON=${TUDA_DIFFTEST_PYTHON}
      -DSCRIPTS=${CMAKE_CURRENT_SOURCE_DIR}
      "-DOPERANDS=${operands}" "-DRESULTS=${results}" "-DPACK_ARGS=${pack_args}"
      ${extra}
      -DWORK_DIR=${work}
      -P ${CMAKE_CURRENT_SOURCE_DIR}/difftest_kernel.cmake)
  set_tests_properties(${test} PROPERTIES TIMEOUT 600)
  if(TUDA_CLANGIR_CXX AND src STREQUAL "${_pr}/prims_kernel.cpp")
    set_tests_properties(${test} PROPERTIES FIXTURES_REQUIRED prim_cir)
  endif()
endfunction()

set(_seen_variants)
set(_shared_variants)
foreach(k IN LISTS _kernels)
  string(REGEX REPLACE "[:@].*" "" v "${k}")
  if(v IN_LIST _seen_variants)
    list(APPEND _shared_variants ${v})
  endif()
  list(APPEND _seen_variants ${v})
endforeach()
foreach(k IN LISTS _kernels)
  string(REPLACE "@" ";" k "${k}")
  list(GET k 0 name)
  string(REGEX REPLACE ":.*" "" test_name "${name}")
  if(test_name IN_LIST _shared_variants)
    string(REGEX REPLACE "^[^:]*:" "" kname "${name}")
    set(test_name ${test_name}.${kname})
  endif()
  add_difftest(difftest.pallas.${test_name} ${name})
endforeach()

# Negative tests: a deliberately wrong Pallas variant against a TUDA kernel
# must fail, naming the semantic difference (proves the comparison can see
# it). variant@TUDA kernel@expected "section/item" entries.
set(_negative
  "vector_add_bad_op@vector_add@kernel/vector_add body (canonical)"
  "vector_add_bad_index_map@vector_add@transform/transform_0 body (canonical)|transform/transform_1 body (canonical)|transform/transform_2 body (canonical)"
  "vector_add_bad_semantics@vector_add@kernel/dimension_semantics"
  "matmul_acc_extra_scratch@matmul_acc@kernel/scratch_operands|kernel/function_type"
  "scoped_no_region@scoped@module/serialized op names|kernel/scoped body (canonical)"
  "dma_copy_no_wait@dma_copy@kernel/dma_copy body (canonical)"
  "dma_copy_hbm@dma_copy@kernel/function_type"
  "prefetch_gather_no_gather@prefetch_gather@transform/transform_0 body (canonical)"
  "dyn_slice_bad_mask@dyn_slice@kernel/dyn_slice body (canonical)"
  "while_break_ignored@while_break@kernel/while_break body (canonical)"
  "dma_double_buffer_same_slot@dma_double_buffer@kernel/dma_double_buffer body (canonical)"
  "switch_chain_ungrouped@switch_chain@kernel/switch_chain body (canonical)"
  "switch_fall_no_fallthrough@switch_fall@kernel/switch_fall body (canonical)"
  "goto_out_no_skip@goto_out@kernel/goto_out body (canonical)"
  "early_return_no_exit@early_return@kernel/early_return body (canonical)"
  "flash_attention_scaled@flash_attention:_flash_attention_kernel@kernel/_flash_attention_kernel body (canonical)"
  "flash_attention_not_causal@flash_attention_causal:_flash_attention_kernel@kernel/_flash_attention_kernel body (canonical)|transform/transform_1 body (canonical)|transform/transform_2 body (canonical)"
  "jax_gmm_whole_k@jax_gmm:kernel@kernel/iteration_bounds"
  "flash_attention_bwd_scaled@flash_attention_bwd:_flash_attention_dkv_kernel@kernel/_flash_attention_dkv_kernel body (canonical)"
  "jax_splash_bwd_full_mask@jax_splash_bwd:splash_mha_dq_no_residuals@kernel/splash_mha_dq_no_residuals body (canonical)"
  "jax_paged_attention_soft_cap@jax_paged_attention:paged_flash_attention_kernel_inline_seq_dim@kernel/paged_flash_attention_kernel_inline_seq_dim body (canonical)"
  "jax_ragged_paged_attention_sliding_window@jax_ragged_paged_attention:ragged_paged_attention_kernel@kernel/ragged_paged_attention_kernel body (canonical)"
  "jax_all_gather_any@jax_all_gather:ag_kernel@kernel/function_type")
# Per-primitive negatives: pallas_prims.py BAD entries (bad name@TUDA prim).
foreach(n reciprocal_approx@reciprocal roll_shift@roll slice_offset@slice
          concatenate_swapped@concatenate argmax_is_argmin@argmax
          reduce_min_is_max@reduce_min_int round_is_round_even@round
          nextafter_swapped@nextafter clamp_int_bound@clamp_int
          mulhi_unsigned@mulhi pad_rows_value@pad_rows
          take_along_axis0@take_along reduce_and_is_or@reduce_and
          stack_swapped@stack reduce_precision_bits@reduce_precision
          unpack_index0@unpack_elementwise conv1d_padding@conv1d
          top_k_k2@top_k4 debug_print_format@debug_print
          cvt_e4m3_via_bf16@cvt_e4m3_f32 cvt_e2m1_via_bf16@cvt_e2m1_f32 sem_array_index@sem_array
          dma_sem_2d_transposed@dma_sem_2d core_map_reversed@core_map
          strided_store_swapped@strided_store empty_ref_scale@empty_ref
          has_memory_space_vmem@has_memory_space
          matmul_batched_highest@matmul_batched transpose3_plus@transpose3
          broadcast3_scale@broadcast3
          emit_pipeline_b3_as_b2@emit_pipeline_b3
          emit_pipeline_b2_body@emit_pipeline_b2)
  string(REPLACE "@" ";" n "${n}")
  list(GET n 0 bad)
  list(GET n 1 target)
  list(APPEND _negative
    "primbad_${bad}@prim_${target}:p_${target}@kernel/p_${target} body (canonical)")
endforeach()
foreach(n IN LISTS _negative)
  string(REPLACE "@" ";" n "${n}")
  list(GET n 0 variant)
  list(GET n 1 kernel)
  list(GET n 2 expect)
  add_difftest(difftest.negative.${variant} ${kernel} ${variant} "${expect}")
endforeach()
