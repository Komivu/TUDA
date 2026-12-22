# Runs tuda-pack on placeholder body bytes and checks the output text.
file(MAKE_DIRECTORY ${WORK_DIR})
file(WRITE ${WORK_DIR}/body.bin "TUDA-PLACEHOLDER")
execute_process(COMMAND ${TUDA_PACK} --help RESULT_VARIABLE rc OUTPUT_VARIABLE help)
if(NOT rc EQUAL 0 OR NOT help MATCHES "--kernel-name")
  message(FATAL_ERROR "tuda-pack --help failed (${rc})")
endif()
execute_process(
  COMMAND ${TUDA_PACK} --kernel-name vector_add --body ${WORK_DIR}/body.bin
          --operand f32[32,128] --operand f32[32,128] --result f32[32,128]
          -o ${WORK_DIR}/out.stablehlo.mlir
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "tuda-pack failed (${rc})")
endif()
file(READ ${WORK_DIR}/out.stablehlo.mlir text)
foreach(needle
    "module @tuda_vector_add attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}"
    "stablehlo.custom_call @tpu_custom_call(%arg0, %arg1)"
    "VFVEQS1QTEFDRUhPTERFUg=="
    "kernel_name = \"vector_add\""
    "result_layouts = [dense<[1, 0]> : tensor<2xindex>]")
  string(FIND "${text}" "${needle}" pos)
  if(pos EQUAL -1)
    message(FATAL_ERROR "missing in tuda-pack output: ${needle}\n--- output ---\n${text}")
  endif()
endforeach()
execute_process(COMMAND ${TUDA_PACK} --kernel-name k --body ${WORK_DIR}/body.bin --operand f32[x]
                RESULT_VARIABLE rc OUTPUT_QUIET ERROR_QUIET)
if(rc EQUAL 0)
  message(FATAL_ERROR "tuda-pack accepted a bad type")
endif()
