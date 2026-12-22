# tpu-opt e2e: vector_add.cir -> Mosaic bytecode -> tuda-pack -> host + mock PJRT.
file(REMOVE_RECURSE ${WORK_DIR})
file(MAKE_DIRECTORY ${WORK_DIR})
function(run)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "failed (${rc}): ${ARGN}\n${out}\n${err}")
  endif()
  set(LAST_OUT "${out}${err}" PARENT_SCOPE)
endfunction()

run(${TPU_OPT} ${CIR} --tuda-to-mosaic -o ${WORK_DIR}/vector_add.mosaic.mlir
    --emit-mosaic-bytecode=${WORK_DIR}/vector_add.mosaic.bc --mosaic-version=15)
file(READ ${WORK_DIR}/vector_add.mosaic.bc magic LIMIT 4 HEX)
if(NOT magic STREQUAL "4d4cef52")
  message(FATAL_ERROR "not MLIR bytecode (magic ${magic})")
endif()
# The body must round-trip through the real deserializer.
run(${TPU_OPT} ${WORK_DIR}/vector_add.mosaic.bc --allow-unregistered-dialect
    --mosaic-serde=serialize=false)
if(NOT LAST_OUT MATCHES "tpu.core_type = #tpu.core_type<tc>")
  message(FATAL_ERROR "deserialized body lost Mosaic attributes:\n${LAST_OUT}")
endif()
run(${TUDA_PACK} --kernel-name vector_add --body ${WORK_DIR}/vector_add.mosaic.bc
    --mosaic-version 15 --operand f32[32,128] --operand f32[32,128]
    --result f32[32,128] -o ${WORK_DIR}/vector_add.stablehlo.mlir)
file(READ ${WORK_DIR}/vector_add.stablehlo.mlir hlo)
if(NOT hlo MATCHES "stablehlo.custom_call @tpu_custom_call")
  message(FATAL_ERROR "bad StableHLO:\n${hlo}")
endif()
set(ENV{TUDA_PJRT_PLUGIN} ${PLUGIN})
run(${HOST} --stablehlo ${WORK_DIR}/vector_add.stablehlo.mlir)
if(NOT LAST_OUT MATCHES "PASS: vector_add")
  message(FATAL_ERROR "host program did not pass:\n${LAST_OUT}")
endif()
message(STATUS "e2e ok:\n${LAST_OUT}")
