# tuda-cc must produce exactly what the three tools give by hand.
file(REMOVE_RECURSE ${WORK_DIR})
file(MAKE_DIRECTORY ${WORK_DIR})
function(run)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "failed (${rc}): ${ARGN}\n${out}\n${err}")
  endif()
endfunction()
set(types --operand f32[32,128] --operand f32[32,128] --result f32[32,128])
run(${CLANGIR_CXX} -std=c++17 -O0 -target x86_64-unknown-linux-gnu -fclangir -emit-cir
    -Xclang -fno-clangir-call-conv-lowering -ffp-contract=off -fno-math-errno
    -I${INCLUDE_DIR} ${SRC} -o ${WORK_DIR}/k.cir)
run(${TPU_OPT} ${WORK_DIR}/k.cir --tuda-to-mosaic -o ${WORK_DIR}/k.mosaic.mlir
    --emit-mosaic-bytecode=${WORK_DIR}/k.bc --mosaic-version=15)
run(${TUDA_PACK} --kernel-name vector_add --body ${WORK_DIR}/k.bc --mosaic-version 15
    ${types} -o ${WORK_DIR}/by_hand.stablehlo.mlir)
run(${TUDA_CC} ${SRC} ${types} -o ${WORK_DIR}/tuda_cc.stablehlo.mlir
    --keep-temps ${WORK_DIR}/temps)
file(READ ${WORK_DIR}/by_hand.stablehlo.mlir a)
file(READ ${WORK_DIR}/tuda_cc.stablehlo.mlir b)
if(NOT a STREQUAL b)
  message(FATAL_ERROR "tuda-cc output differs from the tools run by hand")
endif()
foreach(f vector_add_kernel.cir vector_add_kernel.mosaic.mlir vector_add_kernel.mosaic.bc)
  if(NOT EXISTS ${WORK_DIR}/temps/${f})
    message(FATAL_ERROR "--keep-temps did not keep ${f}")
  endif()
endforeach()
message(STATUS "tuda-cc output identical")
