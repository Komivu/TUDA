# One differential test: lower the same kernel through TUDA and through Pallas
# to StableHLO, then compare the two tpu_custom_calls with mosaic_diff.py.
#
#   cmake -DNAME=<kernel> -DSRC=<kernel.cpp> -DCIR=<checked-in .cir>
#         [-DCLANGIR_CXX=<clang++ with ClangIR>] -DINCLUDE_DIR=<tuda include>
#         -DTPU_OPT=... -DTUDA_PACK=... -DPYTHON=<python with jax>
#         -DSCRIPTS=<test/difftest> -DOPERANDS=<a|b> -DRESULTS=<c>
#         -DWORK_DIR=<dir> [-DPALLAS_NAME=<variant in pallas_kernels.py>]
#         [-DPACK_ARGS=<extra tuda-pack args, |-separated>]
#         [-DEXPECT_SEMANTIC=<section/item|...>] -P difftest_kernel.cmake
# With EXPECT_SEMANTIC the test is a negative one: the comparison must fail and
# report each listed semantic difference.
file(REMOVE_RECURSE ${WORK_DIR})
file(MAKE_DIRECTORY ${WORK_DIR})
function(run)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out
                  ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "failed (${rc}): ${ARGN}\n${out}\n${err}")
  endif()
  set(LAST_OUT "${out}${err}" PARENT_SCOPE)
endfunction()

# 1. C++ -> CIR (regenerate when a ClangIR clang is available, else use the
#    checked-in CIR next to the kernel).
if(SHARED_CIR)
  set(cir ${SHARED_CIR})
elseif(CLANGIR_CXX)
  set(cir ${WORK_DIR}/${NAME}.cir)
  run(${CLANGIR_CXX} -std=c++17 -O0 -target x86_64-unknown-linux-gnu -fclangir
      -emit-cir -Xclang -fno-clangir-call-conv-lowering -ffp-contract=off
      -fno-math-errno -I${INCLUDE_DIR} ${SRC} -o ${cir})
else()
  set(cir ${CIR})
endif()
if(GENERATE_CIR_ONLY)
  return()
endif()

# 2. CIR -> Mosaic -> mosaic-serde'd bytecode (version 15, as jax without a
#    TPU backend).
run(${TPU_OPT} ${cir} --tuda-to-mosaic=kernel=${NAME} -o ${WORK_DIR}/${NAME}.tuda.mosaic.mlir
    --emit-mosaic-bytecode=${WORK_DIR}/${NAME}.tuda.mosaic.bc --mosaic-version=15)

# 3. tpu_custom_call StableHLO.
string(REPLACE "|" ";" operands "${OPERANDS}")
string(REPLACE "|" ";" results "${RESULTS}")
set(pack_args)
foreach(o IN LISTS operands)
  list(APPEND pack_args --operand ${o})
endforeach()
foreach(r IN LISTS results)
  list(APPEND pack_args --result ${r})
endforeach()
string(REPLACE "|" ";" extra_pack_args "${PACK_ARGS}")
run(${TUDA_PACK} --kernel-name ${NAME} --body ${WORK_DIR}/${NAME}.tuda.mosaic.bc
    --mosaic-version 15 ${pack_args} ${extra_pack_args} -o ${WORK_DIR}/${NAME}.tuda.stablehlo.mlir)

# 4. Pallas side.
if(NOT PALLAS_NAME)
  set(PALLAS_NAME ${NAME})
endif()
run(${PYTHON} -I ${SCRIPTS}/pallas_kernels.py --out ${WORK_DIR} ${PALLAS_NAME})

# 5. Compare.
execute_process(
  COMMAND ${PYTHON} -I ${SCRIPTS}/mosaic_diff.py --name ${NAME}
          --variant ${PALLAS_NAME}
          --report ${WORK_DIR}/${NAME}.report.md --dump-dir ${WORK_DIR}
          ${WORK_DIR}/${PALLAS_NAME}.pallas.stablehlo.mlir
          ${WORK_DIR}/${NAME}.tuda.stablehlo.mlir
  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
message("${out}${err}")
if(EXPECT_SEMANTIC)
  if(rc EQUAL 0)
    message(FATAL_ERROR "difftest ${PALLAS_NAME} vs ${NAME} should have failed")
  endif()
  string(REPLACE "|" ";" expected "${EXPECT_SEMANTIC}")
  foreach(e IN LISTS expected)
    string(FIND "${out}" "${e}" pos)
    if(pos EQUAL -1)
      message(FATAL_ERROR "difftest did not report '${e}' as semantic")
    endif()
  endforeach()
  message(STATUS "negative difftest ok: caught ${EXPECT_SEMANTIC}")
elseif(NOT rc EQUAL 0)
  message(FATAL_ERROR "difftest ${NAME} failed; report: ${WORK_DIR}/${NAME}.report.md")
endif()
