# Compiles kernel KERNEL of SRC with tuda-cc twice, with TUDA_KERNEL strings
# and with TUDA_GLOBAL template types (-DTUDA_TEMPLATE_FORM, see
# test/frontend/spelling_kernels.cpp), and requires identical output.
# ARGS ("|"-separated) are extra tuda-cc arguments, e.g. --emit mosaic or
# --operand/--result and a header.
cmake_minimum_required(VERSION 3.20)
string(REPLACE "|" ";" args "${ARGS}")
file(MAKE_DIRECTORY ${WORK_DIR})
set(exts out)
if("--result" IN_LIST args)  # a full StableHLO module: compare the header too
  set(exts out h)
endif()
foreach(form string template)
  set(def)
  if(form STREQUAL "template")
    set(def -DTUDA_TEMPLATE_FORM)
  endif()
  set(header)
  if("h" IN_LIST exts)
    set(header --header ${WORK_DIR}/${KERNEL}.${form}.h)
  endif()
  execute_process(
    COMMAND ${TUDA_CC} ${SRC} -k ${KERNEL} ${def} ${args}
            -o ${WORK_DIR}/${KERNEL}.${form}.out ${header}
    RESULT_VARIABLE rc ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "tuda-cc (${form} form) failed:\n${err}")
  endif()
endforeach()
foreach(ext ${exts})
  execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files
                  ${WORK_DIR}/${KERNEL}.string.${ext} ${WORK_DIR}/${KERNEL}.template.${ext}
                  RESULT_VARIABLE diff)
  if(NOT diff EQUAL 0)
    message(FATAL_ERROR "${KERNEL}: the two spellings give different .${ext} output")
  endif()
endforeach()
message("PASS: ${KERNEL} same output in both spellings")
