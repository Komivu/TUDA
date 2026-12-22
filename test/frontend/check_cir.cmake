# Usage: cmake -DCOMPILER=<clangir clang++> -DSOURCE=... -DOUT=<file.cir>
#              -DFLAGS=<flags separated by |> -DEXPECT=<regexes separated by @@>
#              -P check_cir.cmake
# Emits CIR for SOURCE and checks that every EXPECT regex occurs in it.
string(REPLACE "|" ";" FLAGS "${FLAGS}")
execute_process(
  COMMAND ${COMPILER} ${FLAGS} ${SOURCE} -o ${OUT}
  RESULT_VARIABLE rc ERROR_VARIABLE err)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "CIR emission failed:\n${err}")
endif()
file(READ ${OUT} cir)
string(REPLACE "@@" ";" EXPECT "${EXPECT}")
foreach(re IN LISTS EXPECT)
  if(NOT cir MATCHES "${re}")
    message(FATAL_ERROR "CIR does not match: ${re}")
  endif()
endforeach()
