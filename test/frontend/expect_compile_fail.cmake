# Usage: cmake -DCOMPILER=... -DSOURCE=... -DEXPECT=<regex>
#              -DFLAGS=<flags separated by |> -P expect_compile_fail.cmake
# Passes iff compiling SOURCE fails and the diagnostics match EXPECT.
string(REPLACE "|" ";" FLAGS "${FLAGS}")
execute_process(
  COMMAND ${COMPILER} ${FLAGS} -fsyntax-only ${SOURCE}
  RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(rc EQUAL 0)
  message(FATAL_ERROR "expected compilation to fail, but it succeeded")
endif()
if(NOT "${out}${err}" MATCHES "${EXPECT}")
  message(FATAL_ERROR "compilation failed without the expected diagnostic\n"
                      "  expected: ${EXPECT}\n  got:\n${out}${err}")
endif()
