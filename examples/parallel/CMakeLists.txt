# The kernels are compiled for several shapes: check the variants that differ.
foreach(_v "mm:-DMM_K=512 -DMM_GN=2" "attention:-DAT_H=1 -DAT_BQ=2048 -DAT_BK=1024 -DAT_GQ=2 -DAT_GK=4" "gather:-DAG_N=4")
  string(REGEX REPLACE ":.*" "" _name "${_v}")
  string(REGEX REPLACE "^[^:]*:" "" _flags "${_v}")
  separate_arguments(_flags)
  add_test(NAME frontend.example.parallel.${_name}
    COMMAND ${CMAKE_CXX_COMPILER} -std=c++17 -Wall -Wextra -Werror -DTUDA_MAX_BLOCK_BYTES=67108864 ${_flags}
            -I${PROJECT_SOURCE_DIR}/include -fsyntax-only ${CMAKE_CURRENT_SOURCE_DIR}/kernels.cpp)
endforeach()

# The strategies themselves, with small arrays on one CPU device. Needs no kernels.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  execute_process(COMMAND ${Python3_EXECUTABLE} -c "import jax; jax.shard_map"
                  RESULT_VARIABLE _no_jax OUTPUT_QUIET ERROR_QUIET)
  if(NOT _no_jax)
    add_test(NAME example.parallel.strategies_cpu
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/strategies.py run --ops xla --cpu 1 --emulate --rounds 0)
    set_tests_properties(example.parallel.strategies_cpu PROPERTIES
      PASS_REGULAR_EXPRESSION "\"passed\": true")
  endif()
endif()
