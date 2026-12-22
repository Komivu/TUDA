# Shared by lib/, tools/ and test/tpu-opt/: finds MLIR + ClangIR (once per
# directory scope; imported targets are directory-scoped) and sets the
# include paths / flags LLVM was built with (no RTTI, no exceptions).
if(NOT TARGET MLIRIR OR NOT DEFINED MLIR_INCLUDE_DIRS)
  find_package(MLIR REQUIRED CONFIG)
endif()
if(NOT TARGET MLIRCIR OR NOT DEFINED CLANG_INCLUDE_DIRS)
  find_package(Clang REQUIRED CONFIG)
endif()
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS} ${CLANG_INCLUDE_DIRS})
separate_arguments(_tuda_llvm_defs NATIVE_COMMAND "${LLVM_DEFINITIONS}")
add_compile_definitions(${_tuda_llvm_defs})
if(NOT LLVM_ENABLE_RTTI)
  add_compile_options(-fno-rtti)
endif()
if(NOT LLVM_ENABLE_EH)
  add_compile_options(-fno-exceptions)
endif()
set(TUDA_COMPILER_INCLUDE_DIR ${CMAKE_CURRENT_LIST_DIR}/include)
