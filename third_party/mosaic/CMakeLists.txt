# Builds the real Mosaic TPU dialect (and its mosaic-serde pass) from an
# openxla/xla checkout, outside Bazel. The dialect moved from jax
# (jaxlib/mosaic/dialect/tpu) to xla/mosaic/dialect/tpu.
#
#   TUDA_XLA_SOURCE_DIR  root of an openxla/xla checkout, ideally at the commit
#                        pinned in docs/conventions.md (scripts/fetch_deps.sh
#                        does a sparse checkout of just what is needed).
#
# Output: library target TudaMosaicTPU with include root such that
#   #include "xla/mosaic/dialect/tpu/tpu_dialect.h" works.

set(TUDA_XLA_SOURCE_DIR "" CACHE PATH "openxla/xla checkout (pinned commit)")
if(NOT EXISTS "${TUDA_XLA_SOURCE_DIR}/xla/mosaic/dialect/tpu/tpu_ops.td")
  message(FATAL_ERROR "TUDA_XLA_SOURCE_DIR must point to an openxla/xla checkout "
                      "containing xla/mosaic (run scripts/fetch_deps.sh)")
endif()

include(${PROJECT_SOURCE_DIR}/compiler/TudaCompilerDeps.cmake)
set(_mlir_td_includes)
foreach(_d ${MLIR_INCLUDE_DIRS})
  list(APPEND _mlir_td_includes -I "${_d}")
endforeach()

# --- abseil (the dialect uses absl strings/hash/status) ----------------------
include(FetchContent)
set(ABSL_PROPAGATE_CXX_STD ON)
set(ABSL_ENABLE_INSTALL OFF)
set(BUILD_TESTING_SAVED ${BUILD_TESTING})
set(BUILD_TESTING OFF)
FetchContent_Declare(absl
  GIT_REPOSITORY https://github.com/abseil/abseil-cpp.git
  GIT_TAG 20250512.1
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(absl)
set(BUILD_TESTING ${BUILD_TESTING_SAVED})

# --- TableGen ----------------------------------------------------------------
set(_mosaic_src "${TUDA_XLA_SOURCE_DIR}/xla/mosaic")
set(_gen_root "${CMAKE_CURRENT_BINARY_DIR}/gen")
set(_gen_dir "${_gen_root}/xla/mosaic/dialect/tpu")
file(MAKE_DIRECTORY "${_gen_dir}")

# The .td files include each other as "xla/mosaic/...", so the XLA root goes on
# the tblgen include path. Flags mirror xla/mosaic/BUILD (tpu_inc_gen).
function(tuda_mosaic_tblgen td out)
  set(_out "${_gen_dir}/${out}")
  add_custom_command(OUTPUT "${_out}"
    COMMAND "${MLIR_TABLEGEN_EXE}" ${ARGN} -I "${TUDA_XLA_SOURCE_DIR}"
            ${_mlir_td_includes} "${_mosaic_src}/dialect/tpu/${td}" -o "${_out}"
    DEPENDS "${_mosaic_src}/dialect/tpu/${td}"
    COMMENT "Mosaic TableGen: ${out}" VERBATIM)
  set_property(GLOBAL APPEND PROPERTY TUDA_MOSAIC_GEN "${_out}")
endfunction()

tuda_mosaic_tblgen(tpu_ops.td tpu_ops.h.inc -gen-op-decls -dialect=tpu)
tuda_mosaic_tblgen(tpu_ops.td tpu_ops.cc.inc -gen-op-defs -dialect=tpu)
tuda_mosaic_tblgen(tpu_ops.td tpu_dialect.h.inc -gen-dialect-decls -dialect=tpu)
tuda_mosaic_tblgen(tpu_ops.td tpu_dialect.cc.inc -gen-dialect-defs -dialect=tpu)
tuda_mosaic_tblgen(tpu_ops.td tpu_attr_defs.h.inc -gen-attrdef-decls -dialect=tpu --attrdefs-dialect=tpu)
tuda_mosaic_tblgen(tpu_ops.td tpu_attr_defs.cc.inc -gen-attrdef-defs -dialect=tpu --attrdefs-dialect=tpu)
tuda_mosaic_tblgen(tpu_ops.td tpu_type_defs.h.inc -gen-typedef-decls -dialect=tpu --typedefs-dialect=tpu)
tuda_mosaic_tblgen(tpu_ops.td tpu_type_defs.cc.inc -gen-typedef-defs -dialect=tpu --typedefs-dialect=tpu)
tuda_mosaic_tblgen(tpu_ops.td tpu_passes.h.inc -gen-pass-decls -name=TPU)
tuda_mosaic_tblgen(tpu_enums.td tpu_enums.h.inc -gen-enum-decls -dialect=tpu)
tuda_mosaic_tblgen(tpu_enums.td tpu_enums.cc.inc -gen-enum-defs -dialect=tpu)
get_property(_mosaic_gen GLOBAL PROPERTY TUDA_MOSAIC_GEN)
add_custom_target(TudaMosaicTPUIncGen DEPENDS ${_mosaic_gen})

# --- Library -----------------------------------------------------------------
add_library(TudaMosaicTPU STATIC
  "${_mosaic_src}/util.cc"
  "${_mosaic_src}/serde.cc"
  "${_mosaic_src}/dialect/tpu/tpu_dialect.cc"
  "${_mosaic_src}/dialect/tpu/tpu_dialect_impl.cc"
  "${_mosaic_src}/dialect/tpu/tpu_ops.cc"
  "${_mosaic_src}/dialect/tpu/tpu_ops_impl.cc"
  "${_mosaic_src}/dialect/tpu/util.cc"
  "${_mosaic_src}/dialect/tpu/transforms/serde.cc")
add_dependencies(TudaMosaicTPU TudaMosaicTPUIncGen)
# Mosaic uses C++20 (concepts, requires-clauses); consumers including its
# headers need it too.
target_compile_features(TudaMosaicTPU PUBLIC cxx_std_20)
# Shim first, so "xla/layout.h" resolves to the minimal xla::Tile.
target_include_directories(TudaMosaicTPU SYSTEM PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/shim"
  "${TUDA_XLA_SOURCE_DIR}"
  "${_gen_root}"
  ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
target_compile_options(TudaMosaicTPU PRIVATE -fno-rtti -w)
target_link_libraries(TudaMosaicTPU PUBLIC
  MLIRIR MLIRSupport MLIRPass MLIRArithDialect MLIRFuncDialect
  MLIRVectorDialect MLIRMemRefDialect MLIRViewLikeInterface
  MLIRDataLayoutInterfaces
  absl::hash absl::check absl::status absl::statusor absl::str_format
  absl::strings absl::int128)
