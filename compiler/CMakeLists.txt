# TUDA compiler layer: CIR -> Mosaic lowering (lib/Transforms, tpu-opt) and
# the standalone tuda-cc driver. tuda-cc builds in both Part 1 and Part 2;
# the MLIR/ClangIR tools require TUDA_ENABLE_MLIR=ON.

if(TUDA_ENABLE_MLIR)
  add_subdirectory(lib/Transforms)
  add_subdirectory(tpu-opt)
endif()

add_subdirectory(tuda-cc)
