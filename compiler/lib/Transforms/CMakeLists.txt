include(${CMAKE_CURRENT_SOURCE_DIR}/../../TudaCompilerDeps.cmake)

add_library(tuda_compiler STATIC
  Common.cpp
  ExtractTpuKernels.cpp
  LocalMemory.cpp
  CIRToMosaicTypeConverter.cpp
  ConvertCIRToMosaic.cpp
  Legalize.cpp
  LoopStarts.cpp
  LoopStores.cpp
  MosaicCanonicalizeAndVerify.cpp
  OptAsyncDma.cpp
  OptLoops.cpp
  OptMergeSteps.cpp
  OptPeephole.cpp
  OptTileWiden.cpp
  OptUtil.cpp
  SerializeMosaic.cpp
  Registration.cpp
)
target_include_directories(tuda_compiler PUBLIC ${TUDA_COMPILER_INCLUDE_DIR})
# tuda/kernel_spelling.h: the TUDA_GLOBAL attribute spelling, shared with the
# frontend header.
target_include_directories(tuda_compiler PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(tuda_compiler PUBLIC
  MLIRCIR
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRTransformUtils
  MLIRFuncDialect
  MLIRFuncTransforms
  MLIRArithDialect
  MLIRMathDialect
  MLIRVectorDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRSCFTransforms
  MLIRSCFUtils
  MLIRUBDialect
  MLIRDLTIDialect
  MLIRLLVMDialect
  MLIRReconcileUnrealizedCasts
  MLIRBytecodeWriter
  MLIRBytecodeReader
  MLIRParser
  LLVMDemangle
)
# The real Mosaic TPU dialect + mosaic-serde (third_party/mosaic). Without it
# tpu-opt still runs: tpu attributes are emitted as opaque attributes and
# tpu.matmul as an unregistered op (needs --allow-unregistered-dialect), and
# bytecode emission is unavailable.
if(TARGET TudaMosaicTPU)
  target_link_libraries(tuda_compiler PUBLIC TudaMosaicTPU)
  target_compile_definitions(tuda_compiler PUBLIC TUDA_HAVE_MOSAIC=1)
else()
  message(STATUS "TUDA: TudaMosaicTPU not found; tpu-opt builds without the real tpu dialect")
endif()
