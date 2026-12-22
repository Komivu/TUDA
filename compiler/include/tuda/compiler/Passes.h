// TUDA compiler passes (tpu-opt). Pipeline, see docs/conventions.md §2-3:
//
//   CIR (clang -fclangir -emit-cir)
//     --tuda-extract-tpu-kernels        (1) pick the kernel, inline, structure
//                                           control flow, mem2reg, strip
//     --tuda-convert-cir-to-mosaic      (2+3) CIRToMosaicTypeConverter +
//                                           DialectConversion to Mosaic
//     --tuda-mosaic-canonicalize-verify (4) canonicalize, check, verify
//   = --tuda-to-mosaic
//     --tuda-emit-mosaic-bytecode       mosaic-serde + MLIR bytecode (v0)
#ifndef TUDA_COMPILER_PASSES_H
#define TUDA_COMPILER_PASSES_H

#include <memory>
#include <string>
#include <vector>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
class DialectRegistry;
}

namespace tuda {

struct ExtractTpuKernelsOptions {
  // Kernel to extract; may be empty when the module has exactly one kernel.
  std::string kernel;
  // Carry i1 loop flags and scf.if results as i32 (libtpu < 0.0.55, see
  // createMosaicCanonicalizeAndVerifyPass). Read by the pipeline builder.
  bool i1AsI32 = false;
};

// Options of the tuda-to-mosaic pipeline.
struct TudaToMosaicPipelineOptions {
  // No name: the module's only kernel. One name: that kernel (the output is
  // its module, as before). Several names, or "*" for every kernel: one
  // nested module per kernel, each named after it.
  std::vector<std::string> kernels;
  // See ExtractTpuKernelsOptions::i1AsI32.
  bool i1AsI32 = false;
};

std::unique_ptr<mlir::Pass>
createExtractTpuKernelsPass(ExtractTpuKernelsOptions options = {});
// One nested module per kernel (all kernels for an empty list or "*").
std::unique_ptr<mlir::Pass>
createSplitTpuKernelsPass(llvm::ArrayRef<std::string> kernels = {});
std::unique_ptr<mlir::Pass> createConvertCIRToMosaicPass();
// i1AsI32: carry the i1 values of scf.while loops and the i1 results of
// scf.if ops as i32. libtpu before 0.0.54 computes nested i1 loop flags
// wrongly on TPU v5e (Pallas kernels too); 0.0.54 and later don't need it.
std::unique_ptr<mlir::Pass>
createMosaicCanonicalizeAndVerifyPass(bool i1AsI32 = false);

// Runs the real Mosaic `mosaic-serde{serialize=true target-version=N}` on a
// clone of `module` and writes MLIR bytecode with desired version 0, like
// jax `_lower_mosaic_module_to_asm`. `module` itself is not modified.
mlir::LogicalResult serializeMosaicModule(mlir::ModuleOp module,
                                          int targetVersion,
                                          llvm::raw_ostream &os);
// Pass wrapper around serializeMosaicModule writing to a file. On a module
// of nested kernel modules (several kernels in one run) it writes one file
// per kernel: `%k` in `output` stands for the kernel's name.
std::unique_ptr<mlir::Pass> createEmitMosaicBytecodePass(std::string output,
                                                         int targetVersion);

void buildTudaToMosaicPipeline(mlir::OpPassManager &pm,
                               const ExtractTpuKernelsOptions &options = {});
void buildTudaToMosaicPipeline(mlir::OpPassManager &pm,
                               const TudaToMosaicPipelineOptions &options);

// Registers the passes above and the `tuda-to-mosaic` pipeline.
void registerTudaPasses();
// Dialects (and external interfaces) the passes need.
void registerTudaDialects(mlir::DialectRegistry &registry);

// Default Mosaic serialization version (conventions §3).
inline constexpr int kDefaultMosaicVersion = 15;

} // namespace tuda

#endif // TUDA_COMPILER_PASSES_H
