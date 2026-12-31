// TUDA compiler passes (tpu-opt). Pipeline, see docs/conventions.md §2-3:
//
//   CIR (clang -fclangir -emit-cir)
//     --tuda-extract-tpu-kernels        (1) pick the kernel, inline, structure
//                                           control flow, mem2reg, strip
//     --tuda-convert-cir-to-mosaic      (2+3) CIRToMosaicTypeConverter +
//                                           DialectConversion to Mosaic
//     (opt-level > 0) the optimizer passes below, on Mosaic IR
//     --tuda-mosaic-canonicalize-verify (4) canonicalize, legalize what
//                                           libtpu rejects, check, verify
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

// The device-code optimizer (docs/optimizer.md). Level 0 keeps the lowering
// that matches Pallas op for op. Levels 1 and up rewrite the Mosaic kernel
// without changing any output bit; fastMath also allows rewrites that change
// rounding.
struct OptimizeOptions {
  int level = 0;
  bool fastMath = false;
  // VMEM one kernel may use (tuda-pack --vmem-limit-bytes); 0: the default.
  int64_t vmemLimitBytes = 0;
  // Grid steps to merge into one; 0: as many as pay, 1: none.
  int64_t mergeSteps = 0;
  // The wrapper supplies an alias independently of the C++ annotation.
  bool mayAlias = false;
};
// What libtpu allows a kernel on v4 and v5 unless the custom call says more.
inline constexpr int64_t kDefaultVmemLimitBytes = 16ll * 1024 * 1024;

struct ExtractTpuKernelsOptions {
  // Kernel to extract; may be empty when the module has exactly one kernel.
  std::string kernel;
  // Carry i1 loop flags and scf.if results as i32 (libtpu < 0.0.55, see
  // createMosaicCanonicalizeAndVerifyPass). Read by the pipeline builder.
  bool i1AsI32 = false;
  OptimizeOptions optimize;  // read by the pipeline builder
};

// Options of the tuda-to-mosaic pipeline.
struct TudaToMosaicPipelineOptions {
  // No name: the module's only kernel. One name: that kernel (the output is
  // its module, as before). Several names, or "*" for every kernel: one
  // nested module per kernel, each named after it.
  std::vector<std::string> kernels;
  // See ExtractTpuKernelsOptions::i1AsI32.
  bool i1AsI32 = false;
  OptimizeOptions optimize;
};

std::unique_ptr<mlir::Pass>
createExtractTpuKernelsPass(ExtractTpuKernelsOptions options = {});
// One nested module per kernel (all kernels for an empty list or "*").
std::unique_ptr<mlir::Pass>
createSplitTpuKernelsPass(llvm::ArrayRef<std::string> kernels = {});
std::unique_ptr<mlir::Pass> createConvertCIRToMosaicPass();
// Rewrites i8, i16, i64 and f64 scalars, fmax, copysign ... to what libtpu
// compiles; createMosaicCanonicalizeAndVerifyPass does it too.
std::unique_ptr<mlir::Pass> createMosaicLegalizePass();

// Optimizer passes. Each one works on a Mosaic kernel module (func + scf +
// arith + vector + memref + tpu) and leaves it valid on its own.
std::unique_ptr<mlir::Pass> createMosaicPeepholePass(bool fastMath = false);
std::unique_ptr<mlir::Pass> createMosaicLoopOptPass(int64_t vmemLimitBytes = 0,
                                                    bool fastMath = false);
std::unique_ptr<mlir::Pass> createMosaicTileWidenPass(bool fastMath = false,
                                                   int64_t vmemLimitBytes = 0);
std::unique_ptr<mlir::Pass> createMosaicAsyncDmaPass(int64_t vmemLimitBytes = 0);
std::unique_ptr<mlir::Pass>
createMosaicMergeStepsPass(int64_t steps = 0, int64_t vmemLimitBytes = 0);
// Adds the passes for `options` (nothing at level 0 without fastMath).
void addMosaicOptimizationPasses(mlir::OpPassManager &pm,
                                 const OptimizeOptions &options);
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
