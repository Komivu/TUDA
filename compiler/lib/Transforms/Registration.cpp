#include "tuda/compiler/Passes.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#include "xla/mosaic/dialect/tpu/transforms/serde.h"
#endif

using namespace mlir;

namespace tuda {

namespace {
struct TudaToMosaicOptions : PassPipelineOptions<TudaToMosaicOptions> {
  ListOption<std::string> kernel{
      *this, "kernel",
      llvm::cl::desc("Kernel to compile (needed when the module has several); "
                     "several names (kernel=a,b) or kernel=* compile those "
                     "kernels into one nested module each")};
  Option<bool> i1AsI32{
      *this, "i1-as-i32",
      llvm::cl::desc("Carry i1 loop flags and scf.if results as i32 (for "
                     "libtpu < 0.0.55)"),
      llvm::cl::init(false)};
  Option<int> optLevel{
      *this, "opt-level",
      llvm::cl::desc("Device-code optimization level (0: the Pallas-equivalent "
                     "lowering; 1 and up: bit-exact rewrites)"),
      llvm::cl::init(0)};
  Option<bool> fastMath{
      *this, "fast-math",
      llvm::cl::desc("Also allow rewrites that change rounding"),
      llvm::cl::init(false)};
  Option<bool> mayAlias{
      *this, "may-alias",
      llvm::cl::desc("The custom call wrapper ties an input to a result"),
      llvm::cl::init(false)};
  Option<int64_t> mergeSteps{
      *this, "merge-steps",
      llvm::cl::desc("Grid steps to merge into one (0: as many as pay)"),
      llvm::cl::init(0)};
  Option<int64_t> vmemLimitBytes{
      *this, "vmem-limit-bytes",
      llvm::cl::desc("VMEM the kernel may use, as given to tuda-pack"),
      llvm::cl::init(0)};
};
} // namespace

void addMosaicOptimizationPasses(OpPassManager &pm,
                                 const OptimizeOptions &options) {
  if (options.level <= 0 && !options.fastMath)
    return;
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  pm.addPass(createMosaicLegalizePass());
  pm.addPass(createMosaicPeepholePass(options.fastMath));
  if (options.level <= 0)
    return;
  pm.addPass(createMosaicMergeStepsPass(options.mergeSteps, options.vmemLimitBytes));
  pm.addPass(createMosaicAsyncDmaPass(options.vmemLimitBytes));
  pm.addPass(createMosaicTileWidenPass(options.fastMath, options.vmemLimitBytes));
  pm.addPass(createMosaicLoopOptPass(options.vmemLimitBytes, options.fastMath));
  // The rewrites above may leave what libtpu does not compile.
  pm.addPass(createMosaicLegalizePass());
}

void buildTudaToMosaicPipeline(OpPassManager &pm,
                               const ExtractTpuKernelsOptions &options) {
  pm.addPass(createExtractTpuKernelsPass(options));
  pm.addPass(createConvertCIRToMosaicPass());
  addMosaicOptimizationPasses(pm, options.optimize);
  pm.addPass(createMosaicCanonicalizeAndVerifyPass(options.i1AsI32));
}

void buildTudaToMosaicPipeline(OpPassManager &pm,
                               const TudaToMosaicPipelineOptions &options) {
  const std::vector<std::string> &ks = options.kernels;
  if (ks.size() <= 1 && !(ks.size() == 1 && ks[0] == "*")) {
    buildTudaToMosaicPipeline(
        pm, ExtractTpuKernelsOptions{ks.empty() ? "" : ks[0], options.i1AsI32,
                                     options.optimize});
    return;
  }
  pm.addPass(createSplitTpuKernelsPass(ks));
  buildTudaToMosaicPipeline(pm.nest<ModuleOp>(),
                            ExtractTpuKernelsOptions{"", options.i1AsI32,
                                                     options.optimize});
}

void registerTudaPasses() {
  registerPass([] { return createCanonicalizerPass(); }); // for the lit tests
  registerPass([] { return createExtractTpuKernelsPass(); });
  registerPass([] { return createSplitTpuKernelsPass(); });
  registerPass([] { return createConvertCIRToMosaicPass(); });
  registerPass([] { return createMosaicLegalizePass(); });
  registerPass([] { return createMosaicPeepholePass(); });
  registerPass([] { return createMosaicLoopOptPass(); });
  registerPass([] { return createMosaicTileWidenPass(); });
  registerPass([] { return createMosaicMergeStepsPass(); });
  registerPass([] { return createMosaicAsyncDmaPass(); });
  registerPass([] { return createMosaicCanonicalizeAndVerifyPass(); });
  registerPass([] {
    return createEmitMosaicBytecodePass("-", kDefaultMosaicVersion);
  });
  PassPipelineRegistration<TudaToMosaicOptions>(
      "tuda-to-mosaic",
      "CIR -> Mosaic TPU: extract-tpu-kernels, convert-cir-to-mosaic, "
      "mosaic-canonicalize-verify",
      [](OpPassManager &pm, const TudaToMosaicOptions &o) {
        buildTudaToMosaicPipeline(
            pm, TudaToMosaicPipelineOptions{
                    std::vector<std::string>(o.kernel.begin(), o.kernel.end()),
                    o.i1AsI32,
                    OptimizeOptions{o.optLevel, o.fastMath,
                                    o.vmemLimitBytes, o.mergeSteps, o.mayAlias}});
      });
#ifdef TUDA_HAVE_MOSAIC
  tpu::registerMosaicSerdePass();
#endif
}

void registerTudaDialects(DialectRegistry &registry) {
  // DLTI + LLVM: the CIR module carries a dlti.dl_spec keyed by !llvm types.
  registry.insert<cir::CIRDialect, DLTIDialect, LLVM::LLVMDialect,
                  func::FuncDialect, arith::ArithDialect,
                  math::MathDialect, memref::MemRefDialect, scf::SCFDialect,
                  ub::UBDialect, vector::VectorDialect>();
#ifdef TUDA_HAVE_MOSAIC
  registry.insert<tpu::TPUDialect>();
#endif
}

} // namespace tuda
