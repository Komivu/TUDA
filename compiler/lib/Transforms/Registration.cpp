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
};
} // namespace

void buildTudaToMosaicPipeline(OpPassManager &pm,
                               const ExtractTpuKernelsOptions &options) {
  pm.addPass(createExtractTpuKernelsPass(options));
  pm.addPass(createConvertCIRToMosaicPass());
  pm.addPass(createMosaicCanonicalizeAndVerifyPass(options.i1AsI32));
}

void buildTudaToMosaicPipeline(OpPassManager &pm,
                               const TudaToMosaicPipelineOptions &options) {
  const std::vector<std::string> &ks = options.kernels;
  if (ks.size() <= 1 && !(ks.size() == 1 && ks[0] == "*")) {
    buildTudaToMosaicPipeline(
        pm, ExtractTpuKernelsOptions{ks.empty() ? "" : ks[0], options.i1AsI32});
    return;
  }
  pm.addPass(createSplitTpuKernelsPass(ks));
  buildTudaToMosaicPipeline(pm.nest<ModuleOp>(),
                            ExtractTpuKernelsOptions{"", options.i1AsI32});
}

void registerTudaPasses() {
  registerPass([] { return createExtractTpuKernelsPass(); });
  registerPass([] { return createSplitTpuKernelsPass(); });
  registerPass([] { return createConvertCIRToMosaicPass(); });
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
                    o.i1AsI32});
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
