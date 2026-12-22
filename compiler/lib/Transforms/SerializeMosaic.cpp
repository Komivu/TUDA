// Mosaic serialization, as jax `_lower_mosaic_module_to_asm`
// (jax/_src/tpu_custom_call.py): clone, run
// `mosaic-serde{serialize=true target-version=N}` with unregistered dialects
// allowed, write MLIR bytecode with desired_version = 0.

#include "tuda/compiler/Passes.h"

#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/ToolOutputFile.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/transforms/serde.h"
#endif

using namespace mlir;

namespace tuda {

LogicalResult serializeMosaicModule(ModuleOp module, int targetVersion,
                                    llvm::raw_ostream &os) {
#ifndef TUDA_HAVE_MOSAIC
  (void)targetVersion;
  (void)os;
  return module.emitError("tpu-opt was built without the Mosaic dialect "
                          "(TudaMosaicTPU); mosaic-serde is unavailable");
#else
  // mosaic-serde needs a context that allows unregistered dialects (the
  // stable_mosaic.* ops are unregistered). That flag can't be flipped on a
  // context that is running passes multi-threaded, so serialize in a private,
  // single-threaded context with the same dialects: module -> bytecode ->
  // private context -> mosaic-serde -> bytecode v0.
  std::string buffer;
  {
    llvm::raw_string_ostream bs(buffer);
    if (failed(writeBytecodeToFile(module, bs)))
      return module.emitError("failed to snapshot module as bytecode");
  }
  MLIRContext ctx(module.getContext()->getDialectRegistry(),
                  MLIRContext::Threading::DISABLED);
  ctx.allowUnregisteredDialects(true);
  ctx.loadAllAvailableDialects();
  ParserConfig parserConfig(&ctx);
  OwningOpRef<ModuleOp> clone =
      parseSourceString<ModuleOp>(buffer, parserConfig, "mosaic-snapshot");
  if (!clone)
    return module.emitError("failed to reload module for serialization");
  PassManager pm(&ctx, ModuleOp::getOperationName());
  pm.enableVerifier(false); // stable_mosaic.* ops are unregistered
  pm.addPass(tpu::createMosaicSerdePass(
      tpu::MosaicSerdePassOptions{/*serialize=*/true, targetVersion}));
  if (failed(pm.run(*clone)))
    return module.emitError("mosaic-serde failed");
  BytecodeWriterConfig config;
  config.setDesiredBytecodeVersion(0);
  return writeBytecodeToFile(*clone, os, config);
#endif
}

namespace {

struct EmitMosaicBytecodePass
    : PassWrapper<EmitMosaicBytecodePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EmitMosaicBytecodePass)

  EmitMosaicBytecodePass() = default;
  EmitMosaicBytecodePass(const EmitMosaicBytecodePass &o) : PassWrapper(o) {}
  EmitMosaicBytecodePass(std::string out, int version) {
    output = out;
    targetVersion = version;
  }

  StringRef getArgument() const final { return "tuda-emit-mosaic-bytecode"; }
  StringRef getDescription() const final {
    return "Write the module, serialized with mosaic-serde, as MLIR bytecode "
           "(the tpu_custom_call body); the module itself is unchanged";
  }

  Option<std::string> output{*this, "output",
                             llvm::cl::desc("Output file ('-' = stdout)"),
                             llvm::cl::init("-")};
  Option<int> targetVersion{*this, "target-version",
                            llvm::cl::desc("Mosaic serialization version"),
                            llvm::cl::init(kDefaultMosaicVersion)};

  void runOnOperation() override {
    ModuleOp top = getOperation();
    // Several kernels in one run: a module of named kernel modules only.
    SmallVector<ModuleOp> subs;
    bool onlySubs = !top.getBody()->empty();
    for (Operation &op : *top.getBody()) {
      auto m = dyn_cast<ModuleOp>(op);
      if (m && m.getSymName())
        subs.push_back(m);
      else
        onlySubs = false;
    }
    if (!onlySubs) {
      if (failed(emit(top, output)))
        return signalPassFailure();
      markAllAnalysesPreserved();
      return;
    }
    StringRef out(output);
    if (subs.size() > 1 && !out.contains("%k")) {
      top.emitError("several kernels: the bytecode output name needs %k "
                    "(replaced by each kernel's name), e.g. %k.mosaic.bc");
      return signalPassFailure();
    }
    for (ModuleOp m : subs) {
      std::string path = output;
      for (size_t p; (p = path.find("%k")) != std::string::npos;)
        path.replace(p, 2, m.getSymName()->str());
      if (failed(emit(m, path)))
        return signalPassFailure();
    }
    markAllAnalysesPreserved();
  }

  LogicalResult emit(ModuleOp m, const std::string &path) {
    std::string err;
    auto file = openOutputFile(path, &err);
    if (!file)
      return m.emitError("cannot open ") << path << ": " << err;
    if (failed(serializeMosaicModule(m, targetVersion, file->os())))
      return failure();
    file->keep();
    return success();
  }

  static std::unique_ptr<llvm::ToolOutputFile>
  openOutputFile(StringRef path, std::string *err) {
    std::error_code ec;
    auto f = std::make_unique<llvm::ToolOutputFile>(path, ec,
                                                    llvm::sys::fs::OF_None);
    if (ec) {
      *err = ec.message();
      return nullptr;
    }
    return f;
  }
};

} // namespace

std::unique_ptr<Pass> createEmitMosaicBytecodePass(std::string output,
                                                   int targetVersion) {
  return std::make_unique<EmitMosaicBytecodePass>(std::move(output),
                                                  targetVersion);
}

} // namespace tuda
