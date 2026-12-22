// tpu-opt: mlir-opt for TUDA. Parses CIR (clang -fclangir -emit-cir) and
// Mosaic TPU MLIR, runs the TUDA passes (--tuda-to-mosaic) and, with
// --emit-mosaic-bytecode, writes the serialized kernel body for tuda-pack.
//
//   tpu-opt k.cir --tuda-to-mosaic -o k.mosaic.mlir \
//       --emit-mosaic-bytecode=k.mosaic.bc --mosaic-version=15
#include <string>
#include <vector>

#include "tuda/compiler/Passes.h"

#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"

// Declared only so they show up in --help; main() rewrites them into the
// tuda-emit-mosaic-bytecode pass, appended after all other passes.
static llvm::cl::opt<std::string> emitBytecodeHelp(
    "emit-mosaic-bytecode", llvm::cl::value_desc("file"),
    llvm::cl::desc("After the pipeline, write the mosaic-serde'd module as "
                   "MLIR bytecode (tpu_custom_call body) to <file>"));
static llvm::cl::opt<int> mosaicVersionHelp(
    "mosaic-version", llvm::cl::init(tuda::kDefaultMosaicVersion),
    llvm::cl::desc("Mosaic serialization target version for "
                   "--emit-mosaic-bytecode (default 15)"));

int main(int argc, char **argv) {
  std::vector<std::string> args;
  std::string bytecodeOut;
  std::string version = std::to_string(tuda::kDefaultMosaicVersion);
  for (int i = 0; i < argc; ++i) {
    llvm::StringRef a(argv[i]);
    if (a.consume_front("--emit-mosaic-bytecode=") ||
        a.consume_front("-emit-mosaic-bytecode="))
      bytecodeOut = a.str();
    else if (a.consume_front("--mosaic-version=") ||
             a.consume_front("-mosaic-version="))
      version = a.str();
    else
      args.push_back(argv[i]);
  }
#ifndef TUDA_HAVE_MOSAIC
  // Built without the Mosaic dialect: tpu ops and #tpu attributes can only
  // exist as opaque unregistered IR, so always allow it.
  args.push_back("--allow-unregistered-dialect");
#endif
  if (!bytecodeOut.empty())
    args.push_back("--tuda-emit-mosaic-bytecode=output=" + bytecodeOut +
                   " target-version=" + version);
  std::vector<char *> cargs;
  for (std::string &s : args)
    cargs.push_back(s.data());
  cargs.push_back(nullptr);

  mlir::DialectRegistry registry;
  tuda::registerTudaDialects(registry);
  tuda::registerTudaPasses();
  return mlir::asMainReturnCode(mlir::MlirOptMain(
      static_cast<int>(args.size()), cargs.data(),
      "TUDA tpu-opt: CIR -> Mosaic TPU\n", registry));
}
