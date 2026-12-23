// Shared by the optimizer passes (docs/optimizer.md).
#ifndef TUDA_LIB_TRANSFORMS_OPTUTIL_H
#define TUDA_LIB_TRANSFORMS_OPTUTIL_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/DenseSet.h"

namespace tuda {

// The kernel argument or allocation a memref is a view of; null if unknown.
mlir::Value memrefRoot(mlir::Value memref);
// Whether two buffers (as memrefRoot gives them) may share memory.
bool mayAlias(mlir::Value rootA, mlir::Value rootB);
// The memref that a plain load reads or a plain store writes, or null.
mlir::Value loadedMemref(mlir::Operation *op);
mlir::Value storedMemref(mlir::Operation *op);

// What becomes of the iterations of a loop.
enum class Iterations {
  Alone,    // each one is still an iteration of some loop
  Copies,   // several make up one iteration of a loop
  Straight, // some are straight-line code, next to what is around the loop
};

// Whether a rewrite may change result bits because it brings a float op
// together with a constant (or, for max and min, with its other operand)
// that a loop kept apart so far. Neither MLIR nor libtpu folds such ops the
// way the TPU computes them: the host rounds division, exp, ... differently
// and keeps denormals, which the TPU flushes to zero, and x + 0, x * 1,
// max(x, x) ... become x, denormals, -0 and NaN payloads included.
//
// For splitting, unrolling or unswitching (on the condition decided) a loop:
bool mayChangeFloats(mlir::scf::ForOp loop, Iterations iterations,
                     mlir::Value decided = {});
// For moving loads out of the loops they are in.
bool mayChangeFloats(mlir::func::FuncOp func,
                     llvm::ArrayRef<mlir::Operation *> movedLoads);

// The values that libtpu may know to be constants because a constant was stored
// where they are loaded from.
llvm::DenseSet<mlir::Value> storedConstants(mlir::func::FuncOp func);

} // namespace tuda

#endif // TUDA_LIB_TRANSFORMS_OPTUTIL_H
