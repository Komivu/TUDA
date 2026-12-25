// Shared by the optimizer passes (docs/optimizer.md).
#ifndef TUDA_LIB_TRANSFORMS_OPTUTIL_H
#define TUDA_LIB_TRANSFORMS_OPTUTIL_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseSet.h"

namespace tuda {

// The kernel argument or allocation a memref is a view of; null if unknown.
mlir::Value memrefRoot(mlir::Value memref);
// Whether two buffers (as memrefRoot gives them) may share memory.
bool mayAlias(mlir::Value rootA, mlir::Value rootB);
// The memref that a plain load reads or a plain store writes, or null.
mlir::Value loadedMemref(mlir::Operation *op);
mlir::Value storedMemref(mlir::Operation *op);

// VMEM a buffer takes, padded to whole tiles.
int64_t vmemBytes(mlir::MemRefType type);
// The most bytes of whole tiles that libtpu may have to keep on its stack in
// VMEM while it runs the block.
int64_t tileStackBytes(mlir::Block &block);

// Leave room for libtpu's own allocations.
inline constexpr int64_t kVmemReserveBytes = 2 << 20;
// Above this many registers wider rotations cost more VMEM but run no faster.
inline constexpr int64_t kWholeTileRegisters = 32;

// An index of the grid step that libtpu does not know, or null. It knows that of
// a dimension with one step.
mlir::Value gridIndex(mlir::func::FuncOp f);

// Whether libtpu keeps the resulting tile in one piece, in registers or VMEM,
// instead of computing it register by register along with what uses it: one that
// is rotated or put together from pieces that do not start at a register.
bool keepsTileWhole(mlir::Operation *op);

// Independent rotations may be scheduled all at once after unrolling.
bool dependsOnCarriedTile(mlir::Operation *op, mlir::scf::ForOp loop);
bool unrolledTilesFit(mlir::scf::ForOp loop, int64_t copies, int64_t limit);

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
// `hidden`: after hideStarts(loop).
bool mayChangeFloats(mlir::scf::ForOp loop, Iterations iterations,
                     mlir::Value decided = {}, bool hidden = false);
// Replaces float constants that a loop starts from (the 0 of a sum) by equal
// values that neither MLIR nor libtpu can fold, so that straight-line code
// computes the first iteration as the loop does. Possible in a kernel with a
// grid and for all constants but -0, denormals and NaNs.
bool canHideStarts(mlir::scf::ForOp loop);
void hideStarts(mlir::scf::ForOp loop);
// For moving ops in front of the loop they are in, after which the loop itself
// may go away.
bool mayChangeFloats(mlir::LoopLikeOpInterface from,
                     llvm::ArrayRef<mlir::Operation *> moved);

// The values that libtpu may know to be constants because a constant was stored
// where they are loaded from.
llvm::DenseSet<mlir::Value> storedConstants(mlir::func::FuncOp func);

} // namespace tuda

#endif // TUDA_LIB_TRANSFORMS_OPTUTIL_H
