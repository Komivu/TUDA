#ifndef TUDA_LIB_TRANSFORMS_LEGALIZE_H
#define TUDA_LIB_TRANSFORMS_LEGALIZE_H

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace tuda {

// Rewrites the operations that libtpu does not compile (Legalize.cpp). A
// function without any is left as it is; otherwise *changed is set.
mlir::LogicalResult legalizeForTpu(mlir::func::FuncOp f,
                                   bool *changed = nullptr);

// Gives loops that libtpu rejects for the layout of their start values others
// with the same bits (LoopStarts.cpp).
void fixLoopStarts(mlir::func::FuncOp f);

// Keeps libtpu from dropping stores that only a later iteration of their loop
// reads (LoopStores.cpp).
void keepLoopStores(mlir::func::FuncOp f);

} // namespace tuda

#endif // TUDA_LIB_TRANSFORMS_LEGALIZE_H
