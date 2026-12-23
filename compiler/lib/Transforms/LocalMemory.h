// Locals that MLIR's mem2reg cannot promote by itself: structs, arrays,
// closures, references and pointers to locals, constant tables. See
// LocalMemory.cpp.
#ifndef TUDA_LIB_TRANSFORMS_LOCALMEMORY_H
#define TUDA_LIB_TRANSFORMS_LOCALMEMORY_H

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "mlir/Support/LLVM.h"

namespace tuda {

// Splits aggregates into scalar slots, forwards pointers to their uses and
// promotes what becomes promotable. Loops still are cir.for / cir.while, so
// slots that a loop or branch assigns stay. Never fails: what it does not
// understand is left as it is.
void simplifyLocals(cir::FuncOp func);

// The same once the control flow is scf, to the end: loops that index a local
// array (or walk it with a pointer) and have a constant trip count are
// unrolled, any other run-time index or pointer becomes a chain of selects
// over the slots it can reach. Reports an error for what is left.
mlir::LogicalResult lowerLocals(cir::FuncOp func);

// Turns calls through a function pointer whose target is known into direct
// calls. Returns whether any was changed.
bool resolveIndirectCalls(cir::FuncOp func);

} // namespace tuda

#endif // TUDA_LIB_TRANSFORMS_LOCALMEMORY_H
