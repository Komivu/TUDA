// Pass-2 component: CIRToMosaicTypeConverter + the Tile shape analysis it
// relies on.
//
//   tuda::VmemRef<T, D...> record  -> memref<D...xT, #tpu.memory_space<vmem>>
//   tuda::SmemRef / AnyRef / HbmRef -> same with smem / any / hbm
//   tuda::DmaSem[Array<N>]          -> memref<[N x]!tpu.dma_semaphore,
//                                      #tpu.memory_space<semaphore_mem>>
//   !cir.vector<M*N x T>           -> vector<MxNxT>  (context-aware: the 2-D
//                                     shape comes from TileShapeAnalysis)
//   !s32i / !u32i / ...            -> i32 / ... (signless)
//   !cir.bool -> i1, !cir.float -> f32, !cir.bf16 -> bf16, ...
#ifndef TUDA_LIB_TRANSFORMS_CIRTOMOSAICTYPECONVERTER_H
#define TUDA_LIB_TRANSFORMS_CIRTOMOSAICTYPECONVERTER_H

#include "Common.h"

#include "mlir/IR/Value.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

namespace tuda {

// Recovers the 2-D (M, N) shape of every flat !cir.vector<M*N x T> value.
// Seeds: the load/store/full/matmul intrinsics (whose template arguments and
// VmemRef records carry M and N). The shape then flows through elementwise
// CIR ops and scf.for / scf.if region arguments and results (union-find).
class TileShapeAnalysis {
public:
  // Fails (with a diagnostic) on conflicting shapes or Tiles whose shape
  // cannot be inferred.
  mlir::LogicalResult run(mlir::Operation *root);
  std::optional<llvm::SmallVector<int64_t, 2>> getShape(mlir::Value v) const;

private:
  mlir::Value find(mlir::Value v) const;
  void unite(mlir::Value a, mlir::Value b);
  mlir::LogicalResult seed(mlir::Value v, llvm::ArrayRef<int64_t> shape,
                           mlir::Operation *diagOp);

  mutable llvm::DenseMap<mlir::Value, mlir::Value> parent;
  llvm::DenseMap<mlir::Value, llvm::SmallVector<int64_t, 2>> shapes;
};

// Builds `#tpu.<text>` (e.g. "memory_space<vmem>"). With the real tpu dialect
// this is the typed attribute; without it (scratch builds) an opaque one,
// which needs --allow-unregistered-dialect. Null on failure.
mlir::Attribute getTpuAttr(mlir::MLIRContext *ctx, llvm::StringRef text);

class CIRToMosaicTypeConverter : public mlir::TypeConverter {
public:
  CIRToMosaicTypeConverter(mlir::MLIRContext *ctx,
                           const TileShapeAnalysis &shapes);

  // Element type mapping (CIR scalar -> builtin), null if unsupported.
  static mlir::Type convertScalar(mlir::Type t);
  // memref type of a decoded TUDA reference, null if unsupported.
  static mlir::Type convertRef(mlir::MLIRContext *ctx, const BlockRef &ref);

  // True if a vector compare result is only used as a vec.ternary condition
  // and can therefore stay an i1 mask instead of C's -1/0 int vector.
  static bool isMaskOnly(mlir::Value v);

private:
  const TileShapeAnalysis &shapes;
};

} // namespace tuda

#endif
