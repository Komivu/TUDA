// Shared helpers for the TUDA passes: kernel annotation parsing, intrinsic
// recognition and VmemRef/SmemRef record decoding (docs/conventions.md §1).
#ifndef TUDA_LIB_TRANSFORMS_COMMON_H
#define TUDA_LIB_TRANSFORMS_COMMON_H

#include <optional>
#include <string>

#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

namespace tuda {

// Attributes that ExtractTpuKernelsPass puts on the kernel cir.func and that
// ConvertCIRToMosaicPass turns into Mosaic attributes.
inline constexpr llvm::StringLiteral kKernelAttr = "tuda.kernel";
// An index-map function (tuda::Window<Ref, &fn>) kept next to the kernel;
// ConvertCIRToMosaicPass turns it into the operand's transform_<k>.
inline constexpr llvm::StringLiteral kIndexMapFnAttr = "tuda.index_map_fn";
// On a nested module made by tuda-split-tpu-kernels: the kernel it holds.
inline constexpr llvm::StringLiteral kSplitKernelAttr = "tuda.kernel";
inline constexpr llvm::StringLiteral kGridAttr = "tuda.grid";
inline constexpr llvm::StringLiteral kSemanticsAttr = "tuda.dimension_semantics";
inline constexpr llvm::StringLiteral kIndexMapAttr = "tuda.index_map";
inline constexpr llvm::StringLiteral kCoreAttr = "tuda.core_type";
inline constexpr llvm::StringLiteral kScratchAttr = "tuda.scratch_operands";
inline constexpr llvm::StringLiteral kPrefetchAttr = "tuda.scalar_prefetch";
inline constexpr llvm::StringLiteral kSynchronousAttr = "tuda.synchronous";
// alias= was given: a result shares its buffer with an operand. Stays on the
// Mosaic kernel for the optimizer; MosaicCanonicalizeAndVerifyPass drops it.
inline constexpr llvm::StringLiteral kMayAliasAttr = "tuda.may_alias";
// Marks the scf.execute_region that ExtractTpuKernelsPass builds for a block
// holding tuda::intrin::scoped_alloc calls; ConvertCIRToMosaicPass turns it
// into tpu.region (Pallas run_scoped).
inline constexpr llvm::StringLiteral kRunScopedAttr = "tuda.run_scoped";

// One atom of an index_map entry: a grid id (dim >= 0) or a literal.
struct IndexAtom {
  int gridDim = -1; // 0..3 for i/j/k/l, -1 for a literal
  int64_t literal = 0;
  // >= 0: the atom is pN[...], element (gridDim or literal) of scalar-prefetch
  // operand N.
  int prefetch = -1;
  // Non-empty: the whole index map is this function (tuda::Window<Ref, &fn>),
  // the only atom of its entry. Its C++ name ("ns::fn") when decoded from the
  // type; ExtractTpuKernelsPass replaces it with the cir.func symbol.
  std::string fn;
};

// Parses one index_map atom (i|j|k|l, an integer, pN[i|..|integer]).
std::optional<IndexAtom> parseIndexAtom(llvm::StringRef atom);
// Its text form, as written in the annotation.
std::string printIndexAtom(const IndexAtom &a);

struct KernelSpec {
  // Empty for grid=none (Pallas grid=()): no iteration_bounds, no windows.
  llvm::SmallVector<int64_t> grid;
  llvm::SmallVector<std::string> semantics; // one per grid dim
  // Empty when the annotation has no index_map (then every block index is 0).
  llvm::SmallVector<llvm::SmallVector<IndexAtom>> indexMap;
  std::string core = "tc";
  // The last `scratch` kernel parameters are scratch buffers (Pallas
  // scratch_shapes): no index_map entry, no window_params entry.
  int64_t scratch = 0;
  // The first `prefetch` kernel parameters are scalar-prefetch SMEM refs
  // (Pallas PrefetchScalarGridSpec): no window, extra transform_* arguments.
  int64_t prefetch = 0;
  // Windowed operands (index_map order) with pipeline_mode = synchronous.
  llvm::SmallVector<int64_t> synchronous;
  // alias=I:O was given.
  bool mayAlias = false;
};

// The kernel annotation on a cir.func, or null.
cir::AnnotationAttr getKernelAnnotation(cir::FuncOp func);

// Parses the "key=value" strings of #cir.annotation<"tpu_global", [...]>.
mlir::FailureOr<KernelSpec> parseKernelAnnotation(cir::AnnotationAttr annot,
                                                  mlir::Operation *diagOp);

// Stores / reloads a KernelSpec as tuda.* attributes on an op.
void writeKernelSpec(mlir::Operation *op, const KernelSpec &spec);
mlir::FailureOr<KernelSpec> readKernelSpec(mlir::Operation *op);

enum class IntrinsicKind {
  Load,
  Store,
  StoreMasked,
  SLoad,
  SStore,
  Full,
  Iota,
  RowMax,
  RowSum,
  Broadcast,
  Transpose,
  Reshape,
  TraceStart,
  TraceStop,
  ProgramId,
  NumPrograms,
  Matmul,
  MatmulNT,
  Slice,
  At,
  DmaStart,
  DmaWait,
  SyncCopy,
  ScopedAlloc,
  EmptyRef,
  StridedLoad,
  StridedStore,
  Bitcast,
  RefBitcast,
  RefReshape,
  DeviceId,
  BarrierSemaphore,
  SemSignal,
  SemWait,
  RemoteDmaStart,
  RemoteDmaWait,
  RemoteDmaWaitSend,
  RemoteDmaWaitRecv,
  // Shape-preserving elementwise math, dispatched on the name (reciprocal,
  // rsqrt, erf, atan2, mulhi, is_finite, ...): every operand and the result
  // have one shape.
  MathUnary,
  Roll,
  Extract,
  Concatenate,
  Reduce,    // reduce_sum / reduce_max / reduce_min <D, M, N>
  ReduceAll, // reduce_*_all <M, N> to a scalar
  ArgReduce, // argmax / argmin <D, M, N>
  Gather,    // gather<D>(x, idx): tpu.dynamic_gather
  Element,   // element<R, C, M, N>(x): one scalar of a Tile
  Stack,     // stack<M, N>(xs...): jnp.stack + reshape to (K*M, N)
  BoolReduce, // reduce_and / reduce_or <D, M, N>(mask)
  TpuOp,      // one tpu dialect op by name (reduce_precision, prng, MXU
              // fifo, conv, trace_value, debug_print, ...)
  TopK,       // top_k_values / top_k_indices <K, M, N>(x)
  Unknown,
};

struct IntrinsicInfo {
  IntrinsicKind kind = IntrinsicKind::Unknown;
  std::string name;
  // Integer template arguments in mangling order (`Li<N>E` in the callee's
  // Itanium name): load/store/full -> {M, N}; program_id -> {D}; matmul ->
  // {M, K, N}.
  llvm::SmallVector<int64_t> templateInts;
  // Extra arguments of the "tpu_op:<name>" annotation (trace_start: the
  // message and the level).
  mlir::ArrayAttr annotationArgs;
};

// Recognizes an intrinsic declaration by its "tpu_op:<name>" annotation, or
// failing that, by the demangled prefix "tuda::intrin::<name>".
std::optional<IntrinsicInfo> getIntrinsic(cir::FuncOp callee);
// Same for the direct callee of a call (nullopt for non-intrinsics).
std::optional<IntrinsicInfo> getIntrinsicForCall(cir::CallOp call);
cir::FuncOp lookupCallee(cir::CallOp call);

// A decoded TUDA reference record: tuda::VmemRef<T, D...>, SmemRef<T, D...>,
// AnyRef<T, D...>, HbmRef<T, D...>, VmemSharedRef<T, D...>, DmaSem,
// DmaSemArray<N...>, Sem, SemArray<N...>.
enum class RefSpace { Vmem, Smem, Any, Hbm, Semaphore, VmemShared };
struct BlockRef {
  RefSpace space = RefSpace::Vmem;
  bool smem = false;          // space == Smem (kept for old callers)
  mlir::Type cirElementType;  // pointee of the ptr member (null: semaphore)
  llvm::SmallVector<int64_t> shape;
  // tuda::Window<Ref, Index...>: the index map written on the type (one atom
  // per dim, parsed from the record name). `mapError` holds the text of an
  // index that could not be decoded.
  bool mapped = false;
  llvm::SmallVector<IndexAtom> indexMap;
  std::string mapError;
  // tuda::Sem (a regular semaphore) rather than a DMA semaphore.
  bool regularSemaphore = false;
  bool isSemaphore() const { return space == RefSpace::Semaphore; }
  // Operands that Pallas gives no window (window_params entry {}).
  bool isUnwindowed() const {
    return space == RefSpace::Any || space == RefSpace::Hbm ||
           space == RefSpace::Semaphore || space == RefSpace::VmemShared;
  }
};
std::optional<BlockRef> decodeBlockRef(mlir::Type type);

// tuda::PackedTile<T, M, N> (a fp8 / int4 tile value): the element record
// (pointee of its ptr member) and the shape.
struct PackedTileInfo {
  mlir::Type cirElementType;
  llvm::SmallVector<int64_t> shape;
};
std::optional<PackedTileInfo> decodePackedTile(mlir::Type type);

// Fills spec.indexMap from tuda::Window parameter types when the annotation
// has no index_map= (errors when both are used, or a Window is not a windowed
// operand). Windowed operands without a Window get an all-zero map.
mlir::LogicalResult indexMapFromTypes(cir::FuncOp kernel, KernelSpec &spec);

// Mosaic minimum second-minor tile for an element bit width (8 for 32-bit,
// 16 for 16-bit, 32 for 8-bit), matching tuda::sublane_tile_v.
int64_t sublaneTile(unsigned bitWidth);

} // namespace tuda

#endif // TUDA_LIB_TRANSFORMS_COMMON_H
