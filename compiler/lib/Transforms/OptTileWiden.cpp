// --tuda-mosaic-tile-widen: fits the tiles that loops work on to the vector
// register file (32 registers of 8x128 32-bit words on v5e), both ways.
//
//   widen   a counted loop over C-row chunks becomes one pass over all rows,
//           or a loop over larger chunks when its body carries tiles
//   unroll  a short loop that carries tiles larger than the register file
//           becomes straight-line code
//   strip   a longer one gets a loop over row (or column) chunks around it,
//           together with the loads that feed it and the stores after it
//
// libtpu evaluates straight-line elementwise code register by register however
// large the tile is, but keeps a tile that crosses a loop back edge whole, in
// registers or spilled to VMEM. Rotations and unaligned concatenations
// also keep entire tiles live, even in straight-line code.
//
// All three rest on one analysis (ChunkAnalysis): along one dim of every
// vector, row r of a result depends on row r of the operands only. Then the
// rows can be computed in any grouping without changing a bit. Whatever the
// analysis does not know (DMAs, semaphores, trace scopes, matmuls,
// transposes, reductions over the chunked dim, ...) keeps the loop as it is.
#include "OptUtil.h"
#include "tuda/compiler/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/SetVector.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {
namespace {

#ifdef TUDA_HAVE_MOSAIC

// ------------------------------------------------------------------ costs
//
// Measured on a v5e-1 (libtpu 0.0.55, test/tpu/optimizer/widen.cpp). The time
// of a loop that carries tiles depends on
//   pressure = 2 * carried + invariant   (in vector registers)
// where invariant counts the tiles defined outside the loop that are used in
// it or live across it. Up to about 48 the tiles stay in registers and larger
// chunks only save loop overhead; at 64 it is a draw; above 100 a chunk is no
// better than the whole tile.
constexpr int64_t kFitPressure = 48;
constexpr int64_t kMaxPressure = 64;
// A loop is unrolled fully up to this many tile ops, and this many tile ops
// times registers (100k compile in about 3 s).
constexpr int64_t kUnrollTrips = 64;
constexpr int64_t kUnrollOps = 512;
constexpr int64_t kUnrollWork = 100000;

// A row loop costs 10 to 20 cycles per iteration: with chunks of 64 registers
// one pass is 6% faster, with 128 it is 2%, and a very large tile can also
// be slower (the quantization loop of the W8A8 GEMM: 2% of the whole kernel).
constexpr int64_t kLargeChunk = 128;

constexpr int64_t kLanes = 128;

// Rows of one full register for an element type (8 for f32, 16 for bf16).
int64_t registerRows(Type element) {
  unsigned bits = element.isIntOrFloat() ? element.getIntOrFloatBitWidth() : 32;
  return bits >= 32 ? 8 : 8 * (32 / std::max(bits, 4u));
}

// Vector registers a value takes, with dim `dim` (if >= 0) resized to `size`.
// Masks have registers of their own.
int64_t registersOf(Type type, int dim = -1, int64_t size = 0) {
  auto vt = dyn_cast<VectorType>(type);
  if (!vt || vt.getElementType().isInteger(1))
    return 0;
  SmallVector<int64_t> s(vt.getShape());
  if (dim >= 0)
    s[dim] = size;
  int64_t n = llvm::divideCeil(s.back(), kLanes);
  if (s.size() >= 2)
    n *= llvm::divideCeil(s[s.size() - 2], registerRows(vt.getElementType()));
  for (int64_t d : ArrayRef<int64_t>(s).drop_back(std::min<size_t>(s.size(), 2)))
    n *= d;
  return n;
}

VectorType resized(VectorType vt, int dim, int64_t size) {
  SmallVector<int64_t> s(vt.getShape());
  s[dim] = size;
  return VectorType::get(s, vt.getElementType());
}

// ------------------------------------------------- index arithmetic, accesses

// Offsets are computed in 32 bits, and those of accesses that run are in
// bounds. So numbers modulo 2^32, taken as signed, give the right distances.
int64_t wrap(int64_t v) { return static_cast<int32_t>(static_cast<uint32_t>(v)); }

// c + sum of value * coefficient, modulo 2^32.
struct Affine {
  int64_t c = 0;
  SmallVector<std::pair<Value, int64_t>, 2> terms;

  void add(const Affine &o, int64_t scale) {
    scale = wrap(scale);
    c = wrap(c + o.c * scale);
    for (auto [v, k] : o.terms)
      addTerm(v, k * scale);
  }
  void addTerm(Value v, int64_t k) {
    k = wrap(k);
    for (auto &t : terms)
      if (t.first == v) {
        t.second = wrap(t.second + k);
        if (t.second == 0)
          terms.erase(&t);
        return;
      }
    if (k)
      terms.push_back({v, k});
  }
  int64_t coefficient(Value v) const {
    for (auto &t : terms)
      if (t.first == v)
        return t.second;
    return 0;
  }
};

bool isIndexLike(Type t) {
  return t.isIndex() || t.isInteger(32) || t.isInteger(64);
}

Affine affineOf(Value v, DenseMap<Value, Affine> &seen, int depth) {
  Affine a;
  APInt k;
  if (matchPattern(v, m_ConstantInt(&k))) {
    a.c = wrap(k.getSExtValue());
    return a;
  }
  if (auto it = seen.find(v); it != seen.end())
    return it->second;
  Operation *def = depth < 64 ? v.getDefiningOp() : nullptr;
  auto of = [&](Value x) { return affineOf(x, seen, depth + 1); };
  if (auto op = dyn_cast_or_null<arith::IndexCastOp>(def);
      op && isIndexLike(op.getIn().getType())) {
    a = of(op.getIn());
  } else if (auto op = dyn_cast_or_null<arith::AddIOp>(def)) {
    a = of(op.getLhs());
    a.add(of(op.getRhs()), 1);
  } else if (auto op = dyn_cast_or_null<arith::SubIOp>(def)) {
    a = of(op.getLhs());
    a.add(of(op.getRhs()), -1);
  } else if (auto op = dyn_cast_or_null<arith::MulIOp>(def);
             op && matchPattern(op.getRhs(), m_ConstantInt(&k))) {
    a.add(of(op.getLhs()), k.getSExtValue());
  } else if (op && matchPattern(op.getLhs(), m_ConstantInt(&k))) {
    a.add(of(op.getRhs()), k.getSExtValue());
  } else if (auto op = dyn_cast_or_null<arith::ShLIOp>(def);
             op && matchPattern(op.getRhs(), m_ConstantInt(&k)) && k.ult(31)) {
    a.add(of(op.getLhs()), int64_t(1) << k.getZExtValue());
  } else {
    a.addTerm(v, 1);
  }
  seen[v] = a;
  return a;
}

Affine affineOf(Value v) {
  DenseMap<Value, Affine> seen; // values may be used twice at every step
  return affineOf(v, seen, 0);
}

// The index value of an affine expression; `map` gives the value to use for
// each term.
Value emitAffine(OpBuilder &b, Location loc, const Affine &a,
                 function_ref<Value(Value)> map) {
  Value sum;
  for (auto [v, k] : a.terms) {
    Value t = map(v);
    if (!t.getType().isIndex())
      t = b.createOrFold<arith::IndexCastOp>(loc, b.getIndexType(), t);
    if (k != 1)
      t = b.createOrFold<arith::MulIOp>(
          loc, t, arith::ConstantIndexOp::create(b, loc, k));
    sum = sum ? b.createOrFold<arith::AddIOp>(loc, sum, t) : t;
  }
  if (!sum)
    return arith::ConstantIndexOp::create(b, loc, a.c);
  if (a.c)
    sum = b.createOrFold<arith::AddIOp>(
        loc, sum, arith::ConstantIndexOp::create(b, loc, a.c));
  return sum;
}

bool isVmem(Type t) {
  auto mt = dyn_cast<MemRefType>(t);
  auto space =
      mt ? dyn_cast_or_null<tpu::MemorySpaceAttr>(mt.getMemorySpace()) : nullptr;
  return space && space.getValue() == tpu::MemorySpace::kVmem;
}

// Reads a scalar that no vector store can write.
bool isSmemLoad(Operation *op) {
  auto load = dyn_cast<memref::LoadOp>(op);
  return load && !isVmem(load.getMemRefType());
}

// The buffer a memref is a view of: a kernel operand or an alloca. Distinct
// ones never overlap (each windowed operand has VMEM of its own, also when
// two of them read one HBM array). Null when unknown.
Value rootOf(Value m) {
  while (true) {
    if (auto arg = dyn_cast<BlockArgument>(m))
      return isa<func::FuncOp>(arg.getOwner()->getParentOp()) ? m : Value();
    Operation *def = m.getDefiningOp();
    if (isa<memref::AllocaOp>(def))
      return m;
    auto view = dyn_cast<ViewLikeOpInterface>(def);
    if (!view)
      return {};
    m = view.getViewSource();
  }
}

// One vector load or store, with slices and squeezes folded into the indices.
struct Access {
  Operation *op = nullptr;
  bool write = false;
  Value memref;               // operand of op
  SmallVector<Value> indices; // operands of op
  VectorType type;
  Value base;                // memref without its slices
  SmallVector<Affine> index; // per dim of base
  SmallVector<int64_t> size; // per dim of base
  SmallVector<int> vecDim;   // per dim of base: the vector's dim or -1
  // How it follows the chunks; dim -1: it does not (the same place for all).
  int dim = -1;         // dim of base that advances from chunk to chunk
  bool stacked = false; // one index per chunk, whose rows are all of dim + 1
};

std::optional<Access> accessOf(Operation *op) {
  Access a;
  a.op = op;
  if (auto load = dyn_cast<vector::LoadOp>(op)) {
    a.memref = load.getBase();
    a.indices.assign(load.getIndices().begin(), load.getIndices().end());
    a.type = load.getVectorType();
  } else if (auto store = dyn_cast<vector::StoreOp>(op)) {
    a.write = true;
    a.memref = store.getBase();
    a.indices.assign(store.getIndices().begin(), store.getIndices().end());
    a.type = store.getVectorType();
  } else if (auto store = dyn_cast<tpu::VectorStoreOp>(op)) {
    if (!store.getStrides().empty() || store.getAdd())
      return std::nullopt;
    a.write = true;
    a.memref = store.getBase();
    a.indices.assign(store.getIndices().begin(), store.getIndices().end());
    a.type = cast<VectorType>(store.getValueToStore().getType());
  } else {
    return std::nullopt;
  }
  auto mt = cast<MemRefType>(a.memref.getType());
  if (!isVmem(mt) || !mt.hasStaticShape() || !mt.getLayout().isIdentity() ||
      mt.getElementType() != a.type.getElementType() ||
      a.type.getRank() > mt.getRank() || a.type.isScalable())
    return std::nullopt;
  int lead = mt.getRank() - a.type.getRank();
  for (int i = 0; i < mt.getRank(); ++i) {
    a.index.push_back(affineOf(a.indices[i]));
    a.vecDim.push_back(i - lead >= 0 ? i - lead : -1);
    a.size.push_back(i - lead >= 0 ? a.type.getDimSize(i - lead) : 1);
  }
  a.base = a.memref;
  while (Operation *def = a.base.getDefiningOp()) {
    if (auto slice = dyn_cast<tpu::MemRefSliceOp>(def)) {
      auto st = cast<MemRefType>(slice.getMemRef().getType());
      if (!slice.getDynamicSizes().empty() || !st.hasStaticShape() ||
          !st.getLayout().isIdentity())
        break;
      for (auto [i, off] : llvm::enumerate(slice.getBaseIdx()))
        a.index[i].add(affineOf(off), 1);
      a.base = slice.getMemRef();
    } else if (auto squeeze = dyn_cast<tpu::MemRefSqueezeOp>(def)) {
      auto st = cast<MemRefType>(squeeze.getInput().getType());
      auto rt = cast<MemRefType>(squeeze.getType());
      if (!st.hasStaticShape() || !st.getLayout().isIdentity())
        break;
      SmallVector<Affine> index;
      SmallVector<int64_t> size;
      SmallVector<int> vecDim;
      int r = 0;
      for (int64_t d : st.getShape()) {
        if (r < rt.getRank() && rt.getDimSize(r) == d) {
          index.push_back(a.index[r]);
          size.push_back(a.size[r]);
          vecDim.push_back(a.vecDim[r]);
          ++r;
        } else {
          index.push_back(Affine());
          size.push_back(1);
          vecDim.push_back(-1);
        }
      }
      if (r != rt.getRank())
        break;
      a.index = index;
      a.size = size;
      a.vecDim = vecDim;
      a.base = squeeze.getInput();
    } else {
      break;
    }
  }
  return a;
}

// ------------------------------------------------------------ op semantics

bool isSplatConstant(Operation *op) {
  auto c = dyn_cast<arith::ConstantOp>(op);
  return c && isa<SplatElementsAttr>(c.getValue());
}

// For a pure op with vector results of one shape: which dim of each vector
// operand is which dim of the result.
struct DimRule {
  // Per operand, per operand dim: the result dim whose element r depends on
  // element r of that operand dim only; -1 when there is none. Empty for
  // scalars.
  SmallVector<SmallVector<int, 3>, 3> map;
  // Result dims along which the op itself repeats one value.
  uint32_t repeats = 0;
};

uint32_t allDims(int64_t rank) { return (1u << rank) - 1; }

std::optional<DimRule> dimRule(Operation *op) {
  if (op->getNumResults() == 0 || op->getNumRegions() != 0 ||
      !isMemoryEffectFree(op))
    return std::nullopt;
  auto rt = dyn_cast<VectorType>(op->getResult(0).getType());
  if (!rt || rt.isScalable() || rt.getRank() == 0 || rt.getRank() > 8)
    return std::nullopt;
  DimRule rule;
  rule.map.resize(op->getNumOperands());
  auto identity = [&](unsigned k, int except = -1) {
    auto vt = cast<VectorType>(op->getOperand(k).getType());
    for (int i = 0; i < vt.getRank(); ++i)
      rule.map[k].push_back(i == except ? -1 : i);
  };
  if (isSplatConstant(op)) {
    rule.repeats = allDims(rt.getRank());
    return rule;
  }
  if (OpTrait::hasElementwiseMappableTraits(op) || isa<tpu::BitcastOp>(op)) {
    for (Type t : op->getResultTypes())
      if (!isa<VectorType>(t) || cast<VectorType>(t).getShape() != rt.getShape())
        return std::nullopt;
    for (auto [k, v] : llvm::enumerate(op->getOperands()))
      if (auto vt = dyn_cast<VectorType>(v.getType())) {
        if (vt.getShape() != rt.getShape())
          return std::nullopt;
        identity(k);
      } else if (isa<ShapedType>(v.getType())) {
        return std::nullopt;
      }
    return rule;
  }
  if (op->getNumResults() != 1)
    return std::nullopt;
  if (auto bc = dyn_cast<vector::BroadcastOp>(op)) {
    auto st = dyn_cast<VectorType>(bc.getSourceType());
    int lead = rt.getRank() - (st ? st.getRank() : 0);
    rule.repeats = allDims(lead);
    if (st)
      for (int i = 0; i < st.getRank(); ++i) {
        bool same = st.getDimSize(i) == rt.getDimSize(i + lead);
        rule.map[0].push_back(same ? i + lead : -1);
        if (!same)
          rule.repeats |= 1u << (i + lead);
      }
    return rule;
  }
  if (auto cast_ = dyn_cast<vector::ShapeCastOp>(op)) {
    // Dim i of the source is dim j of the result when as many elements come
    // before both. Unit dims can match several: take the one as far from the
    // end.
    VectorType st = cast_.getSourceVectorType();
    int64_t before = 1;
    for (int i = 0; i < st.getRank(); ++i) {
      int found = -1;
      int64_t pre = 1;
      for (int j = 0; j < rt.getRank(); ++j) {
        if (pre == before && rt.getDimSize(j) == st.getDimSize(i) &&
            (found < 0 || rt.getRank() - j == st.getRank() - i))
          found = j;
        pre *= rt.getDimSize(j);
      }
      rule.map[0].push_back(found);
      before *= st.getDimSize(i);
    }
    return rule;
  }
  if (auto red = dyn_cast<vector::MultiDimReductionOp>(op)) {
    // Over the other dims only: each row is reduced on its own.
    int j = 0;
    for (int i = 0; i < red.getSourceVectorType().getRank(); ++i)
      rule.map[0].push_back(red.isReducedDim(i) ? -1 : j++);
    identity(1);
    return rule;
  }
  if (auto ex = dyn_cast<vector::ExtractStridedSliceOp>(op)) {
    VectorType st = ex.getSourceVectorType();
    if (ex.hasNonUnitStrides())
      return std::nullopt;
    for (int i = 0; i < st.getRank(); ++i)
      rule.map[0].push_back(st.getDimSize(i) == rt.getDimSize(i) ? i : -1);
    return rule;
  }
  if (auto cc = dyn_cast<tpu::ConcatenateOp>(op)) {
    for (unsigned k = 0; k < op->getNumOperands(); ++k)
      identity(k, cc.getDimension());
    return rule;
  }
  if (auto rot = dyn_cast<tpu::DynamicRotateOp>(op)) {
    if (rot.getStride() || rot.getStrideDimension())
      return std::nullopt;
    identity(0, rot.getDimension());
    return rule;
  }
  if (auto iota = dyn_cast<tpu::IotaOp>(op)) {
    rule.repeats = allDims(rt.getRank());
    for (int32_t d : iota.getDimensions())
      rule.repeats &= ~(1u << d);
    return rule;
  }
  return std::nullopt;
}

// ---------------------------------------------------------------- analysis

// How a value depends on the chunk being computed.
struct Kind {
  enum K {
    Same,   // the same for every chunk; along the dims in `repeats` it holds
            // one value and so can be made in any size
    Chunk,  // a vector whose dim `dim` is this chunk's rows
    Offset, // a scalar (or memref) computed from the chunk loop's iv
  } k = Same;
  uint32_t repeats = 0;
  int dim = -1;

  static Kind same(uint32_t repeats = 0) { return {Same, repeats, -1}; }
  static Kind chunk(int dim) { return {Chunk, 0, dim}; }
  static Kind offset() { return {Offset, 0, -1}; }
  bool operator==(const Kind &o) const {
    return k == o.k && repeats == o.repeats && dim == o.dim;
  }
};

// Classifies the values of a list of ops that are to run chunk by chunk.
// Either the chunks are the iterations of a loop with induction variable iv
// (widen), or iv is null and a chunk is a part of dim `axis` (counted from
// the end: 1 lanes, 2 rows) of tiles with `extent` elements there (strip).
struct ChunkAnalysis {
  Value iv;
  int64_t start = 0, step = 0;
  int64_t chunks = 0; // iterations of the iv loop
  int64_t extent = 0; // rows per chunk (widen), of all chunks (strip)
  int axis = 0;

  DenseMap<Value, Kind> kinds;
  SmallVector<Access, 0> accesses;
  DenseMap<Operation *, unsigned> accessIndex;
  // Same values that are needed with another number of rows, with the dim.
  llvm::SetVector<std::pair<Value, int>> demanded;
  DenseMap<Value, int> forced; // loop-carried values to carry in chunks
  DenseSet<Operation *> inside; // every op of the segment, nested ones too

  LogicalResult run(ArrayRef<Operation *> ops) {
    for (Operation *op : ops)
      op->walk([&](Operation *o) { inside.insert(o); });
    if (iv && failed(findExtent(ops)))
      return failure();
    for (int round = 0; round < 8; ++round) {
      kinds.clear();
      accesses.clear();
      accessIndex.clear();
      demanded.clear();
      if (iv)
        kinds[iv] = Kind::offset();
      for (Operation *op : ops)
        if (failed(visit(op)))
          return failure();
      size_t before = forced.size();
      for (Operation *op : ops)
        if (op->walk([&](Operation *o) {
                return failed(demandOperands(o)) ? WalkResult::interrupt()
                                                 : WalkResult::advance();
              }).wasInterrupted())
          return failure();
      if (forced.size() == before)
        return success();
    }
    return failure();
  }

  Kind kindOf(Value v) {
    auto it = kinds.find(v);
    if (it != kinds.end())
      return it->second;
    Kind k = Kind::same(unitDims(v));
    // Values from outside: constants and broadcasts can be made in any size.
    if (Operation *def = v.getDefiningOp(); def && !inside.contains(def))
      if (std::optional<DimRule> rule = dimRule(def))
        if (FailureOr<Kind> r = apply(def, *rule); succeeded(r))
          k = *r;
    kinds[v] = k;
    return k;
  }

  static uint32_t unitDims(Value v) {
    uint32_t m = 0;
    if (auto vt = dyn_cast<VectorType>(v.getType()))
      for (int i = 0; i < vt.getRank(); ++i)
        m |= uint32_t(vt.getDimSize(i) == 1) << i;
    return m;
  }

  // Whether two accesses to one buffer, at least one a store, never touch the
  // same element from two different chunks.
  bool independent(const Access &a, const Access &b) {
    Value ra = rootOf(a.memref), rb = rootOf(b.memref);
    if (!ra || !rb)
      return false;
    if (ra != rb)
      return true;
    if (a.base != b.base)
      return false;
    for (const Access *x : {&a, &b})
      for (const Affine &i : x->index)
        for (auto [v, k] : i.terms)
          if (v != iv && !outside(v))
            return false; // moves within a chunk too
    if (a.dim >= 0 && a.dim == b.dim && a.stacked == b.stacked) {
      Affine d = a.index[a.dim];
      d.add(b.index[a.dim], -1);
      if (d.terms.empty() && d.c == 0)
        return true;
    }
    // Apart in some dim for all chunks?
    for (size_t i = 0; i < a.index.size(); ++i) {
      Affine d = b.index[i];
      d.add(a.index[i], -1);
      if (iv) { // the distance at the first chunk; the spans cover them all
        int64_t k = d.coefficient(iv);
        d.addTerm(iv, -k);
        d.c = wrap(d.c + k * start);
      }
      auto span = [&](const Access &x) {
        return x.size[i] * (iv && x.dim == int(i) ? chunks : 1);
      };
      if (d.terms.empty() && (d.c >= span(a) || -d.c >= span(b)))
        return true;
    }
    return false;
  }
  bool outside(Value v) {
    if (Operation *def = v.getDefiningOp())
      return !inside.contains(def);
    return !inside.contains(cast<BlockArgument>(v).getOwner()->getParentOp());
  }

  LogicalResult checkDependences() {
    for (size_t i = 0; i < accesses.size(); ++i)
      for (size_t j = i; j < accesses.size(); ++j) {
        const Access &a = accesses[i], &b = accesses[j];
        if ((a.write || b.write) && !independent(a, b))
          return failure();
      }
    return success();
  }

private:
  // The chunk size of the iv loop: the rows each access advances by.
  LogicalResult findExtent(ArrayRef<Operation *> ops) {
    auto check = [&](Operation *op) {
      std::optional<Access> a = accessOf(op);
      if (!a || failed(placeInLoop(*a)))
        return WalkResult::advance(); // visit() refuses it
      if (a->dim < 0)
        return WalkResult::advance();
      int64_t e = a->size[a->dim + (a->stacked ? 1 : 0)];
      if (extent && extent != e)
        return WalkResult::interrupt();
      extent = e;
      return WalkResult::advance();
    };
    for (Operation *op : ops)
      if (op->walk(check).wasInterrupted())
        return failure();
    return success(extent != 0);
  }

  // Finds the dim in which an access follows the iv, by exactly its size.
  LogicalResult placeInLoop(Access &a) {
    for (size_t i = 0; i < a.index.size(); ++i) {
      int64_t c = a.index[i].coefficient(iv);
      if (c == 0)
        continue;
      if (a.dim >= 0)
        return failure();
      a.dim = i;
      int64_t advance = wrap(c * step);
      auto mt = cast<MemRefType>(a.base.getType());
      int rank = mt.getRank();
      if (advance == a.size[i] && a.vecDim[i] >= 0 && int(i) >= rank - 2)
        continue;
      // One index of a leading dim per chunk, and all of the rows below it.
      if (advance == 1 && a.size[i] == 1 && int(i) == rank - 3 &&
          a.vecDim[i + 1] >= 0 && a.size[i + 1] == mt.getDimSize(i + 1) &&
          a.size[i + 1] % registerRows(a.type.getElementType()) == 0) {
        a.stacked = true;
        continue;
      }
      return failure();
    }
    return success();
  }

  LogicalResult place(Access &a) {
    if (iv) {
      // iv may appear only where affineOf sees it.
      for (const Affine &i : a.index)
        for (auto [v, k] : i.terms)
          if (v != iv && kindOf(v).k != Kind::Same)
            return failure();
      if (kindOf(a.base).k == Kind::Offset)
        return failure();
      return placeInLoop(a);
    }
    int d = a.type.getRank() - axis;
    if (d < 0 || a.type.getDimSize(d) != extent)
      return success();
    for (size_t i = 0; i < a.vecDim.size(); ++i)
      if (a.vecDim[i] == d)
        a.dim = i;
    return success(a.dim >= 0);
  }

  static int chunkVecDim(const Access &a) {
    return a.vecDim[a.dim + (a.stacked ? 1 : 0)];
  }

  static FailureOr<Kind> join(Kind a, Kind b) {
    if (a.k == Kind::Offset || b.k == Kind::Offset)
      return failure();
    if (a.k == Kind::Same && b.k == Kind::Same)
      return Kind::same(a.repeats & b.repeats);
    if (a.k == Kind::Same)
      std::swap(a, b);
    if (b.k == Kind::Same ? !(b.repeats >> a.dim & 1) : a.dim != b.dim)
      return failure();
    return a;
  }

  // The kind of the result of an op with a DimRule.
  FailureOr<Kind> apply(Operation *op, const DimRule &rule) {
    auto rt = cast<VectorType>(op->getResult(0).getType());
    uint32_t repeats = allDims(rt.getRank());
    bool anyVector = false;
    int dim = -1;
    SmallVector<uint32_t, 3> per;
    for (auto [k, v] : llvm::enumerate(op->getOperands())) {
      Kind kind = kindOf(v);
      if (kind.k == Kind::Offset)
        return failure();
      if (!isa<VectorType>(v.getType()))
        continue;
      anyVector = true;
      uint32_t m = rule.repeats;
      for (auto [i, to] : llvm::enumerate(rule.map[k]))
        if (to >= 0 && (kind.repeats >> i & 1))
          m |= 1u << to;
      if (kind.k == Kind::Chunk) {
        int to = rule.map[k][kind.dim];
        if (to < 0 || (dim >= 0 && dim != to))
          return failure();
        dim = to;
        m |= 1u << to;
      }
      repeats &= m;
    }
    if (!anyVector)
      repeats = rule.repeats;
    if (dim < 0)
      return Kind::same(repeats | unitDims(op->getResult(0)));
    if (!(repeats >> dim & 1)) // mixed with rows that are not this chunk's
      return failure();
    return Kind::chunk(dim);
  }

  LogicalResult visitBlock(Block &block) {
    for (Operation &op : block.without_terminator())
      if (failed(visit(&op)))
        return failure();
    return success();
  }

  LogicalResult visit(Operation *op) {
    if (std::optional<Access> a = accessOf(op)) {
      if (failed(place(*a)))
        return failure();
      if (a->write) {
        if (a->dim < 0)
          return failure();
        int d = chunkVecDim(*a);
        SmallVector<Value> stored = {op->getOperand(0)};
        if (auto s = dyn_cast<tpu::VectorStoreOp>(op)) {
          stored = {s.getValueToStore()};
          if (s.getMask())
            stored.push_back(s.getMask());
        } else {
          stored = {cast<vector::StoreOp>(op).getValueToStore()};
        }
        for (Value v : stored)
          if (failed(join(kindOf(v), Kind::chunk(d))))
            return failure();
      } else {
        kinds[op->getResult(0)] =
            a->dim < 0 ? Kind::same(unitDims(op->getResult(0)))
                       : Kind::chunk(chunkVecDim(*a));
      }
      accessIndex[op] = accesses.size();
      accesses.push_back(*a);
      return success();
    }
    if (auto loop = dyn_cast<scf::ForOp>(op))
      return visitFor(loop);
    if (auto branch = dyn_cast<scf::IfOp>(op))
      return visitIf(branch);
    bool offset = false, chunk = false;
    for (Value v : op->getOperands()) {
      offset |= kindOf(v).k == Kind::Offset;
      chunk |= kindOf(v).k == Kind::Chunk;
    }
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      // SMEM scalars: nothing in here writes SMEM.
      if (offset || isVmem(load.getMemRefType()))
        return failure();
      kinds[load.getResult()] = Kind::same();
      return success();
    }
    if (op->getNumRegions() != 0 || !isMemoryEffectFree(op) ||
        op->hasTrait<OpTrait::IsTerminator>())
      return failure();
    if (offset) {
      if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::ShLIOp,
               arith::IndexCastOp, tpu::MemRefSliceOp, tpu::MemRefSqueezeOp>(
              op) ||
          isa<VectorType>(op->getResult(0).getType()))
        return failure();
      kinds[op->getResult(0)] = Kind::offset();
      return success();
    }
    Kind k = op->getNumResults() ? Kind::same(unitDims(op->getResult(0)))
                                 : Kind::same();
    if (std::optional<DimRule> rule = dimRule(op)) {
      FailureOr<Kind> r = apply(op, *rule);
      if (failed(r))
        return failure();
      k = *r;
    } else if (chunk) {
      return failure();
    }
    for (Value v : op->getResults())
      kinds[v] = k;
    return success();
  }

  LogicalResult visitFor(scf::ForOp loop) {
    for (Value v : {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()})
      if (kindOf(v).k != Kind::Same)
        return failure();
    kinds[loop.getInductionVar()] = Kind::same();
    SmallVector<Kind> carried;
    for (auto [arg, init] : llvm::zip(loop.getRegionIterArgs(), loop.getInits())) {
      Kind k = kindOf(init);
      if (auto it = forced.find(arg); it != forced.end()) {
        FailureOr<Kind> j = join(k, Kind::chunk(it->second));
        if (failed(j))
          return failure();
        k = *j;
      }
      if (k.k == Kind::Offset)
        return failure();
      carried.push_back(k);
    }
    size_t firstAccess = accesses.size();
    while (true) {
      accesses.resize(firstAccess);
      for (auto [arg, k] : llvm::zip(loop.getRegionIterArgs(), carried))
        kinds[arg] = k;
      if (failed(visitBlock(*loop.getBody())))
        return failure();
      bool changed = false;
      for (auto [k, v] : llvm::zip(carried, loop.getYieldedValues())) {
        FailureOr<Kind> j = join(k, kindOf(v));
        if (failed(j))
          return failure();
        changed |= !(*j == k);
        k = *j;
      }
      if (!changed)
        break;
    }
    for (auto [r, k] : llvm::zip(loop.getResults(), carried))
      kinds[r] = k;
    return success();
  }

  LogicalResult visitIf(scf::IfOp op) {
    if (kindOf(op.getCondition()).k != Kind::Same)
      return failure();
    if (failed(visitBlock(*op.thenBlock())) ||
        (op.elseBlock() && failed(visitBlock(*op.elseBlock()))))
      return failure();
    for (auto [i, r] : llvm::enumerate(op.getResults())) {
      FailureOr<Kind> k = join(kindOf(op.thenYield().getOperand(i)),
                               kindOf(op.elseYield().getOperand(i)));
      if (failed(k))
        return failure();
      kinds[r] = *k;
    }
    return success();
  }

  // Notes that v is needed with the chunk's number of rows along dim.
  LogicalResult demand(Value v, int dim) {
    Kind k = kindOf(v);
    if (k.k == Kind::Chunk)
      return success(k.dim == dim);
    if (k.k != Kind::Same || !(k.repeats >> dim & 1) ||
        cast<VectorType>(v.getType()).getDimSize(dim) != extent)
      return failure();
    if (!demanded.insert({v, dim}) || extent == 1)
      return success(); // one row is repeated with a broadcast
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (!isa<scf::ForOp>(arg.getOwner()->getParentOp()) || outside(v))
        return failure();
      forced[arg] = dim;
      return success();
    }
    Operation *def = v.getDefiningOp();
    if (auto loop = dyn_cast<scf::ForOp>(def)) {
      if (outside(v))
        return failure();
      forced[loop.getRegionIterArg(cast<OpResult>(v).getResultNumber())] = dim;
      return success();
    }
    std::optional<DimRule> rule = dimRule(def);
    if (!rule)
      return failure();
    return demandThrough(def, *rule, dim);
  }

  LogicalResult demandThrough(Operation *op, const DimRule &rule, int dim) {
    for (auto [k, v] : llvm::enumerate(op->getOperands()))
      for (auto [i, to] : llvm::enumerate(rule.map[k]))
        if (to == dim && failed(demand(v, i)))
          return failure();
    return success();
  }

  // Everything that a chunked op uses must exist in the chunk's size.
  LogicalResult demandOperands(Operation *op) {
    if (auto it = accessIndex.find(op); it != accessIndex.end()) {
      const Access &a = accesses[it->second];
      if (!a.write)
        return success();
      int d = chunkVecDim(a);
      if (auto s = dyn_cast<tpu::VectorStoreOp>(op)) {
        if (s.getMask() && failed(demand(s.getMask(), d)))
          return failure();
        return demand(s.getValueToStore(), d);
      }
      return demand(cast<vector::StoreOp>(op).getValueToStore(), d);
    }
    if (auto loop = dyn_cast<scf::ForOp>(op)) {
      for (auto [arg, init, y] :
           llvm::zip(loop.getRegionIterArgs(), loop.getInits(),
                     loop.getYieldedValues()))
        if (Kind k = kindOf(arg); k.k == Kind::Chunk)
          if (failed(demand(init, k.dim)) || failed(demand(y, k.dim)))
            return failure();
      return success();
    }
    if (auto branch = dyn_cast<scf::IfOp>(op)) {
      for (auto [i, r] : llvm::enumerate(branch.getResults()))
        if (Kind k = kindOf(r); k.k == Kind::Chunk)
          if (failed(demand(branch.thenYield().getOperand(i), k.dim)) ||
              failed(demand(branch.elseYield().getOperand(i), k.dim)))
            return failure();
      return success();
    }
    if (op->getNumResults() && kindOf(op->getResult(0)).k == Kind::Chunk)
      return demandThrough(op, *dimRule(op), kindOf(op->getResult(0)).dim);
    return success();
  }
};

// ----------------------------------------------------------------- cloning

// Makes a copy of a segment that computes `rows` rows from the chunk on that
// starts at `offset` (strip), or the iterations from iv on (widen).
struct ChunkCloner {
  ChunkAnalysis &an;
  OpBuilder &b;
  int64_t rows;
  Value offset; // index
  Value iv;     // the first iteration, or null: ivConst
  int64_t ivConst = 0;

  IRMapping map;
  DenseMap<std::pair<Value, int>, Value> sized;

  void run(ArrayRef<Operation *> ops) {
    for (auto [v, dim] : an.demanded)
      if (an.outside(v))
        inRows(v, dim);
    for (Operation *op : ops)
      clone(op);
  }

private:
  // The chunk's version of v, whose dim `dim` is the rows.
  Value inRows(Value v, int dim) {
    if (an.kindOf(v).k == Kind::Chunk)
      return map.lookup(v);
    Value &r = sized[{v, dim}];
    if (r)
      return r;
    auto vt = cast<VectorType>(v.getType());
    Value made;
    if (vt.getDimSize(dim) == rows)
      made = map.lookupOrDefault(v);
    else if (vt.getDimSize(dim) == 1)
      made = vector::BroadcastOp::create(b, v.getLoc(), resized(vt, dim, rows),
                                         map.lookupOrDefault(v));
    else
      made = cloneSized(v.getDefiningOp(), dim)
                 ->getResult(cast<OpResult>(v).getResultNumber());
    return sized[{v, dim}] = made;
  }

  // A copy of a pure op with its result dim `dim` in the chunk's size.
  Operation *cloneSized(Operation *op, int dim) {
    if (isSplatConstant(op)) {
      auto splat = cast<SplatElementsAttr>(cast<arith::ConstantOp>(op).getValue());
      auto vt = resized(cast<VectorType>(op->getResult(0).getType()), dim, rows);
      return arith::ConstantOp::create(
          b, op->getLoc(), vt,
          DenseElementsAttr::get(vt, splat.getSplatValue<Attribute>()));
    }
    DimRule rule = *dimRule(op);
    SmallVector<Value> operands;
    for (auto [k, v] : llvm::enumerate(op->getOperands())) {
      Value n;
      for (auto [i, to] : llvm::enumerate(rule.map[k]))
        if (to == dim && !n)
          n = inRows(v, i);
      operands.push_back(n ? n : map.lookupOrDefault(v));
    }
    Operation *n = op->clone();
    n->setOperands(operands);
    for (Value r : n->getResults())
      r.setType(resized(cast<VectorType>(r.getType()), dim, rows));
    if (auto ex = dyn_cast<vector::ExtractStridedSliceOp>(n)) {
      SmallVector<Attribute> sizes(ex.getSizes().getValue());
      if (dim < int(sizes.size()))
        sizes[dim] = b.getI64IntegerAttr(rows);
      ex.setSizesAttr(b.getArrayAttr(sizes));
    }
    return b.insert(n);
  }

  void clone(Operation *op) {
    if (auto it = an.accessIndex.find(op); it != an.accessIndex.end())
      return cloneAccess(an.accesses[it->second]);
    if (auto loop = dyn_cast<scf::ForOp>(op))
      return cloneFor(loop);
    if (auto branch = dyn_cast<scf::IfOp>(op))
      return cloneIf(branch);
    Kind k = op->getNumResults() ? an.kindOf(op->getResult(0)) : Kind::same();
    if (k.k == Kind::Offset)
      return; // cloneAccess computes the offsets anew
    if (k.k == Kind::Chunk) {
      map.map(op->getResults(), cloneSized(op, k.dim)->getResults());
      return;
    }
    b.clone(*op, map);
    makeSized(op->getResults());
  }

  void makeSized(ValueRange values) {
    for (Value v : values)
      for (int d = 0, e = isa<VectorType>(v.getType())
                              ? cast<VectorType>(v.getType()).getRank()
                              : 0;
           d < e; ++d)
        if (an.demanded.contains({v, d}))
          inRows(v, d);
  }

  Value indexOf(const Affine &a, Location loc) {
    Affine at = a;
    if (an.iv && !iv) {
      int64_t k = at.coefficient(an.iv);
      at.addTerm(an.iv, -k);
      at.c = wrap(at.c + k * ivConst);
    }
    return emitAffine(b, loc, at, [&](Value v) {
      return v == an.iv ? iv : map.lookupOrDefault(v);
    });
  }

  void cloneAccess(const Access &a) {
    Location loc = a.op->getLoc();
    int rank = a.type.getRank();
    int dim = a.dim < 0 ? -1 : a.vecDim[a.dim + (a.stacked ? 1 : 0)];
    VectorType type = dim < 0 ? a.type : resized(a.type, dim, rows);
    Value value, mask;
    if (a.write) {
      if (auto s = dyn_cast<tpu::VectorStoreOp>(a.op)) {
        value = inRows(s.getValueToStore(), dim);
        if (s.getMask())
          mask = inRows(s.getMask(), dim);
      } else {
        value = inRows(cast<vector::StoreOp>(a.op).getValueToStore(), dim);
      }
    }
    Value memref = map.lookupOrDefault(a.memref);
    SmallVector<Value> indices;
    VectorType full = type;
    if (a.stacked || an.kindOf(a.memref).k == Kind::Offset) {
      // Address the buffer below the slices, with a vector of its rank.
      memref = map.lookupOrDefault(a.base);
      for (const Affine &i : a.index)
        indices.push_back(indexOf(i, loc));
      SmallVector<int64_t> shape(a.size);
      if (dim >= 0)
        shape[a.dim] = a.stacked ? rows / shape[a.dim + 1] : rows;
      full = VectorType::get(shape, type.getElementType());
    } else {
      for (auto [i, v] : llvm::enumerate(a.indices)) {
        Value n = an.kindOf(v).k == Kind::Offset ? indexOf(affineOf(v), loc)
                                                 : map.lookupOrDefault(v);
        int d = int(i) - (int(a.indices.size()) - rank);
        if (offset && dim >= 0 && d == dim)
          n = b.createOrFold<arith::AddIOp>(loc, n, offset);
        indices.push_back(n);
      }
    }
    auto reshape = [&](Value v, VectorType to) -> Value {
      to = VectorType::get(to.getShape(),
                           cast<VectorType>(v.getType()).getElementType());
      return v.getType() == to ? v
                               : vector::ShapeCastOp::create(b, loc, to, v);
    };
    if (!a.write) {
      Value v = vector::LoadOp::create(b, loc, full, memref, indices);
      map.map(a.op->getResult(0), reshape(v, type));
      makeSized(a.op->getResults());
    } else if (isa<vector::StoreOp>(a.op)) {
      vector::StoreOp::create(b, loc, reshape(value, full), memref, indices);
    } else {
      tpu::VectorStoreOp::create(b, loc, reshape(value, full), memref, indices,
                                 mask ? reshape(mask, full) : Value());
    }
  }

  // The value v of a loop or branch operand whose result has kind k.
  Value carried(Value v, Kind k) {
    return k.k == Kind::Chunk ? inRows(v, k.dim) : map.lookupOrDefault(v);
  }

  void cloneBlock(Block &from, OpBuilder &to, ValueRange results) {
    OpBuilder::InsertionGuard guard(b);
    b.restoreInsertionPoint(to.saveInsertionPoint());
    makeSized(from.getArguments());
    for (Operation &op : from.without_terminator())
      clone(&op);
    SmallVector<Value> yields;
    for (auto [v, r] : llvm::zip(from.getTerminator()->getOperands(), results))
      yields.push_back(carried(v, an.kindOf(r)));
    scf::YieldOp::create(b, from.getTerminator()->getLoc(), yields);
  }

  void cloneFor(scf::ForOp loop) {
    SmallVector<Value> inits;
    for (auto [v, arg] : llvm::zip(loop.getInits(), loop.getRegionIterArgs()))
      inits.push_back(carried(v, an.kindOf(arg)));
    auto n = scf::ForOp::create(
        b, loop.getLoc(), map.lookupOrDefault(loop.getLowerBound()),
        map.lookupOrDefault(loop.getUpperBound()),
        map.lookupOrDefault(loop.getStep()), inits,
        [&](OpBuilder &nb, Location, Value niv, ValueRange args) {
          map.map(loop.getInductionVar(), niv);
          map.map(loop.getRegionIterArgs(), args);
          cloneBlock(*loop.getBody(), nb, loop.getResults());
        });
    n.setUnsignedCmp(loop.getUnsignedCmp());
    n->setDiscardableAttrs(loop->getDiscardableAttrDictionary());
    map.map(loop.getResults(), n.getResults());
    makeSized(loop.getResults());
  }

  void cloneIf(scf::IfOp op) {
    auto arm = [&](Block *from) {
      return [this, from, op](OpBuilder &nb, Location) mutable {
        cloneBlock(*from, nb, op.getResults());
      };
    };
    scf::IfOp n =
        op.elseBlock()
            ? scf::IfOp::create(b, op.getLoc(),
                                map.lookupOrDefault(op.getCondition()),
                                arm(op.thenBlock()), arm(op.elseBlock()))
            : scf::IfOp::create(b, op.getLoc(),
                                map.lookupOrDefault(op.getCondition()),
                                arm(op.thenBlock()));
    n->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    map.map(op.getResults(), n.getResults());
  }
};

// ---------------------------------------------------------------- pressure

// The most vector registers that a loop or branch of the segment needs for the
// tiles it carries (counted twice: old and new are both live) and for those
// that are made before it and used in or after it, with `rows` rows per chunk.
// 0 for straight-line code.
int64_t pressure(ArrayRef<Operation *> ops, ChunkAnalysis &an, int64_t rows) {
  // Program order: each op's number and that of the last op inside it.
  DenseMap<Operation *, std::pair<int, int>> order;
  SmallVector<Operation *> nested;
  int n = 0;
  std::function<void(Operation *)> number = [&](Operation *op) {
    int first = n++;
    for (Region &r : op->getRegions())
      for (Block &blk : r)
        for (Operation &o : blk)
          number(&o);
    order[op] = {first, n - 1};
    if (isa<scf::ForOp, scf::IfOp>(op))
      nested.push_back(op);
  };
  for (Operation *op : ops)
    number(op);

  int64_t most = 0;
  for (Operation *loop : nested) {
    int64_t carried = 0, invariant = 0;
    for (Value r : loop->getResults())
      if (Kind k = an.kindOf(r); k.k == Kind::Chunk)
        carried += registersOf(r.getType(), k.dim, rows);
    if (isa<scf::ForOp>(loop))
      carried *= 2;
    for (auto &[v, k] : an.kinds) {
      if (k.k != Kind::Chunk || an.outside(v))
        continue;
      Operation *def = v.getDefiningOp()
                           ? v.getDefiningOp()
                           : cast<BlockArgument>(v).getOwner()->getParentOp();
      if (loop->isAncestor(def) || order[def].first > order[loop].first)
        continue;
      bool live = llvm::any_of(v.getUses(), [&](OpOperand &use) {
        auto it = order.find(use.getOwner());
        if (it == order.end())
          return false;
        if (use.getOwner() != loop && it->second.first > order[loop].first)
          return true;
        // Used on the next round of a loop around both.
        for (scf::ForOp outer = loop->getParentOfType<scf::ForOp>();
             outer && order.count(outer);
             outer = outer->getParentOfType<scf::ForOp>())
          if (!outer->isAncestor(def) && outer->isAncestor(use.getOwner()))
            return true;
        return false;
      });
      if (live)
        invariant += registersOf(v.getType(), k.dim, rows);
    }
    most = std::max(most, carried + invariant);
  }
  return most;
}

// ------------------------------------------------------------------ rewrites

std::optional<int64_t> constantOf(Value v) {
  APInt k;
  if (matchPattern(v, m_ConstantInt(&k)))
    return k.getSExtValue();
  return std::nullopt;
}

struct Trips {
  int64_t start = 0, step = 0, count = 0;
};

std::optional<Trips> constantTrips(scf::ForOp loop) {
  auto lb = constantOf(loop.getLowerBound()), ub = constantOf(loop.getUpperBound()),
       step = constantOf(loop.getStep());
  if (!lb || !ub || !step || *step <= 0 || loop.getUnsignedCmp())
    return std::nullopt;
  int64_t span = std::max<int64_t>(*ub - *lb, 0);
  return Trips{*lb, *step, (span + *step - 1) / *step};
}

// Unrolls a short loop over tiles fully when the straight-line code stays
// small. `scale`: the tiles are to grow by this much.
bool unrollCarrying(scf::ForOp loop, bool exact, int64_t scale, int64_t limit) {
  std::optional<Trips> trips = constantTrips(loop);
  if (!trips || trips->count < 2 || trips->count > kUnrollTrips)
    return false;
  int64_t ops = 0, work = 0, need = 0;
  llvm::SmallPtrSet<Value, 8> tiles;
  for (Value a : loop.getRegionIterArgs())
    need += 2 * registersOf(a.getType());
  if (!need)  // nothing crosses the back edge
    return false;
  for (Operation &op : loop.getBody()->without_terminator()) {
    for (Value v : op.getOperands())
      if (Operation *def = v.getDefiningOp(); def && !loop->isAncestor(def))
        if (!isSplatConstant(def) && tiles.insert(v).second)
          need += registersOf(v.getType());
    if (accessOf(&op) || isSmemLoad(&op))
      continue;
    if (op.getNumRegions() || !isMemoryEffectFree(&op))
      return false;
    if (auto mm = dyn_cast<tpu::MatmulOp>(op)) {
      ++ops;
      work += registersOf(mm.getType()) *
                  llvm::divideCeil(mm.getLhs().getType().getShape().back(), 128) +
              registersOf(mm.getRhs().getType());
      continue;
    }
    int64_t size = 0;
    for (Type t : op.getOperandTypes())
      size = std::max(size, registersOf(t));
    for (Type t : op.getResultTypes())
      size = std::max(size, registersOf(t));
    if (!size)
      continue;
    if (!dimRule(&op))
      return false;
    if (isa<vector::BroadcastOp, arith::ConstantOp, vector::ShapeCastOp>(op))
      continue;
    ++ops;
    work += size;
  }
  if (need * scale <= kMaxPressure || ops * trips->count > kUnrollOps ||
      work * scale * trips->count > kUnrollWork ||
      !unrolledTilesFit(loop, trips->count * scale, limit))
    return false;
  if (exact && mayChangeFloats(loop, Iterations::Straight)) {
    if (!canHideStarts(loop) ||
        mayChangeFloats(loop, Iterations::Straight, {}, /*hidden=*/true))
      return false;
    hideStarts(loop);
  }
  return succeeded(loopUnrollFull(loop));
}

SmallVector<Operation *> bodyOps(scf::ForOp loop) {
  SmallVector<Operation *> ops;
  for (Operation &op : loop.getBody()->without_terminator())
    ops.push_back(&op);
  return ops;
}

// for (r = lb; r < ub; r += C) { C rows at r }  ->  all the rows at once.
bool widen(scf::ForOp loop, bool exact, int64_t limit) {
  std::optional<Trips> trips = constantTrips(loop);
  if (!trips || trips->count < 2 || loop.getNumResults())
    return false;
  // Chunks that may become one: all, unless tiles are kept whole.
  int64_t whole = 0;
  loop.getBody()->walk([&](Operation *op) {
    if (keepsTileWhole(op))
      whole = std::max(whole, registersOf(op->getResult(0).getType()));
  });
  int64_t most = trips->count;
  if (whole)
    most = std::min(most, kWholeTileRegisters / whole);
  if (most < 2)
    return false;
  for (Operation &op : *loop.getBody())
    for (Type t : op.getResultTypes())
      if (registersOf(t) >= kLargeChunk)
        return false;
  int64_t group = most;
  SmallVector<Operation *> ops;
  std::unique_ptr<ChunkAnalysis> an;
  while (true) {
    ops = bodyOps(loop);
    an = std::make_unique<ChunkAnalysis>();
    an->iv = loop.getInductionVar();
    an->start = trips->start;
    an->step = trips->step;
    an->chunks = trips->count;
    if (failed(an->run(ops)) || failed(an->checkDependences()) ||
        llvm::none_of(an->accesses, [](const Access &a) { return a.write; }))
      return false;
    if (pressure(ops, *an, an->extent * group) <= kMaxPressure)
      break;
    // A loop inside carries tiles that would not fit. Straight-line code has
    // no such limit; else make the chunks as large as fits.
    SmallVector<scf::ForOp> inner;
    loop.getBody()->walk([&](scf::ForOp l) { inner.push_back(l); });
    if (llvm::any_of(inner, [&](scf::ForOp l) {
          return unrollCarrying(l, exact, most, limit);
        }))
      continue;
    group = 1;
    while (group * 2 <= most && group * 2 < trips->count &&
           pressure(ops, *an, an->extent * group * 2) <= kFitPressure)
      group *= 2;
    if (group == 1)
      return false;
    break;
  }
  // One pass over all rows lets libtpu look from the stores of one loop into
  // the loads of the next. Where that may change bits, two chunks have to do.
  if (exact && (group == trips->count || trips->count % group) &&
      mayChangeFloats(loop, Iterations::Straight)) {
    group = std::min(group, trips->count / 2);
    while (group > 1 && trips->count % group)
      --group;
    if (group <= 1)
      return false;
  }

  OpBuilder b(loop);
  Location loc = loop.getLoc();
  int64_t groups = trips->count / group, rest = trips->count % group;
  auto at = [&](int64_t k) { return trips->start + k * trips->step; };
  if (groups > 1) {
    Type t = loop.getInductionVar().getType();
    auto constant = [&](int64_t v) -> Value {
      return arith::ConstantOp::create(b, loc, b.getIntegerAttr(t, v));
    };
    auto outer = scf::ForOp::create(b, loc, constant(at(0)),
                                    constant(at(groups * group)),
                                    constant(group * trips->step));
    OpBuilder body = OpBuilder::atBlockBegin(outer.getBody());
    ChunkCloner{*an, body, an->extent * group, Value(), outer.getInductionVar()}
        .run(ops);
  } else {
    ChunkCloner{*an, b, an->extent * group, Value(), Value(), at(0)}.run(ops);
  }
  if (rest)
    ChunkCloner{*an, b, an->extent * rest, Value(), Value(), at(groups * group)}
        .run(ops);
  loop.erase();
  return true;
}

// Whether nothing in the kernel writes the buffer m is a view of.
bool neverWritten(Value m) {
  Value root = rootOf(m);
  if (!root)
    return false;
  SmallVector<Value> work = {root};
  while (!work.empty())
    for (Operation *user : work.pop_back_val().getUsers()) {
      if (isa<ViewLikeOpInterface>(user))
        work.push_back(user->getResult(0));
      else if (!isa<vector::LoadOp>(user))
        return false;
    }
  return true;
}

// Whether op may run before the segment op `moved` that it now follows. Only
// asked for ops that the segment moves down past.
bool commutes(Operation *op, ArrayRef<Access> moved, bool readsSmem) {
  return !op->walk([&](Operation *o) {
              if (std::optional<Access> a = accessOf(o)) {
                Value root = rootOf(a->memref);
                for (const Access &m : moved)
                  if ((a->write || m.write) &&
                      (!root || !rootOf(m.memref) || root == rootOf(m.memref)))
                    return WalkResult::interrupt();
                return WalkResult::advance();
              }
              if (isSmemLoad(o) || isMemoryEffectFree(o) ||
                  isa<scf::ForOp, scf::IfOp, scf::YieldOp>(o))
                return WalkResult::advance();
              if (auto s = dyn_cast<memref::StoreOp>(o);
                  s && !isVmem(s.getMemRefType()) && !readsSmem)
                return WalkResult::advance();
              return WalkResult::interrupt();
            }).wasInterrupted();
}

// t = load a; for (...) t = f(t, load b); store o, t, for tiles that do not
// fit the registers  ->  the same for one chunk of rows (axis 2) or lanes
// (axis 1) after the other.
//
// When the smallest chunk is still too wide, `later` returns what a second
// split along the other axis has to make of the pressure (num / den).
struct Ratio {
  int64_t num = 1, den = 1;
};

// A loop with a constant number of iterations that rotates tiles from outside of
// it by a different amount each time, to be unrolled in the chunks. Unrolled,
// the rotations take turns in the registers, and by constant amounts they are
// cheaper. On a v5e filters of 16 taps on 64 x 4096 to 256 x 2048 tiles are 10
// to 20% faster in chunks of 8 to 32 rows, also where the whole tiles do not
// fit into VMEM (as a loop, the smallest chunk may be over the pressure).
bool isFilter(scf::ForOp loop) {
  std::optional<Trips> trips = constantTrips(loop);
  if (!trips || trips->count < 2 || trips->count > kUnrollTrips)
    return false;
  bool rotates = false;
  WalkResult inner = loop.getBody()->walk([&](Operation *op) {
    if (isa<LoopLikeOpInterface>(op))
      return WalkResult::interrupt();
    if (auto r = dyn_cast<tpu::DynamicRotateOp>(op))
      rotates |= !matchPattern(r.getAmount(), m_Constant()) &&
                 !dependsOnCarriedTile(op, loop);
    return WalkResult::advance();
  });
  return rotates && !inner.wasInterrupted();
}

bool strip(scf::ForOp loop, int axis, Ratio &later) {
  int64_t extent = 0, largest = 0;
  for (Value a : loop.getRegionIterArgs())
    if (auto vt = dyn_cast<VectorType>(a.getType());
        vt && vt.getRank() >= axis && registersOf(vt) > largest) {
      largest = registersOf(vt);
      extent = vt.getDimSize(vt.getRank() - axis);
    }
  if (2 * largest <= kMaxPressure / 4 || extent <= 1)
    return false;

  // The segment: the loop, all that uses its results, and the ops that make
  // the tiles both need.
  Block *block = loop->getBlock();
  llvm::SetVector<Operation *> moved, fed;
  moved.insert(loop);
  for (size_t i = 0; i < moved.size(); ++i)
    for (Operation *user : moved[i]->getUsers()) {
      Operation *top = block->findAncestorOpInBlock(*user);
      if (!top || top->hasTrait<OpTrait::IsTerminator>())
        return false;
      moved.insert(top);
    }
  std::function<void(Operation *)> feed = [&](Operation *op) {
    op->walk([&](Operation *o) {
      for (Value v : o->getOperands()) {
        Operation *def = v.getDefiningOp();
        auto vt = dyn_cast<VectorType>(v.getType());
        if (!def || !vt || op->isAncestor(def) || moved.contains(def) ||
            fed.contains(def) || !llvm::is_contained(vt.getShape(), extent))
          continue;
        bool load = isa<vector::LoadOp>(def) && accessOf(def);
        if (!load && !dimRule(def))
          continue;
        // From an outer block only what can be computed again.
        if (load && def->getBlock() != block &&
            !neverWritten(cast<vector::LoadOp>(def).getBase()))
          continue;
        feed(def);
        fed.insert(def);
      }
    });
  };
  for (Operation *op : moved)
    feed(op);
  SmallVector<Operation *> outer, ops;
  for (Operation *op : fed)
    (op->getBlock() == block ? ops : outer).push_back(op);
  ops.append(moved.begin(), moved.end());
  llvm::sort(ops, [](Operation *a, Operation *b) { return a->isBeforeInBlock(b); });
  ops.insert(ops.begin(), outer.begin(), outer.end());

  ChunkAnalysis an;
  for (bool again : {true, false}) {
    an = ChunkAnalysis();
    an.axis = axis;
    an.extent = extent;
    if (failed(an.run(ops)))
      return false;
    // What is the same for all chunks stays where it is.
    if (again)
      llvm::erase_if(ops, [&](Operation *op) {
        return fed.contains(op) && llvm::all_of(op->getResults(), [&](Value v) {
                 return an.kindOf(v).k == Kind::Same;
               });
      });
  }
  if (failed(an.checkDependences()))
    return false;

  // Everything goes where its last op is, past the ops in between.
  Operation *last = ops.back();
  DenseSet<Operation *> segment(ops.begin(), ops.end());
  for (Operation *op : ops) {
    if (op->getBlock() != block || op == last)
      continue;
    SmallVector<Access, 0> own;
    bool readsSmem = false;
    op->walk([&](Operation *o) {
      if (auto it = an.accessIndex.find(o); it != an.accessIndex.end())
        own.push_back(an.accesses[it->second]);
      readsSmem |= isa<memref::LoadOp>(o);
    });
    for (Operation *x = op->getNextNode(); x != last; x = x->getNextNode())
      if (!segment.contains(x) && !commutes(x, own, readsSmem))
        return false;
  }

  int64_t unit = axis == 1 ? kLanes : 8;
  if (axis == 2)
    for (auto &[v, k] : an.kinds)
      if (Type t = getElementTypeOrSelf(v.getType());
          k.k == Kind::Chunk && !t.isInteger(1))
        unit = std::max(unit, registerRows(t));
  if (extent % unit || extent == unit || pressure(ops, an, extent) <= kMaxPressure)
    return false;
  // libtpu takes an unaligned offset as a constant only.
  for (const Access &a : an.accesses)
    if (a.dim >= 0 && a.index[a.dim].terms.empty() &&
        a.index[a.dim].c %
            (axis == 1 ? kLanes : registerRows(a.type.getElementType())))
      return false;
  auto need = [&](int64_t rows) {
    return llvm::divideCeil(pressure(ops, an, rows) * later.num, later.den);
  };
  int64_t rows = unit;
  while (rows * 2 < extent && need(rows * 2) <= kFitPressure)
    rows *= 2;
  if (need(rows) > kMaxPressure && !(axis == 2 && isFilter(loop))) {
    later = {unit, extent};
    return false;
  }

  OpBuilder b(last->getContext());
  b.setInsertionPointAfter(last);
  Location loc = loop.getLoc();
  int64_t whole = extent / rows * rows;
  auto constant = [&](int64_t v) -> Value {
    return arith::ConstantIntOp::create(b, loc, v, 32);
  };
  auto chunks = scf::ForOp::create(b, loc, constant(0), constant(whole),
                                   constant(rows));
  {
    OpBuilder body = OpBuilder::atBlockBegin(chunks.getBody());
    Value offset = arith::IndexCastOp::create(body, loc, body.getIndexType(),
                                              chunks.getInductionVar());
    ChunkCloner{an, body, rows, offset, Value()}.run(ops);
  }
  if (whole != extent)
    ChunkCloner{an, b, extent - whole, arith::ConstantIndexOp::create(b, loc, whole),
                Value()}
        .run(ops);
  for (Operation *op : llvm::reverse(ops))
    if (moved.contains(op) || isOpTriviallyDead(op))
      op->erase();
  return true;
}

// for (...) { t = load s; ...; store s, t }: a tile carried in VMEM, which
// costs a load and a store per iteration. Carries it in registers instead,
// provided that the loop can then be unrolled or stripped; else nothing
// changes (whole tiles are better off in VMEM).
bool promote(scf::ForOp loop, bool exact, int64_t limit) {
  // Per buffer: every access, in order. They must all name the same tile.
  llvm::MapVector<Value, SmallVector<Access, 0>> buffers;
  if (loop.getBody()
          ->walk([&](Operation *op) {
            if (std::optional<Access> a = accessOf(op)) {
              Value root = rootOf(a->memref);
              if (!root)
                return WalkResult::interrupt();
              buffers[root].push_back(*a);
              return WalkResult::advance();
            }
            return isSmemLoad(op) || isa<scf::ForOp, scf::IfOp, scf::YieldOp>(op) ||
                           isMemoryEffectFree(op)
                       ? WalkResult::advance()
                       : WalkResult::interrupt();
          })
          .wasInterrupted())
    return false;
  SmallVector<SmallVector<Access, 0>> carried;
  for (auto &[root, all] : buffers) {
    const Access &first = all.front();
    if (first.write || llvm::none_of(all, [](const Access &a) { return a.write; }) ||
        2 * registersOf(first.type) <= kMaxPressure / 2)
      continue;
    if (llvm::all_of(all, [&](const Access &a) {
          auto s = dyn_cast<tpu::VectorStoreOp>(a.op);
          return a.op->getBlock() == loop.getBody() && a.type == first.type &&
                 a.memref == first.memref && a.indices == first.indices &&
                 !(s && s.getMask());
        }) &&
        loop.isDefinedOutsideOfLoop(first.memref) &&
        llvm::all_of(first.indices,
                     [&](Value v) { return loop.isDefinedOutsideOfLoop(v); }))
      carried.push_back(all);
  }
  if (carried.empty())
    return false;

  Operation *backup = loop->clone();
  IRRewriter b(loop);
  Location loc = loop.getLoc();
  SmallVector<Value> inits;
  for (auto &all : carried)
    inits.push_back(vector::LoadOp::create(b, loc, all[0].type, all[0].memref,
                                           all[0].indices));
  unsigned kept = loop.getNumResults();
  auto carrying = cast<scf::ForOp>(*loop.replaceWithAdditionalYields(
      b, inits, /*replaceInitOperandUsesInLoop=*/false,
      [&](OpBuilder &, Location, ArrayRef<BlockArgument> args) {
        // In program order: a stored value may be a load of another buffer.
        SmallVector<Value> now(args.begin(), args.end());
        for (Operation *op : bodyOps(loop))
          for (auto [value, all] : llvm::zip(now, carried)) {
            const Access *a = llvm::find_if(all, [&](const Access &x) { return x.op == op; });
            if (a == all.end())
              continue;
            if (!a->write)
              b.replaceAllUsesWith(op->getResult(0), value);
            else if (auto s = dyn_cast<tpu::VectorStoreOp>(op))
              value = s.getValueToStore();
            else
              value = cast<vector::StoreOp>(op).getValueToStore();
          }
        return now;
      }));
  b.setInsertionPointAfter(carrying);
  SmallVector<Operation *> stores;
  for (auto [i, all] : llvm::enumerate(carried)) {
    stores.push_back(tpu::VectorStoreOp::create(
        b, loc, carrying.getResult(kept + i), all[0].memref, all[0].indices));
    for (const Access &a : all)
      a.op->erase();
  }
  Ratio later;
  if (unrollCarrying(carrying, exact, 1, limit) ||
      strip(carrying, 2, later) || strip(carrying, 1, later)) {
    backup->destroy();
    return true;
  }
  for (Operation *s : stores)
    s->erase();
  b.setInsertionPoint(carrying);
  b.insert(backup);
  for (unsigned i = 0; i < kept; ++i)
    carrying.getResult(i).replaceAllUsesWith(backup->getResult(i));
  carrying.erase();
  for (Value v : inits)
    v.getDefiningOp()->erase();
  return false;
}

bool stripOne(ModuleOp module) {
  return module
      .walk<WalkOrder::PreOrder>([&](scf::ForOp loop) {
        Ratio later;
        if (strip(loop, 2, later) || strip(loop, 1, later))
          return WalkResult::interrupt();
        return WalkResult::advance();
      })
      .wasInterrupted();
}

#endif // TUDA_HAVE_MOSAIC

struct MosaicTileWidenPass : PassWrapper<MosaicTileWidenPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MosaicTileWidenPass)

  MosaicTileWidenPass() = default;
  MosaicTileWidenPass(bool fast, int64_t limit) {
    fastMath = fast;
    if (limit > 0)
      vmemLimit = limit;
  }
  MosaicTileWidenPass(const MosaicTileWidenPass &o) : PassWrapper(o) {}
  Option<int64_t> vmemLimit{*this, "vmem-limit-bytes",
                            llvm::cl::desc("VMEM the kernel may use"),
                            llvm::cl::init(kDefaultVmemLimitBytes)};
  Option<bool> fastMath{
      *this, "fast-math",
      llvm::cl::desc("Also where constants, denormals, -0 or NaNs change bits"),
      llvm::cl::init(false)};

  StringRef getArgument() const final { return "tuda-mosaic-tile-widen"; }
  StringRef getDescription() const final {
    return "Fit the tiles that loops work on to the vector register file";
  }
  void runOnOperation() override {
#ifdef TUDA_HAVE_MOSAIC
    bool changed = false;
    SmallVector<scf::ForOp> loops; // inner loops first
    getOperation().walk([&](scf::ForOp l) { loops.push_back(l); });
    for (scf::ForOp l : loops)
      changed |= widen(l, !fastMath, vmemLimit);
    loops.clear();
    getOperation().walk([&](scf::ForOp l) { loops.push_back(l); });
    for (scf::ForOp l : loops)
      changed |= unrollCarrying(l, !fastMath, 1, vmemLimit);
    // Taking a loop apart may take others along that use what it computes, so
    // collect them again after each.
    for (bool again = true; again;) {
      again = false;
      loops.clear();
      getOperation().walk([&](scf::ForOp l) { loops.push_back(l); });
      for (scf::ForOp l : loops)
        if (promote(l, !fastMath, vmemLimit)) {
          changed = again = true;
          break;
        }
    }
    while (stripOne(getOperation()))
      changed = true;
    if (!changed)
      return;
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    if (failed(runPipeline(pm, getOperation())))
      signalPassFailure();
#endif
  }
};

} // namespace

std::unique_ptr<Pass> createMosaicTileWidenPass(bool fastMath, int64_t limit) {
  return std::make_unique<MosaicTileWidenPass>(fastMath, limit);
}

} // namespace tuda
