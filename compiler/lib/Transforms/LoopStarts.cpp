// Loops that libtpu rejects because of what they start from (part of
// --tuda-mosaic-legalize).
//
// libtpu 0.0.55 keeps a tile whose rows or columns are all equal in one
// register ("replicated"). For a loop it takes the layouts of the start values,
// looks at the body once, and drops what the body made unequal. When that makes
// another carried tile unequal in turn, it reports
//
//   Invalid relayout: Non-singleton logical dimension is replicated in
//   destination but not in source
//
//   zr = 0; zi = 0; n = 0;
//   for (...) { n += zr * zr + zi * zi <= 4; zi = 2 * zr * zi + ci; zr = ... }
//
// n becomes unequal in the second iteration only. Pallas kernels fail the same
// way. Here, a tile that turns unequal after the first iteration starts from a
// copy with the same bits that libtpu cannot see to be replicated. Model the
// layouts (not just which values are equal) to avoid changing working loops.

#include "Legalize.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {
#ifdef TUDA_HAVE_MOSAIC
namespace {

// Which of the last two dimensions of a tile are replicated. For 16-bit
// elements, libtpu puts a broadcast row in registers of 16 rows (Wide), but
// uses 8 rows for a broadcast column and for values narrowed from 32 bits.
enum : uint8_t { None = 0, Rows = 1, Cols = 2, All = Rows | Cols, Wide = 4 };

class Replication {
public:
  // Start values that have to change.
  SmallVector<OpOperand *> late;

  void run(Block &block) {
    for (Operation &op : block)
      visit(&op);
  }

private:
  llvm::DenseMap<Value, uint8_t> known;

  static uint8_t unitDims(Type t) {
    auto vt = dyn_cast<VectorType>(t);
    if (!vt || !vt.getRank())
      return All;
    // A reduction can leave either a row or a column. Use its inferred
    // layout, not the rank, to tell which one.
    if (vt.getRank() == 1)
      return vt.getDimSize(0) == 1 ? All : None;
    return (vt.getShape().back() == 1 ? Cols : None) |
           (vt.getDimSize(vt.getRank() - 2) == 1 ? Rows : None);
  }
  uint8_t get(Value v) {
    DenseElementsAttr a;
    if (!isa<VectorType>(v.getType()) ||
        (matchPattern(v, m_Constant(&a)) && a.isSplat()))
      return All;
    return known.lookup(v) | unitDims(v.getType());
  }

  // A splat takes the other layout. Otherwise, meeting a different register
  // shape loses replication even when both tiles have equal rows.
  static uint8_t join(uint8_t a, uint8_t b) {
    if ((a & All) == All)
      return b;
    if ((b & All) == All)
      return a;
    return (a ^ b) & Wide ? Wide : a & b;
  }

  // libtpu infers the body from the starts, joins the yielded layouts with
  // the starts, then infers the body once more. A loss of replication on this
  // second visit is an error. Only the final visit to nested loops counts:
  // what appeared to need a copy there may no longer be replicated.
  void loop(MutableArrayRef<OpOperand> starts, ValueRange args,
            llvm::function_ref<ValueRange()> body) {
    SmallVector<uint8_t> now;
    for (OpOperand &s : starts)
      now.push_back(get(s.get()));
    size_t outside = late.size();
    auto infer = [&] {
      for (auto [arg, k] : llvm::zip(args, now))
        known[arg] = k;
      return body();
    };
    ValueRange next = infer();
    bool lost = false;
    for (size_t i = 0; i < now.size(); ++i) {
      uint8_t k = join(now[i], get(next[i]));
      lost |= k != now[i];
      now[i] = k;
    }
    if (!lost)
      return;
    late.truncate(outside);
    next = infer();
    for (size_t i = 0; i < now.size(); ++i)
      if (now[i] & ~get(next[i]) & All)
        late.push_back(&starts[i]);
  }

  void visit(Operation *op) {
    if (auto f = dyn_cast<scf::ForOp>(op)) {
      loop(f.getInitArgsMutable(), f.getRegionIterArgs(), [&] {
        run(*f.getBody());
        return ValueRange(f.getYieldedValues());
      });
      for (auto [res, arg] : llvm::zip(f.getResults(), f.getRegionIterArgs()))
        known[res] = known.lookup(arg);
      return;
    }
    if (auto w = dyn_cast<scf::WhileOp>(op)) {
      loop(w.getInitsMutable(), w.getBeforeArguments(), [&] {
        run(*w.getBeforeBody());
        for (auto [arg, v] :
             llvm::zip(w.getAfterArguments(), w.getConditionOp().getArgs()))
          known[arg] = get(v);
        run(*w.getAfterBody());
        return ValueRange(w.getYieldOp().getOperands());
      });
      for (auto [res, v] : llvm::zip(w.getResults(), w.getConditionOp().getArgs()))
        known[res] = get(v);
      return;
    }
    if (op->getNumRegions()) { // scf.if, tpu.region
      SmallVector<uint8_t> k(op->getNumResults(), All);
      for (Region &r : op->getRegions())
        for (Block &b : r) {
          run(b);
          if (b.mightHaveTerminator() &&
              b.getTerminator()->getNumOperands() == k.size())
            for (auto [i, v] : llvm::enumerate(b.getTerminator()->getOperands()))
              k[i] = join(k[i], get(v));
        }
      for (auto [res, bits] : llvm::zip(op->getResults(), k))
        known[res] = bits;
      return;
    }
    for (Value res : op->getResults())
      if (isa<VectorType>(res.getType()))
        known[res] = result(op, res);
  }

  // A shape cast often just adds back the unit dimension of a reduction.
  // Folding leading dimensions into the rows, however, loses row replication.
  uint8_t reshape(Value from, VectorType to) {
    auto src = cast<VectorType>(from.getType());
    if (!src.getRank() || !to.getRank())
      return All;
    uint8_t k = get(from);
    if ((k & All) == All && (src.getRank() == 1 || to.getRank() == 1))
      return k;
    auto rowsCols = [&](VectorType t) -> std::pair<int64_t, int64_t> {
      int64_t n = t.getShape().back();
      if (t.getRank() > 1)
        return {t.getDimSize(t.getRank() - 2), n};
      return k & Cols ? std::pair(n, int64_t(1)) : std::pair(int64_t(1), n);
    };
    auto a = rowsCols(src), b = rowsCols(to);
    if (a == b)
      return k;
    return a.second == b.second ? k & Cols : None;
  }

  uint8_t result(Operation *op, Value res) {
    if (auto b = dyn_cast<vector::BroadcastOp>(op)) {
      auto from = dyn_cast<VectorType>(b.getSource().getType());
      if (!from)
        return All;
      uint8_t k = get(b.getSource()) | (from.getRank() == 1 ? Rows : None);
      if (from.getElementTypeBitWidth() == 16 && (k & All) == Rows)
        k |= Wide;
      return k;
    }
    if (auto i = dyn_cast<tpu::IotaOp>(op)) {
      auto rank = cast<VectorType>(res.getType()).getRank();
      uint8_t k = All;
      for (int32_t d : i.getDimensions())
        k &= d == rank - 1 ? ~Cols : d == rank - 2 ? ~Rows : All;
      return k;
    }
    if (isa<vector::ExtractStridedSliceOp>(op))
      return get(op->getOperand(0));
    // Rotation materializes the whole tile, unless it folds away.
    if (isa<tpu::DynamicRotateOp>(op))
      return matchPattern(op->getOperand(1), m_Zero()) ? get(op->getOperand(0))
                                                       : None;
    if (auto e = dyn_cast<vector::ExtractOp>(op))
      return get(e.getSource()) |
             (cast<VectorType>(res.getType()).getRank() == 1 ? Rows : None);
    if (auto r = dyn_cast<vector::MultiDimReductionOp>(op)) {
      uint8_t k = get(r.getSource());
      int64_t rank = r.getSourceVectorType().getRank();
      for (int64_t d : r.getReductionDims())
        k |= d == rank - 1 ? Cols : d == rank - 2 ? Rows : None;
      return k;
    }
    if (isa<vector::ShapeCastOp, tpu::ReshapeOp>(op))
      return reshape(op->getOperand(0), cast<VectorType>(res.getType()));
    if (auto t = dyn_cast<tpu::TransposeOp>(op)) {
      ArrayRef<int64_t> p = t.getPermutation();
      for (size_t i = 0; i + 2 < p.size(); ++i)
        if (p[i] != int64_t(i))
          return None;
      return (get(op->getOperand(0)) & All) == All ? All : None;
    }
    if (!OpTrait::hasElementwiseMappableTraits(op) && !isa<tpu::BitcastOp>(op))
      return None;
    uint8_t k = All;
    for (Value v : op->getOperands())
      k = join(k, get(v));
    // The mask of a 16-bit compare has the registers of what was compared.
    Type e = getElementTypeOrSelf(res);
    unsigned bits = e.isIntOrFloat() ? e.getIntOrFloatBitWidth() : 0;
    return bits == 16 || bits == 1 ? k : k & All;
  }
};

// v ^ ((row | column) >> 31): the same bits, even for a -1 sentinel (OR
// would fold). Bitcast floats at their original width to preserve NaN payloads.
Value unequalCopy(OpBuilder &b, Location loc, Value v) {
  auto t = cast<VectorType>(v.getType());
  Type e = t.getElementType();
  Type i32 = b.getI32Type();
  auto as = [&](Type elem) { return VectorType::get(t.getShape(), elem); };
  unsigned bits = e.isIntOrFloat() ? e.getIntOrFloatBitWidth() : 0;
  if (t.getRank() < 2 || (bits != 1 && bits != 8 && bits != 16 && bits != 32))
    return v;
  auto iota = [&](int32_t d) -> Value {
    return tpu::IotaOp::create(b, loc, as(i32), b.getDenseI32ArrayAttr({d}));
  };
  auto splat = [&](int32_t k) -> Value {
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(as(i32), k));
  };
  int32_t rank = t.getRank();
  Value zero = arith::ShRSIOp::create(
      b, loc, arith::OrIOp::create(b, loc, iota(rank - 2), iota(rank - 1)),
      splat(31));
  if (bits == 1) {
    v = arith::ExtUIOp::create(b, loc, as(i32), v);
    v = arith::XOrIOp::create(b, loc, v, zero);
    return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, v, splat(0));
  }
  auto ints = as(b.getIntegerType(bits));
  if (bits < 32)
    zero = arith::TruncIOp::create(b, loc, ints, zero);
  if (isa<FloatType>(e))
    v = tpu::BitcastOp::create(b, loc, ints, v);
  v = arith::XOrIOp::create(b, loc, v, zero);
  if (isa<FloatType>(e))
    v = tpu::BitcastOp::create(b, loc, t, v);
  return v;
}

} // namespace

void fixLoopStarts(func::FuncOp f) {
  if (f.isExternal())
    return;
  // A new start may make this loop or one around it lose more. Each pass makes
  // at least one more start unequal.
  for (;;) {
    Replication r;
    r.run(f.getBody().front());
    bool changed = false;
    for (OpOperand *start : r.late) {
      OpBuilder b(start->getOwner());
      Value v = unequalCopy(b, start->getOwner()->getLoc(), start->get());
      changed |= v != start->get();
      start->set(v);
    }
    if (!changed)
      return;
  }
}
#else
void fixLoopStarts(func::FuncOp) {}
#endif

} // namespace tuda
