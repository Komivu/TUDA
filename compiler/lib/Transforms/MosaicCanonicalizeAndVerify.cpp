// Pass 4: --tuda-mosaic-canonicalize-verify
//
// canonicalize + reconcile-unrealized-casts, then checks that the module is a
// clean Mosaic kernel: no cir.* op/type/attribute left, VMEM block shapes
// (8,128)-aligned (second-minor tile scales with packing: 16 for 16-bit, 32
// for 8-bit elements, as tuda::sublane_tile_v), every func verifies.

#include "Common.h"
#include "Legalize.h"
#include "tuda/compiler/Passes.h"

#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {
namespace {

bool isCIR(Type t) {
  bool found = false;
  t.walk([&](Type sub) {
    if (isa<cir::CIRDialect>(sub.getDialect()))
      found = true;
  });
  return found;
}

bool isVmem(MemRefType mt) {
  Attribute ms = mt.getMemorySpace();
  if (!ms)
    return false;
  std::string s;
  llvm::raw_string_ostream os(s);
  ms.print(os);
  return StringRef(s).contains("vmem");
}

// C++ widens a compare to int as 0 / -1 (arith.extsi of the i1), so the 0 / 1
// that jax's astype(bool -> int) gives is written `(a < b) & 1`. That is
// exactly arith.extui of the i1, the op Pallas emits; use it.
struct ExtSIAndOneToExtUI : OpRewritePattern<arith::AndIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::AndIOp op,
                                PatternRewriter &rw) const override {
    for (int i = 0; i < 2; ++i) {
      auto ext = op->getOperand(i).getDefiningOp<arith::ExtSIOp>();
      if (!ext || !getElementTypeOrSelf(ext.getIn().getType()).isInteger(1))
        continue;
      APInt one;
      if (!matchPattern(op->getOperand(1 - i), m_ConstantInt(&one)) ||
          !one.isOne())
        continue;
      rw.replaceOpWithNewOp<arith::ExtUIOp>(op, op.getType(), ext.getIn());
      return success();
    }
    return failure();
  }
};

// `!b` / `b == 0` on a C++ compare result widens the i1 and compares it
// with 0. Pallas writes logical not as xori(b, true), and `b != 0` as b.
struct CmpExtBoolWithZero : OpRewritePattern<arith::CmpIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::CmpIOp op,
                                PatternRewriter &rw) const override {
    auto pred = op.getPredicate();
    if (pred != arith::CmpIPredicate::eq && pred != arith::CmpIPredicate::ne)
      return failure();
    for (int i = 0; i < 2; ++i) {
      Value ext = op->getOperand(i);
      Value b;
      if (auto e = ext.getDefiningOp<arith::ExtSIOp>())
        b = e.getIn();
      else if (auto e = ext.getDefiningOp<arith::ExtUIOp>())
        b = e.getIn();
      if (!b || !getElementTypeOrSelf(b.getType()).isInteger(1))
        continue;
      APInt zero;
      if (!matchPattern(op->getOperand(1 - i), m_ConstantInt(&zero)) ||
          !zero.isZero())
        continue;
      if (pred == arith::CmpIPredicate::ne) {
        rw.replaceOp(op, b);
        return success();
      }
      Type t = b.getType();
      TypedAttr one;
      if (auto st = dyn_cast<ShapedType>(t))
        one = DenseElementsAttr::get(st, rw.getBoolAttr(true));
      else
        one = rw.getBoolAttr(true);
      Value c = arith::ConstantOp::create(rw, op.getLoc(), t, one);
      rw.replaceOpWithNewOp<arith::XOrIOp>(op, b, c);
      return success();
    }
    return failure();
  }
};

// Fold chains of wrapped scalar doublings into a single scale factor.
// In particular, 32 doublings contribute zero to an i32 address. libtpu
// cannot prove the alignment of a tile offset hidden behind such a sum.
// Do not assume alignment or propagate through no-wrap (poison) arithmetic.
struct FoldI32Doubling : OpRewritePattern<arith::AddIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::AddIOp op,
                                PatternRewriter &rw) const override {
    constexpr auto wrap = arith::IntegerOverflowFlags::none;
    if (!op.getType().isInteger(32) || op.getLhs() != op.getRhs() ||
        op.getOverflowFlags() != wrap)
      return failure();
    Value x = op.getLhs();
    APInt scale(32, 2);
    while (!scale.isZero()) {
      auto add = x.getDefiningOp<arith::AddIOp>();
      if (!add || add.getLhs() != add.getRhs() || add.getOverflowFlags() != wrap)
        break;
      x = add.getLhs();
      scale <<= 1;
    }
    APInt c;
    if (auto mul = x.getDefiningOp<arith::MulIOp>();
        mul && mul.getOverflowFlags() == wrap &&
        matchPattern(mul.getRhs(), m_ConstantInt(&c))) {
      x = mul.getLhs();
      scale *= c;
    }
    if (x == op.getLhs())
      return failure();
    Value k = arith::ConstantOp::create(
        rw, op.getLoc(), rw.getIntegerAttr(op.getType(), scale));
    rw.replaceOpWithNewOp<arith::MulIOp>(op, x, k);
    return success();
  }
};

// A double literal used as a float (full<float>(0.1), float(0.1)) is an
// arith.truncf of an f64 constant. arith folds that only when no bit is lost,
// and the TPU has no f64, so round it here the way C++ does.
struct RoundF64Constant : OpRewritePattern<arith::TruncFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter &rw) const override {
    auto to = dyn_cast<FloatType>(op.getType());
    FloatAttr c;
    if (!to || !op.getIn().getType().isF64() ||
        !matchPattern(op.getIn(), m_Constant(&c)))
      return failure();
    APFloat v = c.getValue();
    bool lost;
    v.convert(to.getFloatSemantics(), APFloat::rmNearestTiesToEven, &lost);
    rw.replaceOpWithNewOp<arith::ConstantOp>(op, rw.getFloatAttr(to, v));
    return success();
  }
};

// The canonicalizer folds an scf.if that only picks one of two vectors
// into arith.select on the scalar i1, which Mosaic cannot lower ("Null
// layout / non-vector operand in elementwise operation"). Broadcast the
// condition to a vector mask first, as jnp.where on a scalar does in Pallas.
struct BroadcastSelectCondition : OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::SelectOp op,
                                PatternRewriter &rw) const override {
    auto vt = dyn_cast<VectorType>(op.getType());
    if (!vt || isa<VectorType>(op.getCondition().getType()))
      return failure();
    auto mt = VectorType::get(vt.getShape(), rw.getI1Type());
    Value m = vector::BroadcastOp::create(rw, op.getLoc(), mt,
                                          op.getCondition());
    rw.modifyOpInPlace(op, [&] { op.getConditionMutable().assign(m); });
    return success();
  }
};

// libtpu folds constants that the canonicalizer does not (reductions,
// concatenations, ...), and does so register by register. When an scf.if then
// only picks one of two vectors, it becomes the select that
// BroadcastSelectCondition is there to avoid. If both values of a result need
// nothing but such ops, move these in front of the scf.if, so that the
// canonicalizer makes that select. Anything else stays in its branch.
class HoistFromIfs {
public:
  bool run(ModuleOp module) {
    bool moved = false;
    module.walk<WalkOrder::PostOrder>([&](scf::IfOp op) {
      for (OpResult r : op->getResults()) {
        unsigned k = r.getResultNumber();
        llvm::SetVector<Operation *> ops;
        if (!isa<VectorType>(r.getType()) ||
            !collect(op, op.thenYield().getOperand(k), ops) ||
            !collect(op, op.elseYield().getOperand(k), ops) ||
            !withinBudget(ops))
          continue;
        for (Operation *o : ops)
          o->moveBefore(op);
        moved |= !ops.empty();
      }
    });
    return moved;
  }

private:
  // The ops of op's branches that compute v, operands first; false if one of
  // them has to stay.
  bool collect(scf::IfOp op, Value v, llvm::SetVector<Operation *> &ops) {
    if (!op->isAncestor(v.getParentBlock()->getParentOp()))
      return true;
    Operation *def = v.getDefiningOp();
    if (!def || def->getParentOp() != op)
      return false;
    if (ops.contains(def))
      return true;
    if ((!isFromConstants(v) && !passesRegisters(def) && !cheapIntegerOp(def)) ||
        !llvm::all_of(def->getOperands(),
                      [&](Value o) { return collect(op, o, ops); }))
      return false;
    ops.insert(def);
    return true;
  }

  // Unrolling can expose equal loads (including through different views).
  // libtpu folds x^x and min/max(x,x) a register at a time, then leaves a
  // scalar select on those registers. Speculate only a small amount of pure,
  // non-trapping work; never pull a load, shift or division out of its guard.
  static bool cheapIntegerOp(Operation *op) {
    auto t = dyn_cast<VectorType>(op->getResult(0).getType());
    return t && !t.isScalable() && t.getElementType().isInteger(32) &&
           isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp, arith::MinSIOp,
               arith::MaxSIOp, arith::MinUIOp, arith::MaxUIOp>(op);
  }

  bool withinBudget(const llvm::SetVector<Operation *> &ops) {
    int64_t budget = 16 * 8 * 128;
    for (Operation *op : ops)
      if (cheapIntegerOp(op) && !isFromConstants(op->getResult(0))) {
        budget -= cast<VectorType>(op->getResult(0).getType()).getNumElements();
        if (budget < 0)
          return false;
      }
    return true;
  }

  // Whether libtpu may turn v into a constant.
  bool isFromConstants(Value v) {
    if (auto it = constant.find(v); it != constant.end())
      return it->second;
    Operation *def = v.getDefiningOp();
    bool is = def && (def->hasTrait<OpTrait::ConstantLike>() ||
                      (isPure(def) && !def->getNumRegions() && def->getNumOperands() &&
                       llvm::all_of(def->getOperands(),
                                    [&](Value o) { return isFromConstants(o); })));
    constant[v] = is;
    return is;
  }

  // Ops that only pass on whole registers of their operands.
  static bool passesRegisters(Operation *op) {
    if (isa<vector::ExtractStridedSliceOp>(op))
      return true;
    if (auto c = dyn_cast<vector::ShapeCastOp>(op)) {
      ArrayRef<int64_t> from = c.getSourceVectorType().getShape();
      ArrayRef<int64_t> to = c.getResultVectorType().getShape();
      return from.size() >= 2 && to.size() >= 2 && from.take_back(2) == to.take_back(2);
    }
#ifdef TUDA_HAVE_MOSAIC
    auto aligned = [](Type t) {
      auto vt = dyn_cast<VectorType>(t);
      if (!vt || vt.getRank() < 2 || !vt.getElementType().isIntOrFloat())
        return false;
      int64_t bits = std::max(vt.getElementTypeBitWidth(), 1u);
      return vt.getShape().back() % 128 == 0 &&
             vt.getDimSize(vt.getRank() - 2) % (8 * std::max<int64_t>(32 / bits, 1)) == 0;
    };
    return isa<tpu::ConcatenateOp>(op) && llvm::all_of(op->getOperandTypes(), aligned);
#else
    return false;
#endif
  }

  llvm::DenseMap<Value, bool> constant;
};

// Provenance check for 2-D vectors whose values are identical across all lanes
// of dim 1 (e.g. a column broadcast widened to Mx128, elementwise math on such
// vectors, or a kernel-private VMEM scratch buffer like Flash Attention's m_s
// or W8A8 GEMM's sx that only ever stores lane-replicated tiles).
static bool isLaneReplicated(Value v, llvm::SmallDenseSet<Value, 8> &assumed,
                             llvm::SmallDenseSet<Value, 8> &active);

static bool isPrivateScratchMemRef(Value buf) {
  if (buf.getDefiningOp<memref::AllocaOp>())
    return true;
  auto barg = dyn_cast<BlockArgument>(buf);
  if (!barg)
    return false;
  auto *parentOp = barg.getOwner()->getParentOp();
  auto f = dyn_cast_or_null<func::FuncOp>(parentOp);
  if (!f || barg.getOwner() != &f.getBody().front())
    return false;
  auto sc = f->getAttrOfType<IntegerAttr>("scratch_operands");
  if (!sc || sc.getInt() <= 0)
    return false;
  auto nScratch = static_cast<unsigned>(sc.getInt());
  return nScratch <= f.getNumArguments() &&
         barg.getArgNumber() >= f.getNumArguments() - nScratch;
}

struct ScopedSetInsert {
  llvm::SmallDenseSet<Value, 8> &set;
  Value val;
  bool inserted;
  ScopedSetInsert(llvm::SmallDenseSet<Value, 8> &s, Value v)
      : set(s), val(v), inserted(s.insert(v).second) {}
  ~ScopedSetInsert() {
    if (inserted)
      set.erase(val);
  }
};

static bool isScratchLaneReplicated(Value buf, VectorType vt,
                                    llvm::SmallDenseSet<Value, 8> &assumed,
                                    llvm::SmallDenseSet<Value, 8> &active) {
  if (assumed.contains(buf))
    return true;
  ScopedSetInsert activeGuard(active, buf);
  if (!activeGuard.inserted)
    return false;

  auto mt = dyn_cast<MemRefType>(buf.getType());
  if (!mt || mt.getRank() != 2 || mt.getShape() != vt.getShape())
    return false;
  if (!isPrivateScratchMemRef(buf))
    return false;

  SmallVector<Value, 4> stores;
  for (OpOperand &use : buf.getUses()) {
    Operation *u = use.getOwner();
    if (auto ld = dyn_cast<vector::LoadOp>(u)) {
      if (ld.getBase() != buf)
        return false;
      continue;
    }
    if (auto st = dyn_cast<vector::StoreOp>(u)) {
      if (st.getBase() != buf || st.getValueToStore().getType() != vt ||
          !llvm::all_of(st.getIndices(),
                        [](Value idx) { return matchPattern(idx, m_Zero()); }))
        return false;
      stores.push_back(st.getValueToStore());
      continue;
    }
    if (u->getName().getStringRef() == "tpu.vector_store") {
      if (u->getNumOperands() != 2u + static_cast<unsigned>(mt.getRank()) ||
          u->getOperand(1) != buf || u->getOperand(0).getType() != vt ||
          !llvm::all_of(u->getOperands().drop_front(2),
                        [](Value idx) { return matchPattern(idx, m_Zero()); }))
        return false;
      if (auto addAttr = u->getAttrOfType<BoolAttr>("add");
          addAttr && addAttr.getValue())
        return false;
      if (auto stAttr = u->getAttrOfType<DenseI32ArrayAttr>("strides");
          stAttr && !stAttr.empty())
        return false;
      stores.push_back(u->getOperand(0));
      continue;
    }
    return false;
  }
  if (stores.empty())
    return false;

  // Soundness of induction: at least one store must be lane-replicated without
  // assuming `buf` itself is already lane-replicated (the base case, e.g.
  // kv == 0 storing -inf). Once proven, `buf` may be assumed for self-updates.
  bool hasBase = false;
  for (Value sv : stores) {
    if (isLaneReplicated(sv, assumed, active)) {
      hasBase = true;
      break;
    }
  }
  if (!hasBase)
    return false;

  ScopedSetInsert assumeGuard(assumed, buf);
  for (Value sv : stores)
    if (!isLaneReplicated(sv, assumed, active))
      return false;
  return true;
}

static bool isLaneReplicated(Value v, llvm::SmallDenseSet<Value, 8> &assumed,
                             llvm::SmallDenseSet<Value, 8> &active) {
  if (!isa<VectorType>(v.getType()))
    return true;  // scalar
  auto vt = cast<VectorType>(v.getType());
  if (vt.getRank() == 1)
    return vt.getDimSize(0) == 1;
  if (vt.getRank() != 2)
    return false;
  if (vt.getDimSize(1) == 1)
    return true;
  if (assumed.contains(v))
    return true;
  ScopedSetInsert activeGuard(active, v);
  if (!activeGuard.inserted)
    return false;

  if (auto barg = dyn_cast<BlockArgument>(v)) {
    Block *blk = barg.getOwner();
    if (auto forOp = dyn_cast_or_null<scf::ForOp>(blk->getParentOp())) {
      unsigned numIVs = forOp.getNumInductionVars();
      if (barg.getArgNumber() < numIVs)
        return false;
      unsigned idx = barg.getArgNumber() - numIVs;
      if (!isLaneReplicated(forOp.getInitArgs()[idx], assumed, active))
        return false;
      ScopedSetInsert ag(assumed, v);
      auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      return isLaneReplicated(yieldOp.getOperand(idx), assumed, active);
    }
    auto whileOp = dyn_cast_or_null<scf::WhileOp>(blk->getParentOp());
    if (!whileOp)
      return false;
    unsigned idx = barg.getArgNumber();
    if (blk == &whileOp.getBefore().front()) {
      if (!isLaneReplicated(whileOp.getInits()[idx], assumed, active))
        return false;
      ScopedSetInsert ag(assumed, v);
      return isLaneReplicated(whileOp.getYieldOp().getResults()[idx], assumed,
                              active);
    }
    if (blk == &whileOp.getAfter().front())
      return isLaneReplicated(whileOp.getConditionOp().getArgs()[idx], assumed,
                              active);
    return false;
  }

  Operation *def = v.getDefiningOp();
  if (!def)
    return false;

  DenseElementsAttr dense;
  if (matchPattern(v, m_Constant(&dense)))
    return dense.isSplat();

  if (auto b = dyn_cast<vector::BroadcastOp>(def)) {
    Type st = b.getSource().getType();
    if (!isa<VectorType>(st))
      return true;
    auto svt = cast<VectorType>(st);
    return (svt.getRank() == 1 && svt.getDimSize(0) == 1) ||
           (svt.getRank() == 2 && svt.getDimSize(1) == 1);
  }

  if (auto ld = dyn_cast<vector::LoadOp>(def)) {
    if (!llvm::all_of(ld.getIndices(),
                      [](Value idx) { return matchPattern(idx, m_Zero()); }))
      return false;
    return isScratchLaneReplicated(ld.getBase(), vt, assumed, active);
  }

  if (auto ifOp = dyn_cast<scf::IfOp>(def)) {
    if (ifOp.getElseRegion().empty())
      return false;
    unsigned idx = cast<OpResult>(v).getResultNumber();
    auto thenY = cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
    auto elseY = cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());
    return isLaneReplicated(thenY.getOperand(idx), assumed, active) &&
           isLaneReplicated(elseY.getOperand(idx), assumed, active);
  }

  if (auto forOp = dyn_cast<scf::ForOp>(def)) {
    unsigned idx = cast<OpResult>(v).getResultNumber();
    if (!isLaneReplicated(forOp.getInitArgs()[idx], assumed, active))
      return false;
    ScopedSetInsert ag(assumed, forOp.getRegionIterArgs()[idx]);
    auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    return isLaneReplicated(yieldOp.getOperand(idx), assumed, active);
  }

  if (auto whileOp = dyn_cast<scf::WhileOp>(def)) {
    unsigned idx = cast<OpResult>(v).getResultNumber();
    if (!isLaneReplicated(whileOp.getInits()[idx], assumed, active))
      return false;
    ScopedSetInsert ag(assumed, whileOp.getBeforeArguments()[idx]);
    return isLaneReplicated(whileOp.getConditionOp().getArgs()[idx], assumed,
                            active) &&
           isLaneReplicated(whileOp.getYieldOp().getResults()[idx], assumed,
                            active);
  }

  if ((def->hasTrait<OpTrait::Elementwise>() ||
       def->getName().getStringRef() == "tpu.reciprocal") &&
      def->getNumRegions() == 0 && def->getNumResults() == 1) {
    return llvm::all_of(def->getOperands(), [&](Value opnd) {
      return isLaneReplicated(opnd, assumed, active);
    });
  }

  return false;
}

// Rewrites `broadcast<M, N, M, 1>(extract<0, c, M, 1, M, L>(v))` when `v` is
// provably lane-replicated along dim 1:
//   1. If `v` is itself `vector.broadcast(src)` from a scalar or (1|M)x1
//      column, fold directly to `vector.broadcast(src) -> vector<MxN>`.
//   2. If `N == L`, fold directly to `v` (0 ops).
//   3. Otherwise, when `L == 128`, emit Pallas's canonical
//      `vector.multi_reduction <maximumf|maxsi> [1] + shape_cast + broadcast`,
//      which Mosaic's vector layout pass folds into zero-overhead lane reuse
//      (whereas `extract_strided_slice` to Mx1 forces a ~7.5% slower gather).
struct FoldLaneReplicatedExtractBroadcast
    : OpRewritePattern<vector::BroadcastOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(vector::BroadcastOp bcast,
                                PatternRewriter &rw) const override {
    auto dst = dyn_cast<VectorType>(bcast.getType());
    auto colVt = dyn_cast<VectorType>(bcast.getSource().getType());
    if (!dst || !colVt || dst.getRank() != 2 || colVt.getRank() != 2)
      return failure();
    int64_t M = dst.getDimSize(0), N = dst.getDimSize(1);
    if (colVt.getDimSize(0) != M || colVt.getDimSize(1) != 1)
      return failure();

    auto ext = bcast.getSource().getDefiningOp<vector::ExtractStridedSliceOp>();
    if (!ext)
      return failure();
    Value v = ext.getSource();
    auto src = dyn_cast<VectorType>(v.getType());
    if (!src || src.getRank() != 2 || src.getDimSize(0) != M)
      return failure();
    int64_t L = src.getDimSize(1);
    if (L < 2)
      return failure();

    ArrayAttr offs = ext.getOffsets(), sizes = ext.getSizes(),
              strides = ext.getStrides();
    if (offs.size() != 2 || sizes.size() != 2 || strides.size() != 2)
      return failure();
    int64_t r0 = cast<IntegerAttr>(offs[0]).getInt();
    int64_t c0 = cast<IntegerAttr>(offs[1]).getInt();
    int64_t sm = cast<IntegerAttr>(sizes[0]).getInt();
    int64_t sn = cast<IntegerAttr>(sizes[1]).getInt();
    int64_t st0 = cast<IntegerAttr>(strides[0]).getInt();
    int64_t st1 = cast<IntegerAttr>(strides[1]).getInt();
    if (r0 != 0 || c0 < 0 || c0 >= L || sm != M || sn != 1 || st0 != 1 ||
        st1 != 1)
      return failure();

    // Fast path 1: broadcast(extract(broadcast(col))) -> broadcast(col).
    if (auto prev = v.getDefiningOp<vector::BroadcastOp>()) {
      Value ps = prev.getSource();
      if (!isa<VectorType>(ps.getType())) {
        rw.replaceOpWithNewOp<vector::BroadcastOp>(bcast, dst, ps);
        return success();
      }
      auto pvt = cast<VectorType>(ps.getType());
      if ((pvt.getRank() == 1 && pvt.getDimSize(0) == 1) ||
          (pvt.getRank() == 2 && pvt.getDimSize(1) == 1 &&
           (pvt.getDimSize(0) == 1 || pvt.getDimSize(0) == M))) {
        rw.replaceOpWithNewOp<vector::BroadcastOp>(bcast, dst, ps);
        return success();
      }
    }

    llvm::SmallDenseSet<Value, 8> assumed, active;
    if (!isLaneReplicated(v, assumed, active))
      return failure();

    // Fast path 2: broadcasting back to the exact same MxL shape is `v` itself.
    if (N == L) {
      rw.replaceOp(bcast, v);
      return success();
    }

    // Fast path 3: Mx128 lane-replicated vector widened to MxN.
    Type et = dst.getElementType();
    if (L != 128 || (!isa<FloatType>(et) && !et.isInteger(32)))
      return failure();

    auto redType = VectorType::get({M}, et);
    TypedAttr initAttr;
    vector::CombiningKind kind;
    if (auto ft = dyn_cast<FloatType>(et)) {
      kind = vector::CombiningKind::MAXIMUMF;
      initAttr = rw.getFloatAttr(
          et, APFloat::getInf(ft.getFloatSemantics(), /*Negative=*/true));
    } else {
      kind = vector::CombiningKind::MAXSI;
      initAttr = rw.getIntegerAttr(et, APInt::getSignedMinValue(32));
    }
    Value init = arith::ConstantOp::create(
        rw, bcast.getLoc(), DenseElementsAttr::get(redType, initAttr));
    Value red = vector::MultiDimReductionOp::create(
        rw, bcast.getLoc(), v, init, ArrayRef<bool>{false, true}, kind);
    Value col1 = vector::ShapeCastOp::create(
        rw, bcast.getLoc(), VectorType::get({M, 1}, et), red);
    rw.replaceOpWithNewOp<vector::BroadcastOp>(bcast, dst, col1);
    return success();
  }
};

// Carries every i1 of an scf.while as i32 (extui going in, trunci coming
// out). Only with the pass option i1-as-i32 (tuda-cc --i1-as-i32), for
// libtpu older than 0.0.54: there, on a TPU v5e, kernels with several i1
// values carried through nested scf.while loops (the flags of early returns
// and gotos) gave wrong results although Mosaic's LLO for them was right
// (fuzz seeds 159, 3146, 3265; Pallas kernels written the same way too).
// libtpu 0.0.54 and later run them correctly with the flags in i1, which is
// also what Pallas emits, so the default leaves them alone.
static void widenWhileI1(ModuleOp module) {
  SmallVector<scf::WhileOp> loops;
  module.walk([&](scf::WhileOp w) { loops.push_back(w); });
  // Each trunci made here, mapped to the i32 (0 or 1) that it narrows.
  llvm::SmallDenseMap<Value, Value> narrowed;
  for (scf::WhileOp w : loops) {
    auto isI1 = [](Type t) { return t.isInteger(1); };
    if (llvm::none_of(w.getInits().getTypes(), isI1) &&
        llvm::none_of(w.getResultTypes(), isI1))
      continue;
    OpBuilder b(w);
    Type i32 = b.getI32Type(), i1 = b.getI1Type();
    auto widen = [&](OpBuilder &bb, Value v) -> Value {
      if (!isI1(v.getType()))
        return v;
      if (Value w = narrowed.lookup(v))
        return w;
      APInt c;
      if (matchPattern(v, m_ConstantInt(&c))) {
        // A constant flag becomes an i32 constant at the top of the kernel.
        auto f = w->getParentOfType<func::FuncOp>();
        OpBuilder fb = OpBuilder::atBlockBegin(&f.getBody().front());
        return arith::ConstantIntOp::create(fb, v.getLoc(), i32,
                                            c.getZExtValue());
      }
      return arith::ExtUIOp::create(bb, v.getLoc(), i32, v);
    };
    SmallVector<Value> inits;
    for (Value v : w.getInits())
      inits.push_back(widen(b, v));
    SmallVector<Type> types;
    for (Type t : w.getResultTypes())
      types.push_back(isI1(t) ? i32 : t);
    auto nw = scf::WhileOp::create(b, w.getLoc(), types, inits);
    nw->setAttrs(w->getAttrs());
    nw.getBefore().takeBody(w.getBefore());
    nw.getAfter().takeBody(w.getAfter());
    for (Region *r : {&nw.getBefore(), &nw.getAfter()}) {
      Block &blk = r->front();
      OpBuilder bb = OpBuilder::atBlockBegin(&blk);
      for (BlockArgument a : blk.getArguments()) {
        if (!isI1(a.getType()))
          continue;
        a.setType(i32);
        if (a.use_empty())
          continue;
        auto t = arith::TruncIOp::create(bb, a.getLoc(), i1, a);
        a.replaceAllUsesExcept(t, t);
        narrowed[t] = a;
      }
    }
    scf::ConditionOp cond = nw.getConditionOp();
    OpBuilder cb(cond);
    for (OpOperand &o : cond.getArgsMutable())
      o.set(widen(cb, o.get()));
    scf::YieldOp y = nw.getYieldOp();
    OpBuilder yb(y);
    for (OpOperand &o : y.getResultsMutable())
      o.set(widen(yb, o.get()));
    b.setInsertionPointAfter(nw);
    for (unsigned i = 0, e = w.getNumResults(); i < e; ++i) {
      Value r = nw.getResult(i);
      if (isI1(w.getResult(i).getType())) {
        Value wide = r;
        r = arith::TruncIOp::create(b, w.getLoc(), i1, r);
        narrowed[r] = wide;
      }
      w.getResult(i).replaceAllUsesWith(r);
    }
    w.erase();
  }
  // An extui of one of those truncs (a flag of an inner loop carried on by
  // the outer one) is the i32 itself.
  SmallVector<arith::ExtUIOp> exts;
  module.walk([&](arith::ExtUIOp e) { exts.push_back(e); });
  for (arith::ExtUIOp e : exts)
    if (Value wide = narrowed.lookup(e.getIn()))
      if (wide.getType() == e.getType()) {
        e.replaceAllUsesWith(wide);
        e.erase();
      }
  for (auto [t, wide] : narrowed)
    if (t.use_empty())
      t.getDefiningOp()->erase();
}

// Same for the i1 results of an scf.if: an i1 yielded out of nested ifs
// also came out wrong on a v5e (fuzz seed 3503) and is right as i32.
static void widenIfI1(ModuleOp module) {
  SmallVector<scf::IfOp> ifs;
  module.walk([&](scf::IfOp op) { ifs.push_back(op); });
  for (scf::IfOp op : ifs) {
    auto isI1 = [](Type t) { return t.isInteger(1); };
    if (llvm::none_of(op.getResultTypes(), isI1))
      continue;
    OpBuilder b(op);
    Type i32 = b.getI32Type(), i1 = b.getI1Type();
    SmallVector<Type> types;
    for (Type t : op.getResultTypes())
      types.push_back(isI1(t) ? i32 : t);
    auto nf = scf::IfOp::create(b, op.getLoc(), types, op.getCondition(),
                                /*withElseRegion=*/false);
    nf->setAttrs(op->getAttrs());
    nf.getThenRegion().takeBody(op.getThenRegion());
    nf.getElseRegion().takeBody(op.getElseRegion());
    for (Region *r : {&nf.getThenRegion(), &nf.getElseRegion()}) {
      auto y = cast<scf::YieldOp>(r->front().getTerminator());
      OpBuilder yb(y);
      for (OpOperand &o : y.getResultsMutable())
        if (isI1(o.get().getType()))
          o.set(arith::ExtUIOp::create(yb, o.get().getLoc(), i32, o.get()));
    }
    b.setInsertionPointAfter(nf);
    for (unsigned i = 0, e = op.getNumResults(); i < e; ++i) {
      Value r = nf.getResult(i);
      if (isI1(op.getResult(i).getType()))
        r = arith::TruncIOp::create(b, op.getLoc(), i1, r);
      op.getResult(i).replaceAllUsesWith(r);
    }
    op.erase();
  }
}

// Descending C++ loops lower to scf.while. Unlike scf.for, libtpu does
// not infer alignment from their induction variables. For the recurrence
//   before(init) -> condition(..., iv) -> after(iv) -> yield(iv +/- step)
// any power of two dividing both init and step divides every value of iv,
// including across i32 wraparound. Leave conditional updates and permuted
// loop arguments alone. Only annotate variables used to form addresses.
static void markWhileAlignment(ModuleOp module) {
#ifdef TUDA_HAVE_MOSAIC
  auto address = [](Operation *op) {
    return isa<arith::IndexCastOp, arith::IndexCastUIOp, tpu::MemRefSliceOp>(op);
  };
  module.walk([&](scf::WhileOp w) {
    for (auto [i, a] : llvm::enumerate(w.getAfterArguments())) {
      if (!a.getType().isInteger(32) || i >= w.getInits().size() ||
          w.getConditionOp().getArgs()[i] != w.getBeforeArguments()[i])
        continue;
      Value next = w.getYieldOp().getOperand(i);
      Operation *update = next.getDefiningOp();
      if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp>(update) ||
          update->getOperand(0) != a)
        continue;
      APInt init, step;
      if (!matchPattern(w.getInits()[i], m_ConstantInt(&init)) ||
          !matchPattern(update->getOperand(1), m_ConstantInt(&step)))
        continue;
      unsigned bits = std::min<unsigned>(7, (init | step).countr_zero());
      if (!bits)
        continue;
      SmallVector<OpOperand *> uses;
      for (OpOperand &u : a.getUses()) {
        Operation *op = u.getOwner();
        if (address(op) || (isa<arith::AddIOp, arith::SubIOp>(op) &&
                            llvm::any_of(op->getUsers(), address)))
          uses.push_back(&u);
      }
      if (uses.empty())
        continue;
      OpBuilder b = OpBuilder::atBlockBegin(a.getOwner());
      auto hint = tpu::AssumeMultipleOp::create(b, w.getLoc(), a.getType(),
                                                 a, b.getI32IntegerAttr(1 << bits));
      for (OpOperand *u : uses)
        u->set(hint.getResult());
    }
  });
#endif
}

struct MosaicCanonicalizeAndVerifyPass
    : PassWrapper<MosaicCanonicalizeAndVerifyPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MosaicCanonicalizeAndVerifyPass)

  MosaicCanonicalizeAndVerifyPass() = default;
  explicit MosaicCanonicalizeAndVerifyPass(bool i1AsI32) { this->i1AsI32 = i1AsI32; }
  MosaicCanonicalizeAndVerifyPass(const MosaicCanonicalizeAndVerifyPass &o)
      : PassWrapper(o) {}

  Option<bool> i1AsI32{
      *this, "i1-as-i32",
      llvm::cl::desc("Carry the i1 values of scf.while loops and the i1 "
                     "results of scf.if ops as i32 (for libtpu < 0.0.55, "
                     "which computes nested i1 loop flags wrongly)"),
      llvm::cl::init(false)};

  StringRef getArgument() const final {
    return "tuda-mosaic-canonicalize-verify";
  }
  StringRef getDescription() const final {
    return "Canonicalize the Mosaic kernel, drop casts, check hardware "
           "constraints and that no CIR remains";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createReconcileUnrealizedCastsPass());
    // CSE before the last canonicalize, as Mosaic's own pipeline does: it
    // can turn a compare into a constant and so let an scf.if fold into a
    // select. Doing it here lets BroadcastSelectCondition fix that select.
    pm.addPass(createCSEPass());
    pm.addPass(createCanonicalizerPass());
    auto canonicalize = [&]() -> LogicalResult {
      if (failed(runPipeline(pm, module)))
        return failure();
      RewritePatternSet ps(module.getContext());
      ps.add<ExtSIAndOneToExtUI, CmpExtBoolWithZero, FoldI32Doubling, RoundF64Constant,
             BroadcastSelectCondition, FoldLaneReplicatedExtractBroadcast>(
          module.getContext());
      return applyPatternsGreedily(module, std::move(ps));
    };
    if (failed(canonicalize()))
      return signalPassFailure();
    bool legalized = false;
    for (auto f : module.getOps<func::FuncOp>())
      if (failed(legalizeForTpu(f, &legalized)))
        return signalPassFailure();
    bool hoisted = HoistFromIfs().run(module);
    if ((legalized || hoisted) && failed(canonicalize()))
      return signalPassFailure();
    for (auto f : module.getOps<func::FuncOp>()) {
      fixLoopStarts(f);
      keepLoopStores(f);
    }
    markWhileAlignment(module);
    if (i1AsI32) {
      widenWhileI1(module);
      widenIfI1(module);
    }
    {
      OpPassManager cse(ModuleOp::getOperationName());
      cse.addPass(createCSEPass());  // merge the constants it made
      if (failed(runPipeline(cse, module)))
        return signalPassFailure();
    }

    for (auto f : module.getOps<func::FuncOp>())
      f->removeAttr(kMayAliasAttr);

    // 1. No CIR left.
    WalkResult wr = module.walk([&](Operation *op) {
      auto bad = [&](const Twine &what) {
        op->emitError("CIR ") << what << " survived lowering to Mosaic";
        return WalkResult::interrupt();
      };
      if (op->getDialect() && isa<cir::CIRDialect>(op->getDialect()))
        return bad("operation");
      if (isa<UnrealizedConversionCastOp>(op))
        return bad("type cast (builtin.unrealized_conversion_cast)");
      for (Type t : op->getOperandTypes())
        if (isCIR(t))
          return bad("type");
      for (Type t : op->getResultTypes())
        if (isCIR(t))
          return bad("type");
      for (Region &r : op->getRegions())
        for (Block &b : r)
          for (BlockArgument a : b.getArguments())
            if (isCIR(a.getType()))
              return bad("type");
      for (NamedAttribute a : op->getAttrs())
        if (isa<cir::CIRDialect>(a.getValue().getDialect()))
          return bad("attribute");
      return WalkResult::advance();
    });
    if (wr.wasInterrupted())
      return signalPassFailure();

    // libtpu would reject this too, but only on the TPU machine.
    wr = module.walk([&](Operation *op) {
      auto isF64 = [](Type t) { return getElementTypeOrSelf(t).isF64(); };
      if (llvm::none_of(op->getOperandTypes(), isF64) &&
          llvm::none_of(op->getResultTypes(), isF64))
        return WalkResult::advance();
      if (op->hasTrait<OpTrait::ConstantLike>())
        return WalkResult::advance();  // report the op that uses it
      op->emitError("double arithmetic in a TPU kernel: the TPU has no 64-bit "
                    "floating point; use float (0.1f, not 0.1)");
      return WalkResult::interrupt();
    });
    if (wr.wasInterrupted())
      return signalPassFailure();

    // 2. Block shape alignment of windowed VMEM operands.
    for (auto f : module.getOps<func::FuncOp>()) {
      if (!f->hasAttr("window_params"))
        continue;
      for (BlockArgument arg : f.getArguments()) {
        auto mt = dyn_cast<MemRefType>(arg.getType());
        if (!mt || !isVmem(mt) || mt.getRank() < 2)
          continue;
        unsigned bits = mt.getElementTypeBitWidth();
        int64_t sub = sublaneTile(bits);
        ArrayRef<int64_t> s = mt.getShape();
        // Less than a tile is fine when it is all of the array's dim, which
        // is not visible here: tuda-cc checks it.
        int64_t rows = s[s.size() - 2], cols = s.back();
        if ((cols > 128 && cols % 128) || (rows > sub && rows % sub)) {
          auto grid = f->getAttrOfType<DenseI64ArrayAttr>("iteration_bounds");
          f.emitError("VMEM block ")
              << mt << " (kernel parameter "
              << arg.getArgNumber() + 1 - (grid ? grid.size() : 0)
              << ") violates the TPU tiling: last dim must be a multiple of "
                 "128 and second-minor a multiple of "
              << sub << " for " << bits
              << "-bit elements, or less when it is all of the array's";
          return signalPassFailure();
        }
      }
    }

    // 3. Verify (with the real tpu dialect this checks tpu ops and attrs).
    if (failed(verify(module)))
      return signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createMosaicCanonicalizeAndVerifyPass(bool i1AsI32) {
  return std::make_unique<MosaicCanonicalizeAndVerifyPass>(i1AsI32);
}

} // namespace tuda
