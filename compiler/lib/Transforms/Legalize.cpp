// Pass --tuda-mosaic-legalize
//
// Rewrites what C++ code has and libtpu does not compile. Every rewrite gives
// the same result for all inputs.
//
// Scalars: a TensorCore computes on i1, i32 and f32. long, size_t and
// ptrdiff_t (std::array, sizeof), short and char variables and double literals
// become
//
//   i8, i16   an i32 holding the sign-extended value
//   i64       two i32, low and high half; the high half is dead code wherever
//             only the low one is used (an index, a cast to int)
//   f64       the same operation on f32 where rounding to float afterwards
//             gives the same number; double arithmetic that is left is
//             reported by --tuda-mosaic-canonicalize-verify
//
// Operations: fmax / fmin (arith.maxnumf), copysign, and trunc, pow, popcount
// and ctz of a scalar are made of others.
//
// A kernel without any of these is not touched at all.

#include "Legalize.h"
#include "tuda/compiler/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Threading.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {
namespace {

// The width of an integer that has no scalar arithmetic; 0 for other types.
unsigned oddWidth(Type t) {
  auto i = dyn_cast<IntegerType>(t);
  return i && i.getWidth() != 1 && i.getWidth() != 32 ? i.getWidth() : 0;
}

bool isWide(Type t) { return t.isInteger(64); }

bool isComputeOp(Operation *op) {
  return isa_and_nonnull<arith::ArithDialect, math::MathDialect,
                         scf::SCFDialect>(op->getDialect());
}

// Conversions and constants of i8 and i16 scalars, and loops that carry them,
// are fine; everything else needs i32.
bool allowsNarrowInts(Operation *op) {
  if (auto y = dyn_cast<scf::YieldOp>(op))
    return isa<scf::ForOp>(y->getParentOp());
  return isa<arith::ConstantOp, arith::TruncIOp, arith::ExtSIOp,
             arith::ExtUIOp, arith::SIToFPOp, arith::UIToFPOp,
             arith::FPToSIOp, arith::FPToUIOp, scf::ForOp>(op);
}

// min and max of i8 and i16 tiles. MLIR makes them of i32 ones between
// conversions; a v5e has none.
bool isNarrowMinMax(Operation *op) {
  return isa<arith::MinSIOp, arith::MaxSIOp, arith::MinUIOp, arith::MaxUIOp>(op) &&
         isa<VectorType>(op->getResult(0).getType()) &&
         getElementTypeOrSelf(op->getResult(0)).getIntOrFloatBitWidth() < 32;
}

// Operations libtpu has no lowering for; the scalar-only ones exist on
// vectors.
bool needsExpansion(Operation *op) {
  if (isa<arith::MaxNumFOp, arith::MinNumFOp, math::CopySignOp>(op) ||
      isNarrowMinMax(op))
    return true;
  return isa<math::TruncOp, math::PowFOp, math::CtPopOp,
             math::CountTrailingZerosOp>(op) &&
         !isa<VectorType>(op->getResult(0).getType());
}

bool needsWork(Operation *op) {
  if (!isComputeOp(op))
    return false;
  if (needsExpansion(op))
    return true;
  bool narrow = allowsNarrowInts(op);
  auto bad = [&](Type t) {
    return t.isF64() || isWide(t) || (oddWidth(t) && !narrow);
  };
  return llvm::any_of(op->getOperandTypes(), bad) ||
         llvm::any_of(op->getResultTypes(), bad);
}

//===----------------------------------------------------------------------===//
// f64
//===----------------------------------------------------------------------===//

// Whether the double v is known to hold a value of type float.
bool holdsF32(Value v) {
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (auto e = dyn_cast<arith::ExtFOp>(def))
    return !e.getIn().getType().isF64();
  FloatAttr c;
  if (matchPattern(v, m_Constant(&c))) {
    APFloat x = c.getValue();
    bool lost = false;
    x.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
    return !lost;
  }
  if (isa<arith::NegFOp, math::AbsFOp>(def))
    return holdsF32(def->getOperand(0));
  if (auto s = dyn_cast<arith::SelectOp>(def))
    return holdsF32(s.getTrueValue()) && holdsF32(s.getFalseValue());
  return false;
}

// That value as an f32.
Value asF32(OpBuilder &b, Value v) {
  Operation *def = v.getDefiningOp();
  Location loc = def->getLoc();
  Type f32 = b.getF32Type();
  if (auto e = dyn_cast<arith::ExtFOp>(def)) {
    Value in = e.getIn();
    return in.getType().isF32()
               ? in
               : Value(arith::ExtFOp::create(b, loc, f32, in));
  }
  if (auto c = dyn_cast<arith::ConstantOp>(def)) {
    APFloat x = cast<FloatAttr>(c.getValue()).getValue();
    bool lost;
    x.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
    return arith::ConstantOp::create(b, loc, b.getFloatAttr(f32, x));
  }
  if (isa<arith::NegFOp>(def))
    return arith::NegFOp::create(b, loc, asF32(b, def->getOperand(0)));
  if (isa<math::AbsFOp>(def))
    return math::AbsFOp::create(b, loc, asF32(b, def->getOperand(0)));
  auto s = cast<arith::SelectOp>(def);
  Value x = asF32(b, s.getTrueValue()), y = asF32(b, s.getFalseValue());
  return arith::SelectOp::create(b, loc, s.getCondition(), x, y);
}

// float(a op b) on doubles that hold floats is a op b on the floats: a double
// has more than twice the bits of a float plus two, so that rounding twice is
// rounding once for + - * / and sqrt (not for fma); the rounding functions are
// exact. For exp, sin ... the TPU's float function is what std::exp(float)
// gives too.
struct NarrowTruncF : OpRewritePattern<arith::TruncFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::TruncFOp op,
                                PatternRewriter &rw) const override {
    Value in = op.getIn();
    Operation *def = in.getDefiningOp();
    if (!in.getType().isF64() || !op.getType().isF32() || !def)
      return failure();
    FloatAttr c;
    if (matchPattern(in, m_Constant(&c))) {
      APFloat x = c.getValue();
      bool lost;
      x.convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
      rw.replaceOpWithNewOp<arith::ConstantOp>(
          op, rw.getFloatAttr(rw.getF32Type(), x));
      return success();
    }
    if (isa<arith::SIToFPOp, arith::UIToFPOp>(def)) {
      // A double holds every 32-bit integer.
      if (def->getOperand(0).getType().getIntOrFloatBitWidth() > 32)
        return failure();
      return replace(op, def, def->getOperands(), rw);
    }
    if (auto s = dyn_cast<arith::SelectOp>(def)) {
      Value x = arith::TruncFOp::create(rw, op.getLoc(), op.getType(),
                                        s.getTrueValue());
      Value y = arith::TruncFOp::create(rw, op.getLoc(), op.getType(),
                                        s.getFalseValue());
      rw.replaceOpWithNewOp<arith::SelectOp>(op, s.getCondition(), x, y);
      return success();
    }
    if (!isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::NegFOp, arith::MaximumFOp, arith::MinimumFOp>(def) &&
        !(isa_and_nonnull<math::MathDialect>(def->getDialect()) &&
          !isa<math::FmaOp>(def) &&
          llvm::all_of(def->getOperandTypes(),
                       [](Type t) { return t.isF64(); })))
      return failure();
    if (!llvm::all_of(def->getOperands(), holdsF32))
      return failure();
    SmallVector<Value> args;
    for (Value v : def->getOperands())
      args.push_back(asF32(rw, v));
    return replace(op, def, args, rw);
  }

  static LogicalResult replace(arith::TruncFOp op, Operation *def,
                               ValueRange args, PatternRewriter &rw) {
    OperationState st(def->getLoc(), def->getName());
    st.addOperands(args);
    st.addTypes(op.getType());
    st.addAttributes(def->getAttrs());
    rw.replaceOp(op, rw.create(st)->getResults());
    return success();
  }
};

struct NarrowCmpF : OpRewritePattern<arith::CmpFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::CmpFOp op,
                                PatternRewriter &rw) const override {
    if (!op.getLhs().getType().isF64() || !holdsF32(op.getLhs()) ||
        !holdsF32(op.getRhs()))
      return failure();
    Value a = asF32(rw, op.getLhs()), b = asF32(rw, op.getRhs());
    rw.replaceOpWithNewOp<arith::CmpFOp>(op, op.getPredicate(), a, b);
    return success();
  }
};

template <typename CastOp> struct NarrowFToI : OpRewritePattern<CastOp> {
  using OpRewritePattern<CastOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(CastOp op,
                                PatternRewriter &rw) const override {
    if (!op.getIn().getType().isF64() || !holdsF32(op.getIn()))
      return failure();
    rw.replaceOpWithNewOp<CastOp>(op, op.getType(), asF32(rw, op.getIn()));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Missing operations
//===----------------------------------------------------------------------===//

bool isF32OrVector(Type t) { return isa<VectorType>(t) || t.isF32(); }

// fmax(a, b): the larger one, or the other one when one is a NaN. The TPU's
// ordered compares are false for a NaN, so a >= b ? a : b gives b for a NaN a.
template <typename Op, arith::CmpFPredicate Pred>
struct ExpandMaxNum : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    Value a = op.getLhs(), b = op.getRhs();
    if (!isF32OrVector(a.getType()))
      return failure();
    Location loc = op.getLoc();
    Value r = arith::SelectOp::create(
        rw, loc, arith::CmpFOp::create(rw, loc, Pred, a, b), a, b);
    FloatAttr c;
    SplatElementsAttr s;
    bool isNumber = matchPattern(b, m_Constant(&c)) && !c.getValue().isNaN();
    if (matchPattern(b, m_Constant(&s)))
      isNumber = !s.getSplatValue<APFloat>().isNaN();
    if (!isNumber)
      r = arith::SelectOp::create(
          rw, loc,
          arith::CmpFOp::create(rw, loc, arith::CmpFPredicate::OEQ, b, b), r,
          a);
    rw.replaceOp(op, r);
    return success();
  }
};

Value constantOf(OpBuilder &b, Location loc, Type t, TypedAttr scalar) {
  if (auto vt = dyn_cast<VectorType>(t))
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vt, scalar));
  return arith::ConstantOp::create(b, loc, scalar);
}

// a < b ? a : b, compared as i32.
template <class Op, arith::CmpIPredicate Pred, class Ext>
struct ExpandNarrowMinMax : OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  LogicalResult matchAndRewrite(Op op, PatternRewriter &rw) const override {
    if (!isNarrowMinMax(op))
      return failure();
    auto wide = cast<VectorType>(op.getType()).clone(rw.getI32Type());
    Value a = Ext::create(rw, op.getLoc(), wide, op.getLhs());
    Value b = Ext::create(rw, op.getLoc(), wide, op.getRhs());
    Value first = arith::CmpIOp::create(rw, op.getLoc(), Pred, a, b);
    rw.replaceOpWithNewOp<arith::SelectOp>(op, first, op.getLhs(), op.getRhs());
    return success();
  }
};

struct ExpandCopySign : OpRewritePattern<math::CopySignOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::CopySignOp op,
                                PatternRewriter &rw) const override {
    Type t = op.getType(), et = getElementTypeOrSelf(t);
    if (!isF32OrVector(t))
      return failure();
    Location loc = op.getLoc();
    Type it = rw.getIntegerType(et.getIntOrFloatBitWidth());
    Type bits = it;
    if (auto vt = dyn_cast<VectorType>(t))
      bits = VectorType::get(vt.getShape(), it);
    Value sign = arith::BitcastOp::create(rw, loc, bits, op.getRhs());
    Value neg = arith::CmpIOp::create(
        rw, loc, arith::CmpIPredicate::slt, sign,
        constantOf(rw, loc, bits, rw.getIntegerAttr(it, 0)));
    Value mag = math::AbsFOp::create(rw, loc, op.getLhs());
    rw.replaceOpWithNewOp<arith::SelectOp>(
        op, neg, arith::NegFOp::create(rw, loc, mag), mag);
    return success();
  }
};

struct ExpandTrunc : OpRewritePattern<math::TruncOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::TruncOp op,
                                PatternRewriter &rw) const override {
    Value x = op.getOperand();
    if (!x.getType().isF32())
      return failure();
    Location loc = op.getLoc();
    Value zero = arith::ConstantOp::create(rw, loc, rw.getF32FloatAttr(0.0f));
    rw.replaceOpWithNewOp<arith::SelectOp>(
        op,
        arith::CmpFOp::create(rw, loc, arith::CmpFPredicate::OGE, x, zero),
        math::FloorOp::create(rw, loc, x), math::CeilOp::create(rw, loc, x));
    return success();
  }
};

// The vector instruction on a splat; element 0 of its result.
struct ExpandPow : OpRewritePattern<math::PowFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::PowFOp op,
                                PatternRewriter &rw) const override {
    if (!op.getType().isF32())
      return failure();
    Location loc = op.getLoc();
    auto vt = VectorType::get({8, 128}, rw.getF32Type());
    Value a = vector::BroadcastOp::create(rw, loc, vt, op.getLhs());
    Value b = vector::BroadcastOp::create(rw, loc, vt, op.getRhs());
    Value r = math::PowFOp::create(rw, loc, a, b);
    r = vector::ExtractStridedSliceOp::create(rw, loc, r, ArrayRef<int64_t>{0, 0},
                                              ArrayRef<int64_t>{1, 1},
                                              ArrayRef<int64_t>{1, 1});
    rw.replaceOpWithNewOp<vector::ExtractOp>(op, r, ArrayRef<int64_t>{0, 0});
    return success();
  }
};

struct ExpandCtPop : OpRewritePattern<math::CtPopOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::CtPopOp op,
                                PatternRewriter &rw) const override {
    if (!op.getType().isInteger(32))
      return failure();
    ImplicitLocOpBuilder b(op.getLoc(), rw);
    auto c = [&](uint32_t v) -> Value {
      return arith::ConstantOp::create(b, b.getI32IntegerAttr(int32_t(v)));
    };
    auto field = [&](Value v, int shift, uint32_t mask) -> Value {
      Value s = shift ? Value(arith::ShRUIOp::create(b, v, c(shift))) : v;
      return arith::AndIOp::create(b, s, c(mask));
    };
    // Counts in fields of 2, 4 and 8 bits, then the sum of the four bytes.
    Value x = op.getOperand();
    x = arith::SubIOp::create(b, x, field(x, 1, 0x55555555));
    x = arith::AddIOp::create(b, field(x, 0, 0x33333333),
                              field(x, 2, 0x33333333));
    x = arith::AddIOp::create(b, x, arith::ShRUIOp::create(b, x, c(4)));
    x = arith::MulIOp::create(b, field(x, 0, 0x0f0f0f0f), c(0x01010101));
    rw.replaceOpWithNewOp<arith::ShRUIOp>(op, x, c(24));
    return success();
  }
};

struct ExpandCtz : OpRewritePattern<math::CountTrailingZerosOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(math::CountTrailingZerosOp op,
                                PatternRewriter &rw) const override {
    if (!op.getType().isInteger(32))
      return failure();
    ImplicitLocOpBuilder b(op.getLoc(), rw);
    auto c = [&](int32_t v) -> Value {
      return arith::ConstantOp::create(b, b.getI32IntegerAttr(v));
    };
    // The lowest one bit has 31 - ctz zeros in front; none for 0.
    Value x = op.getOperand();
    Value low = arith::AndIOp::create(b, x, arith::SubIOp::create(b, c(0), x));
    Value n = arith::SubIOp::create(
        b, c(31), math::CountLeadingZerosOp::create(b, low));
    Value none = arith::CmpIOp::create(b, arith::CmpIPredicate::eq, x, c(0));
    rw.replaceOpWithNewOp<arith::SelectOp>(op, none, c(32), n);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// i8, i16, i64
//===----------------------------------------------------------------------===//

// An i64 as two i32.
struct Wide {
  Value lo, hi;
};

// i32 arithmetic, and i64 arithmetic made of it.
struct Emitter {
  OpBuilder &b;
  Location loc;

  Value c(int64_t v) {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(int32_t(v)));
  }
  Value add(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
  Value sub(Value x, Value y) { return arith::SubIOp::create(b, loc, x, y); }
  Value mul(Value x, Value y) { return arith::MulIOp::create(b, loc, x, y); }
  Value band(Value x, Value y) { return arith::AndIOp::create(b, loc, x, y); }
  Value bor(Value x, Value y) { return arith::OrIOp::create(b, loc, x, y); }
  Value bxor(Value x, Value y) { return arith::XOrIOp::create(b, loc, x, y); }
  Value shl(Value x, Value y) { return arith::ShLIOp::create(b, loc, x, y); }
  Value shr(Value x, Value y) { return arith::ShRUIOp::create(b, loc, x, y); }
  Value sar(Value x, Value y) { return arith::ShRSIOp::create(b, loc, x, y); }
  Value cmp(arith::CmpIPredicate p, Value x, Value y) {
    return arith::CmpIOp::create(b, loc, p, x, y);
  }
  Value sel(Value cond, Value x, Value y) {
    return arith::SelectOp::create(b, loc, cond, x, y);
  }
  Value zext(Value i1) {
    return arith::ExtUIOp::create(b, loc, b.getI32Type(), i1);
  }

  // The sign-extended low w bits.
  Value low(Value x, unsigned w) {
    return sar(shl(x, c(32 - w)), c(32 - w));
  }
  Value zeroHigh(Value x, unsigned w) {
    return band(x, c((int64_t(1) << w) - 1));
  }

  Wide wide(int64_t v) { return {c(int32_t(v)), c(int32_t(v >> 32))}; }
  Wide sext(Value x) { return {x, sar(x, c(31))}; }
  Wide zextWide(Value x) { return {x, c(0)}; }

  static std::optional<int32_t> constant(Value v) {
    APInt a;
    if (!matchPattern(v, m_ConstantInt(&a)))
      return std::nullopt;
    return int32_t(a.getSExtValue());
  }
  // Whether x is known to be the sign (zero) extension of its low half.
  static bool isSext(Wide x) {
    auto lo = constant(x.lo), hi = constant(x.hi);
    if (lo && hi)
      return *hi == *lo >> 31;
    auto s = x.hi.getDefiningOp<arith::ShRSIOp>();
    return s && s.getLhs() == x.lo && constant(s.getRhs()) == 31;
  }
  static bool isZext(Wide x) { return constant(x.hi) == 0; }

  Wide add(Wide x, Wide y) {
    Value lo = add(x.lo, y.lo);
    Value carry = zext(cmp(arith::CmpIPredicate::ult, lo, x.lo));
    return {lo, add(add(x.hi, y.hi), carry)};
  }
  Wide sub(Wide x, Wide y) {
    Value borrow = zext(cmp(arith::CmpIPredicate::ult, x.lo, y.lo));
    return {sub(x.lo, y.lo), sub(sub(x.hi, y.hi), borrow)};
  }
  Wide neg(Wide x) { return sub(wide(0), x); }
  Wide sel(Value cond, Wide x, Wide y) {
    return {sel(cond, x.lo, y.lo), sel(cond, x.hi, y.hi)};
  }
  // The high half of the unsigned 64-bit product, from 16-bit digits.
  Value mulhu(Value x, Value y) {
    Value m = c(0xffff), s = c(16);
    Value x0 = band(x, m), x1 = shr(x, s), y0 = band(y, m), y1 = shr(y, s);
    Value t = mul(x0, y0);
    Value u = add(mul(x1, y0), shr(t, s));
    Value v = add(mul(x0, y1), band(u, m));
    return add(add(mul(x1, y1), shr(u, s)), shr(v, s));
  }
  Wide mul(Wide x, Wide y) {
    Value hi = add(add(mulhu(x.lo, y.lo), mul(x.lo, y.hi)), mul(x.hi, y.lo));
    return {mul(x.lo, y.lo), hi};
  }
  // Shifts by n (an i32 in [0, 64)).
  Wide shl(Wide x, Value n) {
    Value m = band(n, c(31)), big = cmp(arith::CmpIPredicate::uge, n, c(32));
    Value lo = shl(x.lo, m);
    Value hi = bor(shl(x.hi, m), shr(shr(x.lo, c(1)), sub(c(31), m)));
    return {sel(big, c(0), lo), sel(big, lo, hi)};
  }
  Wide shr(Wide x, Value n, bool arithmetic) {
    Value m = band(n, c(31)), big = cmp(arith::CmpIPredicate::uge, n, c(32));
    Value hi = arithmetic ? sar(x.hi, m) : shr(x.hi, m);
    Value lo = bor(shr(x.lo, m), shl(shl(x.hi, c(1)), sub(c(31), m)));
    Value fill = arithmetic ? sar(x.hi, c(31)) : c(0);
    return {sel(big, hi, lo), sel(big, fill, hi)};
  }
  Value cmp(arith::CmpIPredicate p, Wide x, Wide y) {
    using P = arith::CmpIPredicate;
    // Sign extension keeps the signed and the unsigned order, zero extension
    // the unsigned one (of values that are not negative as i64).
    if (isSext(x) && isSext(y))
      return cmp(p, x.lo, y.lo);
    if (p == P::eq || p == P::ne)
      return cmp(p, bor(bxor(x.lo, y.lo), bxor(x.hi, y.hi)), c(0));
    P low = p;
    switch (p) {
    case P::slt: low = P::ult; break;
    case P::sle: low = P::ule; break;
    case P::sgt: low = P::ugt; break;
    case P::sge: low = P::uge; break;
    default: break;
    }
    if (isZext(x) && isZext(y))
      return cmp(low, x.lo, y.lo);
    return sel(cmp(P::eq, x.hi, y.hi), cmp(low, x.lo, y.lo),
               cmp(p, x.hi, y.hi));
  }
  Value negative(Wide x) {
    return cmp(arith::CmpIPredicate::slt, x.hi, c(0));
  }
  Wide abs(Wide x) { return sel(negative(x), neg(x), x); }

  // Unsigned quotient and remainder. When both fit in 32 bits (nearly always)
  // one hardware division, otherwise 64 steps of shift and subtract.
  std::pair<Wide, Wide> divRem(Wide n, Wide d) {
    auto small = [&]() -> SmallVector<Value> {
      return {arith::DivUIOp::create(b, loc, n.lo, d.lo), c(0),
              arith::RemUIOp::create(b, loc, n.lo, d.lo), c(0)};
    };
    if (isZext(n) && isZext(d)) {
      SmallVector<Value> r = small();
      return {{r[0], r[1]}, {r[2], r[3]}};
    }
    Value fits = cmp(arith::CmpIPredicate::eq, bor(n.hi, d.hi), c(0));
    auto ifOp = scf::IfOp::create(
        b, loc, fits,
        [&](OpBuilder &, Location) { scf::YieldOp::create(b, loc, small()); },
        [&](OpBuilder &, Location) {
          Value zero = c(0), one = c(1);
          auto loop = scf::ForOp::create(
              b, loc, zero, c(64), one, ValueRange{n.lo, n.hi, zero, zero},
              [&](OpBuilder &, Location, Value, ValueRange a) {
                // q shifts out the dividend's bits and in the quotient's.
                Wide q{a[0], a[1]}, r{a[2], a[3]};
                Value over = cmp(arith::CmpIPredicate::slt, r.hi, zero);
                r = {bor(shl(r.lo, one), shr(q.hi, c(31))),
                     bor(shl(r.hi, one), shr(r.lo, c(31)))};
                q = {shl(q.lo, one), bor(shl(q.hi, one), shr(q.lo, c(31)))};
                Value ge = arith::OrIOp::create(
                    b, loc, over, cmp(arith::CmpIPredicate::uge, r, d));
                r = sel(ge, sub(r, d), r);
                q.lo = bor(q.lo, zext(ge));
                scf::YieldOp::create(b, loc,
                                     ValueRange{q.lo, q.hi, r.lo, r.hi});
              });
          scf::YieldOp::create(b, loc, loop.getResults());
        });
    return {{ifOp.getResult(0), ifOp.getResult(1)},
            {ifOp.getResult(2), ifOp.getResult(3)}};
  }
  Wide div(Wide x, Wide y, bool isSigned, bool remainder) {
    if (!isSigned) {
      auto [q, r] = divRem(x, y);
      return remainder ? r : q;
    }
    if (isSext(x) && isSext(y)) {
      // Fits, except INT_MIN / -1.
      if (remainder && !(constant(y.lo) && constant(y.lo) != -1)) {
        // INT_MIN % -1 is not defined for i32; it is 0.
        Value m1 = cmp(arith::CmpIPredicate::eq, y.lo, c(-1));
        Value r = arith::RemSIOp::create(b, loc, x.lo, sel(m1, c(1), y.lo));
        return sext(r);
      }
      if (constant(y.lo) && constant(y.lo) != -1)
        return sext(remainder
                        ? Value(arith::RemSIOp::create(b, loc, x.lo, y.lo))
                        : Value(arith::DivSIOp::create(b, loc, x.lo, y.lo)));
      auto mag = [&](Value v) {
        return sel(cmp(arith::CmpIPredicate::slt, v, c(0)), sub(c(0), v), v);
      };
      Wide q = zextWide(
          arith::DivUIOp::create(b, loc, mag(x.lo), mag(y.lo)));
      return sel(cmp(arith::CmpIPredicate::slt, bxor(x.lo, y.lo), c(0)),
                 neg(q), q);
    }
    auto [q, r] = divRem(abs(x), abs(y));
    if (remainder)
      return sel(negative(x), neg(r), r);
    return sel(cmp(arith::CmpIPredicate::slt, bxor(x.hi, y.hi), c(0)), neg(q),
               q);
  }

  Value uitofp(Value x) {
    return arith::UIToFPOp::create(b, loc, b.getF32Type(), x);
  }
  Value toFloat(Wide x, bool isSigned) {
    if (isSigned && isSext(x))
      return arith::SIToFPOp::create(b, loc, b.getF32Type(), x.lo);
    if (isZext(x))
      return uitofp(x.lo);
    Value isNeg = isSigned ? negative(x) : Value();
    Wide m = isSigned ? abs(x) : x;
    // The top 32 bits from the first one bit on, the last of them set when a
    // bit below is: uitofp then rounds once, as from all 64 bits.
    Value fits = cmp(arith::CmpIPredicate::eq, m.hi, c(0));
    Value n = sub(c(32), math::CountLeadingZerosOp::create(b, loc, m.hi));
    Value top = shr(m, n, /*arithmetic=*/false).lo;
    Wide back = shl(Wide{top, c(0)}, n);
    Value rest = zext(cmp(arith::CmpIPredicate::ne, back.lo, m.lo));
    Value scale = arith::BitcastOp::create(b, loc, b.getF32Type(),
                                           shl(add(n, c(127)), c(23)));
    Value big = arith::MulFOp::create(b, loc, uitofp(bor(top, rest)), scale);
    Value r = sel(fits, uitofp(m.lo), big);
    return isNeg ? sel(isNeg, arith::NegFOp::create(b, loc, r), r) : r;
  }
  Wide fromFloat(Value x) {
    Value bits = arith::BitcastOp::create(b, loc, b.getI32Type(), x);
    Value e = sub(band(shr(bits, c(23)), c(255)), c(150));
    Value m = bor(band(bits, c(0x7fffff)), c(0x800000));
    Wide big = shl(Wide{m, c(0)}, band(e, c(63)));
    big = sel(cmp(arith::CmpIPredicate::slt, bits, c(0)), neg(big), big);
    Value small = arith::FPToSIOp::create(b, loc, b.getI32Type(), x);
    // Below 2^31 the i32 conversion is exact.
    return sel(cmp(arith::CmpIPredicate::slt, e, c(8)), sext(small), big);
  }
};

class ScalarOpPattern : public ConversionPattern {
public:
  ScalarOpPattern(const TypeConverter &tc, MLIRContext *ctx)
      : ConversionPattern(tc, MatchAnyOpTypeTag(), 1, ctx) {}

  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<ValueRange> in,
                  ConversionPatternRewriter &rw) const override {
    if (!isa_and_nonnull<arith::ArithDialect, math::MathDialect>(
            op->getDialect()) ||
        op->getNumResults() != 1)
      return failure();
    Emitter e{rw, op->getLoc()};
    Type rt = op->getResult(0).getType();
    Type st = op->getNumOperands() ? op->getOperand(0).getType() : rt;
    if (isWide(rt)) {
      std::optional<Wide> r = wideResult(op, in, st, e);
      if (!r)
        return failure();
      rw.replaceOpWithMultiple(
          op, SmallVector<SmallVector<Value>>{{r->lo, r->hi}});
      return success();
    }
    Value r = llvm::any_of(op->getOperandTypes(), isWide)
                  ? fromWide(op, in, st, rt, e)
                  : narrow(op, in, st, rt, e);
    if (!r)
      return failure();
    rw.replaceOp(op, r);
    return success();
  }

private:
  static Wide pair(ValueRange v) { return {v[0], v[1]}; }

  // An integer operand of up to 32 bits as i32, by signedness.
  static Value to32(Value v, Type original, bool isSigned, Emitter &e) {
    if (original.isInteger(1))
      return isSigned ? Value(arith::ExtSIOp::create(e.b, e.loc,
                                                     e.b.getI32Type(), v))
                      : e.zext(v);
    unsigned w = oddWidth(original);
    return w && !isSigned ? e.zeroHigh(v, w) : v;
  }

  static std::optional<Wide> wideResult(Operation *op, ArrayRef<ValueRange> in,
                                        Type st, Emitter &e) {
    if (auto c = dyn_cast<arith::ConstantOp>(op))
      return e.wide(cast<IntegerAttr>(c.getValue()).getValue().getSExtValue());
    if (isa<arith::ExtSIOp>(op))
      return e.sext(to32(in[0][0], st, true, e));
    if (isa<arith::ExtUIOp>(op))
      return e.zextWide(to32(in[0][0], st, false, e));
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op)) {
      Value lo = arith::IndexCastOp::create(e.b, e.loc, e.b.getI32Type(),
                                            in[0][0]);
      return isa<arith::IndexCastOp>(op) ? e.sext(lo) : e.zextWide(lo);
    }
    if (isa<arith::FPToSIOp, arith::FPToUIOp>(op))
      return st.isF32() ? std::optional(e.fromFloat(in[0][0])) : std::nullopt;
    if (isa<arith::SelectOp>(op))
      return e.sel(in[0][0], pair(in[1]), pair(in[2]));
    if (isa<math::AbsIOp>(op))
      return e.abs(pair(in[0]));
    if (in.size() != 2 || !isWide(st))
      return std::nullopt;
    Wide x = pair(in[0]), y = pair(in[1]);
    using P = arith::CmpIPredicate;
    return llvm::TypeSwitch<Operation *, std::optional<Wide>>(op)
        .Case<arith::AddIOp>([&](auto) { return e.add(x, y); })
        .Case<arith::SubIOp>([&](auto) { return e.sub(x, y); })
        .Case<arith::MulIOp>([&](auto) { return e.mul(x, y); })
        .Case<arith::AndIOp>([&](auto) {
          return Wide{e.band(x.lo, y.lo), e.band(x.hi, y.hi)};
        })
        .Case<arith::OrIOp>([&](auto) {
          return Wide{e.bor(x.lo, y.lo), e.bor(x.hi, y.hi)};
        })
        .Case<arith::XOrIOp>([&](auto) {
          return Wide{e.bxor(x.lo, y.lo), e.bxor(x.hi, y.hi)};
        })
        .Case<arith::ShLIOp>([&](auto) { return e.shl(x, y.lo); })
        .Case<arith::ShRUIOp>([&](auto) { return e.shr(x, y.lo, false); })
        .Case<arith::ShRSIOp>([&](auto) { return e.shr(x, y.lo, true); })
        .Case<arith::DivSIOp>([&](auto) { return e.div(x, y, true, false); })
        .Case<arith::RemSIOp>([&](auto) { return e.div(x, y, true, true); })
        .Case<arith::DivUIOp>([&](auto) { return e.div(x, y, false, false); })
        .Case<arith::RemUIOp>([&](auto) { return e.div(x, y, false, true); })
        .Case<arith::MaxSIOp>(
            [&](auto) { return e.sel(e.cmp(P::sgt, x, y), x, y); })
        .Case<arith::MinSIOp>(
            [&](auto) { return e.sel(e.cmp(P::slt, x, y), x, y); })
        .Case<arith::MaxUIOp>(
            [&](auto) { return e.sel(e.cmp(P::ugt, x, y), x, y); })
        .Case<arith::MinUIOp>(
            [&](auto) { return e.sel(e.cmp(P::ult, x, y), x, y); })
        .Default([](auto) { return std::nullopt; });
  }

  // i64 operands, another result.
  static Value fromWide(Operation *op, ArrayRef<ValueRange> in, Type st,
                        Type rt, Emitter &e) {
    if (!isWide(st))
      return {};
    Wide x = pair(in[0]);
    if (auto c = dyn_cast<arith::CmpIOp>(op))
      return e.cmp(c.getPredicate(), x, pair(in[1]));
    if (isa<arith::TruncIOp>(op)) {
      if (rt.isInteger(1))
        return arith::TruncIOp::create(e.b, e.loc, rt, x.lo);
      unsigned w = oddWidth(rt);
      return w ? e.low(x.lo, w) : x.lo;
    }
    if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(op))
      return arith::IndexCastOp::create(e.b, e.loc, rt, x.lo);
    if (isa<arith::SIToFPOp, arith::UIToFPOp>(op) && rt.isF32())
      return e.toFloat(x, isa<arith::SIToFPOp>(op));
    return {};
  }

  // i8 and i16 operands or results: the i32 operation on extended operands.
  static Value narrow(Operation *op, ArrayRef<ValueRange> in, Type st, Type rt,
                      Emitter &e) {
    OpBuilder &b = e.b;
    Location loc = e.loc;
    Type i32 = b.getI32Type();
    unsigned rw = oddWidth(rt), sw = oddWidth(st);
    if (auto c = dyn_cast<arith::ConstantOp>(op))
      return e.c(cast<IntegerAttr>(c.getValue()).getValue().getSExtValue());
    Value x = in[0][0];
    if (isa<arith::ExtSIOp, arith::ExtUIOp>(op)) {
      Value v = to32(x, st, isa<arith::ExtSIOp>(op), e);
      return rw ? e.low(v, rw) : v;
    }
    if (isa<arith::TruncIOp>(op))
      return rw ? e.low(x, rw)
                : Value(arith::TruncIOp::create(b, loc, rt, x));
    if (isa<arith::SIToFPOp>(op))
      return arith::SIToFPOp::create(b, loc, rt, x);
    if (isa<arith::UIToFPOp>(op))
      return arith::UIToFPOp::create(b, loc, rt, e.zeroHigh(x, sw));
    if (isa<arith::FPToSIOp, arith::FPToUIOp>(op))
      return e.low(arith::FPToSIOp::create(b, loc, i32, x), rw);
    if (isa<arith::IndexCastOp>(op))
      return sw ? Value(arith::IndexCastOp::create(b, loc, rt, x))
                : e.low(arith::IndexCastOp::create(b, loc, i32, x), rw);
    if (isa<arith::SelectOp>(op))
      return e.sel(x, in[1][0], in[2][0]);
    if (isa<math::AbsIOp>(op))
      return e.low(math::AbsIOp::create(b, loc, x), rw);
    if (in.size() != 2 || !sw)
      return {};
    Value y = in[1][0];
    // Sign extension keeps the order of unsigned numbers, too.
    if (auto c = dyn_cast<arith::CmpIOp>(op))
      return e.cmp(c.getPredicate(), x, y);
    auto z = [&](Value v) { return e.zeroHigh(v, sw); };
    Value r =
        llvm::TypeSwitch<Operation *, Value>(op)
            .Case<arith::AddIOp>([&](auto) { return e.add(x, y); })
            .Case<arith::SubIOp>([&](auto) { return e.sub(x, y); })
            .Case<arith::MulIOp>([&](auto) { return e.mul(x, y); })
            .Case<arith::AndIOp>([&](auto) { return e.band(x, y); })
            .Case<arith::OrIOp>([&](auto) { return e.bor(x, y); })
            .Case<arith::XOrIOp>([&](auto) { return e.bxor(x, y); })
            .Case<arith::ShLIOp>([&](auto) { return e.shl(x, y); })
            .Case<arith::ShRSIOp>([&](auto) { return e.sar(x, y); })
            .Case<arith::ShRUIOp>([&](auto) { return e.shr(z(x), y); })
            .Case<arith::DivSIOp, arith::RemSIOp, arith::MaxSIOp,
                  arith::MinSIOp, arith::MaxUIOp, arith::MinUIOp>(
                [&](auto o) -> Value {
                  return decltype(o)::create(b, loc, x, y);
                })
            .Case<arith::DivUIOp, arith::RemUIOp>([&](auto o) -> Value {
              return decltype(o)::create(b, loc, z(x), z(y));
            })
            .Default([](auto) { return Value(); });
    if (!r || isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op))
      return r;
    return e.low(r, rw);
  }
};

// tpu.region and its tpu.yield, by name (the dialect may be missing).
class RegionPattern : public ConversionPattern {
public:
  RegionPattern(const TypeConverter &tc, MLIRContext *ctx)
      : ConversionPattern(tc, MatchAnyOpTypeTag(), 1, ctx) {}
  LogicalResult
  matchAndRewrite(Operation *op, ArrayRef<ValueRange> in,
                  ConversionPatternRewriter &rw) const override {
    StringRef name = op->getName().getStringRef();
    if (name == "tpu.yield") {
      SmallVector<Value> flat;
      for (ValueRange v : in)
        llvm::append_range(flat, v);
      rw.modifyOpInPlace(op, [&] { op->setOperands(flat); });
      return success();
    }
    if (name != "tpu.region")
      return failure();
    SmallVector<Type> types;
    SmallVector<size_t> count;
    for (Type t : op->getResultTypes()) {
      size_t before = types.size();
      if (failed(getTypeConverter()->convertType(t, types)))
        return failure();
      count.push_back(types.size() - before);
    }
    OperationState st(op->getLoc(), op->getName());
    st.addTypes(types);
    st.addAttributes(op->getAttrs());
    st.addRegion();
    Operation *made = rw.create(st);
    rw.inlineRegionBefore(op->getRegion(0), made->getRegion(0),
                          made->getRegion(0).end());
    SmallVector<SmallVector<Value>> results;
    size_t at = 0;
    for (size_t n : count) {
      results.emplace_back(made->getResults().slice(at, n));
      at += n;
    }
    rw.replaceOpWithMultiple(op, std::move(results));
    return success();
  }
};

// for (i64 iv = lb; iv < ub; iv += step): an i32 loop when the bounds are
// known to fit, otherwise an scf.while.
void lowerWideFor(scf::ForOp loop) {
  OpBuilder b(loop);
  Location loc = loop.getLoc();
  Type i32 = b.getI32Type();
  auto fits = [&](Value v) -> Value {
    if (auto x = v.getDefiningOp<arith::ExtSIOp>();
        x && x.getIn().getType() == i32)
      return x.getIn();
    APInt c;
    if (matchPattern(v, m_ConstantInt(&c)) && c.isSignedIntN(32))
      return arith::ConstantOp::create(
          b, loc, b.getI32IntegerAttr(int32_t(c.getSExtValue())));
    return {};
  };
  Value lb = fits(loop.getLowerBound()), ub = fits(loop.getUpperBound()),
        st = fits(loop.getStep());
  Block *body = loop.getBody();
  if (lb && ub && st) {
    auto made = scf::ForOp::create(b, loc, lb, ub, st, loop.getInitArgs());
    made->setAttrs(loop->getAttrs());
    Block *to = made.getBody();
    if (!to->empty())
      to->back().erase();
    OpBuilder ib = OpBuilder::atBlockBegin(to);
    Value iv = arith::ExtSIOp::create(ib, loc, b.getI64Type(),
                                      made.getInductionVar());
    body->getArgument(0).replaceAllUsesWith(iv);
    for (auto [from, into] : llvm::zip(loop.getRegionIterArgs(),
                                       made.getRegionIterArgs()))
      from.replaceAllUsesWith(into);
    to->getOperations().splice(to->end(), body->getOperations());
    loop.replaceAllUsesWith(made.getResults());
    loop.erase();
    return;
  }
  SmallVector<Value> inits{loop.getLowerBound()};
  llvm::append_range(inits, loop.getInitArgs());
  SmallVector<Type> types;
  for (Value v : inits)
    types.push_back(v.getType());
  auto w = scf::WhileOp::create(
      b, loc, types, inits,
      [&](OpBuilder &nb, Location l, ValueRange a) {
        Value go = arith::CmpIOp::create(nb, l, arith::CmpIPredicate::slt,
                                         a[0], loop.getUpperBound());
        scf::ConditionOp::create(nb, l, go, a);
      },
      [&](OpBuilder &nb, Location l, ValueRange a) {
        for (auto [from, into] : llvm::zip(body->getArguments(), a))
          from.replaceAllUsesWith(into);
        Block *to = nb.getInsertionBlock();
        auto y = cast<scf::YieldOp>(body->getTerminator());
        SmallVector<Value> next(y.getOperands());
        y.erase();
        to->getOperations().splice(to->end(), body->getOperations());
        nb.setInsertionPointToEnd(to);
        next.insert(next.begin(),
                    arith::AddIOp::create(nb, l, a[0], loop.getStep()));
        scf::YieldOp::create(nb, l, next);
      });
  loop.replaceAllUsesWith(w.getResults().drop_front());
  loop.erase();
}

LogicalResult legalizeInts(func::FuncOp f) {
  MLIRContext *ctx = f.getContext();
  SmallVector<scf::ForOp> loops;
  f.walk([&](scf::ForOp l) {
    if (isWide(l.getInductionVar().getType()))
      loops.push_back(l);
  });
  for (scf::ForOp l : loops)
    lowerWideFor(l);

  TypeConverter tc;
  tc.addConversion([](Type t) { return t; });
  tc.addConversion([](IntegerType t, SmallVectorImpl<Type> &out)
                       -> std::optional<LogicalResult> {
    if (!oddWidth(t))
      return std::nullopt;
    if (t.getWidth() > 32 && t.getWidth() != 64)
      return failure();
    out.append(isWide(t) ? 2 : 1, IntegerType::get(t.getContext(), 32));
    return success();
  });
  // Between an op that keeps its i8 / i16 (a load, a splat) and i32.
  tc.addSourceMaterialization([](OpBuilder &b, Type t, ValueRange v,
                                 Location loc) -> Value {
    if (v.size() != 1 || !oddWidth(t) || isWide(t))
      return {};
    return arith::TruncIOp::create(b, loc, t, v[0]);
  });
  tc.addTargetMaterialization([](OpBuilder &b, Type t, ValueRange v,
                                 Location loc) -> Value {
    if (v.size() != 1 || !oddWidth(v[0].getType()) ||
        isWide(v[0].getType()) || !t.isInteger(32))
      return {};
    return arith::ExtSIOp::create(b, loc, t, v[0]);
  });

  ConversionTarget target(*ctx);
  RewritePatternSet patterns(ctx);
  scf::populateSCFStructuralTypeConversionsAndLegality(tc, patterns, target);
  patterns.add<ScalarOpPattern, RegionPattern>(tc, ctx);
  // The conversions that the materializations make are legal.
  target.markUnknownOpDynamicallyLegal([&](Operation *op) {
    StringRef name = op->getName().getStringRef();
    bool compute = isa_and_nonnull<arith::ArithDialect, math::MathDialect>(
                       op->getDialect()) ||
                   name == "tpu.region" || name == "tpu.yield";
    if (isa<arith::TruncIOp, arith::ExtSIOp>(op) &&
        !llvm::any_of(op->getOperandTypes(), isWide) &&
        !llvm::any_of(op->getResultTypes(), isWide))
      return true;
    auto bad = [&](Type t) {
      return isWide(t) || (compute && oddWidth(t));
    };
    return !llvm::any_of(op->getOperandTypes(), bad) &&
           !llvm::any_of(op->getResultTypes(), bad);
  });

  std::optional<Location> where;
  LogicalResult r = success();
  {
    uint64_t thread = llvm::get_threadid();
    ScopedDiagnosticHandler quiet(ctx, [&](Diagnostic &d) {
      if (llvm::get_threadid() != thread)
        return failure();
      if (!where)
        where = d.getLocation();
      return success();
    });
    r = applyPartialConversion(f, target, std::move(patterns));
  }
  if (failed(r))
    return emitError(where.value_or(f.getLoc()))
           << "this operation on a 64-bit, 16-bit or 8-bit integer is not "
              "supported in TPU kernels; use std::int32_t";
  return success();
}

struct LegalizePass
    : PassWrapper<LegalizePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LegalizePass)
  StringRef getArgument() const final { return "tuda-mosaic-legalize"; }
  StringRef getDescription() const final {
    return "Rewrite i8, i16, i64 and f64 scalars and other operations that "
           "libtpu does not compile";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, math::MathDialect, scf::SCFDialect>();
#ifdef TUDA_HAVE_MOSAIC
    registry.insert<tpu::TPUDialect>(); // for fixLoopStarts
#endif
  }
  void runOnOperation() override {
    for (func::FuncOp f : getOperation().getOps<func::FuncOp>())
      if (failed(legalizeForTpu(f)))
        return signalPassFailure();
      else
        fixLoopStarts(f);
  }
};

} // namespace

LogicalResult legalizeForTpu(func::FuncOp f, bool *changed) {
  auto contains = [&](llvm::function_ref<bool(Operation *)> want) {
    return f.walk([&](Operation *op) {
              return want(op) ? WalkResult::interrupt() : WalkResult::advance();
            })
        .wasInterrupted();
  };
  if (!contains(needsWork))
    return success();
  if (changed)
    *changed = true;
  // Most of it folds away: an index that was widened, 0.5 as a float.
  MLIRContext *ctx = f.getContext();
  RewritePatternSet patterns(ctx);
  patterns.add<NarrowTruncF, NarrowCmpF, NarrowFToI<arith::FPToSIOp>,
               NarrowFToI<arith::FPToUIOp>,
               ExpandMaxNum<arith::MaxNumFOp, arith::CmpFPredicate::OGE>,
               ExpandMaxNum<arith::MinNumFOp, arith::CmpFPredicate::OLE>,
               ExpandNarrowMinMax<arith::MinSIOp, arith::CmpIPredicate::slt, arith::ExtSIOp>,
               ExpandNarrowMinMax<arith::MaxSIOp, arith::CmpIPredicate::sgt, arith::ExtSIOp>,
               ExpandNarrowMinMax<arith::MinUIOp, arith::CmpIPredicate::ult, arith::ExtUIOp>,
               ExpandNarrowMinMax<arith::MaxUIOp, arith::CmpIPredicate::ugt, arith::ExtUIOp>,
               ExpandCopySign, ExpandTrunc, ExpandPow, ExpandCtPop, ExpandCtz>(
      ctx);
  for (RegisteredOperationName name : ctx->getRegisteredOperations())
    if (name.getDialectNamespace() == "arith" ||
        name.getDialectNamespace() == "scf")
      name.getCanonicalizationPatterns(patterns, ctx);
  (void)applyPatternsGreedily(f, std::move(patterns));
  bool ints = contains([](Operation *op) {
    auto odd = [](Type t) { return oddWidth(t) != 0; };
    return needsWork(op) && (llvm::any_of(op->getOperandTypes(), odd) ||
                             llvm::any_of(op->getResultTypes(), odd));
  });
  return ints ? legalizeInts(f) : success();
}

std::unique_ptr<Pass> createMosaicLegalizePass() {
  return std::make_unique<LegalizePass>();
}

} // namespace tuda
