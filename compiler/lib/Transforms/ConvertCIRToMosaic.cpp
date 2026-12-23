// Pass 3: --tuda-convert-cir-to-mosaic
//
// DialectConversion from the extracted, mem2reg'ed CIR kernel (pass 1) to a
// Mosaic TPU kernel module shaped exactly like Pallas' (conventions §2):
//
//   func.func @k(%i: i32..., %ref: memref<..., #tpu.memory_space<vmem>>...)
//     attributes {dimension_semantics, iteration_bounds, scalar_prefetch = 0,
//                 scratch_operands = N, tpu.core_type, window_params}
//   func.func @transform_<k>(%i: i32...) -> (i32, i32)   // index_map
//
// The last N (= "scratch=N") operands are scratch buffers: same memref type as
// a block operand, but no window_params entry and no transform function
// (Pallas scratch_shapes). A block marked tuda.run_scoped by pass 1 becomes
// tpu.region with its scoped_alloc calls as memref.alloca (Pallas run_scoped).
//
// Intrinsics: load -> vector.load, store -> tpu.vector_store (as Pallas;
// vector.store without the tpu dialect), full -> arith.constant splat /
// vector.broadcast, program_id -> grid block argument,
// num_programs -> arith.constant, matmul -> tpu.matmul. Tile arithmetic ->
// arith / math on vector<MxN>; scf.for / scf.if (from pass 1) keep their
// structure and only change types.

#include "CIRToMosaicTypeConverter.h"
#include "Common.h"
#include "tuda/compiler/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include <limits>
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Demangle/Demangle.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {
namespace {

Type cirElementType(Type t) {
  if (auto v = dyn_cast<cir::VectorType>(t))
    return v.getElementType();
  return t;
}

bool isSignedCIR(Type t) {
  auto i = dyn_cast<cir::IntType>(cirElementType(t));
  return i && i.isSigned();
}

// memref.load without the default nontemporal/invariant = false attributes
// that the C++ builder spells out (Pallas, built from Python, leaves them
// unset; same meaning, but the difftest compares the attributes).
Value plainLoad(OpBuilder &b, Location loc, Value ref, ValueRange idx) {
  auto ld = memref::LoadOp::create(b, loc, ref, idx);
  ld.removeNontemporalAttr();
  ld.removeInvariantAttr();
  return ld;
}

std::string memorySpaceName(MemRefType mt) {
  std::string str;
  llvm::raw_string_ostream os(str);
  if (Attribute ms = mt.getMemorySpace())
    os << ms;
  return str;
}
bool isSmem(MemRefType mt) {
  return StringRef(memorySpaceName(mt)).contains("<smem>");
}
// pl.ANY / HBM refs and semaphores have no window (Pallas window_params {}).
bool isUnwindowed(MemRefType mt) {
  std::string str = memorySpaceName(mt);
  StringRef s(str);
  return s.contains("<any>") || s.contains("<hbm>") ||
         s.contains("semaphore_mem");
}

Value constantLike(OpBuilder &b, Location loc, Type t, int64_t v) {
  Type elem = getElementTypeOrSelf(t);
  TypedAttr scalar = isa<FloatType>(elem)
                         ? TypedAttr(b.getFloatAttr(elem, double(v)))
                         : TypedAttr(b.getIntegerAttr(elem, v));
  if (auto vt = dyn_cast<VectorType>(t))
    return arith::ConstantOp::create(b, loc, DenseElementsAttr::get(vt, scalar));
  return arith::ConstantOp::create(b, loc, scalar);
}

//===----------------------------------------------------------------------===//
// Generic patterns
//===----------------------------------------------------------------------===//

// unrealized casts left by pass 1 (i32 <-> !s32i, !cir.bool -> i1, memref ->
// VmemRef record): fold once both sides convert to the same type.
struct FoldCastPattern : OpConversionPattern<UnrealizedConversionCastOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(UnrealizedConversionCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    if (op->getNumOperands() != 1 || op->getNumResults() != 1)
      return failure();
    Type to = getTypeConverter()->convertType(op.getResult(0));
    Value in = adaptor.getInputs()[0];
    if (!to || in.getType() != to)
      return rw.notifyMatchFailure(op, "types differ after conversion");
    rw.replaceOp(op, in);
    return success();
  }
};

struct ReturnPattern : OpConversionPattern<cir::ReturnOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<func::ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

struct ConstantPattern : OpConversionPattern<cir::ConstantOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Type t = getTypeConverter()->convertType(op.getResult());
    if (!t)
      return rw.notifyMatchFailure(op, "unsupported type");
    Type elem = getElementTypeOrSelf(t);
    auto scalarAttr = [&](Attribute a) -> TypedAttr {
      if (auto i = dyn_cast<cir::IntAttr>(a))
        return rw.getIntegerAttr(elem, i.getValue());
      if (auto f = dyn_cast<cir::FPAttr>(a))
        return rw.getFloatAttr(elem, f.getValue());
      if (auto bl = dyn_cast<cir::BoolAttr>(a))
        return rw.getIntegerAttr(elem, bl.getValue() ? 1 : 0);
      // An undefined value (mem2reg's initial value of a slot that a path
      // never stores, such as a return slot carried through a loop) is never
      // read, so zero stands in for it.
      if (isa<cir::ZeroAttr, cir::UndefAttr, cir::PoisonAttr>(a))
        return isa<FloatType>(elem) ? TypedAttr(rw.getFloatAttr(elem, 0.0))
                                    : TypedAttr(rw.getIntegerAttr(elem, 0));
      return {};
    };
    Attribute v = op.getValue();
    TypedAttr result;
    if (auto vt = dyn_cast<VectorType>(t)) {
      SmallVector<Attribute> elts;
      if (auto cv = dyn_cast<cir::ConstVectorAttr>(v)) {
        for (Attribute e : cv.getElts()) {
          TypedAttr s = scalarAttr(e);
          if (!s)
            return op.emitError("unsupported constant vector element");
          elts.push_back(s);
        }
      } else if (TypedAttr s = scalarAttr(v)) {
        elts.assign(vt.getNumElements(), s);
      }
      if (elts.empty())
        return op.emitError("unsupported vector constant");
      bool splat = llvm::all_equal(elts);
      result = splat ? DenseElementsAttr::get(vt, elts.front())
                     : DenseElementsAttr::get(vt, elts);
    } else {
      result = scalarAttr(v);
    }
    if (!result)
      return op.emitError("unsupported constant ") << v;
    rw.replaceOpWithNewOp<arith::ConstantOp>(op, result);
    return success();
  }
};

enum class Bin { Add, Sub, Mul, Div, Rem, And, Or, Xor, Max, Min,
                 MaxNum, MinNum, Maximum, Minimum, Pow, CopySign, ATan2 };

template <typename CirOp>
struct BinaryPattern : OpConversionPattern<CirOp> {
  BinaryPattern(const TypeConverter &tc, MLIRContext *ctx, Bin kind)
      : OpConversionPattern<CirOp>(tc, ctx), kind(kind) {}
  LogicalResult
  matchAndRewrite(CirOp op, typename CirOp::Adaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Type t = this->getTypeConverter()->convertType(op->getResult(0));
    if (!t)
      return rw.notifyMatchFailure(op, "unsupported type");
    Value a = adaptor.getOperands()[0], b = adaptor.getOperands()[1];
    Location loc = op.getLoc();
    bool fp = isa<FloatType>(getElementTypeOrSelf(t));
    bool sgn = isSignedCIR(op->getResult(0).getType());
    Value r;
    switch (kind) {
    case Bin::Add:
      r = fp ? Value(arith::AddFOp::create(rw, loc, a, b))
             : Value(arith::AddIOp::create(rw, loc, a, b));
      break;
    case Bin::Sub:
      r = fp ? Value(arith::SubFOp::create(rw, loc, a, b))
             : Value(arith::SubIOp::create(rw, loc, a, b));
      break;
    case Bin::Mul:
      r = fp ? Value(arith::MulFOp::create(rw, loc, a, b))
             : Value(arith::MulIOp::create(rw, loc, a, b));
      break;
    case Bin::Div:
      r = fp ? Value(arith::DivFOp::create(rw, loc, a, b))
           : sgn ? Value(arith::DivSIOp::create(rw, loc, a, b))
                 : Value(arith::DivUIOp::create(rw, loc, a, b));
      break;
    case Bin::Rem:
      r = fp ? Value(arith::RemFOp::create(rw, loc, a, b))
           : sgn ? Value(arith::RemSIOp::create(rw, loc, a, b))
                 : Value(arith::RemUIOp::create(rw, loc, a, b));
      break;
    case Bin::And:
      r = arith::AndIOp::create(rw, loc, a, b);
      break;
    case Bin::Or:
      r = arith::OrIOp::create(rw, loc, a, b);
      break;
    case Bin::Xor:
      r = arith::XOrIOp::create(rw, loc, a, b);
      break;
    case Bin::Max:
      r = sgn ? Value(arith::MaxSIOp::create(rw, loc, a, b))
              : Value(arith::MaxUIOp::create(rw, loc, a, b));
      break;
    case Bin::Min:
      r = sgn ? Value(arith::MinSIOp::create(rw, loc, a, b))
              : Value(arith::MinUIOp::create(rw, loc, a, b));
      break;
    case Bin::MaxNum:
      r = arith::MaxNumFOp::create(rw, loc, a, b);
      break;
    case Bin::MinNum:
      r = arith::MinNumFOp::create(rw, loc, a, b);
      break;
    case Bin::Maximum:
      r = arith::MaximumFOp::create(rw, loc, a, b);
      break;
    case Bin::Minimum:
      r = arith::MinimumFOp::create(rw, loc, a, b);
      break;
    case Bin::Pow:
      r = math::PowFOp::create(rw, loc, a, b);
      break;
    case Bin::CopySign:
      r = math::CopySignOp::create(rw, loc, a, b);
      break;
    case Bin::ATan2:
      r = math::Atan2Op::create(rw, loc, a, b);
      break;
    }
    rw.replaceOp(op, r);
    return success();
  }
  Bin kind;
};

// Unary float math: cir.<op> %x -> math.<op> / arith.negf.
template <typename CirOp, typename MathOp>
struct UnaryPattern : OpConversionPattern<CirOp> {
  using OpConversionPattern<CirOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(CirOp op, typename CirOp::Adaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    rw.replaceOpWithNewOp<MathOp>(op, adaptor.getOperands()[0]);
    return success();
  }
};

// cir.minus / cir.not / cir.inc / cir.dec / cir.abs on ints.
template <typename CirOp>
struct IntUnaryPattern : OpConversionPattern<CirOp> {
  using OpConversionPattern<CirOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(CirOp op, typename CirOp::Adaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Value x = adaptor.getOperands()[0];
    Location loc = op.getLoc();
    Type t = x.getType();
    Value r;
    if constexpr (std::is_same_v<CirOp, cir::MinusOp>)
      r = arith::SubIOp::create(rw, loc, constantLike(rw, loc, t, 0), x);
    else if constexpr (std::is_same_v<CirOp, cir::NotOp>)
      r = arith::XOrIOp::create(rw, loc, x, constantLike(rw, loc, t, -1));
    else if constexpr (std::is_same_v<CirOp, cir::IncOp>)
      r = arith::AddIOp::create(rw, loc, x, constantLike(rw, loc, t, 1));
    else if constexpr (std::is_same_v<CirOp, cir::DecOp>)
      r = arith::SubIOp::create(rw, loc, x, constantLike(rw, loc, t, 1));
    else
      r = math::AbsIOp::create(rw, loc, x);
    rw.replaceOp(op, r);
    return success();
  }
};

template <typename CirOp>
struct FmaPattern : OpConversionPattern<CirOp> {
  using OpConversionPattern<CirOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(CirOp op, typename CirOp::Adaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    auto ops = adaptor.getOperands();
    rw.replaceOpWithNewOp<math::FmaOp>(op, ops[0], ops[1], ops[2]);
    return success();
  }
};

struct ShiftPattern : OpConversionPattern<cir::ShiftOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::ShiftOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Value v = adaptor.getValue(), amt = adaptor.getAmount();
    Type t = v.getType();
    if (t != amt.getType()) {
      // C++ does not convert the amount to the type of the value.
      unsigned vw = getElementTypeOrSelf(t).getIntOrFloatBitWidth(),
               aw = getElementTypeOrSelf(amt.getType()).getIntOrFloatBitWidth();
      if (vw < aw)
        amt = arith::TruncIOp::create(rw, op.getLoc(), t, amt);
      else if (isSignedCIR(op.getAmount().getType()))
        amt = arith::ExtSIOp::create(rw, op.getLoc(), t, amt);
      else
        amt = arith::ExtUIOp::create(rw, op.getLoc(), t, amt);
    }
    if (op.getIsShiftleft())
      rw.replaceOpWithNewOp<arith::ShLIOp>(op, v, amt);
    else if (isSignedCIR(op.getValue().getType()))
      rw.replaceOpWithNewOp<arith::ShRSIOp>(op, v, amt);
    else
      rw.replaceOpWithNewOp<arith::ShRUIOp>(op, v, amt);
    return success();
  }
};

arith::CmpIPredicate intPred(cir::CmpOpKind k, bool sgn) {
  using P = arith::CmpIPredicate;
  switch (k) {
  case cir::CmpOpKind::lt: return sgn ? P::slt : P::ult;
  case cir::CmpOpKind::le: return sgn ? P::sle : P::ule;
  case cir::CmpOpKind::gt: return sgn ? P::sgt : P::ugt;
  case cir::CmpOpKind::ge: return sgn ? P::sge : P::uge;
  case cir::CmpOpKind::eq: return P::eq;
  default: return P::ne;
  }
}

std::optional<arith::CmpFPredicate> floatPred(cir::FCmpOpKind k) {
  using P = arith::CmpFPredicate;
  using K = cir::FCmpOpKind;
  switch (k) {
  case K::_false: return P::AlwaysFalse;
  case K::oeq: return P::OEQ;
  case K::ogt: return P::OGT;
  case K::oge: return P::OGE;
  case K::olt: return P::OLT;
  case K::ole: return P::OLE;
  case K::one: return P::ONE;
  case K::ord: return P::ORD;
  case K::ueq: return P::UEQ;
  case K::ugt: return P::UGT;
  case K::uge: return P::UGE;
  case K::ult: return P::ULT;
  case K::ule: return P::ULE;
  // != on floats: Pallas lowers lax.ne to ONE on the TensorCore in
  // forward-compatible mode (older TC compilers reject UNE and lower ONE to
  // the same unordered hardware compare; lowering.py, _cmp_lowering_rule).
  case K::une: return P::ONE;
  case K::uno: return P::UNO;
  case K::_true: return P::AlwaysTrue;
  }
  return std::nullopt;
}

// Widens an i1 (vector) compare result to the converted result type: i1 stays,
// iN becomes C's 0 / -1 via sign extension.
Value fixCompareResult(OpBuilder &b, Location loc, Value cmp, Type want) {
  if (cmp.getType() == want)
    return cmp;
  return arith::ExtSIOp::create(b, loc, want, cmp);
}

struct CmpPattern : OpConversionPattern<cir::CmpOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::CmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Value a = adaptor.getLhs(), b = adaptor.getRhs();
    if (isa<FloatType>(a.getType())) {
      using P = arith::CmpFPredicate;
      P p = P::UNE;
      switch (op.getKind()) {
      case cir::CmpOpKind::lt: p = P::OLT; break;
      case cir::CmpOpKind::le: p = P::OLE; break;
      case cir::CmpOpKind::gt: p = P::OGT; break;
      case cir::CmpOpKind::ge: p = P::OGE; break;
      case cir::CmpOpKind::eq: p = P::OEQ; break;
      default: break;
      }
      rw.replaceOpWithNewOp<arith::CmpFOp>(op, p, a, b);
      return success();
    }
    if (!a.getType().isIntOrIndex())
      return op.emitError("this comparison is not supported in TPU kernels "
                          "(only numbers, bools and pointers into one local "
                          "array can be compared)");
    rw.replaceOpWithNewOp<arith::CmpIOp>(
        op, intPred(op.getKind(), isSignedCIR(op.getLhs().getType())), a, b);
    return success();
  }
};

template <typename CirOp>
struct FCmpPattern : OpConversionPattern<CirOp> {
  using OpConversionPattern<CirOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(CirOp op, typename CirOp::Adaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Type want = this->getTypeConverter()->convertType(op->getResult(0));
    auto pred = floatPred(op.getKind());
    if (!want || !pred)
      return rw.notifyMatchFailure(op, "unsupported");
    Value c = arith::CmpFOp::create(rw, op.getLoc(), *pred, adaptor.getLhs(),
                                    adaptor.getRhs());
    rw.replaceOp(op, fixCompareResult(rw, op.getLoc(), c, want));
    return success();
  }
};

struct VecCmpPattern : OpConversionPattern<cir::VecCmpOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::VecCmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Type want = getTypeConverter()->convertType(op.getResult());
    if (!want)
      return rw.notifyMatchFailure(op, "unsupported");
    Value c = arith::CmpIOp::create(
        rw, op.getLoc(),
        intPred(op.getKind(), isSignedCIR(op.getLhs().getType())),
        adaptor.getLhs(), adaptor.getRhs());
    rw.replaceOp(op, fixCompareResult(rw, op.getLoc(), c, want));
    return success();
  }
};

// Turns an int mask (C semantics, nonzero = true) into i1.
Value toI1(OpBuilder &b, Location loc, Value cond) {
  if (getElementTypeOrSelf(cond.getType()).isInteger(1))
    return cond;
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, cond,
                               constantLike(b, loc, cond.getType(), 0));
}

struct VecTernaryPattern : OpConversionPattern<cir::VecTernaryOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::VecTernaryOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Value c = toI1(rw, op.getLoc(), adaptor.getCond());
    // `c ? 1 : 0` on an int vector is a bool -> int cast; Pallas spells it
    // arith.extui (x.astype(jnp.int32), e.g. in jnp.floor_divide's sign).
    Type rt = adaptor.getLhs().getType();
    if (getElementTypeOrSelf(rt).isInteger(32) &&
        matchPattern(adaptor.getLhs(), m_One()) &&
        matchPattern(adaptor.getRhs(), m_Zero())) {
      rw.replaceOpWithNewOp<arith::ExtUIOp>(op, rt, c);
      return success();
    }
    rw.replaceOpWithNewOp<arith::SelectOp>(op, c, adaptor.getLhs(),
                                           adaptor.getRhs());
    return success();
  }
};

struct SelectPattern : OpConversionPattern<cir::SelectOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    // A scalar `c && x` / `c || x` (a ternary on bools with a constant arm):
    // arith.andi / arith.ori, as Pallas emits for jnp.logical_and / _or.
    Value t = adaptor.getTrueValue(), f = adaptor.getFalseValue();
    if (t.getType().isInteger(1)) {
      if (matchPattern(f, m_Zero())) {
        rw.replaceOpWithNewOp<arith::AndIOp>(op, adaptor.getCondition(), t);
        return success();
      }
      if (matchPattern(t, m_One())) {
        rw.replaceOpWithNewOp<arith::OrIOp>(op, adaptor.getCondition(), f);
        return success();
      }
    }
    rw.replaceOpWithNewOp<arith::SelectOp>(op, adaptor.getCondition(),
                                           adaptor.getTrueValue(),
                                           adaptor.getFalseValue());
    return success();
  }
};

struct VecSplatPattern : OpConversionPattern<cir::VecSplatOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::VecSplatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    auto t = dyn_cast_or_null<VectorType>(
        getTypeConverter()->convertType(op.getResult()));
    if (!t)
      return rw.notifyMatchFailure(op, "unsupported");
    rw.replaceOpWithNewOp<vector::BroadcastOp>(op, t, adaptor.getValue());
    return success();
  }
};

// t[k] of a Tile: k counts the elements row by row. A run-time k rotates the
// element to the corner first: Mosaic extracts at constant positions only.
struct VecExtractPattern : OpConversionPattern<cir::VecExtractOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::VecExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    Value x = adaptor.getVec(), index = adaptor.getIndex();
    auto vt = dyn_cast<VectorType>(x.getType());
    if (!vt)
      return rw.notifyMatchFailure(op, "unsupported");
    int64_t rank = vt.getRank();
    SmallVector<int64_t> at(rank, 0), ones(rank, 1);
    APInt c;
    if (matchPattern(index, m_ConstantInt(&c))) {
      int64_t k = c.getSExtValue();
      if (k < 0 || k >= vt.getNumElements())
        return op.emitError("this index is outside of the Tile");
      for (int64_t d = rank - 1; d >= 0; --d) {
        at[d] = k % vt.getDimSize(d);
        k /= vt.getDimSize(d);
      }
    } else {
#ifdef TUDA_HAVE_MOSAIC
      if (rank != 2)
        return op.emitError("a run-time index into a Tile needs a 2-D Tile");
      auto [r, col] = rowAndColumn(rw, loc, vt, index);
      Value pos[] = {r, col};
      for (int d = 0; d < 2; ++d) {
        Value n = i32(rw, loc, vt.getDimSize(d));
        Value shift = arith::RemUIOp::create(
            rw, loc, arith::SubIOp::create(rw, loc, n, pos[d]), n);
        if (vt.getDimSize(d) != 1)
          x = tpu::DynamicRotateOp::create(rw, loc, vt, x, shift,
                                           rw.getSI32IntegerAttr(d),
                                           IntegerAttr(), IntegerAttr());
      }
#else
      return op.emitError("a run-time index into a Tile needs the Mosaic tpu "
                          "dialect");
#endif
    }
    x = vector::ExtractStridedSliceOp::create(rw, loc, x, at, ones, ones);
    rw.replaceOpWithNewOp<vector::ExtractOp>(op, x,
                                             SmallVector<int64_t>(rank, 0));
    return success();
  }

  static Value i32(OpBuilder &b, Location loc, int64_t v) {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(int32_t(v)));
  }
  static std::pair<Value, Value> rowAndColumn(OpBuilder &b, Location loc,
                                              VectorType vt, Value index) {
    if (index.getType() != b.getI32Type())
      index = index.getType().getIntOrFloatBitWidth() > 32
                  ? Value(arith::TruncIOp::create(b, loc, b.getI32Type(), index))
                  : Value(arith::ExtSIOp::create(b, loc, b.getI32Type(), index));
    Value n = i32(b, loc, vt.getDimSize(1));
    return {arith::DivUIOp::create(b, loc, index, n),
            arith::RemUIOp::create(b, loc, index, n)};
  }
};

// t[k] = v: v where the row and the column are those of k.
struct VecInsertPattern : OpConversionPattern<cir::VecInsertOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::VecInsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
#ifdef TUDA_HAVE_MOSAIC
    Location loc = op.getLoc();
    Value x = adaptor.getVec();
    auto vt = dyn_cast<VectorType>(x.getType());
    if (!vt || vt.getRank() != 2)
      return op.emitError("assigning an element needs a 2-D Tile");
    APInt c;
    if (matchPattern(adaptor.getIndex(), m_ConstantInt(&c)) &&
        c.uge(vt.getNumElements()))
      return op.emitError("this index is outside of the Tile");
    auto [r, col] =
        VecExtractPattern::rowAndColumn(rw, loc, vt, adaptor.getIndex());
    auto it = VectorType::get(vt.getShape(), rw.getI32Type());
    Value mask;
    Value pos[] = {r, col};
    for (int32_t d = 0; d < 2; ++d) {
      Value n = tpu::IotaOp::create(rw, loc, it, rw.getDenseI32ArrayAttr({d}));
      Value here = arith::CmpIOp::create(
          rw, loc, arith::CmpIPredicate::eq, n,
          vector::BroadcastOp::create(rw, loc, it, pos[d]));
      mask = mask ? Value(arith::AndIOp::create(rw, loc, mask, here)) : here;
    }
    rw.replaceOpWithNewOp<arith::SelectOp>(
        op, mask, vector::BroadcastOp::create(rw, loc, vt, adaptor.getValue()),
        x);
    return success();
#else
    return op.emitError("assigning an element of a Tile needs the Mosaic tpu "
                        "dialect");
#endif
  }
};

// std::isnan, isinf, isfinite, isnormal.
struct IsFPClassPattern : OpConversionPattern<cir::IsFPClassOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::IsFPClassOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    using P = arith::CmpFPredicate;
    Location loc = op.getLoc();
    Value x = adaptor.getSrc();
    auto ft = dyn_cast<FloatType>(x.getType());
    if (!ft)
      return rw.notifyMatchFailure(op, "unsupported");
    auto cst = [&](const APFloat &v) -> Value {
      return arith::ConstantOp::create(rw, loc, rw.getFloatAttr(ft, v));
    };
    const llvm::fltSemantics &sem = ft.getFloatSemantics();
    Value inf = cst(APFloat::getInf(sem));
    Value mag = math::AbsFOp::create(rw, loc, x);
    Value r;
    switch (static_cast<unsigned>(op.getFlags())) {
    case llvm::fcNan:
      r = arith::CmpFOp::create(rw, loc, P::UNE, x, x);
      break;
    case llvm::fcInf:
      r = arith::CmpFOp::create(rw, loc, P::OEQ, mag, inf);
      break;
    case llvm::fcFinite:
      r = arith::CmpFOp::create(rw, loc, P::OLT, mag, inf);
      break;
    case llvm::fcNormal:
      r = arith::AndIOp::create(
          rw, loc, arith::CmpFOp::create(rw, loc, P::OLT, mag, inf),
          arith::CmpFOp::create(rw, loc, P::OGE, mag,
                                cst(APFloat::getSmallestNormalized(sem))));
      break;
    default:
      return op.emitError("this floating-point classification is not "
                          "supported in TPU kernels (isnan, isinf, isfinite "
                          "and isnormal are)");
    }
    rw.replaceOp(op, r);
    return success();
  }
};

struct SignBitPattern : OpConversionPattern<cir::SignBitOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::SignBitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    Value x = adaptor.getInput();
    Type t = getTypeConverter()->convertType(op.getResult());
    if (!t || !isa<FloatType>(x.getType()))
      return rw.notifyMatchFailure(op, "unsupported");
    Type it = rw.getIntegerType(x.getType().getIntOrFloatBitWidth());
    Value neg = arith::CmpIOp::create(
        rw, loc, arith::CmpIPredicate::slt,
        arith::BitcastOp::create(rw, loc, it, x),
        arith::ConstantOp::create(rw, loc, rw.getIntegerAttr(it, 0)));
    rw.replaceOp(op, t == neg.getType()
                         ? neg
                         : Value(arith::ExtUIOp::create(rw, loc, t, neg)));
    return success();
  }
};

// lround / lrint: a rounding function, then the cast to long.
template <typename CirOp, typename MathOp>
struct RoundToIntPattern : OpConversionPattern<CirOp> {
  using OpConversionPattern<CirOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(CirOp op, typename CirOp::Adaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Type t = this->getTypeConverter()->convertType(op.getResult());
    Value r = MathOp::create(rw, op.getLoc(), adaptor.getOperands()[0]);
    rw.replaceOpWithNewOp<arith::FPToSIOp>(op, t, r);
    return success();
  }
};

// atan(x) = atan2(x, 1), which the TPU has.
struct ATanPattern : OpConversionPattern<cir::ATanOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::ATanOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Value x = adaptor.getOperands()[0];
    rw.replaceOpWithNewOp<math::Atan2Op>(
        op, x, constantLike(rw, op.getLoc(), x.getType(), 1));
    return success();
  }
};

struct RotatePattern : OpConversionPattern<cir::RotateOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::RotateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Location loc = op.getLoc();
    Value x = adaptor.getInput(), n = adaptor.getAmount();
    Type t = x.getType();
    if (n.getType() != t)
      return rw.notifyMatchFailure(op, "unsupported");
    unsigned w = getElementTypeOrSelf(t).getIntOrFloatBitWidth();
    Value mask = constantLike(rw, loc, t, w - 1);
    Value m = arith::AndIOp::create(rw, loc, n, mask);
    Value k = arith::AndIOp::create(
        rw, loc,
        arith::SubIOp::create(rw, loc, constantLike(rw, loc, t, 0), n), mask);
    if (!op.isRotateLeft())
      std::swap(m, k);
    rw.replaceOpWithNewOp<arith::OrIOp>(
        op, arith::ShLIOp::create(rw, loc, x, m),
        arith::ShRUIOp::create(rw, loc, x, k));
    return success();
  }
};

// __builtin_expect(x, c) and the hints of [[likely]]: the value itself.
template <typename CirOp> struct ForwardPattern : OpConversionPattern<CirOp> {
  using OpConversionPattern<CirOp>::OpConversionPattern;
  LogicalResult
  matchAndRewrite(CirOp op, typename CirOp::Adaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    rw.replaceOp(op, adaptor.getOperands()[0]);
    return success();
  }
};

struct AssumePattern : OpConversionPattern<cir::AssumeOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::AssumeOp op, OpAdaptor,
                  ConversionPatternRewriter &rw) const override {
    rw.eraseOp(op);
    return success();
  }
};

struct CastPattern : OpConversionPattern<cir::CastOp> {
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(cir::CastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    Type to = getTypeConverter()->convertType(op.getResult());
    Value src = adaptor.getSrc();
    if (!to)
      return rw.notifyMatchFailure(op, "unsupported type");
    Location loc = op.getLoc();
    Type fromE = getElementTypeOrSelf(src.getType());
    Type toE = getElementTypeOrSelf(to);
    bool sgn = isSignedCIR(op.getSrc().getType());
    unsigned fw = fromE.getIntOrFloatBitWidth(), tw = toE.getIntOrFloatBitWidth();
    Value r;
    switch (op.getKind()) {
    case cir::CastKind::integral:
      if (fw == tw)
        r = src;
      else if (fw > tw)
        r = arith::TruncIOp::create(rw, loc, to, src);
      else if (sgn)
        r = arith::ExtSIOp::create(rw, loc, to, src);
      else
        r = arith::ExtUIOp::create(rw, loc, to, src);
      break;
    case cir::CastKind::int_to_float:
      r = sgn ? Value(arith::SIToFPOp::create(rw, loc, to, src))
              : Value(arith::UIToFPOp::create(rw, loc, to, src));
      break;
    case cir::CastKind::float_to_int:
      r = isSignedCIR(op.getResult().getType())
              ? Value(arith::FPToSIOp::create(rw, loc, to, src))
              : Value(arith::FPToUIOp::create(rw, loc, to, src));
      break;
    case cir::CastKind::floating:
      if (fw == tw)
        r = src;
      else if (fw > tw)
        r = arith::TruncFOp::create(rw, loc, to, src);
      else
        r = arith::ExtFOp::create(rw, loc, to, src, arith::FastMathFlagsAttr{});
      break;
    case cir::CastKind::int_to_bool:
      r = toI1(rw, loc, src);
      break;
    case cir::CastKind::float_to_bool:
      r = arith::CmpFOp::create(rw, loc, arith::CmpFPredicate::UNE, src,
                                arith::ConstantOp::create(
                                    rw, loc, rw.getFloatAttr(fromE, 0.0)));
      break;
    case cir::CastKind::bool_to_int:
      r = arith::ExtUIOp::create(rw, loc, to, src);
      break;
    case cir::CastKind::bool_to_float:
      r = arith::UIToFPOp::create(rw, loc, to, src);
      break;
    case cir::CastKind::bitcast:
      if (fw != tw)
        return op.emitError("bitcast between different widths");
      r = arith::BitcastOp::create(rw, loc, to, src);
      break;
    default:
      return op.emitError("unsupported cast kind in TPU kernel");
    }
    rw.replaceOp(op, r);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Intrinsic calls
//===----------------------------------------------------------------------===//

// i32 / index operands for memref indexing. A constant becomes
// arith.constant N : index (what Pallas emits for static indices), anything
// else arith.index_cast (what Pallas emits for pl.ds / program_id indices).
Value toIndex(OpBuilder &b, Location loc, Value v) {
  if (v.getType().isIndex())
    return v;
  APInt c;
  if (matchPattern(v, m_ConstantInt(&c)))
    return arith::ConstantIndexOp::create(b, loc, c.getSExtValue());
  return arith::IndexCastOp::create(b, loc, b.getIndexType(), v);
}

Value toI32(OpBuilder &b, Location loc, Value v) {
  Type i32 = b.getI32Type();
  if (v.getType() == i32)
    return v;
  APInt c;
  if (matchPattern(v, m_ConstantInt(&c)))
    return arith::ConstantOp::create(b, loc,
                                     b.getI32IntegerAttr(c.getSExtValue()));
  if (v.getType().isIndex())
    return arith::IndexCastOp::create(b, loc, i32, v);
  unsigned w = v.getType().getIntOrFloatBitWidth();
  if (w > 32)
    return arith::TruncIOp::create(b, loc, i32, v);
  return arith::ExtSIOp::create(b, loc, i32, v);
}

// The vector a load/store of a Tile from a rank-r ref moves: the Tile's
// shape padded with leading 1s (vector<1x...x1xMxN>), or the whole block
// when the Tile is the block with its unit dims squeezed out (Pallas block
// dims of None / pl.Squeezed: a 1x4x1x128 block read as a 4x128 array).
VectorType windowType(VectorType tile, MemRefType ref) {
  int64_t rank = ref.getRank();
  if (rank > tile.getRank()) {
    SmallVector<int64_t> squeezed;
    for (int64_t d : ref.getShape())
      if (d != 1)
        squeezed.push_back(d);
    ArrayRef<int64_t> ts = tile.getShape();
    bool tailOnes = ref.getShape().take_back(ts.size()) == ts;
    if (!tailOnes && ArrayRef<int64_t>(squeezed) == ts)
      return VectorType::get(ref.getShape(), tile.getElementType());
  }
  SmallVector<int64_t> shape(
      std::max<int64_t>(rank - tile.getRank(), 0), 1);
  llvm::append_range(shape, tile.getShape());
  return VectorType::get(shape, tile.getElementType());
}

struct IntrinsicCallPattern : OpConversionPattern<cir::CallOp> {
  IntrinsicCallPattern(const TypeConverter &tc, MLIRContext *ctx,
                       const KernelSpec &spec)
      : OpConversionPattern(tc, ctx), spec(spec) {}

  // top_k_values / top_k_indices on the same Tile share Pallas's rounds: the
  // first call emits both results and leaves the other one here for its
  // sibling call.
  mutable llvm::DenseMap<Operation *, Value> topKShared;

  LogicalResult
  matchAndRewrite(cir::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rw) const override {
    auto info = getIntrinsicForCall(op);
    if (!info)
      return op.emitError("call to a non-intrinsic function survived "
                          "inlining");
    Location loc = op.getLoc();
    ValueRange args = adaptor.getOperands();
    auto resultType = [&]() -> Type {
      return op->getNumResults()
                 ? getTypeConverter()->convertType(op->getResult(0))
                 : Type();
    };
    auto memref = [&](unsigned i) -> MemRefType {
      return i < args.size() ? dyn_cast<MemRefType>(args[i].getType())
                             : MemRefType();
    };
    // Index operands args[from..]: one per ref dim, or all zeros if none.
    auto indices = [&](MemRefType mt, unsigned from,
                       SmallVectorImpl<Value> &out) -> LogicalResult {
      if (args.size() == from) {
        Value c0 = arith::ConstantIndexOp::create(rw, loc, 0);
        out.assign(mt.getRank(), c0);
        return success();
      }
      if (args.size() - from != static_cast<size_t>(mt.getRank()))
        return op.emitError("expected ")
               << mt.getRank() << " indices, got " << args.size() - from;
      for (Value v : args.drop_front(from))
        out.push_back(toIndex(rw, loc, v));
      return success();
    };
    switch (info->kind) {
    case IntrinsicKind::Load: {
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      MemRefType mt = memref(0);
      if (!mt || !vt)
        return op.emitError("bad tuda::load");
      SmallVector<Value> idx;
      if (failed(indices(mt, 1, idx)))
        return failure();
      VectorType wt = windowType(vt, mt);
      auto ld = vector::LoadOp::create(rw, loc, wt, args[0], idx);
      // The C++ builder stores the default nontemporal = false explicitly;
      // Pallas leaves it unset. Same meaning, but drop it so the serialized
      // body matches Pallas (test/difftest).
      ld.removeNontemporalAttr();
      Value r = ld;
      if (wt != vt) // Pallas: x_ref[0, 0] -> load 1x1xMxN + shape_cast
        r = vector::ShapeCastOp::create(rw, loc, vt, r);
      rw.replaceOp(op, r);
      return success();
    }
    case IntrinsicKind::Store:
    case IntrinsicKind::StoreMasked: {
      bool masked = info->kind == IntrinsicKind::StoreMasked;
      MemRefType mt = memref(0);
      unsigned firstIdx = masked ? 3 : 2;
      if (!mt || args.size() < firstIdx || !isa<VectorType>(args[1].getType()))
        return op.emitError("bad tuda::") << info->name;
      SmallVector<Value> idx;
      if (failed(indices(mt, firstIdx, idx)))
        return failure();
      auto vt = cast<VectorType>(args[1].getType());
      VectorType wt = windowType(vt, mt);
      Value v = args[1];
      Value mask = masked ? args[2] : Value();
      if (mask)
        mask = toI1(rw, loc, mask);
      if (wt != vt) {
        v = vector::ShapeCastOp::create(rw, loc, wt, v);
        if (mask)
          mask = vector::ShapeCastOp::create(
              rw, loc, windowType(cast<VectorType>(mask.getType()), mt),
              mask);
      }
#ifdef TUDA_HAVE_MOSAIC
      // The op Pallas emits for `ref[...] = v` (lowering.py,
      // _masked_swap_lowering_rule): tpu.vector_store with empty strides,
      // add = false, and the mask of pltpu.store(..., mask=). Pallas also
      // loads the old value first (swap semantics); that load is dead and
      // canonicalize removes it, so it is not emitted here.
      tpu::VectorStoreOp::create(rw, loc, v, args[0], idx, mask);
#else
      if (mask)
        return op.emitError("tuda::store_masked needs the Mosaic tpu dialect");
      vector::StoreOp::create(rw, loc, v, args[0], idx);
#endif
      rw.eraseOp(op);
      return success();
    }
    case IntrinsicKind::SLoad: {
      MemRefType mt = memref(0);
      if (!mt)
        return op.emitError("bad tuda::sload");
      SmallVector<Value> idx;
      if (failed(indices(mt, 1, idx)))
        return failure();
      rw.replaceOp(op, plainLoad(rw, loc, args[0], idx));
      return success();
    }
    case IntrinsicKind::SStore: {
      MemRefType mt = memref(0);
      if (!mt || args.size() < 2)
        return op.emitError("bad tuda::sstore");
      SmallVector<Value> idx;
      if (failed(indices(mt, 2, idx)))
        return failure();
      auto st = memref::StoreOp::create(rw, loc, args[1], args[0], idx);
      st.removeNontemporalAttr(); // Pallas leaves the default unset
      rw.eraseOp(op);
      return success();
    }
    case IntrinsicKind::Full: {
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      if (args.size() != 1 || !vt)
        return op.emitError("bad tuda::full");
      Attribute cst;
      if (matchPattern(args[0], m_Constant(&cst)) && isa<TypedAttr>(cst)) {
        rw.replaceOpWithNewOp<arith::ConstantOp>(
            op, DenseElementsAttr::get(vt, cst));
        return success();
      }
      rw.replaceOpWithNewOp<vector::BroadcastOp>(op, vt, args[0]);
      return success();
    }
    case IntrinsicKind::Iota: {
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      if (!vt || info->templateInts.size() < 3)
        return op.emitError("bad tuda::iota");
#ifdef TUDA_HAVE_MOSAIC
      rw.replaceOpWithNewOp<tpu::IotaOp>(
          op, vt,
          rw.getDenseI32ArrayAttr({int32_t(info->templateInts.back())}));
      return success();
#else
      return op.emitError("tuda::iota needs the Mosaic tpu dialect");
#endif
    }
    case IntrinsicKind::Broadcast: {
      // Pallas: an implicit broadcast of a (1, N) or (M, 1) array against an
      // (M, N) one, or jnp.broadcast_to. Mosaic: vector.broadcast.
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      if (args.size() != 1 || !vt)
        return op.emitError("bad tuda::broadcast");
      rw.replaceOpWithNewOp<vector::BroadcastOp>(op, vt, args[0]);
      return success();
    }
    case IntrinsicKind::Transpose: {
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      auto &ti = info->templateInts;
      bool nd = ti.size() >= 6;
      if (args.size() != 1 || !vt || vt.getRank() != (nd ? 3 : 2))
        return op.emitError("bad tuda::transpose");
#ifdef TUDA_HAVE_MOSAIC
      rw.replaceOpWithNewOp<tpu::TransposeOp>(
          op, vt, args[0],
          nd ? rw.getDenseI64ArrayAttr({ti[0], ti[1], ti[2]})
             : rw.getDenseI64ArrayAttr({1, 0}));
      return success();
#else
      return op.emitError("tuda::transpose needs the Mosaic tpu dialect");
#endif
    }
    case IntrinsicKind::Reshape: {
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      if (args.size() != 1 || !vt)
        return op.emitError("bad tuda::reshape");
      rw.replaceOpWithNewOp<vector::ShapeCastOp>(op, vt, args[0]);
      return success();
    }
    case IntrinsicKind::RowMax:
    case IntrinsicKind::RowSum: {
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      if (args.size() != 1 || !vt || vt.getRank() != 2)
        return op.emitError("bad tuda::") << info->name;
      bool isMax = info->kind == IntrinsicKind::RowMax;
      Type et = vt.getElementType();
      bool fp = isa<FloatType>(et);
      auto red = VectorType::get({vt.getDimSize(0)}, et);
      TypedAttr init;
      vector::CombiningKind kind;
      if (isMax && fp) {
        kind = vector::CombiningKind::MAXIMUMF;
        init = rw.getFloatAttr(
            et, APFloat::getInf(cast<FloatType>(et).getFloatSemantics(),
                                /*Negative=*/true));
      } else if (isMax) {
        kind = isSignedCIR(op.getArgOperands()[0].getType())
                   ? vector::CombiningKind::MAXSI
                   : vector::CombiningKind::MAXUI;
        unsigned w = et.getIntOrFloatBitWidth();
        init = rw.getIntegerAttr(
            et, kind == vector::CombiningKind::MAXSI ? APInt::getSignedMinValue(w)
                                                     : APInt::getZero(w));
      } else {
        kind = vector::CombiningKind::ADD;
        init = fp ? TypedAttr(rw.getFloatAttr(et, 0.0))
                  : TypedAttr(rw.getIntegerAttr(et, 0));
      }
      // Pallas (jnp.max / jnp.sum over axis 1, then [:, None] and an
      // implicit broadcast against an (M, N) array).
      Value acc = arith::ConstantOp::create(rw, loc,
                                            DenseElementsAttr::get(red, init));
      Value r = vector::MultiDimReductionOp::create(rw, loc, args[0], acc,
                                                    ArrayRef<bool>{false, true},
                                                    kind);
      r = vector::ShapeCastOp::create(
          rw, loc, VectorType::get({vt.getDimSize(0), 1}, et), r);
      if (vt.getDimSize(1) == 1) { // row_max_col / row_sum_col
        rw.replaceOp(op, r);
        return success();
      }
      rw.replaceOpWithNewOp<vector::BroadcastOp>(op, vt, r);
      return success();
    }
    case IntrinsicKind::Matmul:
    case IntrinsicKind::MatmulNT: {
      Type rt = resultType();
      if (args.size() != 3 || !rt)
        return op.emitError("bad tuda::") << info->name;
      // (M,K) x (K,N): contract lhs dim 1 with rhs dim 0, output dims
      // (lhs 0, rhs 1); jax `jax_dot_dims_to_tpu_dot_dot_dims` for
      // dimension_numbers (((1,), (0,)), ((), ())). matmul_nt, (M,K) x (N,K)
      // with (((1,), (1,)), ((), ())): rhs contracting 1, non-contracting 0.
      // matmul_tn, (K,M) x (K,N) with (((0,), (0,)), ((), ())): lhs
      // contracting 0, non-contracting 1.
      // matmul_batched, (B,M,K) x (B,K,N) with (((2,), (1,)), ((0,), (0,))):
      // batch dim 0 on both sides, output (batch, lhs 1, rhs 2).
      bool nt = info->kind == IntrinsicKind::MatmulNT;
      bool tn = info->name == "matmul_tn";
      bool bt = info->name == "matmul_batched";
      Attribute dims = getTpuAttr(
          getContext(),
          nt   ? "dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>"
          : tn ? "dot_dimension_numbers<[0], [0], [1], [1], [0, 1, 1, 1], [], []>"
          : bt ? "dot_dimension_numbers<[2], [1], [1], [2], [0, 0, 0, 1, 1, 2], "
                 "[0], [0]>"
               : "dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>");
      if (!dims)
        return op.emitError("tpu dialect unavailable for tpu.matmul (build "
                            "with TudaMosaicTPU or pass "
                            "--allow-unregistered-dialect)");
      OperationState st(loc, "tpu.matmul");
      st.addOperands(args);
      st.addTypes(rt);
      st.addAttribute("dimension_numbers", dims);
      st.addAttribute("transpose_lhs_hint", rw.getBoolAttr(false));
      if (info->name == "matmul_highest") {
        Attribute prec = getTpuAttr(getContext(), "contract_precision<fp32>");
        if (!prec)
          return op.emitError("tpu dialect unavailable for matmul precision");
        st.addAttribute("precision", prec);
      }
      Operation *mm = rw.create(st);
      rw.replaceOp(op, mm->getResults());
      return success();
    }
    case IntrinsicKind::ScopedAlloc:
    case IntrinsicKind::EmptyRef: {
      // Pallas run_scoped: memref.alloca (VMEM/SMEM) or tpu.sem_alloc
      // (semaphores) inside the tpu.region (lowering.py, _alloc_value);
      // jax.empty_ref: the same, where it is called.
      auto mt = dyn_cast_or_null<MemRefType>(resultType());
      if (!args.empty() || !mt)
        return op.emitError("bad tuda::") << info->name
               << " (the template argument must be a tuda::VmemRef, "
                  "SmemRef, DmaSem, DmaSemArray, Sem or SemArray)";
      if (info->kind == IntrinsicKind::ScopedAlloc &&
          !op->getParentOfType<scf::ExecuteRegionOp>())
        return op.emitError("internal: scoped_alloc outside a run_scoped "
                            "region");
      if (!mt.getElementType().isIntOrIndexOrFloat()) {
#ifdef TUDA_HAVE_MOSAIC
        rw.replaceOpWithNewOp<tpu::AllocaSemaphoreOp>(op, mt);
        return success();
#else
        return op.emitError("semaphores need the Mosaic tpu dialect");
#endif
      }
      rw.replaceOpWithNewOp<memref::AllocaOp>(op, mt);
      return success();
    }
#ifdef TUDA_HAVE_MOSAIC
    case IntrinsicKind::Slice: {
      auto rt = dyn_cast_or_null<MemRefType>(resultType());
      MemRefType mt = memref(0);
      if (!rt || !mt || args.size() != 1 + static_cast<size_t>(mt.getRank()))
        return op.emitError("bad tuda::slice");
      for (auto [d, s] : llvm::zip(mt.getShape(), rt.getShape()))
        if (s > d)
          return op.emitError("tuda::slice size ")
                 << s << " exceeds the dimension " << d;
      SmallVector<Value> off;
      for (Value v : args.drop_front())
        off.push_back(toI32(rw, loc, v));
      rw.replaceOpWithNewOp<tpu::MemRefSliceOp>(op, rt, args[0], off,
                                                ValueRange{});
      return success();
    }
    case IntrinsicKind::At: {
      auto rt = dyn_cast_or_null<MemRefType>(resultType());
      MemRefType mt = memref(0);
      bool window = args.size() == static_cast<size_t>(mt ? mt.getRank() + 1 : 0);
      // at(sems, i, j, ...): one semaphore of a semaphore array, picked in
      // one memref_slice to 1 x ... x 1 (Pallas sems.at[i, j]).
      bool pick = window && rt && rt.getRank() == 0 && mt.getRank() > 1;
      if (!rt || !mt || mt.getRank() < 1 || (args.size() != 2 && !window) ||
          (window && !pick && rt.getRank() + 1 != mt.getRank()))
        return op.emitError("bad tuda::at");
      // Pallas ref.at[i]: memref_slice [i, 0, ...] to 1 x rest, then squeeze.
      // at<D...>(ref, i, off...) (ref.at[i, pl.ds(off, D), ...]) slices the
      // other dims too, in the same op.
      SmallVector<Value> off{toI32(rw, loc, args[1])};
      for (int64_t d = 1; d < mt.getRank(); ++d)
        off.push_back(window ? toI32(rw, loc, args[d + 1])
                             : arith::ConstantOp::create(
                                   rw, loc, rw.getI32IntegerAttr(0)));
      SmallVector<int64_t> shape{1};
      if (pick)
        shape.assign(mt.getRank(), 1);
      else if (window)
        llvm::append_range(shape, rt.getShape());
      else
        llvm::append_range(shape, mt.getShape().drop_front());
      auto st = MemRefType::get(shape, mt.getElementType(),
                                MemRefLayoutAttrInterface(),
                                mt.getMemorySpace());
      Value sl = tpu::MemRefSliceOp::create(rw, loc, st, args[0], off,
                                            ValueRange{});
      rw.replaceOpWithNewOp<tpu::MemRefSqueezeOp>(op, rt, sl);
      return success();
    }
    case IntrinsicKind::StridedLoad: {
      // Pallas ref[start::step, :] (strided_load_kv): tpu.strided_load with
      // the row/column strides from strided_load<M, N, SM, SN>.
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      MemRefType mt = memref(0);
      auto &ti = info->templateInts;
      if (!vt || !mt || ti.size() < 4 || mt.getRank() != 2)
        return op.emitError("bad tuda::strided_load");
      SmallVector<Value> idx;
      if (failed(indices(mt, 1, idx)))
        return failure();
      rw.replaceOpWithNewOp<tpu::StridedLoadOp>(
          op, vt, args[0], idx,
          rw.getDenseI32ArrayAttr({int32_t(ti[2]), int32_t(ti[3])}));
      return success();
    }
    case IntrinsicKind::StridedStore: {
      // Pallas ref[pl.ds(r, M, stride=SM), :] = v: tpu.strided_store.
      MemRefType mt = memref(0);
      auto &ti = info->templateInts;
      if (!mt || ti.size() < 4 || mt.getRank() != 2 || args.size() < 2 ||
          !isa<VectorType>(args[1].getType()))
        return op.emitError("bad tuda::strided_store");
      SmallVector<Value> idx;
      if (failed(indices(mt, 2, idx)))
        return failure();
      tpu::StridedStoreOp::create(
          rw, loc, args[1], args[0], idx,
          rw.getDenseI32ArrayAttr({int32_t(ti[2]), int32_t(ti[3])}));
      rw.eraseOp(op);
      return success();
    }
    case IntrinsicKind::Bitcast: {
      // pltpu.bitcast(x, dtype) of a vector: tpu.bitcast (same bit width).
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      if (!vt || args.size() != 1)
        return op.emitError("bad tuda::bitcast");
      rw.replaceOpWithNewOp<tpu::BitcastOp>(op, vt, args[0]);
      return success();
    }
    case IntrinsicKind::RefBitcast:
    case IntrinsicKind::RefReshape: {
      // ref.bitcast(dtype) / ref.reshape(...): tpu.memref_bitcast /
      // tpu.memref_reshape (views of the same VMEM bytes).
      auto rt = dyn_cast_or_null<MemRefType>(resultType());
      if (!rt || !memref(0) || args.size() != 1)
        return op.emitError("bad tuda::") << info->name;
      if (info->kind == IntrinsicKind::RefBitcast)
        rw.replaceOpWithNewOp<tpu::MemRefBitcastOp>(op, rt, args[0]);
      else
        rw.replaceOpWithNewOp<tpu::MemRefReshapeOp>(op, rt, args[0]);
      return success();
    }
    case IntrinsicKind::DmaStart:
    case IntrinsicKind::DmaWait: {
      if (!memref(0) || !memref(1) || !memref(2))
        return op.emitError("bad tuda::") << info->name;
      if (info->kind == IntrinsicKind::DmaStart)
        tpu::EnqueueDMAOp::create(rw, loc, /*source=*/args[0],
                                  /*source_semaphore=*/Value(),
                                  /*target=*/args[1],
                                  /*target_semaphore=*/args[2],
                                  /*device_id=*/Value(), /*core_id=*/Value());
      else
        createWait(rw, loc, args[0], args[1], args[2]);
      rw.eraseOp(op);
      return success();
    }
    case IntrinsicKind::DeviceId:
      rw.replaceOpWithNewOp<tpu::DeviceIdOp>(op, rw.getI32Type());
      return success();
    case IntrinsicKind::BarrierSemaphore: {
      auto rt = dyn_cast_or_null<MemRefType>(resultType());
      if (!rt || !args.empty())
        return op.emitError("bad tuda::barrier_semaphore");
      rw.replaceOpWithNewOp<tpu::GetBarrierSemaphoreOp>(op, rt);
      return success();
    }
    case IntrinsicKind::SemSignal:
    case IntrinsicKind::SemWait: {
      bool signal = info->kind == IntrinsicKind::SemSignal;
      if (!memref(0) || args.size() < 2 || args.size() > (signal ? 3u : 2u))
        return op.emitError("bad tuda::") << info->name;
      Value amount = toI32(rw, loc, args[1]);
      if (signal)
        tpu::SemaphoreSignalOp::create(
            rw, loc, args[0], amount,
            args.size() == 3 ? toI32(rw, loc, args[2]) : Value(),
            /*core_id=*/Value());
      else
        tpu::SemaphoreWaitOp::create(rw, loc, args[0], amount);
      rw.eraseOp(op);
      return success();
    }
    case IntrinsicKind::RemoteDmaStart:
    case IntrinsicKind::RemoteDmaWait:
    case IntrinsicKind::RemoteDmaWaitSend:
    case IntrinsicKind::RemoteDmaWaitRecv: {
      if (args.size() != 5 || !memref(0) || !memref(1) || !memref(2) ||
          !memref(3))
        return op.emitError("bad tuda::") << info->name;
      Value device = toI32(rw, loc, args[4]);
      if (info->kind == IntrinsicKind::RemoteDmaStart) {
        tpu::EnqueueDMAOp::create(rw, loc, /*source=*/args[0],
                                  /*source_semaphore=*/args[2],
                                  /*target=*/args[1],
                                  /*target_semaphore=*/args[3], device,
                                  /*core_id=*/Value());
      } else {
        // A combined wait keeps Pallas' send-then-receive order. Each split
        // wait consumes just its own semaphore, at the call site.
        if (info->kind != IntrinsicKind::RemoteDmaWaitRecv)
          createWait(rw, loc, args[0], args[1], args[3], args[2], device,
                     /*waitTarget=*/false);
        if (info->kind != IntrinsicKind::RemoteDmaWaitSend)
          createWait(rw, loc, args[0], args[1], args[3], Value(), device,
                     /*waitTarget=*/true);
      }
      rw.eraseOp(op);
      return success();
    }
    case IntrinsicKind::TraceStart: {
      // Pallas jax.named_scope / pltpu.trace: tpu.trace_start {message,
      // level}, from the annotation of the TUDA_TRACE_START helper.
      ArrayAttr a = info->annotationArgs;
      auto msg = a && a.size() == 2 ? dyn_cast<StringAttr>(a[0]) : nullptr;
      auto level = a && a.size() == 2 ? dyn_cast<IntegerAttr>(a[1]) : nullptr;
      if (!msg || !level)
        return op.emitError("bad TUDA_TRACE_START (needs a string literal "
                            "message and an integer level)");
      tpu::TraceStartOp::create(rw, loc, msg,
                                rw.getI32IntegerAttr(level.getInt()));
      rw.eraseOp(op);
      return success();
    }
    case IntrinsicKind::TraceStop:
      tpu::TraceStopOp::create(rw, loc);
      rw.eraseOp(op);
      return success();
    case IntrinsicKind::SyncCopy: {
      if (!memref(0) || !memref(1))
        return op.emitError("bad tuda::sync_copy");
      // Pallas pltpu.sync_copy: a run_scoped DMA semaphore around
      // start + wait.
      auto region = tpu::RegionOp::create(rw, loc, TypeRange{});
      Block *body = rw.createBlock(&region.getRegion());
      rw.setInsertionPointToStart(body);
      auto semType = MemRefType::get(
          {}, tpu::DMASemaphoreType::get(getContext()),
          MemRefLayoutAttrInterface(),
          getTpuAttr(getContext(), "memory_space<semaphore_mem>"));
      Value sem = tpu::AllocaSemaphoreOp::create(rw, loc, semType);
      // Pallas slices both refs inside the scope, once for the start and
      // once for the wait (destination first; lowering.py, _dma_start /
      // _dma_wait rules), so re-create a sliced operand at each use.
      SmallVector<Operation *> views;
      std::function<Value(Value)> remat = [&](Value v) -> Value {
        Operation *def = v.getDefiningOp();
        if (!def || !isa<tpu::MemRefSliceOp, tpu::MemRefSqueezeOp>(def))
          return v;
        if (!llvm::is_contained(views, def))
          views.push_back(def);
        IRMapping m;
        m.map(def->getOperand(0), remat(def->getOperand(0)));
        return rw.clone(*def, m)->getResult(0);
      };
      Value dst = remat(args[1]), src = remat(args[0]);
      tpu::EnqueueDMAOp::create(rw, loc, src, Value(), dst, sem, Value(),
                                Value());
      dst = remat(args[1]);
      src = remat(args[0]);
      createWait(rw, loc, src, dst, sem);
      tpu::YieldOp::create(rw, loc, ValueRange{});
      rw.setInsertionPointAfter(region);
      rw.eraseOp(op);
      // The views made before the scope are dead now (later views first).
      for (Operation *v : llvm::reverse(views))
        if (v->use_empty())
          rw.eraseOp(v);
      return success();
    }
    case IntrinsicKind::MathUnary: {
      Type rt = resultType();
      StringRef n = info->name;
      bool binary =
          n == "atan2" || n == "pow" || n == "mulhi" || n == "copysign";
      if (args.size() != (binary ? 2u : 1u) || !rt)
        return op.emitError("bad tuda::") << info->name;
      Value x = args[0];
      Value r;
      if (n == "reciprocal" || n == "reciprocal_approx")
        // pltpu.reciprocal: tpu.reciprocal, approx only when asked
        // (lowering.py, _reciprocal_lowering_rule).
        r = tpu::ReciprocalOp::create(
            rw, loc, rt, x,
            n == "reciprocal_approx" ? rw.getBoolAttr(true) : BoolAttr());
      else if (n == "rsqrt")
        r = math::RsqrtOp::create(rw, loc, x);
      else if (n == "erf")
        r = math::ErfOp::create(rw, loc, x);
      else if (n == "exp2")
        r = math::Exp2Op::create(rw, loc, x);
      else if (n == "log1p")
        r = math::Log1pOp::create(rw, loc, x);
      else if (n == "tan")
        r = math::TanOp::create(rw, loc, x);
      else if (n == "round_even")
        r = math::RoundEvenOp::create(rw, loc, x);
      else if (n == "clz")
        r = math::CountLeadingZerosOp::create(rw, loc, x);
      else if (n == "popcount")
        r = math::CtPopOp::create(rw, loc, x);
      else if (n == "atan2")
        r = math::Atan2Op::create(rw, loc, x, args[1]);
      else if (n == "pow")
        r = math::PowFOp::create(rw, loc, x, args[1]);
      else if (n == "copysign")
        r = math::CopySignOp::create(rw, loc, x, args[1]);
      else if (n == "mulhi") {
        // lax.mulhi (lowering.py, _mulhi_lowering_rule): the high half of
        // arith.mulsi_extended / mului_extended.
        if (isSignedCIR(op.getArgOperands()[0].getType()))
          r = arith::MulSIExtendedOp::create(rw, loc, x, args[1]).getHigh();
        else
          r = arith::MulUIExtendedOp::create(rw, loc, x, args[1]).getHigh();
      } else if (n == "is_finite") {
        // lax.is_finite (lowering.py, _is_finite_lowering_rule): not
        // tpu.weird, then astype(int32) widens the i1 with extui.
        auto vt = cast<VectorType>(rt);
        auto i1 = VectorType::get(vt.getShape(), rw.getI1Type());
        Value w = tpu::WeirdOp::create(rw, loc, i1, x);
        Value ones = arith::ConstantOp::create(
            rw, loc, DenseElementsAttr::get(i1, rw.getBoolAttr(true)));
        r = arith::ExtUIOp::create(rw, loc, vt,
                                   arith::XOrIOp::create(rw, loc, w, ones));
      }
      else
        return op.emitError("unknown TUDA math intrinsic '") << n << "'";
      rw.replaceOp(op, r);
      return success();
    }
    case IntrinsicKind::Roll: {
      // pltpu.roll(x, shift, axis): tpu.dynamic_rotate with an i32 amount
      // (lowering.py, _roll_lowering_rule).
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      if (args.size() != 2 || !vt || info->templateInts.empty())
        return op.emitError("bad tuda::roll");
      rw.replaceOpWithNewOp<tpu::DynamicRotateOp>(
          op, vt, args[0], toI32(rw, loc, args[1]),
          rw.getSI32IntegerAttr(info->templateInts[0]), IntegerAttr(),
          IntegerAttr());
      return success();
    }
    case IntrinsicKind::Extract: {
      // A static slice of a value: vector.extract_strided_slice
      // (lowering.py, _slice_lowering_rule).
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      auto& ti = info->templateInts;
      if (args.size() != 1 || !vt || ti.size() < 4)
        return op.emitError("bad tuda::extract");
      rw.replaceOpWithNewOp<vector::ExtractStridedSliceOp>(
          op, args[0], ArrayRef<int64_t>{ti[0], ti[1]},
          ArrayRef<int64_t>{ti[2], ti[3]}, ArrayRef<int64_t>{1, 1});
      return success();
    }
    case IntrinsicKind::Concatenate: {
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      if (args.empty() || !vt || info->templateInts.empty())
        return op.emitError("bad tuda::concatenate");
      rw.replaceOpWithNewOp<tpu::ConcatenateOp>(
          op, vt, args, rw.getI32IntegerAttr(info->templateInts[0]));
      return success();
    }
    case IntrinsicKind::Reduce:
    case IntrinsicKind::ReduceAll: {
      // jnp.sum / max / min: vector.multi_reduction with Pallas's neutral
      // init (lowering.py, _reduce_lowering_rule), then a shape_cast for
      // keepdims.
      Type rt = resultType();
      auto src = dyn_cast<VectorType>(args.empty() ? Type()
                                                   : args[0].getType());
      bool all = info->kind == IntrinsicKind::ReduceAll;
      if (args.size() != 1 || !rt || !src || src.getRank() != 2 ||
          (!all && info->templateInts.empty()))
        return op.emitError("bad tuda::") << info->name;
      StringRef n = info->name;
      bool isSum = n.starts_with("reduce_sum"),
           isMax = n.starts_with("reduce_max");
      Type et = src.getElementType();
      bool fp = isa<FloatType>(et);
      bool sgn = !fp && isSignedCIR(op.getArgOperands()[0].getType());
      vector::CombiningKind kind;
      TypedAttr init;
      if (isSum) {
        kind = vector::CombiningKind::ADD;
        init = fp ? TypedAttr(rw.getFloatAttr(et, 0.0))
                  : TypedAttr(rw.getIntegerAttr(et, 0));
      } else if (fp) {
        kind = isMax ? vector::CombiningKind::MAXIMUMF
                     : vector::CombiningKind::MINIMUMF;
        init = rw.getFloatAttr(
            et, APFloat::getInf(cast<FloatType>(et).getFloatSemantics(),
                                /*Negative=*/isMax));
      } else {
        unsigned w = et.getIntOrFloatBitWidth();
        if (isMax)
          kind = sgn ? vector::CombiningKind::MAXSI
                     : vector::CombiningKind::MAXUI;
        else
          kind = sgn ? vector::CombiningKind::MINSI
                     : vector::CombiningKind::MINUI;
        APInt v = isMax ? (sgn ? APInt::getSignedMinValue(w) : APInt::getZero(w))
                        : (sgn ? APInt::getSignedMaxValue(w)
                               : APInt::getMaxValue(w));
        init = rw.getIntegerAttr(et, v);
      }
      if (all) {
        Value acc = arith::ConstantOp::create(rw, loc, init);
        rw.replaceOpWithNewOp<vector::MultiDimReductionOp>(
            op, args[0], acc, ArrayRef<bool>{true, true}, kind);
        return success();
      }
      auto vt = dyn_cast<VectorType>(rt);
      int64_t d = info->templateInts[0];
      if (!vt || (d != 0 && d != 1))
        return op.emitError("bad tuda::") << n << " dim";
      auto red = VectorType::get({src.getDimSize(1 - d)}, et);
      Value acc = arith::ConstantOp::create(rw, loc,
                                            DenseElementsAttr::get(red, init));
      Value r = vector::MultiDimReductionOp::create(
          rw, loc, args[0], acc, ArrayRef<bool>{d == 0, d == 1}, kind);
      rw.replaceOpWithNewOp<vector::ShapeCastOp>(op, vt, r);
      return success();
    }
    case IntrinsicKind::ArgReduce: {
      // jnp.argmax / argmin(x, axis, keepdims=True): tpu.reduce_index with
      // the reduced dim kept, tpu.reshape dropping it (lowering.py,
      // _argmax_lowering_rule), then the keepdims vector.shape_cast.
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      auto src = dyn_cast<VectorType>(args.empty() ? Type()
                                                   : args[0].getType());
      if (args.size() != 1 || !vt || !src || info->templateInts.empty())
        return op.emitError("bad tuda::") << info->name;
      int64_t d = info->templateInts[0];
      auto kind = info->name == "argmax" ? tpu::ReductionKind::kArgMax
                                         : tpu::ReductionKind::kArgMin;
      Value r = tpu::ReduceIndexOp::create(
          rw, loc, vt, args[0], rw.getI32IntegerAttr(d),
          tpu::ReductionKindAttr::get(getContext(), kind));
      r = tpu::ReshapeOp::create(
          rw, loc,
          VectorType::get({src.getDimSize(1 - d)}, vt.getElementType()), r);
      rw.replaceOpWithNewOp<vector::ShapeCastOp>(op, vt, r);
      return success();
    }
    case IntrinsicKind::Gather: {
      // jnp.take_along_axis(x, idx, axis=D): tpu.dynamic_gather in [D].
      if (args.size() != 2 || info->templateInts.empty())
        return op.emitError("bad tuda::gather");
      rw.replaceOpWithNewOp<tpu::DynamicGatherOp>(
          op, args[0].getType(), args[0], args[1],
          rw.getDenseI32ArrayAttr({int32_t(info->templateInts[0])}));
      return success();
    }
    case IntrinsicKind::Element: {
      // x[R, C] on a value: a 1x1 extract_strided_slice, then vector.extract
      // (Pallas's static indexing of a vector value).
      auto src = dyn_cast<VectorType>(args.empty() ? Type()
                                                   : args[0].getType());
      if (args.size() != 1 || !src || src.getRank() != 2 ||
          info->templateInts.size() < 2)
        return op.emitError("bad tuda::element");
      int64_t r0 = info->templateInts[0], c0 = info->templateInts[1];
      Value s = vector::ExtractStridedSliceOp::create(
          rw, loc, args[0], ArrayRef<int64_t>{r0, c0},
          ArrayRef<int64_t>{1, 1}, ArrayRef<int64_t>{1, 1});
      rw.replaceOpWithNewOp<vector::ExtractOp>(op, s,
                                               ArrayRef<int64_t>{0, 0});
      return success();
    }
    case IntrinsicKind::Stack: {
      // jnp.stack(xs) then reshape to 2-D: each operand shape_cast to
      // 1xMxN, tpu.concatenate in 0, shape_cast to (K*M)xN.
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      if (args.empty() || !vt)
        return op.emitError("bad tuda::stack");
      SmallVector<Value> parts;
      for (Value a : args) {
        auto at = cast<VectorType>(a.getType());
        SmallVector<int64_t> sh{1};
        llvm::append_range(sh, at.getShape());
        parts.push_back(vector::ShapeCastOp::create(
            rw, loc, VectorType::get(sh, at.getElementType()), a));
      }
      auto pt = cast<VectorType>(parts[0].getType());
      SmallVector<int64_t> sh(pt.getShape());
      sh[0] = int64_t(parts.size());
      Value c = tpu::ConcatenateOp::create(
          rw, loc, VectorType::get(sh, pt.getElementType()), parts,
          rw.getI32IntegerAttr(0));
      rw.replaceOpWithNewOp<vector::ShapeCastOp>(op, vt, c);
      return success();
    }
    case IntrinsicKind::BoolReduce: {
      // jnp.all / any(mask, axis=D, keepdims=True).astype(int32), as Pallas
      // lowers it (_reduce_and/_reduce_or_lowering_rule): select 1.0/0.0,
      // multi_reduction minimumf/maximumf, cmpf ogt 0, keepdims shape_cast,
      // then extui for the int result.
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      auto src = dyn_cast<VectorType>(args.empty() ? Type()
                                                   : args[0].getType());
      if (args.size() != 1 || !vt || !src || src.getRank() != 2 ||
          info->templateInts.empty())
        return op.emitError("bad tuda::") << info->name;
      int64_t d = info->templateInts[0];
      bool isAnd = info->name == "reduce_and";
      Value mask = args[0];
      auto i1 = rw.getI1Type();
      if (src.getElementType() != i1) {
        Value z = arith::ConstantOp::create(
            rw, loc, src, DenseElementsAttr::get(src, rw.getZeroAttr(
                              src.getElementType())));
        mask = arith::CmpIOp::create(rw, loc, arith::CmpIPredicate::ne,
                                     mask, z);
      }
      auto f32 = rw.getF32Type();
      auto ft = VectorType::get(src.getShape(), f32);
      Value one = vector::BroadcastOp::create(
          rw, loc, ft, arith::ConstantOp::create(rw, loc, rw.getF32FloatAttr(1.0)));
      Value zero = vector::BroadcastOp::create(
          rw, loc, ft, arith::ConstantOp::create(rw, loc, rw.getF32FloatAttr(0.0)));
      Value sel = arith::SelectOp::create(rw, loc, mask, one, zero);
      auto red = VectorType::get({src.getDimSize(1 - d)}, f32);
      float initV = isAnd ? std::numeric_limits<float>::infinity()
                          : -std::numeric_limits<float>::infinity();
      Value init = arith::ConstantOp::create(
          rw, loc, red, DenseElementsAttr::get(red, rw.getF32FloatAttr(initV)));
      Value r = vector::MultiDimReductionOp::create(
          rw, loc, sel, init, ArrayRef<bool>{d == 0, d == 1},
          isAnd ? vector::CombiningKind::MINIMUMF
                : vector::CombiningKind::MAXIMUMF);
      Value z1 = vector::BroadcastOp::create(
          rw, loc, red, arith::ConstantOp::create(rw, loc, rw.getF32FloatAttr(0.0)));
      Value b = arith::CmpFOp::create(rw, loc, arith::CmpFPredicate::OGT, r, z1);
      b = vector::ShapeCastOp::create(
          rw, loc, VectorType::get(vt.getShape(), i1), b);
      if (vt.getElementType() == i1)
        rw.replaceOp(op, b);
      else
        rw.replaceOpWithNewOp<arith::ExtUIOp>(op, vt, b);
      return success();
    }
    case IntrinsicKind::TopK: {
      if (auto it = topKShared.find(op); it != topKShared.end()) {
        rw.replaceOp(op, it->second);
        return success();
      }
      // lax.top_k(x, K, is_stable=False) as Pallas unrolls it
      // (lowering.py, _top_k_impl): per round tpu.reduce_index arg_max +
      // three tpu.reshape, multi_reduction maximumf, then mask the picked
      // column with -inf; the K maxima / indices are concatenated along 1.
      auto vt = dyn_cast_or_null<VectorType>(resultType());
      auto src = dyn_cast<VectorType>(args.empty() ? Type()
                                                   : args[0].getType());
      if (args.size() != 1 || !vt || !src || src.getRank() != 2 ||
          !isa<FloatType>(src.getElementType()) ||
          info->templateInts.size() < 3)
        return op.emitError("bad tuda::") << info->name
                                          << " (needs a float (M, N) Tile)";
      int64_t k = info->templateInts[0], m = src.getDimSize(0),
              n = src.getDimSize(1);
      Type et = src.getElementType();
      auto i32 = rw.getI32Type();
      auto ivt = VectorType::get({m, n}, i32);
      Value iota = tpu::IotaOp::create(rw, loc, ivt,
                                       rw.getDenseI32ArrayAttr({1}));
      auto ninfAttr = rw.getFloatAttr(
          et, APFloat::getInf(cast<FloatType>(et).getFloatSemantics(),
                              /*Negative=*/true));
      auto redT = VectorType::get({m}, et);
      Value cur = args[0];
      SmallVector<Value> maxes, idxs;
      for (int64_t i = 0; i < k; ++i) {
        Value ri = tpu::ReduceIndexOp::create(
            rw, loc, VectorType::get({m, 1}, i32), cur,
            rw.getI32IntegerAttr(1),
            tpu::ReductionKindAttr::get(getContext(),
                                        tpu::ReductionKind::kArgMax));
        // One reshape, as Pallas emits it: the v15 round trip in the
        // comparison turns it into the 3-reshape chain on both sides.
        Value r3 = tpu::ReshapeOp::create(rw, loc, VectorType::get({m}, i32),
                                          ri);
        Value init = arith::ConstantOp::create(
            rw, loc, redT, DenseElementsAttr::get(redT, ninfAttr));
        Value mx = vector::MultiDimReductionOp::create(
            rw, loc, cur, init, ArrayRef<bool>{false, true},
            vector::CombiningKind::MAXIMUMF);
        Value sc = vector::ShapeCastOp::create(
            rw, loc, VectorType::get({m, 1}, i32), r3);
        Value bc = vector::BroadcastOp::create(rw, loc, ivt, sc);
        Value eq = arith::CmpIOp::create(rw, loc, arith::CmpIPredicate::eq,
                                         iota, bc);
        Value ninf = vector::BroadcastOp::create(
            rw, loc, src, arith::ConstantOp::create(rw, loc, ninfAttr));
        cur = arith::SelectOp::create(rw, loc, eq, ninf, cur);
        maxes.push_back(mx);
        idxs.push_back(r3);
      }
      // Values first, then indices, as Pallas stacks them.
      auto concat = [&](ArrayRef<Value> parts) -> Value {
        Type pet = cast<VectorType>(parts[0].getType()).getElementType();
        SmallVector<Value> cols;
        for (Value v : parts)
          cols.push_back(vector::ShapeCastOp::create(
              rw, loc, VectorType::get({m, 1}, pet), v));
        if (cols.size() == 1)
          return cols[0];
        return tpu::ConcatenateOp::create(rw, loc, VectorType::get({m, k}, pet),
                                          cols, rw.getI32IntegerAttr(1));
      };
      Value valsV = concat(maxes);
      Value idxV = concat(idxs);
      bool vals = info->name == "top_k_values";
      for (Operation *n = op->getNextNode(); n; n = n->getNextNode()) {
        auto c = dyn_cast<cir::CallOp>(n);
        auto ci = c ? getIntrinsicForCall(c) : std::nullopt;
        if (ci && ci->kind == IntrinsicKind::TopK && ci->name != info->name &&
            ci->templateInts == info->templateInts &&
            c.getArgOperands().size() == 1 &&
            c.getArgOperands()[0] == op.getArgOperands()[0]) {
          topKShared[n] = vals ? idxV : valsV;
          break;
        }
      }
      rw.replaceOp(op, vals ? valsV : idxV);
      return success();
    }
    case IntrinsicKind::TpuOp: {
      StringRef nm = info->name;
      auto &ti = info->templateInts;
      auto i32a = [&](int64_t v) { return rw.getI32IntegerAttr(int32_t(v)); };
      auto create = [&](StringRef opName, ValueRange operands,
                        TypeRange types,
                        ArrayRef<NamedAttribute> attrs) -> Operation * {
        OperationState st(loc, opName);
        st.addOperands(operands);
        st.addTypes(types);
        st.addAttributes(attrs);
        return rw.create(st);
      };
      auto finish = [&](Operation *made) {
        if (op->getNumResults())
          rw.replaceOp(op, made->getResults());
        else
          rw.eraseOp(op);
        return success();
      };
      auto need = [&](bool ok) -> LogicalResult {
        if (ok)
          return success();
        return op.emitError("bad tuda::") << nm;
      };
      auto packedType = [&](int64_t code) -> Type {
        switch (code) {
        case 1: return rw.getBF16Type();
        case 2: return rw.getIntegerType(8);
        case 3: return rw.getIntegerType(16);
        default: return Type();
        }
      };
      Type rt = resultType();
      if (nm == "reduce_precision") {
        if (failed(need(args.size() == 1 && ti.size() >= 2)))
          return failure();
        return finish(create("tpu.reduce_precision", args,
                             {args[0].getType()},
                             {rw.getNamedAttr("exponent_bits", i32a(ti[0])),
                              rw.getNamedAttr("mantissa_bits",
                                              i32a(ti[1]))}));
      }
      if (nm == "stochastic_round") {
        if (failed(need(args.size() == 2 && rt)))
          return failure();
        return finish(create("tpu.stochastic_convert", args, {rt}, {}));
      }
      if (nm == "pack_elementwise_") {
        Type pt = ti.empty() ? Type() : packedType(ti[0]);
        if (failed(need(!args.empty() && rt && pt)))
          return failure();
        return finish(create("tpu.pack_elementwise", args, {rt},
                             {rw.getNamedAttr("target_type",
                                              TypeAttr::get(pt))}));
      }
      if (nm == "unpack_elementwise_") {
        Type pt = ti.empty() ? Type() : packedType(ti[0]);
        if (failed(need(args.size() == 1 && rt && pt && ti.size() >= 2)))
          return failure();
        return finish(create("tpu.unpack_elementwise", args, {rt},
                             {rw.getNamedAttr("source_type", TypeAttr::get(pt)),
                              rw.getNamedAttr("index", i32a(ti[1]))}));
      }
      if (nm == "delay") {
        if (failed(need(args.size() == 1)))
          return failure();
        return finish(create("tpu.delay", args, {}, {}));
      }
      if (nm == "multiple_of") {
        if (failed(need(args.size() == 1 && rt && !ti.empty())))
          return failure();
        return finish(create("tpu.assume_multiple", args, {rt},
                             {rw.getNamedAttr("multiple", i32a(ti[0]))}));
      }
      if (nm == "prng_seed")
        return finish(create("tpu.prng_set_seed_32", args, {}, {}));
      if (nm == "prng_random_bits") {
        if (failed(need(args.empty() && rt)))
          return failure();
        return finish(create("tpu.prng_random_bits", {}, {rt}, {}));
      }
      if (nm == "has_memory_space") {
        // tpu.memref_memory_space_is: the space is resolved by Mosaic.
        static const char *spaces[] = {"vmem", "smem", "any", "hbm",
                                       "semaphore_mem", "vmem_shared"};
        if (failed(need(args.size() == 1 && memref(0) && !ti.empty() &&
                        ti[0] >= 0 && ti[0] < 6 && ti[0] != 2)))
          return failure();
        Attribute ms = getTpuAttr(
            rw.getContext(),
            (Twine("memory_space<") + spaces[ti[0]] + ">").str());
        return finish(create("tpu.memref_memory_space_is", args,
                             {rw.getI1Type()},
                             {rw.getNamedAttr("memory_space", ms)}));
      }
      if (nm == "semaphore_read") {
        if (failed(need(args.size() == 1 && memref(0))))
          return failure();
        return finish(create("tpu.sem_read", args, {rw.getI32Type()}, {}));
      }
      if (nm == "matmul_push_rhs") {
        if (failed(need(args.size() == 1 && !ti.empty())))
          return failure();
        SmallVector<NamedAttribute> at{
            rw.getNamedAttr("mxu_index", i32a(ti[0]))};
        if (ti.size() >= 2 && ti[1] != 0)
          at.push_back(rw.getNamedAttr("staging_register", i32a(ti[1])));
        return finish(create("tpu.matmul_push_rhs", args, {}, at));
      }
      if (nm == "matmul_lhs_fifo" || nm == "matmul_lhs_fifo_reuse") {
        if (failed(need(args.size() == 1 && !ti.empty())))
          return failure();
        SmallVector<NamedAttribute> at{
            rw.getNamedAttr("mxu_index", i32a(ti[0]))};
        if (nm == "matmul_lhs_fifo")
          at.push_back(rw.getNamedAttr("load_staged_rhs",
                                       i32a(ti.size() >= 2 ? ti[1] : 0)));
        return finish(create("tpu.matmul_lhs_fifo", args, {}, at));
      }
      if (nm == "matmul_pop_fifo") {
        if (failed(need(args.empty() && rt)))
          return failure();
        return finish(create(
            "tpu.matmul_pop_fifo", {}, {rt},
            {rw.getNamedAttr("mxu_index", i32a(ti.size() >= 3 ? ti[2] : 0))}));
      }
      if (nm == "trace_value") {
        ArrayAttr a = info->annotationArgs;
        auto label = a && a.size() == 1 ? dyn_cast<StringAttr>(a[0]) : nullptr;
        if (!label || args.size() != 1)
          return op.emitError("bad TUDA_TRACE_VALUE (needs a string literal "
                              "label and one int32 / float value)");
        return finish(create("tpu.trace_value", args, {},
                             {rw.getNamedAttr("label", label)}));
      }
      if (nm == "debug_print") {
        // pl.debug_print with scalars: tpu.log; each "{...}" field becomes
        // "$<f|u|s><index>", the index counting string.Formatter().parse
        // chunks (an escaped "{{" / "}}" ends a chunk too).
        ArrayAttr a = info->annotationArgs;
        auto fmtA = a && a.size() == 1 ? dyn_cast<StringAttr>(a[0]) : nullptr;
        if (!fmtA)
          return op.emitError("bad TUDA_DEBUG_PRINT (needs a string literal "
                              "format)");
        StringRef fmt = fmtA.getValue();
        std::string out;
        bool hasFields = false;
        unsigned chunk = 0, field = 0;
        for (size_t i = 0; i < fmt.size(); ++i) {
          char c = fmt[i];
          if ((c == '{' || c == '}') && i + 1 < fmt.size() &&
              fmt[i + 1] == c) {
            out += c; // escaped brace ends a literal-only chunk
            ++i;
            ++chunk;
            continue;
          }
          if (c == '{') {
            size_t close = fmt.find('}', i);
            if (close == StringRef::npos || field >= args.size())
              return op.emitError("bad TUDA_DEBUG_PRINT format: one {} per "
                                  "argument");
            Type t = args[field].getType();
            char spec = isa<FloatType>(t) ? 'f'
                        : isSignedCIR(op.getArgOperands()[field].getType())
                            ? 's'
                            : 'u';
            out += "$";
            out += spec;
            out += std::to_string(chunk);
            ++chunk;
            ++field;
            hasFields = true;
            i = close;
            continue;
          }
          out += c;
        }
        if (hasFields && field != args.size())
          return op.emitError("bad TUDA_DEBUG_PRINT format: one {} per "
                              "argument");
        SmallVector<NamedAttribute> at{rw.getNamedAttr(
            "tag", rw.getStringAttr(hasFields ? StringRef(out) : fmt))};
        if (hasFields)
          at.push_back(rw.getNamedAttr("formatted", rw.getBoolAttr(true)));
        return finish(create("tpu.log", args, {}, at));
      }
      if (nm == "conv" || nm == "conv1d") {
        if (failed(need(args.size() == 3 && rt)))
          return failure();
        bool one = nm == "conv1d";
        if (one && ti.size() < 7)
          return op.emitError("bad tuda::conv1d");
        Attribute dims = getTpuAttr(
            getContext(), one ? "conv_dimension_numbers<0, 2, [1], 1, 2, [0], "
                                "0, 2, [1]>"
                              : "conv_dimension_numbers<0, 1, [], 0, 1, [], 0, "
                                "1, []>");
        if (!dims)
          return op.emitError("tpu dialect unavailable for tpu.conv");
        auto arr = [&](ArrayRef<int64_t> v) {
          return rw.getDenseI64ArrayAttr(v);
        };
        SmallVector<int64_t> unit, pad;
        SmallVector<bool> rev;
        if (one) {
          unit = {1};
          pad = {ti[5], ti[6]};
          rev = {false};
        }
        return finish(create(
            "tpu.conv", args, {rt},
            {rw.getNamedAttr("dimension_numbers", dims),
             rw.getNamedAttr("window_strides", arr(unit)),
             rw.getNamedAttr("padding", arr(pad)),
             rw.getNamedAttr("lhs_dilation", arr(unit)),
             rw.getNamedAttr("rhs_dilation", arr(unit)),
             rw.getNamedAttr("window_reversal", rw.getDenseBoolArrayAttr(rev))}));
      }
      if (nm == "convert_packed_") {
        // astype to or from fp8 / int4 (jnp astype): the same arith casts as
        // a Tile conversion. int4 counts as signed.
        auto vt = dyn_cast_or_null<VectorType>(rt);
        if (failed(need(args.size() == 1 && vt)))
          return failure();
        Value src = args[0];
        Type fromE = getElementTypeOrSelf(src.getType());
        Type toE = vt.getElementType();
        auto sgn = [](Type cirT) {
          return isa<cir::StructType>(cirT) || isSignedCIR(cirT);
        };
        bool fromSigned = sgn(op->getOperand(0).getType());
        bool toSigned = sgn(op->getResult(0).getType());
        unsigned fw = fromE.getIntOrFloatBitWidth();
        unsigned tw = toE.getIntOrFloatBitWidth();
        Value r;
        if (isa<FloatType>(fromE) && isa<FloatType>(toE))
          r = fw > tw ? Value(arith::TruncFOp::create(rw, loc, vt, src))
                      : Value(arith::ExtFOp::create(rw, loc, vt, src,
                                                    arith::FastMathFlagsAttr{}));
        else if (isa<IntegerType>(fromE) && isa<FloatType>(toE))
          r = fromSigned ? Value(arith::SIToFPOp::create(rw, loc, vt, src))
                         : Value(arith::UIToFPOp::create(rw, loc, vt, src));
        else if (isa<FloatType>(fromE) && isa<IntegerType>(toE))
          r = toSigned ? Value(arith::FPToSIOp::create(rw, loc, vt, src))
                       : Value(arith::FPToUIOp::create(rw, loc, vt, src));
        else if (fw > tw)
          r = arith::TruncIOp::create(rw, loc, vt, src);
        else
          r = fromSigned ? Value(arith::ExtSIOp::create(rw, loc, vt, src))
                         : Value(arith::ExtUIOp::create(rw, loc, vt, src));
        rw.replaceOp(op, r);
        return success();
      }
      if (nm == "unstack") {
        auto vt = dyn_cast_or_null<VectorType>(rt);
        if (failed(need(args.size() == 1 && vt && ti.size() >= 4)))
          return failure();
        int64_t idx = ti[0], kk = ti[1], m = ti[2], n = ti[3];
        Type et = vt.getElementType();
        Value s3 = vector::ShapeCastOp::create(
            rw, loc, VectorType::get({kk, m, n}, et), args[0]);
        Value e = vector::ExtractStridedSliceOp::create(
            rw, loc, s3, ArrayRef<int64_t>{idx, 0, 0},
            ArrayRef<int64_t>{1, m, n}, ArrayRef<int64_t>{1, 1, 1});
        rw.replaceOpWithNewOp<vector::ShapeCastOp>(op, vt, e);
        return success();
      }
      return op.emitError("unknown tuda tpu op ") << nm;
    }
#else
    case IntrinsicKind::Slice:
    case IntrinsicKind::MathUnary:
    case IntrinsicKind::Gather:
    case IntrinsicKind::Element:
    case IntrinsicKind::Stack:
    case IntrinsicKind::BoolReduce:
    case IntrinsicKind::TpuOp:
    case IntrinsicKind::TopK:
    case IntrinsicKind::Roll:
    case IntrinsicKind::Extract:
    case IntrinsicKind::Concatenate:
    case IntrinsicKind::Reduce:
    case IntrinsicKind::ReduceAll:
    case IntrinsicKind::ArgReduce:
    case IntrinsicKind::At:
    case IntrinsicKind::StridedLoad:
    case IntrinsicKind::StridedStore:
    case IntrinsicKind::Bitcast:
    case IntrinsicKind::RefBitcast:
    case IntrinsicKind::RefReshape:
    case IntrinsicKind::DeviceId:
    case IntrinsicKind::BarrierSemaphore:
    case IntrinsicKind::SemSignal:
    case IntrinsicKind::SemWait:
    case IntrinsicKind::RemoteDmaStart:
    case IntrinsicKind::RemoteDmaWait:
    case IntrinsicKind::RemoteDmaWaitSend:
    case IntrinsicKind::RemoteDmaWaitRecv:
    case IntrinsicKind::DmaStart:
    case IntrinsicKind::DmaWait:
    case IntrinsicKind::SyncCopy:
    case IntrinsicKind::TraceStart:
    case IntrinsicKind::TraceStop:
      return op.emitError("tuda::") << info->name
                                    << " needs the Mosaic tpu dialect";
#endif
    case IntrinsicKind::ProgramId:
    case IntrinsicKind::NumPrograms:
      return op.emitError("internal: program_id/num_programs should have "
                          "been rewritten before conversion");
    case IntrinsicKind::Unknown:
      break;
    }
    return op.emitError("unknown TUDA intrinsic '") << info->name << "'";
  }

#ifdef TUDA_HAVE_MOSAIC
  // Pallas .wait() (lowering.py, _dma_wait_lowering_rule): tpu.wait_dma with
  // the copy's refs and wait_target = true.
  static void createWait(OpBuilder &b, Location loc, Value src, Value dst,
                         Value sem, Value srcSem = Value(),
                         Value device = Value(), bool waitTarget = true) {
    OperationState st(loc, tpu::WaitDMAOp::getOperationName());
    tpu::WaitDMAOp::build(b, st, src, /*source_semaphore=*/srcSem, dst, sem,
                          /*device_id=*/device, /*core_id=*/Value(),
                          /*subcore_id=*/Value(), /*priority=*/0,
                          /*strict_ordering=*/false,
                          /*wait_target=*/waitTarget);
    b.create(st);
  }
#endif

  const KernelSpec &spec;
};

//===----------------------------------------------------------------------===//
// The pass
//===----------------------------------------------------------------------===//

struct ConvertCIRToMosaicPass
    : PassWrapper<ConvertCIRToMosaicPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertCIRToMosaicPass)

  StringRef getArgument() const final { return "tuda-convert-cir-to-mosaic"; }
  StringRef getDescription() const final {
    return "Lower the extracted CIR kernel to a Mosaic TPU kernel module";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, func::FuncDialect, math::MathDialect,
                    memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
#ifdef TUDA_HAVE_MOSAIC
    registry.insert<tpu::TPUDialect>();
#endif
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();
    cir::FuncOp k;
    for (auto f : module.getOps<cir::FuncOp>())
      if (f->hasAttr(kKernelAttr))
        k = f;
    if (!k) {
      module.emitError("no extracted kernel (run --tuda-extract-tpu-kernels "
                       "first)");
      return signalPassFailure();
    }
    FailureOr<KernelSpec> specOr = readKernelSpec(k);
    if (failed(specOr))
      return signalPassFailure();
    KernelSpec spec = *specOr;

    TileShapeAnalysis shapes;
    if (failed(shapes.run(k)))
      return signalPassFailure();
    CIRToMosaicTypeConverter converter(ctx, shapes);

    // Kernel signature: grid ids (i32) first, then the converted operands.
    // Done by hand (not via the signature-conversion pattern) so that the
    // grid block arguments exist before program_id is rewritten.
    OpBuilder b(k);
    Location loc = k.getLoc();
    unsigned ngrid = spec.grid.size();
    Type i32 = b.getI32Type();
    SmallVector<Type> inputs(ngrid, i32);
    SmallVector<MemRefType> refTypes;
    for (Type t : k.getFunctionType().getInputs()) {
      auto mt = dyn_cast_or_null<MemRefType>(converter.convertType(t));
      if (!mt) {
        k.emitError("kernel parameter of type ")
            << t << " is not a TUDA memory reference (VmemRef, SmemRef, AnyRef, HbmRef, DmaSem, DmaSemArray)";
        return signalPassFailure();
      }
      inputs.push_back(mt);
      refTypes.push_back(mt);
    }
    auto f = func::FuncOp::create(b, loc, k.getSymName(),
                                  b.getFunctionType(inputs, {}));
    f.getBody().takeBody(k.getBody());
    Block &entry = f.front();
    for (unsigned i = 0; i < ngrid; ++i)
      entry.insertArgument(i, i32, loc);
    OpBuilder eb = OpBuilder::atBlockBegin(&entry);
    for (unsigned i = ngrid; i < entry.getNumArguments(); ++i) {
      BlockArgument arg = entry.getArgument(i);
      Type cirType = arg.getType();
      arg.setType(inputs[i]);
      auto c = UnrealizedConversionCastOp::create(eb, loc, cirType, arg);
      arg.replaceAllUsesExcept(c.getResult(0), c);
    }
    k.erase();

    // program_id<D> -> grid block arg D; num_programs<D> -> constant.
    SmallVector<cir::CallOp> gridCalls;
    f.walk([&](cir::CallOp call) {
      auto info = getIntrinsicForCall(call);
      if (info && (info->kind == IntrinsicKind::ProgramId ||
                   info->kind == IntrinsicKind::NumPrograms))
        gridCalls.push_back(call);
    });
    for (cir::CallOp call : gridCalls) {
      auto info = getIntrinsicForCall(call);
      if (info->templateInts.empty() ||
          info->templateInts[0] >= static_cast<int64_t>(ngrid)) {
        call.emitError("grid dimension out of range for grid of rank ")
            << ngrid;
        return signalPassFailure();
      }
      int64_t d = info->templateInts[0];
      OpBuilder cb(call);
      Value v;
      if (info->kind == IntrinsicKind::ProgramId) {
        v = entry.getArgument(d);
      } else if (ShapedType::isDynamic(spec.grid[d])) {
        // A run-time extent ("?"): Pallas pl.num_programs ->
        // tpu.iteration_bound.
        OperationState st(call.getLoc(), "tpu.iteration_bound");
        st.addAttribute("dim", cb.getI32IntegerAttr(d));
        st.addTypes(cb.getI32Type());
        v = cb.create(st)->getResult(0);
      } else {
        v = arith::ConstantOp::create(cb, call.getLoc(),
                                      cb.getI32IntegerAttr(spec.grid[d]));
      }
      Value c = UnrealizedConversionCastOp::create(
                    cb, call.getLoc(), call.getResult().getType(), v)
                    .getResult(0);
      call.getResult().replaceAllUsesWith(c);
      call.erase();
    }

    if (failed(convertBody(f, converter, spec)))
      return signalPassFailure();

    if (failed(convertRunScopedRegions(f)))
      return signalPassFailure();

    if (failed(addMosaicAttributes(module, f, spec, refTypes)))
      return signalPassFailure();

    // Intrinsic declarations and the index-map functions (now transforms).
    for (auto decl : llvm::make_early_inc_range(module.getOps<cir::FuncOp>()))
      decl.erase();
  }

  // C and C++ library functions and builtins without a TPU instruction.
  LogicalResult rejectUnsupported(func::FuncOp f) {
    WalkResult wr = f.walk([](Operation *op) {
      if (!op->getDialect() || !isa<cir::CIRDialect>(op->getDialect()))
        return WalkResult::advance();
      StringRef name = op->getName().stripDialect();
      StringRef hint =
          llvm::StringSwitch<StringRef>(name)
              .Case("fmod", "x - y * std::trunc(x / y), for quotients that fit "
                            "in a float")
              .Case("asin", "std::atan2(x, std::sqrt((1 - x) * (1 + x)))")
              .Case("acos", "std::atan2(std::sqrt((1 - x) * (1 + x)), x)")
              .Case("sinh", "0.5f * (std::exp(x) - std::exp(-x))")
              .Case("cosh", "0.5f * (std::exp(x) + std::exp(-x))")
              .Case("exp10", "std::exp2(x * 3.3219281f)")
              .Case("log10", "std::log2(x) * 0.30103f")
              .Case("ldexp", "x * std::exp2(float(n))")
              .Cases({"frexp", "modf"}, "std::trunc and std::log2")
              .Cases({"bitreverse", "byte_swap", "clrsb", "ffs", "parity",
                      "fshl", "fshr"},
                     "shifts and masks")
              .Default("");
      if (hint.empty())
        return WalkResult::advance();
      op->emitError("the TPU has no instruction for '")
          << name << "'; use " << hint;
      return WalkResult::interrupt();
    });
    return failure(wr.wasInterrupted());
  }

  // Dialect conversion of a body (the kernel or an index-map transform).
  LogicalResult convertBody(func::FuncOp f,
                            CIRToMosaicTypeConverter &converter,
                            const KernelSpec &spec) {
    if (failed(rejectUnsupported(f)))
      return failure();
    MLIRContext *ctx = f.getContext();
    ConversionTarget target(*ctx);
    target.addLegalDialect<arith::ArithDialect, math::MathDialect,
                           vector::VectorDialect, memref::MemRefDialect,
                           func::FuncDialect>();
    target.addLegalDialect("tpu");
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<cir::CIRDialect>();
    target.addLegalOp<cir::FuncOp>(); // intrinsic declarations, erased below
    target.addDynamicallyLegalOp<UnrealizedConversionCastOp>(
        [&](UnrealizedConversionCastOp op) {
          return converter.isLegal(op->getOperandTypes()) &&
                 converter.isLegal(op->getResultTypes());
        });
    target.markUnknownOpDynamicallyLegal([](Operation *op) {
      return op->getName().getStringRef().starts_with("tpu.");
    });

    RewritePatternSet patterns(ctx);
    scf::populateSCFStructuralTypeConversionsAndLegality(converter, patterns,
                                                         target);
    patterns.add<FoldCastPattern, ReturnPattern, ConstantPattern, ShiftPattern,
                 CmpPattern, FCmpPattern<cir::VecFCmpOp>,
                 FCmpPattern<cir::FCmpOp>, VecCmpPattern, VecTernaryPattern,
                 SelectPattern, VecSplatPattern, CastPattern,
                 UnaryPattern<cir::FNegOp, arith::NegFOp>,
                 UnaryPattern<cir::ExpOp, math::ExpOp>,
                 UnaryPattern<cir::LogOp, math::LogOp>,
                 UnaryPattern<cir::SqrtOp, math::SqrtOp>,
                 UnaryPattern<cir::TanhOp, math::TanhOp>,
                 UnaryPattern<cir::SinOp, math::SinOp>,
                 UnaryPattern<cir::CosOp, math::CosOp>,
                 UnaryPattern<cir::FAbsOp, math::AbsFOp>,
                 UnaryPattern<cir::FloorOp, math::FloorOp>,
                 UnaryPattern<cir::CeilOp, math::CeilOp>,
                 UnaryPattern<cir::RoundOp, math::RoundOp>,
                 UnaryPattern<cir::TruncOp, math::TruncOp>,
                 UnaryPattern<cir::RoundEvenOp, math::RoundEvenOp>,
                 UnaryPattern<cir::RintOp, math::RoundEvenOp>,
                 UnaryPattern<cir::NearbyintOp, math::RoundEvenOp>,
                 UnaryPattern<cir::TanOp, math::TanOp>,
                 UnaryPattern<cir::Exp2Op, math::Exp2Op>,
                 UnaryPattern<cir::Log2Op, math::Log2Op>,
                 UnaryPattern<cir::BitClzOp, math::CountLeadingZerosOp>,
                 UnaryPattern<cir::BitCtzOp, math::CountTrailingZerosOp>,
                 UnaryPattern<cir::BitPopcountOp, math::CtPopOp>,
                 RoundToIntPattern<cir::LroundOp, math::RoundOp>,
                 RoundToIntPattern<cir::LlroundOp, math::RoundOp>,
                 RoundToIntPattern<cir::LrintOp, math::RoundEvenOp>,
                 RoundToIntPattern<cir::LlrintOp, math::RoundEvenOp>,
                 ATanPattern, RotatePattern, VecExtractPattern,
                 VecInsertPattern, IsFPClassPattern, SignBitPattern,
                 ForwardPattern<cir::ExpectOp>, ForwardPattern<cir::FreezeOp>,
                 AssumePattern,
                 IntUnaryPattern<cir::MinusOp>, IntUnaryPattern<cir::NotOp>,
                 IntUnaryPattern<cir::IncOp>, IntUnaryPattern<cir::DecOp>,
                 IntUnaryPattern<cir::AbsOp>, FmaPattern<cir::FMAOp>,
                 FmaPattern<cir::FMulAddOp>>(converter, ctx);
    patterns.add<IntrinsicCallPattern>(converter, ctx, spec);
    patterns.add<BinaryPattern<cir::AddOp>>(converter, ctx, Bin::Add);
    patterns.add<BinaryPattern<cir::FAddOp>>(converter, ctx, Bin::Add);
    patterns.add<BinaryPattern<cir::SubOp>>(converter, ctx, Bin::Sub);
    patterns.add<BinaryPattern<cir::FSubOp>>(converter, ctx, Bin::Sub);
    patterns.add<BinaryPattern<cir::MulOp>>(converter, ctx, Bin::Mul);
    patterns.add<BinaryPattern<cir::FMulOp>>(converter, ctx, Bin::Mul);
    patterns.add<BinaryPattern<cir::DivOp>>(converter, ctx, Bin::Div);
    patterns.add<BinaryPattern<cir::FDivOp>>(converter, ctx, Bin::Div);
    patterns.add<BinaryPattern<cir::RemOp>>(converter, ctx, Bin::Rem);
    patterns.add<BinaryPattern<cir::FRemOp>>(converter, ctx, Bin::Rem);
    patterns.add<BinaryPattern<cir::AndOp>>(converter, ctx, Bin::And);
    patterns.add<BinaryPattern<cir::OrOp>>(converter, ctx, Bin::Or);
    patterns.add<BinaryPattern<cir::XorOp>>(converter, ctx, Bin::Xor);
    patterns.add<BinaryPattern<cir::MaxOp>>(converter, ctx, Bin::Max);
    patterns.add<BinaryPattern<cir::MinOp>>(converter, ctx, Bin::Min);
    patterns.add<BinaryPattern<cir::FMaxNumOp>>(converter, ctx, Bin::MaxNum);
    patterns.add<BinaryPattern<cir::FMinNumOp>>(converter, ctx, Bin::MinNum);
    patterns.add<BinaryPattern<cir::FMaximumOp>>(converter, ctx, Bin::Maximum);
    patterns.add<BinaryPattern<cir::FMinimumOp>>(converter, ctx, Bin::Minimum);
    patterns.add<BinaryPattern<cir::PowOp>>(converter, ctx, Bin::Pow);
    patterns.add<BinaryPattern<cir::CopysignOp>>(converter, ctx, Bin::CopySign);
    patterns.add<BinaryPattern<cir::ATan2Op>>(converter, ctx, Bin::ATan2);

    return applyPartialConversion(f, target, std::move(patterns));
  }

  // transform_<k> from an index-map function (tuda::Window<Ref, &fn>): its
  // parameters are the grid ids (s32) and optionally the scalar-prefetch
  // refs; it returns cir.vec.create of the block indices (pass 1 scalarized
  // the vector locals), which becomes func.return of the lanes.
  LogicalResult buildFnTransform(ModuleOp module, OpBuilder &mb,
                                 StringRef name, StringRef sym,
                                 unsigned ngrid,
                                 ArrayRef<MemRefType> prefetchTypes,
                                 int64_t rank, const KernelSpec &spec,
                                 Operation *diagOp) {
    auto src = module.lookupSymbol<cir::FuncOp>(sym);
    if (!src || !src->hasAttr(kIndexMapFnAttr))
      return diagOp->emitError("internal: index map function '")
             << sym << "' is missing (run --tuda-extract-tpu-kernels first)";
    std::string cxxName = llvm::demangle(sym.str());
    ArrayRef<Type> params = src.getFunctionType().getInputs();
    auto isI32 = [](Type t) {
      auto it = dyn_cast<cir::IntType>(t);
      return it && it.getWidth() == 32;
    };
    auto vt = dyn_cast<cir::VectorType>(src.getFunctionType().getReturnType());
    bool ok = (params.size() == ngrid ||
               params.size() == ngrid + prefetchTypes.size()) &&
              llvm::all_of(params.take_front(std::min<size_t>(ngrid,
                                                              params.size())),
                           isI32) &&
              vt && vt.getFixedSize() == static_cast<uint64_t>(rank) &&
              isI32(vt.getElementType());
    if (!ok) {
      InFlightDiagnostic d = src.emitError("index map function '")
                             << cxxName << "' must take " << ngrid
                             << " int (one per grid dimension)";
      if (!prefetchTypes.empty())
        d << ", optionally followed by the " << prefetchTypes.size()
          << " scalar-prefetch operands,";
      return d << " and return tuda::BlockIndex<" << rank << ">";
    }
    MLIRContext *ctx = module.getContext();
    auto c = cast<cir::FuncOp>(src->clone());
    module.push_back(c);
    // The analysis runs once the return no longer builds a vector (it would
    // take a vec.create for a Tile).
    TileShapeAnalysis shapes;
    CIRToMosaicTypeConverter converter(ctx, shapes);
    Type i32 = IntegerType::get(ctx, 32);
    SmallVector<Type> ins(ngrid, i32);
    llvm::append_range(ins, prefetchTypes);
    SmallVector<Type> outs(rank, i32);
    Location loc = src.getLoc();
    auto tf = func::FuncOp::create(mb, loc, name,
                                   FunctionType::get(ctx, ins, outs));
    tf.getBody().takeBody(c.getBody());
    c.erase();
    Block &entry = tf.front();
    OpBuilder eb = OpBuilder::atBlockBegin(&entry);
    for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
      BlockArgument arg = entry.getArgument(i);
      Type cirType = arg.getType();
      if (i >= ngrid && converter.convertType(cirType) != ins[i])
        return src.emitError("index map function '")
               << cxxName << "' parameter " << i << " must be scalar-prefetch "
               << "operand " << (i - ngrid) << " as the kernel declares it";
      arg.setType(ins[i]);
      auto cast = UnrealizedConversionCastOp::create(eb, loc, cirType, arg);
      arg.replaceAllUsesExcept(cast.getResult(0), cast);
    }
    for (unsigned i = entry.getNumArguments(); i < ins.size(); ++i)
      entry.addArgument(ins[i], loc);
    auto ret = dyn_cast<cir::ReturnOp>(entry.getTerminator());
    auto vc = ret && ret.getNumOperands() == 1
                  ? ret.getOperand(0).getDefiningOp<cir::VecCreateOp>()
                  : cir::VecCreateOp();
    if (!vc)
      return src.emitError("index map function '")
             << cxxName << "': internal: expected the block index to be "
             << "built at the return";
    OpBuilder rb(ret);
    SmallVector<Value> lanes;
    for (Value e : vc.getElements())
      lanes.push_back(
          UnrealizedConversionCastOp::create(rb, ret.getLoc(), i32, e)
              .getResult(0));
    func::ReturnOp::create(rb, ret.getLoc(), lanes);
    ret.erase();
    if (vc->use_empty())
      vc.erase();
    if (failed(shapes.run(tf)))
      return failure();
    return convertBody(tf, converter, spec);
  }

  // scf.execute_region {tuda.run_scoped} -> "tpu.region" with tpu.yield, the
  // op Pallas emits for run_scoped (lowering.py, _run_scoped_lowering_rule).
  // Built generically so that the pass also works without the tpu dialect
  // (then the module needs --allow-unregistered-dialect to print).
  LogicalResult convertRunScopedRegions(func::FuncOp f) {
    SmallVector<scf::ExecuteRegionOp> regions;
    f.walk([&](scf::ExecuteRegionOp op) {
      if (op->hasAttr(kRunScopedAttr))
        regions.push_back(op);
    });
    // Walk order is post-order, so inner regions are rewritten first.
    for (scf::ExecuteRegionOp op : regions) {
      if (!op.getRegion().hasOneBlock())
        return op.emitError("internal: run_scoped region has more than one "
                            "block");
      for (Type t : op.getResultTypes())
        if (!isa<FloatType, IntegerType, VectorType, IndexType>(t))
          return op.emitError("a run_scoped body may only return scalars or "
                              "Tiles (tpu.region results), not ")
                 << t;
      OpBuilder b(op);
      OperationState st(op.getLoc(), "tpu.region");
      st.addTypes(op.getResultTypes());
      Region *region = st.addRegion();
      region->takeBody(op.getRegion());
      Block &body = region->front();
      auto yield = cast<scf::YieldOp>(body.getTerminator());
      OpBuilder yb(yield);
      OperationState ys(yield.getLoc(), "tpu.yield");
      ys.addOperands(yield.getOperands());
      yb.create(ys);
      yield.erase();
      Operation *tr = b.create(st);
      op.replaceAllUsesWith(tr->getResults());
      op.erase();
    }
    return success();
  }

  // transform_<k> from index atoms (i/j/k/l, literals, pN[...]).
  LogicalResult buildAtomTransform(OpBuilder &mb, Location loc,
                                   StringRef name, unsigned ngrid,
                                   ArrayRef<MemRefType> prefetchTypes,
                                   MemRefType mt, const KernelSpec &spec,
                                   int64_t widx, func::FuncOp f) {
    Builder b(mb.getContext());
    SmallVector<Type> outs(mt.getRank(), b.getI32Type());
    SmallVector<Type> ins(ngrid, b.getI32Type());
    llvm::append_range(ins, prefetchTypes);
    auto tf = func::FuncOp::create(mb, loc, name,
                                   b.getFunctionType(ins, outs));
    Block *body = tf.addEntryBlock();
    OpBuilder tb = OpBuilder::atBlockEnd(body);
    SmallVector<Value> results;
    if (spec.indexMap.empty()) {
      for (int64_t d = 0; d < mt.getRank(); ++d)
        results.push_back(
            arith::ConstantOp::create(tb, loc, tb.getI32IntegerAttr(0)));
    } else {
      const auto &entry = spec.indexMap[widx];
      if (static_cast<int64_t>(entry.size()) != mt.getRank())
        return f.emitError("index_map entry ")
               << widx << " has " << entry.size()
               << " indices but the operand has rank " << mt.getRank();
      for (const IndexAtom &a : entry) {
        if (a.prefetch < 0) {
          results.push_back(
              a.gridDim >= 0
                  ? Value(body->getArgument(a.gridDim))
                  : Value(arith::ConstantOp::create(
                        tb, loc, tb.getI32IntegerAttr(a.literal))));
          continue;
        }
        // pN[a]: Pallas `lambda i, idx: (idx[i], ...)` -> index_cast +
        // memref.load from the prefetch operand.
        MemRefType pt = prefetchTypes[a.prefetch];
        if (pt.getRank() != 1 || !pt.getElementType().isInteger(32))
          return f.emitError("index_map atom '")
                 << printIndexAtom(a)
                 << "' needs a 1-D int32 scalar-prefetch operand, not " << pt;
        Value idx =
            a.gridDim >= 0
                ? Value(arith::IndexCastOp::create(
                      tb, loc, tb.getIndexType(),
                      body->getArgument(a.gridDim)))
                : Value(arith::ConstantIndexOp::create(tb, loc, a.literal));
        results.push_back(plainLoad(
            tb, loc, body->getArgument(ngrid + a.prefetch), idx));
      }
    }
    func::ReturnOp::create(tb, loc, results);
    return success();
  }

  // Pallas function attributes + one transform_<k> per windowed operand.
  LogicalResult addMosaicAttributes(ModuleOp module, func::FuncOp f,
                                    const KernelSpec &spec,
                                    ArrayRef<MemRefType> refTypes) {
    MLIRContext *ctx = module.getContext();
    Builder b(ctx);
    SmallVector<Attribute> sem;
    for (const std::string &s : spec.semantics) {
      Attribute a = getTpuAttr(ctx, "dimension_semantics<" + s + ">");
      if (!a)
        return f.emitError("tpu dialect unavailable (build with TudaMosaicTPU "
                           "or pass --allow-unregistered-dialect)");
      sem.push_back(a);
    }
    f->setAttr("dimension_semantics", b.getArrayAttr(sem));
    if (!spec.grid.empty())
      f->setAttr("iteration_bounds", b.getDenseI64ArrayAttr(spec.grid));
    f->setAttr("scalar_prefetch", b.getI64IntegerAttr(spec.prefetch));
    if (spec.scratch + spec.prefetch > static_cast<int64_t>(refTypes.size()))
    {
      InFlightDiagnostic d = f.emitError("scratch=") << spec.scratch;
      if (spec.prefetch)
        d << " and prefetch=" << spec.prefetch;
      return d << " but the kernel has only " << refTypes.size()
               << " parameters";
    }
    f->setAttr("scratch_operands", b.getI64IntegerAttr(spec.scratch));
    if (spec.mayAlias)
      f->setAttr(kMayAliasAttr, b.getUnitAttr());
    f->setAttr("tpu.core_type", getTpuAttr(ctx, "core_type<" + spec.core + ">"));

    // Scalar-prefetch operands (the leading `prefetch` parameters) are extra
    // arguments of every transform_*; scratch operands (the trailing
    // `scratch`) get nothing. Every other operand is a block operand: a
    // VMEM/SMEM ref gets a window and transform_<k>, an AnyRef/HbmRef (Pallas
    // memory_space=pl.ANY / HBM) an empty window `{}` and no transform. <k>
    // counts all block operands, as Pallas numbers its block mappings.
    ArrayRef<MemRefType> prefetchTypes = refTypes.take_front(spec.prefetch);
    for (MemRefType mt : prefetchTypes)
      if (!isSmem(mt))
        return f.emitError("scalar-prefetch operands (prefetch=")
               << spec.prefetch << ") must be tuda::SmemRef, not " << mt;
    refTypes = refTypes.drop_front(spec.prefetch).drop_back(spec.scratch);
    int64_t nwindowed = llvm::count_if(
        refTypes, [](MemRefType mt) { return !isUnwindowed(mt); });
    if (!spec.indexMap.empty() &&
        static_cast<int64_t>(spec.indexMap.size()) != nwindowed)
      return f.emitError("index_map has ")
             << spec.indexMap.size() << " entries but the kernel has "
             << nwindowed << " windowed block operands"
             << (spec.scratch && spec.prefetch
                     ? " (scratch and prefetch operands take no entry)"
                 : spec.scratch  ? " (scratch operands take no entry)"
                 : spec.prefetch ? " (prefetch operands take no entry)"
                                 : "")
             << (nwindowed != static_cast<int64_t>(refTypes.size())
                     ? " (AnyRef/HbmRef operands take no entry)"
                     : "");
    for (int64_t s : spec.synchronous)
      if (s >= nwindowed)
        return f.emitError("synchronous=")
               << s << " is out of range: the kernel has " << nwindowed
               << " windowed block operands";
    // grid=none (Pallas grid=()): every operand is the whole array, there
    // are no windows and no transform functions.
    if (spec.grid.empty()) {
      if (!spec.indexMap.empty())
        return f.emitError("a kernel with grid=none has no index maps; use "
                           "plain VmemRef/SmemRef operands, not tuda::Window");
      if (spec.prefetch)
        return f.emitError("prefetch= needs a grid (the kernel has "
                           "grid=none)");
      return success();
    }
    OpBuilder mb = OpBuilder::atBlockEnd(module.getBody());
    Location loc = f.getLoc();
    unsigned ngrid = spec.grid.size();
    SmallVector<Attribute> windows;
    int64_t widx = 0;
    for (auto [idx, mt] : llvm::enumerate(refTypes)) {
      if (isUnwindowed(mt)) {
        windows.push_back(b.getDictionaryAttr({}));
        continue;
      }
      std::string name = "transform_" + std::to_string(idx);
      if (!spec.indexMap.empty() && spec.indexMap[widx].size() == 1 &&
          !spec.indexMap[widx][0].fn.empty()) {
        if (failed(buildFnTransform(module, mb, name,
                                    spec.indexMap[widx][0].fn, ngrid,
                                    prefetchTypes, mt.getRank(), spec, f)))
          return failure();
      } else if (failed(buildAtomTransform(mb, loc, name, ngrid, prefetchTypes,
                                           mt, spec, widx, f))) {
        return failure();
      }
      SmallVector<NamedAttribute> entries;
      // Pallas sets pipeline_mode = synchronous on blocks with a trivial
      // window (block shape == array shape, index map all literal 0); TUDA
      // cannot see the array shape, so the kernel says so (synchronous=).
      if (llvm::is_contained(spec.synchronous, widx))
        entries.push_back(b.getNamedAttr(
            "pipeline_mode", getTpuAttr(ctx, "pipeline_mode<synchronous>")));
      entries.push_back(b.getNamedAttr("transform_indices",
                                       FlatSymbolRefAttr::get(ctx, name)));
      entries.push_back(b.getNamedAttr(
          "window_bounds", b.getDenseI64ArrayAttr(mt.getShape())));
      windows.push_back(b.getDictionaryAttr(entries));
      ++widx;
    }
    f->setAttr("window_params", b.getArrayAttr(windows));
    return success();
  }
};

} // namespace

std::unique_ptr<Pass> createConvertCIRToMosaicPass() {
  return std::make_unique<ConvertCIRToMosaicPass>();
}

} // namespace tuda
