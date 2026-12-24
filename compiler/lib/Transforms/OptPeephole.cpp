// --tuda-mosaic-peephole: local rewrites to cheaper ops (docs/optimizer.md).
//
// libtpu computes x / y as x * r(y), where r is its own reciprocal (Newton
// steps, up to 1 ulp off; far off for |y| >= 2^109), and does so again in
// every iteration even for a constant y. Only tiles are rewritten; scalar
// code is not where the time goes.
#include "OptUtil.h"
#include "tuda/compiler/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace tuda {
namespace {

std::optional<APFloat> splatValue(Value v) {
  DenseElementsAttr attr;
  if (!matchPattern(v, m_Constant(&attr)) || !attr.isSplat() ||
      !isa<FloatType>(attr.getElementType()))
    return std::nullopt;
  return attr.getSplatValue<APFloat>();
}

// x / c -> x * (1 / c).
//
// Exact when c is a power of two and neither c nor 1 / c is a denormal
// (flushed to zero) or so large that the reciprocal loses digits. Checked on
// a v5e over all x: f32 and bf16 for 2^-126 to 2^108, f16 for 2^-14 to 2^14.
// Other constants round differently from libtpu's reciprocal: fast-math.
//
// Not for an x loaded from a buffer that was filled with a constant: libtpu
// folds a product of it but no quotient, and goes on from there (0 + x / -8
// becomes x / -8, which is -0, and 0 + x * -0.125 becomes 0).
struct DivByConstant : OpRewritePattern<arith::DivFOp> {
  DivByConstant(MLIRContext *ctx, bool fastMath,
                const llvm::DenseSet<Operation *> &keep)
      : OpRewritePattern(ctx), fastMath(fastMath), keep(keep) {}
  LogicalResult matchAndRewrite(arith::DivFOp op,
                                PatternRewriter &rw) const override {
    auto vt = dyn_cast<VectorType>(op.getType());
    std::optional<APFloat> c = vt ? splatValue(op.getRhs()) : std::nullopt;
    if (!c || !c->isFiniteNonZero() || c->isDenormal() || keep.contains(op))
      return failure();
    Type et = vt.getElementType();
    if (!et.isF32() && !et.isBF16() && !et.isF16())
      return failure();
    APFloat inv(c->getSemantics(), 1);
    APFloat::opStatus status = inv.divide(*c, APFloat::rmNearestTiesToEven);
    if (!inv.isFiniteNonZero() || inv.isDenormal())
      return failure();
    int limit = et.isF16() ? 14 : 100;
    bool exact = status == APFloat::opOK && std::abs(ilogb(*c)) <= limit;
    if (!exact && !fastMath)
      return failure();
    Value k = arith::ConstantOp::create(rw, op.getLoc(),
                                        DenseElementsAttr::get(vt, inv));
    rw.replaceOpWithNewOp<arith::MulFOp>(op, op.getLhs(), k);
    return success();
  }
  bool fastMath;
  const llvm::DenseSet<Operation *> &keep;
};

// Fast-math: a / sqrt(x) -> a * rsqrt(x), and without the product for a = 1,
// when the square root is only divided by.
struct DivBySqrt : OpRewritePattern<arith::DivFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::DivFOp op,
                                PatternRewriter &rw) const override {
    auto vt = dyn_cast<VectorType>(op.getType());
    auto root = op.getRhs().getDefiningOp<math::SqrtOp>();
    if (!vt || !root || !(vt.getElementType().isF32() || vt.getElementType().isBF16()))
      return failure();
    for (OpOperand &use : root->getUses())
      if (!isa<arith::DivFOp>(use.getOwner()) || use.getOperandNumber() != 1)
        return failure();
    rw.setInsertionPointAfter(root);
    Value r = math::RsqrtOp::create(rw, op.getLoc(), root.getOperand());
    rw.setInsertionPoint(op);
    std::optional<APFloat> a = splatValue(op.getLhs());
    if (a && a->isExactlyValue(1.0))
      rw.replaceOp(op, r);
    else
      rw.replaceOpWithNewOp<arith::MulFOp>(op, op.getLhs(), r);
    return success();
  }
};

// Fast-math: a / (x * sqrt(x)) -> a * r * r * r with r = rsqrt(x), the
// inverse square law of a force along a distance vector.
struct DivByCubedRoot : OpRewritePattern<arith::DivFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::DivFOp op,
                                PatternRewriter &rw) const override {
    auto vt = dyn_cast<VectorType>(op.getType());
    auto product = op.getRhs().getDefiningOp<arith::MulFOp>();
    if (!vt || !product || !product->hasOneUse() ||
        !(vt.getElementType().isF32() || vt.getElementType().isBF16()))
      return failure();
    Value x = product.getLhs();
    auto root = product.getRhs().getDefiningOp<math::SqrtOp>();
    if (!root || root.getOperand() != x) {
      x = product.getRhs();
      root = product.getLhs().getDefiningOp<math::SqrtOp>();
    }
    if (!root || root.getOperand() != x || !root->hasOneUse())
      return failure();
    Value r = math::RsqrtOp::create(rw, op.getLoc(), x);
    Value v = arith::MulFOp::create(rw, op.getLoc(), op.getLhs(), r);
    v = arith::MulFOp::create(rw, op.getLoc(), v, r);
    rw.replaceOpWithNewOp<arith::MulFOp>(op, v, r);
    return success();
  }
};

// Fast-math: x / y in a loop that y does not change in: one reciprocal in
// front of the loop. (On a v5e with libtpu 0.0.55 this gives the bits of
// x / y, but only because of how libtpu divides.)
struct DivByInvariant : OpRewritePattern<arith::DivFOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::DivFOp op,
                                PatternRewriter &rw) const override {
    auto vt = dyn_cast<VectorType>(op.getType());
    if (!vt)
      return failure();
    LoopLikeOpInterface outer;
    for (auto l = op->getParentOfType<LoopLikeOpInterface>();
         l && l.isDefinedOutsideOfLoop(op.getRhs());
         l = l->getParentOfType<LoopLikeOpInterface>()) {
      // All of it moves out of the loop then.
      if (l.isDefinedOutsideOfLoop(op.getLhs()))
        return failure();
      outer = l;
    }
    if (!outer)
      return failure();
    rw.setInsertionPoint(outer);
    Value one = arith::ConstantOp::create(
        rw, op.getLoc(),
        DenseElementsAttr::get(
            vt, rw.getFloatAttr(vt.getElementType(), 1.0).getValue()));
    Value r = arith::DivFOp::create(rw, op.getLoc(), one, op.getRhs());
    rw.setInsertionPoint(op);
    rw.replaceOpWithNewOp<arith::MulFOp>(op, op.getLhs(), r);
    return success();
  }
};

struct MosaicPeepholePass : PassWrapper<MosaicPeepholePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MosaicPeepholePass)

  MosaicPeepholePass() = default;
  explicit MosaicPeepholePass(bool fast) { fastMath = fast; }
  MosaicPeepholePass(const MosaicPeepholePass &o) : PassWrapper(o) {}
  Option<bool> fastMath{*this, "fast-math",
                        llvm::cl::desc("Allow rewrites that change rounding"),
                        llvm::cl::init(false)};

  StringRef getArgument() const final { return "tuda-mosaic-peephole"; }
  StringRef getDescription() const final {
    return "Cheaper equivalents of single ops";
  }
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    RewritePatternSet patterns(ctx);
    llvm::DenseSet<Operation *> keep;
    if (!fastMath)
      getOperation().walk([&](func::FuncOp f) {
        llvm::DenseSet<Value> known = storedConstants(f);
        f.walk([&](arith::DivFOp op) {
          if (known.contains(op.getLhs()))
            keep.insert(op);
        });
      });
    patterns.add<DivByConstant>(ctx, fastMath, keep);
    if (fastMath)
      patterns.add<DivBySqrt, DivByCubedRoot, DivByInvariant>(ctx);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createMosaicPeepholePass(bool fastMath) {
  return std::make_unique<MosaicPeepholePass>(fastMath);
}

} // namespace tuda
