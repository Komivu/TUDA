#include "OptUtil.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {

//===----------------------------------------------------------------------===//
// Memory
//===----------------------------------------------------------------------===//

Value memrefRoot(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (isa<memref::AllocaOp>(def))
      return v;
    auto view = dyn_cast<ViewLikeOpInterface>(def);
    if (!view)
      return {};
    v = view.getViewSource();
  }
  Operation *parent = v.getParentBlock()->getParentOp();
  return isa<func::FuncOp>(parent) ? v : Value();
}

// An allocation or a scratch operand: no other operand shares its memory.
static bool isPrivateBuffer(Value root) {
  auto arg = dyn_cast<BlockArgument>(root);
  if (!arg)
    return true;
  auto f = cast<func::FuncOp>(arg.getOwner()->getParentOp());
  auto scratch = f->getAttrOfType<IntegerAttr>("scratch_operands");
  return scratch &&
         arg.getArgNumber() + scratch.getInt() >= int64_t(f.getNumArguments());
}

bool mayAlias(Value rootA, Value rootB) {
  if (!rootA || !rootB || rootA == rootB)
    return true;
  return !isPrivateBuffer(rootA) && !isPrivateBuffer(rootB);
}

Value loadedMemref(Operation *op) {
  if (auto l = dyn_cast<vector::LoadOp>(op))
    return l.getBase();
  if (auto l = dyn_cast<memref::LoadOp>(op))
    return l.getMemref();
#ifdef TUDA_HAVE_MOSAIC
  if (auto l = dyn_cast<tpu::VectorLoadOp>(op))
    return l.getBase();
  if (auto l = dyn_cast<tpu::StridedLoadOp>(op))
    return l.getBase();
#endif
  return {};
}

Value storedMemref(Operation *op) {
  if (auto s = dyn_cast<vector::StoreOp>(op))
    return s.getBase();
  if (auto s = dyn_cast<memref::StoreOp>(op))
    return s.getMemref();
#ifdef TUDA_HAVE_MOSAIC
  if (auto s = dyn_cast<tpu::VectorStoreOp>(op))
    return s.getBase();
  if (auto s = dyn_cast<tpu::StridedStoreOp>(op))
    return s.getBase();
#endif
  return {};
}

bool keepsTileWhole(Operation *op) {
#ifdef TUDA_HAVE_MOSAIC
  if (isa<tpu::DynamicRotateOp>(op))
    return true;
  auto unaligned = [](Type t) {
    auto vt = dyn_cast<VectorType>(t);
    return vt && vt.getRank() && vt.getShape().back() % 128;
  };
  return isa<tpu::ConcatenateOp>(op) &&
         llvm::any_of(op->getOperandTypes(), unaligned);
#else
  return false;
#endif
}

bool dependsOnCarriedTile(Operation *op, scf::ForOp loop) {
  SmallVector<Value> work(op->getOperands());
  llvm::DenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (auto a = dyn_cast<BlockArgument>(v)) {
      if (a.getOwner() == loop.getBody() && a != loop.getInductionVar() &&
          isa<VectorType>(a.getType()))
        return true;
    } else if (Operation *def = v.getDefiningOp();
               loop->isProperAncestor(def) && !def->getNumRegions()) {
      llvm::append_range(work, def->getOperands());
    }
  }
  return false;
}

Value gridIndex(func::FuncOp f) {
  auto grid = f->getAttrOfType<DenseI64ArrayAttr>("iteration_bounds");
  if (!grid)
    return {};
  // It also finds the sign bit of an index if a grid of several dimensions has
  // two steps in all.
  int64_t all = 1;
  for (int64_t steps : grid.asArrayRef())
    all = steps > 0 && steps <= 2 && all <= 2 ? all * steps : 3;
  if (grid.size() > 1 && all == 2)
    return {};
  for (auto [arg, steps] : llvm::zip(f.getArguments(), grid.asArrayRef()))
    if (steps != 1 && arg.getType().isInteger(32))
      return arg;
  return {};
}

namespace {

// The value a plain store writes.
Value storedValue(Operation *op) {
  if (auto s = dyn_cast<vector::StoreOp>(op))
    return s.getValueToStore();
  if (auto s = dyn_cast<memref::StoreOp>(op))
    return s.getValueToStore();
#ifdef TUDA_HAVE_MOSAIC
  if (auto s = dyn_cast<tpu::VectorStoreOp>(op))
    return s.getValueToStore();
  if (auto s = dyn_cast<tpu::StridedStoreOp>(op))
    return s.getValueToStore();
#endif
  return {};
}

//===----------------------------------------------------------------------===//
// Float ops and constants
//===----------------------------------------------------------------------===//

// Classes of constants; a value that may be one of several has several bits.
// Checked on a v5e with libtpu 0.0.55 for f32 and bf16: a literal operand
// gives other bits than the same value from memory for x + 0, x - 0 and
// -0 - x (denormals count as zeros), x * 1, x / 1, max(x, -inf) and
// min(x, inf), and for no other class of constant.
enum : uint8_t {
  PosZero = 1,
  NegZero = 2,
  One = 4,
  NegInf = 8,
  PosInf = 16,
  Other = 32,
  Any = 63,
};

uint8_t classOf(const APFloat &f) {
  if (f.isDenormal())
    return PosZero | NegZero;
  if (f.isZero())
    return f.isNegative() ? NegZero : PosZero;
  if (f.isInfinity())
    return f.isNegative() ? NegInf : PosInf;
  return f.isExactlyValue(1.0) ? One : Other;
}

uint8_t classOf(Attribute a) {
  if (auto f = dyn_cast<FloatAttr>(a))
    return classOf(f.getValue());
  if (auto d = dyn_cast<DenseElementsAttr>(a);
      d && d.isSplat() && isa<FloatType>(d.getElementType()))
    return classOf(d.getSplatValue<APFloat>());
  return Any;
}

bool isPlain(Operation *op) {
  return isMemoryEffectFree(op) && !op->getNumRegions() &&
         !op->hasTrait<OpTrait::IsTerminator>() &&
         !op->hasTrait<OpTrait::ConstantLike>();
}

// Ops that only move elements around.
bool movesElements(Operation *op) {
#ifdef TUDA_HAVE_MOSAIC
  if (isa<tpu::TransposeOp, tpu::ConcatenateOp, tpu::DynamicRotateOp>(op))
    return true;
#endif
  return isa<vector::BroadcastOp, vector::ShapeCastOp, vector::ExtractOp,
             vector::ExtractStridedSliceOp>(op);
}

bool computesFloats(Operation *op) {
  if (!isPlain(op) || movesElements(op) || isa<arith::SelectOp>(op))
    return false;
#ifdef TUDA_HAVE_MOSAIC
  if (isa<tpu::BitcastOp>(op))
    return false;
#endif
  return llvm::any_of(op->getOperandTypes(), [](Type t) {
    return !isa<BaseMemRefType>(t) && isa<FloatType>(getElementTypeOrSelf(t));
  });
}

// The constant that all elements of a float tile are, if a value that only the
// TPU finds out can stand for it: c + 0.0, which has the bits of c.
std::optional<APFloat> hideableSplat(Value v) {
  DenseElementsAttr a;
  if (!isa<VectorType>(v.getType()) || !matchPattern(v, m_Constant(&a)) ||
      !a.isSplat() || !(a.getElementType().isF32() || a.getElementType().isBF16()))
    return std::nullopt;
  APFloat c = a.getSplatValue<APFloat>();
  if (c.isNaN() || c.isDenormal() || c.isNegZero())
    return std::nullopt;
  return c;
}

struct Guard {
  func::FuncOp func;
  scf::ForOp loop; // null when only loads move
  bool hidden = false; // hideStarts(loop) comes first
  Iterations iterations = Iterations::Alone;
  Value decided;
  // Ops that move in front of the loop `from`, and whether nothing remains of
  // that loop then.
  llvm::SmallPtrSet<Operation *, 8> moved;
  LoopLikeOpInterface from;
  bool vanishes = false;

  // What is a constant already, what libtpu may know to be one because it was
  // stored as one, and what else may be one after the rewrite.
  llvm::DenseMap<Value, uint8_t> now, stored, later;
  // Scalars computed from the induction variable and constants only.
  llvm::DenseSet<Value> onIv;
  struct Store {
    Operation *op;
    Value root, value;
  };
  SmallVector<Store> stores;
  llvm::DenseMap<Operation *, Value> loadRoots;
  bool changed = false;

  // Finds the constants; true if there is a max or min.
  bool analyze() {
    bool minMax = false;
    if (auto grid = func->getAttrOfType<DenseI64ArrayAttr>("iteration_bounds"))
      for (auto [arg, steps] : llvm::zip(func.getArguments(), grid.asArrayRef()))
        if (steps == 1)
          now[arg] = Any;
    func.walk<WalkOrder::PreOrder>([&](Operation *op) {
      if (Value ref = storedMemref(op))
        stores.push_back({op, memrefRoot(ref), storedValue(op)});
      else if (Value ref = loadedMemref(op))
        loadRoots[op] = memrefRoot(ref);
      Attribute value;
      if (op->getNumResults() == 1 && matchPattern(op, m_Constant(&value)))
        now[op->getResult(0)] = classOf(value);
      else if (isPlain(op) && op->getNumOperands() &&
               llvm::all_of(op->getOperands(), [&](Value v) { return now.contains(v); }))
        for (Value r : op->getResults())
          now[r] = Any;
      minMax |= isa<arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp,
                    arith::MinNumFOp>(op);
    });
    if (loop)
      onIv.insert(loop.getInductionVar());
    do {
      changed = false;
      func.walk<WalkOrder::PreOrder>([&](Operation *op) { visit(op); });
    } while (changed);
    return minMax;
  }

  bool mayChange() {
    if (from)
      if (auto f = dyn_cast<scf::ForOp>(from.getOperation()))
        vanishes = leavesNothing(f);
    bool minMax = analyze();
    if (later.empty() && !minMax)
      return false;
    return func
        .walk([&](Operation *op) {
          return computesFloats(op) && changes(op) ? WalkResult::interrupt()
                                                   : WalkResult::advance();
        })
        .wasInterrupted();
  }

private:
  uint8_t kinds(Value v) {
    return now.lookup(v) | stored.lookup(v) | later.lookup(v);
  }
  void add(Value v, uint8_t k, bool isNew = true) {
    llvm::DenseMap<Value, uint8_t> &to = isNew ? later : stored;
    if (!now.contains(v) && (to.lookup(v) | k) != to.lookup(v)) {
      to[v] |= k;
      changed = true;
    }
  }

  bool inLoop(Operation *op) { return loop && loop->isProperAncestor(op); }

  // Whether iterations of f may end up next to the code around it.
  bool opens(scf::ForOp f) {
    if (f == loop)
      return iterations == Iterations::Straight;
    // A loop inside with bounds that turn constant may run once, or never.
    return inLoop(f) && (later.lookup(f.getLowerBound()) ||
                         later.lookup(f.getUpperBound()) || later.lookup(f.getStep()));
  }
  bool joins(scf::ForOp f) {
    return opens(f) || (f == loop && iterations == Iterations::Copies);
  }
  bool isDecided(Value cond) {
    return cond == decided || onIv.contains(cond) || kinds(cond);
  }
  // Whether libtpu may newly see that a load reads what a store to the same
  // buffer wrote. It does not look through loops: not into or out of one, nor
  // past one that lies between the two.
  bool sees(Operation *load, const Store &s) {
    if (moved.contains(load))
      return true;
    Operation *gone = iterations == Iterations::Straight ? loop.getOperation()
                      : vanishes                         ? from.getOperation()
                                                         : nullptr;
    if (gone) {
      for (Operation *p = gone->getParentOp(); p != func; p = p->getParentOp())
        if (isa<LoopLikeOpInterface>(p) &&
            p->isProperAncestor(load) != p->isProperAncestor(s.op))
          return false; // that loop stays
      if (gone->isProperAncestor(load) || gone->isProperAncestor(s.op))
        return true;
      Block *block = gone->getBlock();
      Operation *before = block->findAncestorOpInBlock(*s.op);
      Operation *after = block->findAncestorOpInBlock(*load);
      return !before || !after ||
             (before->isBeforeInBlock(gone) && gone->isBeforeInBlock(after));
    }
    return iterations == Iterations::Copies && inLoop(load) && inLoop(s.op);
  }

  // What result k of f is once `moved` are in front of `from`, if f does not
  // compute it any more: the canonicalizer then replaces the result.
  Value settled(scf::ForOp f, unsigned k) {
    Value y = f.getYieldedValues()[k];
    while (!f.isDefinedOutsideOfLoop(y) && !moved.contains(y.getDefiningOp())) {
      auto inner = dyn_cast_or_null<scf::ForOp>(y.getDefiningOp());
      if (!inner)
        return {};
      Value next = inner.getYieldedValues()[cast<OpResult>(y).getResultNumber()];
      if (isa<BlockArgument>(next) && !inner.isDefinedOutsideOfLoop(next))
        return {};
      y = next;
    }
    return y;
  }

  // Whether moving the ops leaves nothing of the loop.
  bool leavesNothing(scf::ForOp f) {
    for (OpResult r : f->getResults())
      if (!r.use_empty() && !settled(f, r.getResultNumber()))
        return false;
    return !f.getBody()
                ->walk([&](Operation *op) {
                  return isPure(op) || loadedMemref(op) ||
                                 isa<scf::SCFDialect>(op->getDialect())
                             ? WalkResult::advance()
                             : WalkResult::interrupt();
                })
                .wasInterrupted();
  }

  void visit(Operation *op) {
    if (auto f = dyn_cast<scf::ForOp>(op)) {
      bool open = opens(f), join = joins(f);
      if (open) {
        add(f.getInductionVar(), Any);
        onIv.insert(f.getInductionVar());
      }
      for (auto [arg, init, next, res] :
           llvm::zip(f.getRegionIterArgs(), f.getInitArgs(), f.getYieldedValues(),
                     f.getResults())) {
        uint8_t i = kinds(init), n = kinds(next);
        if (f == loop && hidden && hideableSplat(init))
          i = 0;
        if (open)
          add(arg, i);
        if (join)
          add(arg, n);
        // The loop to be rewritten is known to run: what it yields comes last.
        if (f == loop || (from && settled(f, cast<OpResult>(res).getResultNumber())))
          add(res, n);
        else if (open)
          add(res, i | n);
        // The same constant all the way.
        else if (i && n && (later.lookup(init) || later.lookup(next))) {
          add(arg, i | n);
          add(res, i | n);
        }
      }
    } else if (auto w = dyn_cast<scf::WhileOp>(op)) {
      for (auto [arg, init, next] :
           llvm::zip(w.getBeforeArguments(), w.getInits(), w.getYieldOp().getOperands()))
        if (kinds(init) && kinds(next) && (later.lookup(init) || later.lookup(next)))
          add(arg, kinds(init) | kinds(next));
      for (auto [arg, res, v] : llvm::zip(w.getAfterArguments(), w.getResults(),
                                          w.getConditionOp().getArgs())) {
        add(arg, later.lookup(v));
        add(res, later.lookup(v));
      }
    } else if (auto i = dyn_cast<scf::IfOp>(op)) {
      for (unsigned k = 0; k < i.getNumResults(); ++k)
        choose(i.getResult(k), i.getCondition(), i.thenYield().getOperand(k),
               i.elseYield().getOperand(k));
    } else if (auto s = dyn_cast<arith::SelectOp>(op)) {
      choose(s.getResult(), s.getCondition(), s.getTrueValue(), s.getFalseValue());
    } else if (op->getNumRegions()) { // tpu.region
      for (Region &r : op->getRegions())
        if (!r.empty() && r.front().mightHaveTerminator() &&
            r.front().getTerminator()->getNumOperands() == op->getNumResults())
          for (auto [v, res] :
               llvm::zip(r.front().getTerminator()->getOperands(), op->getResults()))
            add(res, later.lookup(v));
    } else if (loadRoots.contains(op)) {
      Value res = op->getResult(0);
      for (const Store &s : stores)
        if (uint8_t k = kinds(s.value); k && mayAlias(loadRoots.lookup(op), s.root))
          add(res, getElementTypeOrSelf(s.value) == getElementTypeOrSelf(res) ? k : Any,
              sees(op, s));
    } else if (isPlain(op) && op->getNumOperands()) {
      if (llvm::all_of(op->getOperands(), [&](Value v) {
            return onIv.contains(v) || now.contains(v);
          }))
        for (Value r : op->getResults())
          if (!now.contains(r) && getElementTypeOrSelf(r.getType()).isIntOrIndex())
            onIv.insert(r);
      uint8_t all = 0;
      bool isNew = false;
      for (Value v : op->getOperands()) {
        uint8_t k = kinds(v);
        if (!k)
          return;
        all |= k;
        isNew |= later.lookup(v) != 0;
      }
      for (Value r : op->getResults())
        add(r, movesElements(op) ? all : uint8_t(Any), isNew);
    }
  }

  void choose(Value res, Value cond, Value a, Value b) {
    uint8_t ka = kinds(a), kb = kinds(b);
    if (isDecided(cond) || (ka && kb && (later.lookup(a) || later.lookup(b))))
      add(res, ka | kb);
  }

  // Whether v may hold a denormal, a -0 that came as one, or a NaN with a
  // payload: anything but the result of arithmetic.
  bool isRaw(Value v) {
    Operation *def = v.getDefiningOp();
    if (!def)
      return true;
#ifdef TUDA_HAVE_MOSAIC
    if (isa<tpu::MatmulOp>(def))
      return false;
#endif
    if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::TanhOp, math::SqrtOp,
            math::RsqrtOp>(def))
      return false;
    if (!isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
             arith::MaximumFOp, arith::MinimumFOp>(def))
      return true;
    // x + 0 is x to libtpu.
    return llvm::any_of(def->getOperands(),
                        [&](Value o) { return (now.lookup(o) & ~Other) != 0; });
  }

  bool changes(Operation *op) {
    bool all = true, some = false;
    for (Value v : op->getOperands()) {
      all &= kinds(v) != 0;
      some |= later.lookup(v) != 0;
    }
    if (some && all)
      return true;
    bool isMax = isa<arith::MaximumFOp, arith::MaxNumFOp>(op);
    bool isMin = isa<arith::MinimumFOp, arith::MinNumFOp>(op);
    if ((isMax || isMin) && mayMeet(op->getOperand(0), op->getOperand(1)))
      return true;
    if (!some || isa<arith::CmpFOp>(op))
      return false;
#ifdef TUDA_HAVE_MOSAIC
    if (auto mm = dyn_cast<tpu::MatmulOp>(op))
      return later.lookup(mm.getLhs()) || later.lookup(mm.getRhs());
#endif
    if (op->getNumOperands() != 2)
      return true;
    Value l = op->getOperand(0), r = op->getOperand(1);
    uint8_t kl = later.lookup(l), kr = later.lookup(r);
    auto either = [&](uint8_t k) {
      return ((kl & k) && isRaw(r)) || ((kr & k) && isRaw(l));
    };
    if (isa<arith::AddFOp>(op))
      return ((kl | kr) & PosZero) || either(NegZero);
    if (isa<arith::SubFOp>(op))
      return ((kl | kr) & NegZero) || ((kr & PosZero) && isRaw(l));
    if (isa<arith::MulFOp>(op))
      return either(One);
    if (isa<arith::DivFOp>(op))
      return (kr & One) && isRaw(l);
    if (isMax || isMin)
      return either(isMax ? NegInf : PosInf);
    return true;
  }

  // Whether two values are the same in some copy: No, as they were (Known),
  // or only after the rewrite (New).
  enum Same { No, Known, New };

  // Whether the operands of a max or min may turn out to be one raw value.
  bool mayMeet(Value a, Value b) {
    if (a == b)
      return false;
    steps = 0;
    return isSame(a, b, /*raw=*/true) == New;
  }
  Same isSame(Value a, Value b, bool raw = false) {
    if (++steps > 4096)
      return New;
    llvm::MapVector<Value, bool> as, bs;
    if (!sources(a, as) || !sources(b, bs))
      return New;
    Same best = No;
    for (auto [x, newX] : as)
      for (auto [y, newY] : bs)
        if (!raw || (isRaw(x) && isRaw(y)))
          best = std::max(best, isSameValue(x, y, newX || newY));
    return best;
  }
  Same isSameValue(Value x, Value y, bool isNew) {
    if (x == y)
      return isNew ? New : Known;
    APInt i, j;
    if (matchPattern(x, m_ConstantInt(&i)) && matchPattern(y, m_ConstantInt(&j)))
      return i == j ? Known : No;
    // Not the shapes: libtpu compares register by register.
    if (getElementTypeOrSelf(x) != getElementTypeOrSelf(y))
      return No;
    if (x.getType().isIntOrIndex() &&
        (onIv.contains(x) || onIv.contains(y) || later.lookup(x) || later.lookup(y)))
      return iterations == Iterations::Alone ? No : New;
    Operation *p = x.getDefiningOp(), *q = y.getDefiningOp();
    if (!p || !q || p->getName() != q->getName() || p->getNumRegions() ||
        p->getNumOperands() != q->getNumOperands())
      return No;
    if (loadRoots.contains(p)) {
      if (loadRoots.lookup(p) != loadRoots.lookup(q))
        return No;
      isNew |= moved.contains(p) || moved.contains(q);
    } else if (!isPlain(p)) {
      return No;
    }
    Same all = isNew ? New : Known;
    for (auto [o, r] : llvm::zip(p->getOperands(), q->getOperands())) {
      Same one = isSame(o, r);
      if (one == No)
        return No;
      all = std::max(all, one);
    }
    return all;
  }
  // The values v may stand for, and whether only after the rewrite; false if
  // there are too many.
  bool sources(Value v, llvm::MapVector<Value, bool> &out) {
    out.insert({v, false});
    for (size_t i = 0; i < out.size(); ++i) {
      if (out.size() > 1024)
        return false;
      auto [x, isNew] = *(out.begin() + i);
      Operation *def = x.getDefiningOp();
      auto f = def ? dyn_cast<scf::ForOp>(def)
                   : dyn_cast_or_null<scf::ForOp>(
                         cast<BlockArgument>(x).getOwner()->getParentOp());
      if (f && x != f.getInductionVar() && joins(f)) {
        unsigned k = def ? cast<OpResult>(x).getResultNumber()
                         : cast<BlockArgument>(x).getArgNumber() - 1;
        out.insert({f.getYieldedValues()[k], true});
        if (opens(f))
          out.insert({f.getInitArgs()[k], true});
      } else if (f && from && x != f.getInductionVar()) {
        unsigned k = def ? cast<OpResult>(x).getResultNumber()
                         : cast<BlockArgument>(x).getArgNumber() - 1;
        if (Value y = settled(f, k)) {
          out.insert({y, true});
          if (!def) // and libtpu may see that both are the same
            out.insert({f.getInitArgs()[k], true});
        }
      } else if (auto s = dyn_cast_or_null<arith::SelectOp>(def)) {
        if (isDecided(s.getCondition())) {
          out.insert({s.getTrueValue(), true});
          out.insert({s.getFalseValue(), true});
        }
      } else if (auto s = dyn_cast_or_null<scf::IfOp>(def)) {
        unsigned k = cast<OpResult>(x).getResultNumber();
        if (isDecided(s.getCondition())) {
          out.insert({s.thenYield().getOperand(k), true});
          out.insert({s.elseYield().getOperand(k), true});
        }
      } else if (def && loadRoots.contains(def)) {
        for (const Store &s : stores)
          if (mayAlias(loadRoots.lookup(def), s.root))
            out.insert({s.value, isNew || sees(def, s)});
      }
    }
    return true;
  }
  int steps = 0;
};

} // namespace

llvm::DenseSet<Value> storedConstants(func::FuncOp func) {
  Guard g;
  g.func = func;
  g.analyze();
  llvm::DenseSet<Value> values;
  for (auto [v, kinds] : g.stored)
    values.insert(v);
  return values;
}

bool mayChangeFloats(scf::ForOp loop, Iterations iterations, Value decided,
                     bool hidden) {
  // libtpu's late accumulation pass can regroup a chain of products with
  // independent factors loaded in successive iterations. This changes the
  // rounding even if none of the factors are known constants. Keep the
  // back edge for a product reduction, but not for a recurrence such as
  // x = x * (y + x), where the next factor depends on the previous product.
  if (iterations != Iterations::Alone)
    for (auto [arg, next] : llvm::zip(loop.getRegionIterArgs(), loop.getYieldedValues()))
      if (auto mul = next.getDefiningOp<arith::MulFOp>(); mul && isa<VectorType>(arg.getType()))
        for (unsigned i = 0; i < 2; ++i) {
          if (mul->getOperand(i) != arg)
            continue;
          Value factor = mul->getOperand(1 - i);
          Operation *def = factor.getDefiningOp();
          if (def && loop->isProperAncestor(def) && !dependsOnCarriedTile(def, loop))
            return true;
        }
  Guard g;
  g.hidden = hidden;
  g.func = loop->getParentOfType<func::FuncOp>();
  g.loop = loop;
  g.iterations = iterations;
  g.decided = decided;
  return g.mayChange();
}

bool canHideStarts(scf::ForOp loop) {
  return gridIndex(loop->getParentOfType<func::FuncOp>()) &&
         llvm::any_of(loop.getInitArgs(),
                      [](Value v) { return hideableSplat(v).has_value(); });
}

void hideStarts(scf::ForOp loop) {
  OpBuilder b(loop);
  Location loc = loop.getLoc();
  Type f32 = b.getF32Type();
  // 0 for every grid index. libtpu knows that an index is not negative, and
  // finds index < 0 and min(index, 0), but not this one (0.0.55, v5e).
  Value zero = arith::SIToFPOp::create(
      b, loc, f32,
      arith::ShRSIOp::create(
          b, loc, gridIndex(loop->getParentOfType<func::FuncOp>()),
          arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(31))));
  for (OpOperand &init : loop.getInitArgsMutable()) {
    std::optional<APFloat> c = hideableSplat(init.get());
    if (!c)
      continue;
    Value v = zero;
    if (!c->isZero()) {
      bool lost;
      c->convert(APFloat::IEEEsingle(), APFloat::rmNearestTiesToEven, &lost);
      v = arith::AddFOp::create(
          b, loc, arith::ConstantOp::create(b, loc, b.getFloatAttr(f32, *c)), v);
    }
    auto t = cast<VectorType>(init.get().getType());
    if (!t.getElementType().isF32())
      v = arith::TruncFOp::create(b, loc, t.getElementType(), v);
    init.set(vector::BroadcastOp::create(b, loc, t, v));
  }
}

bool mayChangeFloats(LoopLikeOpInterface from, ArrayRef<Operation *> moved) {
  Guard g;
  g.func = from->getParentOfType<func::FuncOp>();
  g.from = from;
  g.moved.insert(moved.begin(), moved.end());
  return g.mayChange();
}

} // namespace tuda
