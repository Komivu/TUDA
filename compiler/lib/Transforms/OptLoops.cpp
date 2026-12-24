// --tuda-mosaic-loop-opt: loops inside a kernel (docs/optimizer.md).
//
//   1. loop-invariant code motion, loads included when nothing in the loop
//      can write to the buffer;
//   2. index-set splitting: conditions that depend only on the induction
//      variable become constant in each part, and loop unswitching for the
//      loop-invariant ones;
//   3. unrolling.
//
// Loops that start or wait for DMAs, signal semaphores or allocate buffers
// only get (1).
#include "OptUtil.h"
#include "tuda/compiler/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/TypeSwitch.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {
namespace {

// Limits, from the measurements in docs/optimizer.md. Sizes are estimated
// vector instructions (one per 8x128 register and op).
//
// The gain of unrolling levels off after 16 copies. libtpu takes about 50 us
// per instruction, so a loop body stays below 0.2 s.
constexpr int64_t kMaxCopies = 16;
constexpr int64_t kMaxUnrolledSize = 4096;
// Without a carried tile unrolling only saves the 10 to 20 cycles that starting
// an iteration costs. Once a body has this many instructions that is lost in
// the noise, and the larger kernel is no faster (24 heads of qk_rmsnorm_rope).
constexpr int64_t kMaxPlainUnrolledSize = 1024;
// Loops up to this trip count disappear if they fit in kMaxUnrolledSize.
constexpr int64_t kMaxFullTrip = 64;
// Splitting copies the body once per part.
constexpr int64_t kMaxParts = 4;
constexpr int64_t kMaxSplitSize = 8192;
// What all copies together may add to one kernel.
constexpr int64_t kMaxGrowth = 32768;
// Iterations looked at one by one to find where a condition changes.
constexpr int64_t kMaxEvaluatedTrip = 1 << 16;
// Registers up to which a cheap broadcast or iota is better kept in a
// register than made again in every iteration.
constexpr int64_t kRegisterFit = 64;

//===----------------------------------------------------------------------===//
// Sizes
//===----------------------------------------------------------------------===//

// 8x128 vector registers of a value; 0 for scalars.
int64_t vregs(Type t) {
  auto vt = dyn_cast<VectorType>(t);
  if (!vt || vt.getRank() == 0 || vt.isScalable())
    return 0;
  int64_t bits = vt.getElementTypeBitWidth();
  int64_t rowsPerReg = bits == 1 ? 8 : 8 * (32 / std::clamp<int64_t>(bits, 1, 32));
  ArrayRef<int64_t> s = vt.getShape();
  int64_t cols = llvm::divideCeil(s.back(), 128);
  int64_t rows = s.size() > 1 ? llvm::divideCeil(s[s.size() - 2], rowsPerReg) : 1;
  int64_t n = rows * cols;
  for (int64_t d : s.drop_back(std::min<size_t>(s.size(), 2)))
    n *= d;
  return n;
}

int64_t vregs(ValueRange vs) {
  int64_t n = 0;
  for (Value v : vs)
    n += vregs(v.getType());
  return n;
}

// Instructions per register of an elementwise op.
int64_t opWeight(Operation *op) {
  if (isa<math::ExpOp, math::Exp2Op, math::LogOp, math::TanhOp>(op))
    return 6;
  if (isa<arith::DivFOp, math::SqrtOp, math::RsqrtOp, math::SinOp, math::CosOp>(op))
    return 14;
  if (isa<math::PowFOp, math::Atan2Op, arith::DivSIOp, arith::DivUIOp,
          arith::RemSIOp, arith::RemUIOp>(op))
    return 30;
  return 1;
}

// Estimated instructions of one op, nested regions included (once each).
int64_t codeSize(Operation *root) {
  int64_t n = 0;
  root->walk([&](Operation *op) {
    if (op->hasTrait<OpTrait::ConstantLike>() ||
        op->hasTrait<OpTrait::IsTerminator>() || op->getNumRegions())
      return;
#ifdef TUDA_HAVE_MOSAIC
    if (auto mm = dyn_cast<tpu::MatmulOp>(op)) {
      int64_t k = cast<VectorType>(mm.getLhs().getType()).getShape().back();
      n += vregs(mm.getResult().getType()) * llvm::divideCeil(k, 128) +
           vregs(mm.getRhs().getType());
      return;
    }
    if (isa<tpu::TransposeOp>(op)) {
      n += 4 * vregs(op->getResults());
      return;
    }
#endif
    if (isa<vector::MultiDimReductionOp>(op)) {
      n += 2 * vregs(op->getOperands());
      return;
    }
    // Stores have no result.
    int64_t r = std::max(vregs(op->getResults()),
                         op->getNumResults() ? 0 : vregs(op->getOperands()));
    n += std::max<int64_t>(r, 1) * opWeight(op);
  });
  return n;
}

int64_t codeSize(Block &body) {
  int64_t n = 0;
  for (Operation &op : body)
    n += codeSize(&op);
  return n;
}

//===----------------------------------------------------------------------===//
// Memory
//===----------------------------------------------------------------------===//

// What a loop does to memory. `other`: something besides plain loads and
// stores and control flow, such as DMAs, semaphores, trace marks and
// allocations.
struct LoopMemory {
  SmallVector<Value> writtenRoots;
  bool other = false;
};

LoopMemory analyzeMemory(Operation *loop) {
  LoopMemory m;
  for (Region &r : loop->getRegions())
    r.walk([&](Operation *op) {
      if (loadedMemref(op))
        return;
      if (Value ref = storedMemref(op)) {
        m.writtenRoots.push_back(memrefRoot(ref));
        return;
      }
      if (isa<scf::SCFDialect>(op->getDialect()) || isPure(op))
        return;
      m.other = true;
    });
  return m;
}

//===----------------------------------------------------------------------===//
// Counted loops
//===----------------------------------------------------------------------===//

// An scf.for with constant bounds: the values lb, lb + step, ... (trip).
struct Counted {
  int64_t lb, step, trip;
  int64_t iv(int64_t k) const { return lb + k * step; }
};

std::optional<Counted> getCounted(scf::ForOp loop) {
  APInt lb, ub, step;
  if (loop.getUnsignedCmp() || !matchPattern(loop.getLowerBound(), m_ConstantInt(&lb)) ||
      !matchPattern(loop.getUpperBound(), m_ConstantInt(&ub)) ||
      !matchPattern(loop.getStep(), m_ConstantInt(&step)))
    return std::nullopt;
  // 32-bit values only, so that nothing here can overflow.
  for (const APInt &v : {lb, ub, step})
    if (!v.isSignedIntN(32))
      return std::nullopt;
  Counted c{lb.getSExtValue(), step.getSExtValue(), 0};
  if (c.step <= 0)
    return std::nullopt;
  int64_t span = ub.getSExtValue() - c.lb;
  c.trip = span <= 0 ? 0 : llvm::divideCeil(span, c.step);
  if (!llvm::isInt<32>(c.iv(c.trip)))
    return std::nullopt;
  return c;
}

Value constantInt(OpBuilder &b, Location loc, Type t, int64_t v) {
  return arith::ConstantOp::create(b, loc, t, b.getIntegerAttr(t, v));
}

// Conditions with a known value in one copy of a loop body.
using Known = SmallVector<std::pair<Value, bool>>;

// Clones the body of `loop` for one iteration at `b`; returns what it
// yields.
SmallVector<Value> cloneIteration(OpBuilder &b, scf::ForOp loop, Value iv,
                                  ValueRange args, const Known &known) {
  IRMapping map;
  map.map(loop.getInductionVar(), iv);
  map.map(loop.getRegionIterArgs(), args);
  SmallVector<Value> constants;
  for (auto [v, value] : known)
    constants.push_back(constantInt(b, v.getLoc(), b.getI1Type(), value));
  for (Operation &op : loop.getBody()->without_terminator())
    b.clone(op, map);
  for (auto [kv, c] : llvm::zip(known, constants)) {
    map.lookup(kv.first).replaceAllUsesWith(c);
    map.map(kv.first, c);
  }
  SmallVector<Value> results;
  for (Value v : loop.getBody()->getTerminator()->getOperands())
    results.push_back(map.lookupOrDefault(v));
  return results;
}

// Iterations [first, last) of `loop`, `copies` per iteration of the new
// loop (last - first is a multiple of it); straight-line code if that is one
// iteration. `known(k)`: the conditions of copy k.
SmallVector<Value> emitIterations(OpBuilder &b, scf::ForOp loop, const Counted &c,
                                  int64_t first, int64_t last, int64_t copies,
                                  ValueRange args,
                                  function_ref<Known(int64_t)> known) {
  Location loc = loop.getLoc();
  Type t = loop.getInductionVar().getType();
  if (last - first == copies) {
    SmallVector<Value> vals(args);
    for (int64_t k = 0; k < copies; ++k)
      vals = cloneIteration(b, loop, constantInt(b, loc, t, c.iv(first + k)), vals,
                            known(k));
    return vals;
  }
  Value lb = constantInt(b, loc, t, c.iv(first));
  Value ub = constantInt(b, loc, t, c.iv(last));
  Value step = constantInt(b, loc, t, c.step * copies);
  auto nw = scf::ForOp::create(
      b, loc, lb, ub, step, args,
      [&](OpBuilder &bb, Location, Value iv, ValueRange carried) {
        SmallVector<Value> vals(carried);
        for (int64_t k = 0; k < copies; ++k) {
          Value ivk = iv;
          if (k)
            ivk = arith::AddIOp::create(bb, loc, iv,
                                        constantInt(bb, loc, t, k * c.step));
          vals = cloneIteration(bb, loop, ivk, vals, known(k));
        }
        scf::YieldOp::create(bb, loc, vals);
      });
  nw->setDiscardableAttrs(loop->getDiscardableAttrDictionary());
  return SmallVector<Value>(nw.getResults());
}

//===----------------------------------------------------------------------===//
// 1. Loop-invariant code motion
//===----------------------------------------------------------------------===//

// Moves the invariant ops at the top level of a loop's regions in front of
// it. Measured: worth it for every op but the cheap ones that need no tile as
// input (broadcasts, iotas and an op or two on them) when the loop already
// uses more registers than there are. A tile that does not stay in a register
// takes VMEM as long as the loop runs: `budget` is what may be used up, in
// registers.
bool hoistInvariants(LoopLikeOpInterface loop, bool exact, int64_t &budget,
                     llvm::DenseSet<Operation *> &paid) {
  auto forOp = dyn_cast<scf::ForOp>(loop.getOperation());
  std::optional<Counted> counted;
  if (forOp)
    counted = getCounted(forOp);
  if (counted && counted->trip == 0)
    return false;
  LoopMemory memory = analyzeMemory(loop);
  // A load moves only if it was going to run anyway.
  auto invariantLoad = [&](Operation *op) {
    Value ref = loadedMemref(op);
    if (!ref || !counted || memory.other)
      return false;
    Value root = memrefRoot(ref);
    return llvm::none_of(memory.writtenRoots,
                         [&](Value w) { return mayAlias(root, w); });
  };

  llvm::SetVector<Operation *> inv;
  auto isInvariant = [&](Value v) {
    return loop.isDefinedOutsideOfLoop(v) ||
           (v.getDefiningOp() && inv.contains(v.getDefiningOp()));
  };
  auto findInvariants = [&](bool withLoads) {
    for (Region *region : loop.getLoopRegions())
      for (Operation &op : region->front().without_terminator()) {
        if (!isPure(&op) && !(withLoads && invariantLoad(&op)))
          continue;
        bool ok = !op.walk([&](Operation *inner) {
                       for (Value v : inner->getOperands())
                         if (!op.isAncestor(v.getParentBlock()->getParentOp()) &&
                             !isInvariant(v))
                           return WalkResult::interrupt();
                       return WalkResult::advance();
                     }).wasInterrupted();
        if (ok)
          inv.insert(&op);
      }
  };
  for (Region *region : loop.getLoopRegions())
    if (!region->hasOneBlock())
      return false;
  findInvariants(true);
  SmallVector<Operation *> loads;
  llvm::copy_if(inv, std::back_inserter(loads), loadedMemref);
  if (!loads.empty() &&
      exact && mayChangeFloats(loop->getParentOfType<func::FuncOp>(), loads)) {
    inv.clear();
    findInvariants(false);
  }
  if (inv.empty())
    return false;

  // Cheap to make again: instructions per register, without a tile input.
  llvm::DenseMap<Operation *, int64_t> again;
  int64_t againRegs = 0;
  for (Operation *op : inv) {
    if (op->getNumRegions() || loadedMemref(op) || !vregs(op->getResults()))
      continue;
    int64_t cost = op->hasTrait<OpTrait::ConstantLike>() ? 0 : opWeight(op);
    bool ok = true;
    for (Value v : op->getOperands()) {
      Operation *def = v.getDefiningOp();
      if (vregs(v.getType()) == 0 || (def && def->hasTrait<OpTrait::ConstantLike>()))
        continue;
      if (def && again.count(def))
        cost += again.lookup(def);
      else if (auto vt = dyn_cast<VectorType>(v.getType());
               !vt || vt.getRank() < 2 || vt.getDimSize(vt.getRank() - 2) != 1)
        ok = false;
    }
    if (!ok || cost > 2)
      continue;
    again[op] = cost;
    againRegs += vregs(op->getResults());
  }
  bool fits = false;
  if (!again.empty()) {
    llvm::SetVector<Value> liveIn;
    loop->walk([&](Operation *op) {
      for (Value v : op->getOperands()) {
        Operation *def = v.getDefiningOp();
        if (loop.isDefinedOutsideOfLoop(v) &&
            !(def && def->hasTrait<OpTrait::ConstantLike>()))
          liveIn.insert(v);
      }
    });
    int64_t carried = 0;
    for (BlockArgument a : loop.getRegionIterArgs())
      carried += vregs(a.getType());
    fits = carried + vregs(liveIn.getArrayRef()) + againRegs <= kRegisterFit;
  }
  llvm::SmallPtrSet<Operation *, 16> stay;
  if (!fits)
    for (Operation *op : llvm::reverse(inv))
      if (again.count(op) && llvm::none_of(op->getUsers(), [&](Operation *u) {
            return inv.contains(u) && !stay.contains(u);
          }))
        stay.insert(op);

  bool moved = false;
  for (Operation *op : inv) {
    if (stay.contains(op))
      continue;
    int64_t regs = op->hasTrait<OpTrait::ConstantLike>() || paid.contains(op)
                       ? 0
                       : vregs(op->getResults());
    bool needsStaying =
        op->walk([&](Operation *o) {
            return llvm::any_of(o->getOperands(),
                                [&](Value v) {
                                  Operation *def = v.getDefiningOp();
                                  return def && stay.contains(def);
                                })
                       ? WalkResult::interrupt()
                       : WalkResult::advance();
          }).wasInterrupted();
    if (needsStaying || (regs && regs > budget)) {
      stay.insert(op);
      continue;
    }
    budget -= regs;
    paid.insert(op);
    op->moveBefore(loop);
    moved = true;
  }
  return moved;
}

void hoistInvariants(func::FuncOp f, bool exact, int64_t &budget) {
  llvm::DenseSet<Operation *> paid;
  // Inner loops first, so that an op can move out of several.
  f.walk<WalkOrder::PostOrder>([&](LoopLikeOpInterface loop) {
    if (isa<scf::ForOp, scf::WhileOp>(loop.getOperation()))
      hoistInvariants(loop, exact, budget, paid);
  });
}

// Registers' worth of VMEM that hoisted tiles may take: half of what the
// buffers of the kernel leave free (libtpu keeps two blocks of a window).
int64_t hoistBudget(func::FuncOp f, int64_t vmemLimit) {
  auto bytes = [](Value v) -> int64_t {
    auto t = dyn_cast<MemRefType>(v.getType());
    if (!t || !t.hasStaticShape() || !t.getElementType().isIntOrFloat())
      return 0;
    return 4096 * vregs(VectorType::get(t.getShape(), t.getElementType()));
  };
  auto scratch = f->getAttrOfType<IntegerAttr>("scratch_operands");
  int64_t windows = f->hasAttr("window_params")
                        ? f.getNumArguments() - (scratch ? scratch.getInt() : 0)
                        : 0;
  int64_t used = 0;
  for (BlockArgument a : f.getArguments())
    used += bytes(a) * (a.getArgNumber() < windows ? 2 : 1);
  f.walk([&](memref::AllocaOp a) { used += bytes(a); });
  return std::max<int64_t>((vmemLimit - used) / 2 / 4096, 0);
}

//===----------------------------------------------------------------------===//
// 2. Splitting
//===----------------------------------------------------------------------===//

// Integer ops that evaluate() knows.
bool isEvaluable(Operation *op) {
  if (op->getNumResults() != 1 || !op->getResult(0).getType().isIntOrIndex())
    return false;
  return isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::DivUIOp, arith::RemSIOp, arith::RemUIOp, arith::AndIOp,
             arith::OrIOp, arith::XOrIOp, arith::MaxSIOp, arith::MinSIOp,
             arith::MaxUIOp, arith::MinUIOp, arith::ExtSIOp, arith::ExtUIOp,
             arith::TruncIOp, arith::IndexCastOp, arith::IndexCastUIOp,
             arith::CmpIOp, arith::SelectOp>(op);
}

// The value of `op` for constant operands; none for a division by zero or an
// index that does not fit 32 bits.
std::optional<APInt> evaluate(Operation *op, ArrayRef<APInt> v) {
  auto width = [](Type t) { return t.isIndex() ? 64u : t.getIntOrFloatBitWidth(); };
  unsigned w = width(op->getResult(0).getType());
  bool isDiv = isa<arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(op);
  if (isDiv && (v[1].isZero() || (v[1].isAllOnes() && v[0].isMinSignedValue())))
    return std::nullopt;
  // An index has 32 bits on the TPU.
  if (isa<arith::DivUIOp, arith::RemUIOp>(op) && op->getResult(0).getType().isIndex() &&
      (v[0].isNegative() || v[1].isNegative()))
    return std::nullopt;
  std::optional<APInt> r =
      llvm::TypeSwitch<Operation *, std::optional<APInt>>(op)
          .Case([&](arith::AddIOp) { return v[0] + v[1]; })
          .Case([&](arith::SubIOp) { return v[0] - v[1]; })
          .Case([&](arith::MulIOp) { return v[0] * v[1]; })
          .Case([&](arith::DivSIOp) { return v[0].sdiv(v[1]); })
          .Case([&](arith::DivUIOp) { return v[0].udiv(v[1]); })
          .Case([&](arith::RemSIOp) { return v[0].srem(v[1]); })
          .Case([&](arith::RemUIOp) { return v[0].urem(v[1]); })
          .Case([&](arith::AndIOp) { return v[0] & v[1]; })
          .Case([&](arith::OrIOp) { return v[0] | v[1]; })
          .Case([&](arith::XOrIOp) { return v[0] ^ v[1]; })
          .Case([&](arith::MaxSIOp) { return v[0].sgt(v[1]) ? v[0] : v[1]; })
          .Case([&](arith::MinSIOp) { return v[0].slt(v[1]) ? v[0] : v[1]; })
          .Case([&](arith::MaxUIOp) { return v[0].ugt(v[1]) ? v[0] : v[1]; })
          .Case([&](arith::MinUIOp) { return v[0].ult(v[1]) ? v[0] : v[1]; })
          .Case<arith::ExtSIOp, arith::TruncIOp, arith::IndexCastOp>(
              [&](Operation *) { return v[0].sextOrTrunc(w); })
          .Case<arith::ExtUIOp, arith::IndexCastUIOp>(
              [&](Operation *) { return v[0].zextOrTrunc(w); })
          .Case([&](arith::CmpIOp c) {
            return APInt(1, arith::applyCmpPredicate(c.getPredicate(), v[0], v[1]));
          })
          .Case([&](arith::SelectOp) { return v[0].isZero() ? v[2] : v[1]; })
          .Default([](Operation *) { return std::nullopt; });
  if (r && op->getResult(0).getType().isIndex() && !r->isSignedIntN(32))
    return std::nullopt;
  return r;
}

// Does the i1 decide an scf.if, or an arith.select of tiles, directly or
// through scalar logic?
bool controlsTiles(Value cond, int depth = 0) {
  for (OpOperand &use : cond.getUses()) {
    Operation *u = use.getOwner();
    if (isa<scf::IfOp>(u))
      return true;
    if (auto s = dyn_cast<arith::SelectOp>(u);
        s && use.getOperandNumber() == 0 && isa<VectorType>(s.getType()))
      return true;
    if (depth < 8 && isEvaluable(u) && controlsTiles(u->getResult(0), depth + 1))
      return true;
  }
  return false;
}

// A condition in a counted loop that depends only on the induction variable.
struct IvCondition {
  Value cond;
  std::vector<bool> values;  // per iteration
  int64_t changes = 0;
};

SmallVector<IvCondition> findIvConditions(scf::ForOp loop, const Counted &c) {
  SmallVector<IvCondition> conds;
  if (c.trip < 2 || c.trip > kMaxEvaluatedTrip)
    return conds;
  // Ops whose operands are constants, the induction variable or such ops.
  llvm::DenseMap<Value, unsigned> slot;
  SmallVector<APInt> env;
  SmallVector<std::pair<Operation *, SmallVector<unsigned>>> ops;
  auto widthOf = [](Type t) { return t.isIndex() ? 64u : t.getIntOrFloatBitWidth(); };
  slot[loop.getInductionVar()] = 0;
  unsigned ivWidth = widthOf(loop.getInductionVar().getType());
  env.push_back(APInt(ivWidth, 0));
  loop.getBody()->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (!isEvaluable(op))
      return;
    SmallVector<unsigned> operands;
    for (Value v : op->getOperands()) {
      auto it = slot.find(v);
      if (it == slot.end()) {
        APInt k;
        if (!v.getType().isIntOrIndex() || !matchPattern(v, m_ConstantInt(&k)))
          return;
        it = slot.try_emplace(v, env.size()).first;
        env.push_back(k);
      }
      operands.push_back(it->second);
    }
    slot[op->getResult(0)] = env.size();
    env.push_back(APInt(widthOf(op->getResult(0).getType()), 0));
    ops.emplace_back(op, operands);
  });
  for (auto &[op, _] : ops) {
    Value v = op->getResult(0);
    if (!v.getType().isInteger(1))
      continue;
    // Only where it leaves the evaluated ops.
    bool leaves = llvm::any_of(v.getUses(), [&](OpOperand &use) {
      Operation *u = use.getOwner();
      if (u->getNumResults() == 1 && slot.count(u->getResult(0)))
        return false;
      if (auto s = dyn_cast<arith::SelectOp>(u))
        return use.getOperandNumber() == 0 && isa<VectorType>(s.getType());
      return isa<scf::IfOp>(u) ||
             (isEvaluable(u) && controlsTiles(u->getResult(0)));
    });
    if (leaves)
      conds.push_back({v, {}, 0});
  }
  if (conds.empty())
    return conds;
  for (int64_t k = 0; k < c.trip; ++k) {
    env[0] = APInt(ivWidth, c.iv(k), /*isSigned=*/true);
    for (auto &[op, operands] : ops) {
      SmallVector<APInt, 3> v;
      for (unsigned s : operands)
        v.push_back(env[s]);
      std::optional<APInt> r = evaluate(op, v);
      if (!r)
        return {};
      env[slot.lookup(op->getResult(0))] = *r;
    }
    for (IvCondition &ic : conds) {
      bool now = !env[slot.lookup(ic.cond)].isZero();
      ic.changes += k && now != ic.values.back();
      ic.values.push_back(now);
    }
  }
  return conds;
}

// Splits a counted loop where conditions on its induction variable change,
// if they do so in a few places only (first / last iteration, iv < c).
bool splitIndexSet(scf::ForOp loop, bool exact, int64_t &budget) {
  std::optional<Counted> c = getCounted(loop);
  if (!c)
    return false;
  SmallVector<IvCondition> conds = findIvConditions(loop, *c);
  llvm::erase_if(conds, [](const IvCondition &ic) { return ic.changes >= kMaxParts; });
  if (conds.empty())
    return false;
  SmallVector<int64_t> cuts = {0};
  for (int64_t k = 1; k < c->trip; ++k)
    if (llvm::any_of(conds, [&](const IvCondition &ic) {
          return ic.values[k] != ic.values[k - 1];
        }))
      cuts.push_back(k);
  int64_t parts = cuts.size();
  int64_t size = codeSize(*loop.getBody());
  if (parts > kMaxParts || parts * size > kMaxSplitSize ||
      (parts - 1) * size > budget)
    return false;
  cuts.push_back(c->trip);
  bool straight = false;
  for (int64_t p = 0; p < parts; ++p)
    straight |= cuts[p + 1] - cuts[p] == 1;
  if (exact &&
      mayChangeFloats(loop, straight ? Iterations::Straight : Iterations::Alone))
    return false;
  budget -= (parts - 1) * size;
  OpBuilder b(loop);
  SmallVector<Value> vals(loop.getInitArgs());
  for (int64_t p = 0; p < parts; ++p)
    vals = emitIterations(b, loop, *c, cuts[p], cuts[p + 1], 1, vals, [&](int64_t) {
      Known known;
      for (const IvCondition &ic : conds)
        known.emplace_back(ic.cond, ic.values[cuts[p]]);
      return known;
    });
  loop.replaceAllUsesWith(vals);
  loop.erase();
  return true;
}

// for { if (c) A else B } with an invariant c -> if (c) for { A } else
// for { B }.
bool unswitch(scf::ForOp loop, bool exact, int64_t &budget) {
  Value cond;
  for (Operation &op : *loop.getBody())
    if (auto i = dyn_cast<scf::IfOp>(op))
      if (loop.isDefinedOutsideOfLoop(i.getCondition()) &&
          !matchPattern(i.getCondition(), m_Constant())) {
        cond = i.getCondition();
        break;
      }
  int64_t size = codeSize(*loop.getBody());
  if (!cond || 2 * size > kMaxSplitSize || size > budget ||
      (exact && mayChangeFloats(loop, Iterations::Alone, cond)))
    return false;
  budget -= size;
  OpBuilder b(loop);
  Location loc = loop.getLoc();
  auto sel = scf::IfOp::create(b, loc, loop.getResultTypes(), cond,
                               /*withElseRegion=*/true);
  for (bool value : {true, false}) {
    Block &blk = (value ? sel.getThenRegion() : sel.getElseRegion()).front();
    if (!blk.empty())
      blk.getTerminator()->erase();
    OpBuilder bb = OpBuilder::atBlockEnd(&blk);
    Value c = constantInt(bb, loc, bb.getI1Type(), value);
    auto copy = cast<scf::ForOp>(bb.clone(*loop));
    cond.replaceUsesWithIf(
        c, [&](OpOperand &u) { return copy->isProperAncestor(u.getOwner()); });
    scf::YieldOp::create(bb, loc, copy.getResults());
  }
  loop.replaceAllUsesWith(sel.getResults());
  loop.erase();
  return true;
}

//===----------------------------------------------------------------------===//
// 3. Unrolling
//===----------------------------------------------------------------------===//

// Two rotations of a wide tile by different run-time amounts in one iteration
// take libtpu twice as long as the same two in two iterations (64 x 4096 f32,
// 1.6 to 2 times, v5e). By constants, as after unrolling all of a loop, they
// are cheaper than in the loop.
bool rotatesWideTiles(scf::ForOp loop) {
#ifdef TUDA_HAVE_MOSAIC
  return loop.getBody()
      ->walk([](tpu::DynamicRotateOp op) {
        return vregs(op->getResults()) >= 128 &&
                       !matchPattern(op.getAmount(), m_Constant())
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      })
      .wasInterrupted();
#else
  return false;
#endif
}

bool unroll(scf::ForOp loop, bool exact, int64_t &budget, int64_t vmemLimit) {
  std::optional<Counted> c = getCounted(loop);
  if (!c || c->trip < 2)
    return false;
  bool hasTile = false;
  WalkResult inner = loop.getBody()->walk([&](Operation *op) {
    hasTile |= vregs(op->getResults()) > 0 || vregs(op->getOperands()) > 0;
    return isa<LoopLikeOpInterface>(op) ? WalkResult::interrupt()
                                        : WalkResult::advance();
  });
  if (inner.wasInterrupted() || !hasTile)
    return false;
  // Else a loop has to remain, also for the iterations left over.
  bool straight = !exact || !mayChangeFloats(loop, Iterations::Straight);
  bool hide = !straight && canHideStarts(loop) &&
              !mayChangeFloats(loop, Iterations::Straight, {}, /*hidden=*/true);
  int64_t size = std::max<int64_t>(codeSize(*loop.getBody()), 1);

  // Conditions with a short period (r % 2 == 0) become constants.
  SmallVector<IvCondition> conds = findIvConditions(loop, *c);
  int64_t period = 1;
  if (!conds.empty()) {
    auto periodic = [&](int64_t p) {
      return llvm::all_of(conds, [&](const IvCondition &ic) {
        for (int64_t k = p; k < c->trip; ++k)
          if (ic.values[k] != ic.values[k - p])
            return false;
        return true;
      });
    };
    while (period <= kMaxCopies && !periodic(period))
      ++period;
    if (period > kMaxCopies) {
      period = 1;
      conds.clear();
    }
  }

  int64_t limit = std::min(
      vregs(ValueRange(loop.getRegionIterArgs())) ? kMaxUnrolledSize
                                                  : kMaxPlainUnrolledSize,
      budget);
  int64_t copies;
  if ((straight || hide) && c->trip <= kMaxFullTrip && c->trip * size <= limit) {
    copies = c->trip;
    straight = true;
  } else {
    if ((!straight && mayChangeFloats(loop, Iterations::Copies)) ||
        rotatesWideTiles(loop))
      return false;
    int64_t most = std::min({kMaxCopies, straight ? c->trip : c->trip / 2, limit / size});
    if (most < period) {
      period = 1;
      conds.clear();
    }
    most -= most % period;
    if (most < 2)
      return false;
    // Prefer a factor that leaves no remainder.
    copies = 0;
    for (int64_t u = most; u >= 2; u -= period) {
      if (c->trip % u == 0 && u > most / 2) {
        copies = u;
        break;
      }
      if (!copies && (straight || c->trip % u != 1))
        copies = u;
    }
    if (!copies)
      return false;
  }
#ifdef TUDA_HAVE_MOSAIC
  if (!unrolledTilesFit(loop, copies, vmemLimit))
    return false;
#endif
  if (hide && copies == c->trip)
    hideStarts(loop);
  budget -= copies * size;
  auto known = [&](int64_t first) {
    return [&conds, first](int64_t k) {
      Known r;
      for (const IvCondition &ic : conds)
        r.emplace_back(ic.cond, ic.values[first + k]);
      return r;
    };
  };
  int64_t rest = c->trip % copies, last = c->trip - rest;
  OpBuilder b(loop);
  SmallVector<Value> vals = emitIterations(b, loop, *c, 0, last, copies,
                                           loop.getInitArgs(), known(0));
  if (rest && straight)
    vals = emitIterations(b, loop, *c, last, c->trip, rest, vals, known(last));
  else if (rest)
    vals = emitIterations(b, loop, *c, last, c->trip, 1, vals,
                          [](int64_t) { return Known(); });
  loop.replaceAllUsesWith(vals);
  loop.erase();
  return true;
}

struct MosaicLoopOptPass : PassWrapper<MosaicLoopOptPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MosaicLoopOptPass)

  MosaicLoopOptPass() = default;
  MosaicLoopOptPass(int64_t limit, bool fast) {
    if (limit > 0)
      vmemLimit = limit;
    fastMath = fast;
  }
  MosaicLoopOptPass(const MosaicLoopOptPass &o) : PassWrapper(o) {}
  Option<int64_t> vmemLimit{
      *this, "vmem-limit-bytes",
      llvm::cl::desc("VMEM the kernel may use, as given to tuda-pack"),
      llvm::cl::init(kDefaultVmemLimitBytes)};
  Option<bool> fastMath{
      *this, "fast-math",
      llvm::cl::desc("Also where constants, denormals, -0 or NaNs change bits"),
      llvm::cl::init(false)};
  Option<bool> unrollLoops{*this, "unroll", llvm::cl::desc("Unroll loops"),
                           llvm::cl::init(true)};
  Option<bool> splitLoops{*this, "split",
                          llvm::cl::desc("Split and unswitch loops"),
                          llvm::cl::init(true)};

  StringRef getArgument() const final { return "tuda-mosaic-loop-opt"; }
  StringRef getDescription() const final {
    return "Loop-invariant code motion, peeling and unrolling";
  }

  LogicalResult cleanUp() {
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    return runPipeline(pm, getOperation());
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<func::FuncOp> funcs;
    for (auto f : module.getOps<func::FuncOp>())
      if (f.walk([](LoopLikeOpInterface) { return WalkResult::interrupt(); })
              .wasInterrupted())
        funcs.push_back(f);
    if (funcs.empty())
      return;

    llvm::DenseMap<Operation *, int64_t> budget, hoistable;
    for (func::FuncOp f : funcs) {
      budget[f] = kMaxGrowth;
      hoistable[f] = hoistBudget(f, vmemLimit);
      hoistInvariants(f, !fastMath, hoistable[f]);
    }

    // Every split makes conditions constant, and the canonicalizer may leave
    // new ones; the budget and the round limit end it.
    for (int round = 0; splitLoops && round < 4; ++round) {
      bool changed = false;
      for (func::FuncOp f : funcs) {
        SmallVector<scf::ForOp> loops;
        f.walk<WalkOrder::PostOrder>([&](scf::ForOp l) { loops.push_back(l); });
        for (scf::ForOp l : loops) {
          if (analyzeMemory(l).other)
            continue;
          // One rewrite per loop nest and round: the outer loop's handle
          // stays valid, copies of the inner ones are seen next time.
          changed |= splitIndexSet(l, !fastMath, budget[f]) ||
                     unswitch(l, !fastMath, budget[f]);
        }
      }
      if (!changed)
        break;
      if (failed(cleanUp()))
        return signalPassFailure();
      for (func::FuncOp f : funcs)
        hoistInvariants(f, !fastMath, hoistable[f]);
    }

    for (func::FuncOp f : funcs) {
      SmallVector<scf::ForOp> loops;
      f.walk<WalkOrder::PostOrder>([&](scf::ForOp l) { loops.push_back(l); });
      for (scf::ForOp l : loops)
        if (unrollLoops && !analyzeMemory(l).other)
          unroll(l, !fastMath, budget[f], vmemLimit);
    }
    if (failed(cleanUp()))
      return signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createMosaicLoopOptPass(int64_t vmemLimitBytes, bool fastMath) {
  return std::make_unique<MosaicLoopOptPass>(vmemLimitBytes, fastMath);
}

} // namespace tuda
