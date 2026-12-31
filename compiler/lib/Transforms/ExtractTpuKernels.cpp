// Pass 1: --tuda-extract-tpu-kernels
//
//  * picks the cir.func annotated "tpu_global" (option kernel=NAME when the
//    module has several), parses the annotation into tuda.* attributes;
//  * force-inlines every non-intrinsic callee (small custom inliner: upstream
//    CIR has no DialectInlinerInterface);
//  * drops everything else (other functions, globals, CIR module attributes);
//  * structures control flow: break / continue become flags, cir.scope is
//    inlined into its parent block, canonical cir.for -> scf.for, other
//    loops (while, do-while, any other for) -> scf.while, cir.if -> scf.if,
//    cir.ternary -> scf.if;
//  * promotes every local to SSA with MLIR mem2reg;
//  * lambdas: forwards the fields of a closure object (captured pointers or
//    values, each stored once) to the inlined operator() body, so that the
//    captured locals become promotable;
//  * run_scoped: a C++ block that directly holds tuda::intrin::scoped_alloc
//    calls (the block in tuda::run_scoped) becomes scf.execute_region marked
//    tuda.run_scoped instead of being inlined; pass 3 turns it into
//    tpu.region.
//
// Why control flow is structured *before* the last mem2reg (and not in the
// CIR-to-Mosaic conversion as originally planned): CIR's own region
// promotion refuses stores inside regions. CIRMemorySlot.cpp:
//   cir::IfOp::isRegionPromotable(...) { ... return !hasValueStores; }
//   cir::ScopeOp::isRegionPromotable(...) { ... return !hasValueStores; }
// and cir.for does not implement PromotableRegionOpInterface at all, so a
// loop-carried Tile (`acc = acc + ...` in a for body) can never be promoted
// in CIR form. scf.for / scf.if do implement it with stores (they grow
// iter_args / results), so we convert first and run mem2reg again.
// Comparisons, casts and the loop IV cross the CIR <-> builtin boundary
// through builtin.unrealized_conversion_cast, folded by pass 3/4.

#include "Common.h"
#include "LocalMemory.h"
#include "clang/CIR/Dialect/Builder/CIRBaseBuilder.h"
#include "tuda/compiler/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Mem2Reg.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Support/Threading.h"

#include <functional>

using namespace mlir;

namespace tuda {
namespace {

bool isLoopOp(Operation *op);
Operation *breakTarget(Operation *brk);

std::string cxxName(cir::FuncOp f) {
  return llvm::demangle(f.getSymName().str());
}

// Inline `call` (a direct call to a defined cir.func) at the call site.
LogicalResult inlineCall(cir::CallOp call, cir::FuncOp callee) {
  Region &body = callee.getBody();
  if (!body.hasOneBlock())
    return call.emitError("cannot inline '")
           << cxxName(callee)
           << "': helper functions must be straight-line at the top level "
              "(no goto / early return)";
  Block &entry = body.front();
  auto ret = dyn_cast<cir::ReturnOp>(entry.getTerminator());
  if (!ret)
    return call.emitError("cannot inline '") << cxxName(callee) << "'";
  WalkResult nestedRet = callee.walk([&](cir::ReturnOp r) {
    return r == ret ? WalkResult::advance() : WalkResult::interrupt();
  });
  if (nestedRet.wasInterrupted())
    return call.emitError("cannot inline '")
           << cxxName(callee)
           << "': early return inside a branch or loop is not supported";
  auto args = call.getArgOperands();
  if (args.size() != entry.getNumArguments())
    return call.emitError("argument count mismatch when inlining");
  IRMapping map;
  for (auto [formal, actual] : llvm::zip(entry.getArguments(), args))
    map.map(formal, actual);
  OpBuilder b(call);
  for (Operation &op : entry.without_terminator())
    b.clone(op, map);
  for (auto [res, v] : llvm::zip(call->getResults(), ret.getOperands()))
    res.replaceAllUsesWith(map.lookupOrDefault(v));
  call.erase();
  return success();
}

// What to use instead of a library function that a kernel cannot call.
StringRef libraryHint(StringRef name) {
  return llvm::StringSwitch<StringRef>(name)
      .Cases({"printf", "puts", "putchar", "fprintf"},
             "; print with TUDA_DEBUG_PRINT")
      .Cases({"malloc", "calloc", "free", "_Znwm", "_Znam", "_ZdlPv", "_ZdlPvm",
              "_ZdaPv"},
             "; a kernel has no heap: use a local, tuda::run_scoped or a "
             "scratch= operand")
      .Default("");
}

LogicalResult inlineHelpers(cir::FuncOp kernel) {
  for (int iter = 0;; ++iter) {
    SmallVector<std::pair<cir::CallOp, cir::FuncOp>> work;
    cir::CallOp indirect;
    WalkResult wr = kernel.walk([&](cir::CallOp call) {
      cir::FuncOp callee = lookupCallee(call);
      if (!callee) {
        indirect = call;
        return WalkResult::advance();
      }
      if (getIntrinsic(callee))
        return WalkResult::advance();
      if (callee.getBody().empty()) {
        call.emitError("call to '")
            << cxxName(callee)
            << "', which is neither defined in this translation unit nor a "
               "tuda::intrin intrinsic"
            << libraryHint(callee.getSymName());
        return WalkResult::interrupt();
      }
      work.push_back({call, callee});
      return WalkResult::advance();
    });
    if (wr.wasInterrupted())
      return failure();
    if (work.empty()) {
      if (!indirect)
        return success();
      // The target is usually a function pointer that was passed to a helper.
      if (resolveIndirectCalls(kernel))
        continue;
      return indirect.emitError(
          "indirect calls are not supported in TPU kernels: the called "
          "function must be known at compile time (pass a lambda or a "
          "function object to a template instead)");
    }
    if (iter > 64)
      return kernel.emitError("inlining depth exceeded (recursive helper?)");
    for (auto [call, callee] : work)
      if (failed(inlineCall(call, callee)))
        return failure();
  }
}

// Every defined function that f calls or takes the address of, also in the
// initializer of a table it uses.
void forEachCallee(cir::FuncOp f, llvm::function_ref<void(cir::FuncOp)> fn) {
  llvm::DenseSet<Attribute> seen;
  std::function<void(Attribute)> visit = [&](Attribute attrs) {
    attrs.walk([&](FlatSymbolRefAttr ref) {
      if (!seen.insert(ref).second)
        return;
      Operation *target = SymbolTable::lookupNearestSymbolFrom(f, ref);
      if (auto g = dyn_cast_or_null<cir::GlobalOp>(target)) {
        if (std::optional<Attribute> init = g.getInitialValue(); init && *init)
          visit(*init);
        return;
      }
      auto callee = dyn_cast_or_null<cir::FuncOp>(target);
      if (callee && !callee.getBody().empty() && !getIntrinsic(callee))
        fn(callee);
    });
  };
  f.walk([&](Operation *op) {
    if (isa<cir::CallOp, cir::GetGlobalOp, cir::ConstantOp>(op))
      visit(op->getAttrDictionary());
  });
}

// A TPU kernel has no call stack: every helper is inlined.
LogicalResult rejectRecursion(cir::FuncOp root) {
  llvm::DenseMap<Operation *, int> state; // 1: on the stack, 2: done
  std::function<LogicalResult(cir::FuncOp)> visit =
      [&](cir::FuncOp f) -> LogicalResult {
    state[f] = 1;
    LogicalResult r = success();
    f.walk([&](cir::CallOp call) {
      cir::FuncOp callee = lookupCallee(call);
      if (failed(r) || !callee || callee.getBody().empty() ||
          getIntrinsic(callee))
        return;
      int s = state.lookup(callee);
      if (s == 1)
        r = call.emitError("recursive call of '")
            << cxxName(callee)
            << "': a TPU kernel has no call stack; write a loop, or make the "
               "depth a template parameter";
      else if (s == 0)
        r = visit(callee);
    });
    state[f] = 2;
    return r;
  };
  return visit(root);
}

// cir.try -> its body: nothing a kernel calls can throw (a throw expression
// is a call that inlineHelpers rejects), so no handler ever runs. Clang wraps
// every noexcept function in one. Code that cannot be reached (after a
// return, after an assert or a library check fails) goes away, and a function
// that ends in such a trap ends in a return instead.
LogicalResult normalizeExits(cir::FuncOp f) {
  if (f.getBody().empty())
    return success();
  cir::CIRBaseBuilderTy b(*f.getContext());
  SmallVector<cir::TryOp> tries;
  f.walk([&](cir::TryOp t) { tries.push_back(t); });
  for (cir::TryOp t : tries) {
    Region &body = t.getTryRegion();
    for (Block &blk : llvm::make_early_inc_range(llvm::drop_begin(body)))
      if (blk.hasNoPredecessors() && !isa<cir::LabelOp>(blk.front())) {
        blk.dropAllUses();
        blk.erase();
      }
    b.setInsertionPoint(t);
    auto scope = cir::ScopeOp::create(
        b, t.getLoc(), [](OpBuilder &ob, Location l) {
          cir::YieldOp::create(ob, l);
        });
    scope.getScopeRegion().takeBody(body);
    t.erase();
  }

  // A jump out of ({ ... }) would skip the value it yields.
  WalkResult jumps = f.walk([&](cir::ScopeOp s) {
    if (!s->getNumResults())
      return WalkResult::advance();
    return s.walk([&](Operation *op) {
      Operation *target = nullptr;
      if (isa<cir::BreakOp>(op))
        target = breakTarget(op);
      else if (isa<cir::ContinueOp>(op))
        for (target = op->getParentOp(); target && !isLoopOp(target);)
          target = target->getParentOp();
      else if (!isa<cir::ReturnOp, cir::GotoOp>(op))
        return WalkResult::advance();
      if (target && s->isProperAncestor(target))
        return WalkResult::advance();
      op->emitError("a jump out of a statement expression is not supported "
                    "in TPU kernels; use a lambda");
      return WalkResult::interrupt();
    });
  });
  if (jumps.wasInterrupted())
    return failure();

  SmallVector<Operation *> stops;
  f.walk([&](Operation *op) {
    if (isa<cir::TrapOp, cir::UnreachableOp>(op))
      stops.push_back(op);
  });
  Region &body = f.getBody();
  for (Operation *stop : stops) {
    // The call that does not return: abort, a failed assert, the throw of a
    // library check such as std::array::at.
    if (auto call = dyn_cast_or_null<cir::CallOp>(stop->getPrevNode()))
      if (cir::FuncOp callee = lookupCallee(call);
          isa<cir::UnreachableOp>(stop) && callee && callee.getBody().empty() &&
          !getIntrinsic(callee) && call->use_empty()) {
        if (callee.getSymName() == "__assert_fail" ||
            callee.getSymName() == "abort")
          call.emitWarning("a TPU kernel cannot stop the program: this check "
                           "has no effect");
        call.erase();
      }
    b.setInsertionPoint(stop);
    Location loc = stop->getLoc();
    Region *r = stop->getParentRegion();
    if (r != &body) {
      SmallVector<Value> none;
      for (Type t : r->getParentOp()->getResultTypes())
        none.push_back(
            cir::ConstantOp::create(b, loc, cir::UndefAttr::get(t)));
      cir::YieldOp::create(b, loc, none);
      stop->erase();
      continue;
    }
    if (stop->getBlock() != &body.back()) {
      cir::BrOp::create(b, loc, stop->getBlock()->getNextNode());
      stop->erase();
      continue;
    }
    // The end of the function. Often the last statement is a block that
    // returns (an if constexpr, the body of a noexcept accessor).
    auto last = dyn_cast_or_null<cir::ScopeOp>(stop->getPrevNode());
    if (last && !last->getNumResults() && last.getScopeRegion().hasOneBlock() &&
        isa<cir::ReturnOp>(last.getScopeRegion().front().getTerminator())) {
      stop->getBlock()->getOperations().splice(
          Block::iterator(stop), last.getScopeRegion().front().getOperations());
      last.erase();
      stop->erase();
      continue;
    }
    Type result = f.getFunctionType().getReturnType();
    if (isa<cir::VoidType>(result)) {
      cir::ReturnOp::create(b, loc);
    } else {
      Value slot;
      f.walk([&](cir::AllocaOp a) {
        if (a.getReturnSlot() && a.getAllocaType() == result)
          slot = a.getAddr();
      });
      if (!slot)
        return stop->emitError("the function must end with a return");
      cir::ReturnOp::create(
          b, loc, Value(cir::LoadOp::create(b, loc, slot)));
    }
    stop->erase();
  }
  return success();
}

// clang's temporaries (agg.tmp / ref.tmp: e.g. the by-value copy of a Window
// passed to store) live within one full-expression, but sit with the
// function's locals. Inside a loop mem2reg would carry them from iteration to
// iteration (seeded with undef); a carried Window or Ref value cannot be
// lowered. Move each one into the innermost region holding all its uses.
void sinkTemporaries(cir::FuncOp func) {
  SmallVector<cir::AllocaOp> temps;
  func.walk([&](cir::AllocaOp a) {
    StringRef n = a.getName();
    if (!a->use_empty() && (n.starts_with("agg.tmp") || n.starts_with("ref.tmp")))
      temps.push_back(a);
  });
  for (cir::AllocaOp a : temps) {
    Region *r = nullptr;
    for (Operation *u : a->getUsers()) {
      Region *ur = u->getParentRegion();
      if (!r) {
        r = ur;
        continue;
      }
      while (r && !r->isAncestor(ur))
        r = r->getParentRegion();
    }
    if (!r || r == a->getParentRegion() || r->empty() ||
        !a->getParentRegion()->isAncestor(r))
      continue;
    a->moveBefore(&r->front(), r->front().begin());
  }
}

// Runs MLIR mem2reg on all CIR allocas in `func` until nothing changes.
void promoteAllocas(Operation *func) {
  for (int i = 0; i < 16; ++i) {
    SmallVector<PromotableAllocationOpInterface> allocas;
    func->walk(
        [&](PromotableAllocationOpInterface a) { allocas.push_back(a); });
    if (allocas.empty())
      return;
    DominanceInfo dom(func);
    DataLayout dl = DataLayout::closest(func);
    Block &entry = func->getRegion(0).front();
    OpBuilder b(&entry, entry.begin());
    if (failed(tryToPromoteMemorySlots(allocas, b, dl, dom)))
      return;
  }
}

Value castTo(OpBuilder &b, Location loc, Type t, Value v) {
  if (v.getType() == t)
    return v;
  return UnrealizedConversionCastOp::create(b, loc, t, v).getResult(0);
}

// Moves the ops of `from` (minus a trailing cir.yield) in front of `before`.
// Fails on any other terminator (break / continue / return).
LogicalResult spliceRegionBody(Region &from, Operation *before,
                               Operation *diagOp,
                               SmallVectorImpl<Value> *yielded = nullptr) {
  if (from.empty())
    return success();
  if (!from.hasOneBlock())
    return diagOp->emitError(
        "unstructured control flow (break / continue / goto / early return) "
        "is not supported in TPU kernels");
  Block &blk = from.front();
  if (!blk.empty()) {
    Operation &last = blk.back();
    if (auto y = dyn_cast<cir::YieldOp>(last)) {
      if (yielded)
        yielded->append(y->operand_begin(), y->operand_end());
      y.erase();
    } else if (isa<cir::ReturnOp>(last)) {
      return last.emitError("early return inside a branch or loop is not "
                            "supported in TPU kernels (use a flag, or "
                            "break out of the loop)");
    } else if (last.hasTrait<OpTrait::IsTerminator>()) {
      return last.emitError("'")
             << last.getName()
             << "' is not supported here (only structured control flow)";
    }
  }
  before->getBlock()->getOperations().splice(Block::iterator(before),
                                             blk.getOperations());
  return success();
}

bool isScopedAlloc(Operation &op) {
  auto call = dyn_cast<cir::CallOp>(op);
  if (!call)
    return false;
  auto info = getIntrinsicForCall(call);
  return info && info->kind == IntrinsicKind::ScopedAlloc;
}

bool isRunScoped(Operation *op) {
  return isa<scf::ExecuteRegionOp>(op) && op->hasAttr(kRunScopedAttr);
}

// The block of a tuda::run_scoped body -> scf.execute_region {tuda.run_scoped}
// with no results yet; mem2reg adds results for locals that the body assigns
// and later code reads (ExecuteRegionOp is a PromotableRegionOpInterface).
LogicalResult convertRunScopedScope(cir::ScopeOp s) {
  OpBuilder b(s);
  Location loc = s.getLoc();
  auto er = scf::ExecuteRegionOp::create(b, loc, TypeRange{});
  er->setAttr(kRunScopedAttr, b.getUnitAttr());
  Block *blk = b.createBlock(&er.getRegion());
  b.setInsertionPointToEnd(blk);
  auto y = scf::YieldOp::create(b, loc);
  if (failed(spliceRegionBody(s.getScopeRegion(), y, s)))
    return failure();
  s.erase();
  return success();
}

LogicalResult inlineScopes(cir::FuncOp func) {
  SmallVector<Operation *> scopes;
  func.walk([&](Operation *op) { // inner first
    if (isa<cir::ScopeOp, cir::CleanupScopeOp>(op))
      scopes.push_back(op);
  });
  for (Operation *op : scopes) {
    if (auto c = dyn_cast<cir::CleanupScopeOp>(op)) {
      // A block with destructors: its statements, then the destructors. A
      // jump out of the block is a flag by now, tested after them.
      if (failed(spliceRegionBody(c.getBodyRegion(), c, c)) ||
          (c.getCleanupKind() != cir::CleanupKind::EH &&
           failed(spliceRegionBody(c.getCleanupRegion(), c, c))))
        return failure();
      c.erase();
      continue;
    }
    auto s = cast<cir::ScopeOp>(op);
    Region &r = s.getScopeRegion();
    if (!r.empty() && !s->getNumResults() &&
        llvm::any_of(r.front(), isScopedAlloc)) {
      if (failed(convertRunScopedScope(s)))
        return failure();
      continue;
    }
    SmallVector<Value> yielded; // a statement expression's value
    if (failed(spliceRegionBody(r, s, s, &yielded)))
      return failure();
    if (yielded.size() != s->getNumResults())
      return s.emitError("a jump out of a statement expression is not "
                         "supported in TPU kernels; use a lambda");
    s->replaceAllUsesWith(yielded);
    s.erase();
  }
  return success();
}

// A lambda is a closure object (a cir.alloca of an anonymous record) whose
// fields hold the captures: pointers to the captured locals for [&], copies
// for [=]. After the inliner pastes operator() into the kernel, the body reads
// the captures back through cir.get_member, which keeps the captured locals
// from being promoted (their address is stored in memory). When every field
// is stored exactly once and that store dominates every read of the field,
// replace the reads by the stored value and delete the closure.
bool forwardClosureFields(cir::FuncOp func) {
  SmallVector<cir::AllocaOp> allocas;
  func.walk([&](cir::AllocaOp a) {
    if (isa<cir::RecordType>(a.getAllocaType()))
      allocas.push_back(a);
  });
  bool changed = false;
  DominanceInfo dom(func);
  for (cir::AllocaOp a : allocas) {
    if (decodeBlockRef(a.getAllocaType()))
      continue; // VmemRef/SmemRef locals are handled by mem2reg
    llvm::DenseMap<uint64_t, cir::StoreOp> stores;
    llvm::DenseMap<uint64_t, SmallVector<cir::LoadOp>> loads;
    SmallVector<cir::GetMemberOp> members;
    bool ok = !a->use_empty();
    for (Operation *u : a->getUsers()) {
      auto gm = dyn_cast<cir::GetMemberOp>(u);
      if (!gm) {
        ok = false;
        break;
      }
      members.push_back(gm);
      for (Operation *o : gm->getUsers()) {
        auto st = dyn_cast<cir::StoreOp>(o);
        auto ld = dyn_cast<cir::LoadOp>(o);
        if (st && st.getAddr() == gm.getResult() && !st.getIsVolatile()) {
          if (!stores.try_emplace(gm.getIndex(), st).second)
            ok = false;
        } else if (ld && !ld.getIsVolatile()) {
          loads[gm.getIndex()].push_back(ld);
        } else {
          ok = false;
        }
      }
      if (!ok)
        break;
    }
    for (auto &[idx, lds] : loads) {
      auto it = stores.find(idx);
      if (!ok || it == stores.end()) {
        ok = false;
        break;
      }
      for (cir::LoadOp ld : lds)
        if (ld.getType() != it->second.getValue().getType() ||
            !dom.properlyDominates(it->second.getOperation(), ld))
          ok = false;
    }
    if (!ok)
      continue;
    for (auto &[idx, lds] : loads)
      for (cir::LoadOp ld : lds) {
        ld.replaceAllUsesWith(stores.find(idx)->second.getValue());
        ld.erase();
      }
    for (auto &[idx, st] : stores)
      st.erase();
    for (cir::GetMemberOp gm : members)
      gm.erase();
    a.erase();
    changed = true;
  }
  return changed;
}

bool isHoistableBoundOp(Operation &op, cir::ForOp forOp) {
  // A local that the loop only reads (e.g. `int n = ...; i < n`): its slot is
  // not promoted yet because cir.for blocks mem2reg; reading it once before
  // the loop is equivalent.
  if (auto load = dyn_cast<cir::LoadOp>(op)) {
    auto slot = load.getAddr().getDefiningOp<cir::AllocaOp>();
    return slot && !load.getIsVolatile() &&
           llvm::all_of(slot->getUsers(), [&](Operation *u) {
             return !forOp->isAncestor(u) || isa<cir::LoadOp>(u);
           });
  }
  if (auto call = dyn_cast<cir::CallOp>(op)) {
    auto info = getIntrinsicForCall(call);
    return info && (info->kind == IntrinsicKind::ProgramId ||
                    info->kind == IntrinsicKind::NumPrograms);
  }
  return isPure(&op) && op.getNumRegions() == 0;
}

// for (int iv = lb; iv < ub; iv += st) body  ->  scf.for (i32 IV).
// Any other for loop sets `notCanonical` (nothing is changed) and becomes an
// scf.while instead.
LogicalResult convertFor(cir::ForOp forOp, bool &notCanonical) {
  Location loc = forOp.getLoc();
  auto unsupported = [&](const Twine &) {
    notCanonical = true;
    return failure();
  };
  if (!forOp.getCleanup().empty())
    return unsupported("loop has a cleanup region");
  Region &cond = forOp.getCond(), &body = forOp.getBody(),
         &step = forOp.getStep();
  if (!cond.hasOneBlock() || !body.hasOneBlock() || !step.hasOneBlock())
    return unsupported("break / continue / early return in the loop");
  Block &cb = cond.front();
  auto condOp = dyn_cast<cir::ConditionOp>(cb.getTerminator());
  auto cmp = condOp ? condOp.getCondition().getDefiningOp<cir::CmpOp>()
                    : cir::CmpOp();
  if (!cmp || cmp->getBlock() != &cb)
    return unsupported("the condition is not a comparison");

  // iv < bound, iv <= bound, bound > iv, bound >= iv.
  cir::LoadOp ivLoad;
  Value bound;
  bool inclusive = false;
  auto lhsLoad = cmp.getLhs().getDefiningOp<cir::LoadOp>();
  auto rhsLoad = cmp.getRhs().getDefiningOp<cir::LoadOp>();
  cir::CmpOpKind kind = cmp.getKind();
  if (lhsLoad && lhsLoad->getBlock() == &cb &&
      (kind == cir::CmpOpKind::lt || kind == cir::CmpOpKind::le)) {
    ivLoad = lhsLoad;
    bound = cmp.getRhs();
    inclusive = kind == cir::CmpOpKind::le;
  } else if (rhsLoad && rhsLoad->getBlock() == &cb &&
             (kind == cir::CmpOpKind::gt || kind == cir::CmpOpKind::ge)) {
    ivLoad = rhsLoad;
    bound = cmp.getLhs();
    inclusive = kind == cir::CmpOpKind::ge;
  } else {
    return unsupported("the condition must be `i < bound` or `i <= bound`");
  }
  auto slot = ivLoad.getAddr().getDefiningOp<cir::AllocaOp>();
  if (!slot)
    return unsupported("the induction variable is not a local int");
  auto ivType =
      dyn_cast<cir::IntType>(cast<cir::PointerType>(slot.getType()).getPointee());
  if (!ivType)
    return unsupported("the induction variable is not an integer");
  Value slotAddr = slot.getAddr();

  // Everything else in the condition must be loop invariant and hoistable.
  SmallVector<Operation *> hoist;
  for (Operation &op : cb) {
    if (&op == ivLoad || &op == cmp || &op == condOp)
      continue;
    for (Value v : op.getOperands())
      if (v == ivLoad.getResult())
        return unsupported("the bound depends on the induction variable");
    if (!isHoistableBoundOp(op, forOp))
      return unsupported("the bound must be loop invariant (constants, "
                         "arithmetic, locals not written in the loop, "
                         "program_id / num_programs)");
    hoist.push_back(&op);
  }

  // Step region: [const] load iv; add (load, c) | inc (load); store -> iv.
  Block &sb = step.front();
  cir::StoreOp stepStore;
  for (Operation &op : sb)
    if (auto st = dyn_cast<cir::StoreOp>(op))
      if (st.getAddr() == slotAddr)
        stepStore = st;
  if (!stepStore)
    return unsupported("the step does not update the induction variable");
  Value stepVal;
  Operation *stepConst = nullptr;
  Operation *upd = stepStore.getValue().getDefiningOp();
  auto isIvLoad = [&](Value v) {
    auto l = v.getDefiningOp<cir::LoadOp>();
    return l && l.getAddr() == slotAddr;
  };
  if (auto inc = dyn_cast_or_null<cir::IncOp>(upd); inc && isIvLoad(inc.getInput())) {
    // stepVal stays null: built as constant 1 below.
  } else if (auto add = dyn_cast_or_null<cir::AddOp>(upd)) {
    if (isIvLoad(add.getLhs()))
      stepVal = add.getRhs();
    else if (isIvLoad(add.getRhs()))
      stepVal = add.getLhs();
    else
      return unsupported("the step must be `i += c` or `++i`");
    if (stepVal.getParentRegion() == &step) {
      stepConst = stepVal.getDefiningOp();
      if (!isa_and_nonnull<cir::ConstantOp>(stepConst))
        return unsupported("the step must be a loop invariant value");
    }
  } else {
    return unsupported("the step must be `i += c` or `++i`");
  }
  for (Operation &op : sb)
    if (!isa<cir::LoadOp, cir::YieldOp>(op) && &op != upd && &op != stepStore &&
        &op != stepConst)
      return unsupported("unexpected operation in the step");

  // The IV may only be read in the body and initialized right before.
  cir::StoreOp initStore;
  for (Operation *user : slotAddr.getUsers()) {
    if (forOp->isAncestor(user)) {
      if (isa<cir::StoreOp>(user) && body.isAncestor(user->getParentRegion()))
        return unsupported("the induction variable is modified in the body");
      if (!isa<cir::LoadOp, cir::StoreOp>(user))
        return unsupported("the induction variable's address is taken");
      continue;
    }
    auto st = dyn_cast<cir::StoreOp>(user);
    if (!st || st->getBlock() != forOp->getBlock() ||
        !st->isBeforeInBlock(forOp))
      return unsupported("the induction variable is used outside the loop");
    if (!initStore || initStore->isBeforeInBlock(st))
      initStore = st;
  }
  if (!initStore)
    return unsupported("the induction variable is not initialized");

  // Rewrite.
  OpBuilder b(forOp);
  for (Operation *op : hoist)
    op->moveBefore(forOp);
  auto i = b.getIntegerType(ivType.getWidth());
  Value lb = castTo(b, loc, i, initStore.getValue());
  Value ub = castTo(b, loc, i, bound);
  if (inclusive)
    ub = arith::AddIOp::create(
        b, loc, ub, arith::ConstantOp::create(b, loc, b.getIntegerAttr(i, 1)));
  Value st;
  if (!stepVal)
    st = arith::ConstantOp::create(b, loc, b.getIntegerAttr(i, 1));
  else if (stepConst)
    st = castTo(b, loc, i, b.clone(*stepConst)->getResult(0));
  else
    st = castTo(b, loc, i, stepVal);
  auto scfFor = scf::ForOp::create(b, loc, lb, ub, st, ValueRange{}, nullptr,
                                   /*unsignedCmp=*/ivType.isUnsigned());
  Block *newBody = scfFor.getBody();
  if (failed(spliceRegionBody(body, newBody->getTerminator(), forOp)))
    return failure();
  OpBuilder bb = OpBuilder::atBlockBegin(newBody);
  Value iv = castTo(bb, loc, ivType, scfFor.getInductionVar());
  for (Operation *user : llvm::make_early_inc_range(slotAddr.getUsers()))
    if (scfFor->isAncestor(user)) {
      auto load = cast<cir::LoadOp>(user);
      load.getResult().replaceAllUsesWith(iv);
      load.erase();
    }
  forOp.erase();
  initStore.erase();
  if (slotAddr.use_empty())
    slot.erase();
  return success();
}

// ---- while / do-while / non-canonical for, break / continue --------------
//
// Pallas only has lax.while_loop (scf.while, the condition in the "before"
// region) and lax.fori_loop (scf.for). C++ loops map onto these:
//   while (c) body            ->  scf.while { c } do { body }
//   do body while (c)         ->  scf.while { body; c } do { }
//   for (init; c; step) body  ->  init; scf.while { c } do { body; step }
// (canonical counted for loops stay scf.for, see convertFor). Locals the loop
// assigns become carried values in the mem2reg run that follows.
//
// break / continue have no structured counterpart, so they are turned into
// flags first (eliminateJumps): a jump stores `skip = true` (and, for break,
// `brk = true`) and ends its block; every statement of the loop body that the
// jump would skip is wrapped in `if (!skip)`; `skip` is reset at the top of
// each iteration and a loop with a break also exits when `brk` is set, i.e.
// its condition becomes `c && !brk` (a for loop with a break is therefore
// always an scf.while). The flags are ordinary bool locals, so mem2reg turns
// them into carried i1 values like any other variable.

using LoopFlags = llvm::DenseMap<Operation *, Value>; // loop -> brk flag

Region &loopBody(Operation *loop) {
  if (auto w = dyn_cast<cir::WhileOp>(loop))
    return w.getBody();
  if (auto d = dyn_cast<cir::DoWhileOp>(loop))
    return d.getBody();
  return cast<cir::ForOp>(loop).getBody();
}

void guardRange(Block *blk, Block::iterator first, Block::iterator last,
                ArrayRef<Value> flags, Location loc);

// Wraps the ops of `blk` from `first` up to the terminator in
// `if (!flag) { ... }`.
void guardFrom(Block *blk, Block::iterator first, Value flag, Location loc) {
  Block::iterator end = blk->end();
  if (!blk->empty() && blk->back().hasTrait<OpTrait::IsTerminator>())
    end = Block::iterator(&blk->back());
  guardRange(blk, first, end, {flag}, loc);
}

// The statements after `op` in its block, which a jump inside `op` skips.
void guardRest(Operation *op, Value skip) {
  guardFrom(op->getBlock(), std::next(Block::iterator(op)), skip,
            op->getLoc());
}

/// A switch case that ends in continue, return or goto keeps that jump when
/// its body moves into an if, so the jump is followed by the if's yield. The
/// yield is never reached; drop it so the jump is the last op again.
void dropYieldAfterJump(Operation *jump) {
  Operation *next = jump->getNextNode();
  if (next && isa<cir::YieldOp>(next) && next->getNumOperands() == 0 &&
      !next->getNextNode())
    next->erase();
}

LogicalResult eliminateJumps(cir::FuncOp func, LoopFlags &breakFlags) {
  llvm::MapVector<Operation *, SmallVector<Operation *>> byLoop;
  WalkResult wr = func.walk([&](Operation *op) {
    if (!isa<cir::BreakOp, cir::ContinueOp>(op))
      return WalkResult::advance();
    Operation *loop = op->getParentOp();
    while (loop && !isa<cir::WhileOp, cir::DoWhileOp, cir::ForOp>(loop)) {
      if (isa<cir::FuncOp>(loop)) {
        loop = nullptr;
        break;
      }
      loop = loop->getParentOp();
    }
    if (!loop) {
      op->emitError("'") << op->getName() << "' outside of a loop";
      return WalkResult::interrupt();
    }
    byLoop[loop].push_back(op);
    return WalkResult::advance();
  });
  if (wr.wasInterrupted())
    return failure();
  if (byLoop.empty())
    return success();

  cir::CIRBaseBuilderTy b(*func.getContext());
  cir::BoolType boolTy = b.getBoolTy();
  // The flags are declared right before their loop, so an enclosing loop
  // does not carry them (and they come after the user's locals, which clang
  // declares first, in a loop's carried values: the order a hand-written
  // lax.while_loop state tuple would have).
  auto newFlag = [&](Operation *loop, StringRef name) {
    b.setInsertionPoint(loop);
    return b.createAlloca(loop->getLoc(), b.getPointerTo(boolTy), name,
                          b.getI64IntegerAttr(1));
  };
  for (auto &[loop, jumps] : byLoop) {
    Location loc = loop->getLoc();
    bool hasBreak = llvm::any_of(jumps, llvm::IsaPred<cir::BreakOp>);
    Value brk;
    if (hasBreak) {
      brk = newFlag(loop, "tuda.break");
      b.setInsertionPoint(loop);
      b.createStore(loc, b.getFalse(loc), brk);
      breakFlags[loop] = brk;
    }
    Value skip = newFlag(loop, "tuda.skip");
    Region &body = loopBody(loop);
    if (!body.hasOneBlock())
      return loop->emitError(
          "unstructured control flow (goto / early return) in a loop body");
    b.setInsertionPointToStart(&body.front());
    b.createStore(loc, b.getFalse(loc), skip);
    for (Operation *jump : jumps) {
      Location jl = jump->getLoc();
      Block *jb = jump->getBlock();
      dropYieldAfterJump(jump);
      if (jump->getNextNode() || jb->getParent()->getBlocks().size() != 1)
        return jump->emitError("unreachable code after '")
               << jump->getName() << "' is not supported";
      b.setInsertionPoint(jump);
      b.createStore(jl, b.getTrue(jl), skip);
      if (isa<cir::BreakOp>(jump))
        b.createStore(jl, b.getTrue(jl), brk);
      cir::YieldOp::create(b, jl);
      Operation *op = jb->getParentOp();
      jump->erase();
      while (op != loop) {
        Operation *parent = op->getParentOp();
        guardRest(op, skip);
        op = parent;
      }
    }
    // After a break the step of a for loop does not run either (the loop
    // variable may be read after the loop).
    if (auto f = dyn_cast<cir::ForOp>(loop); f && brk && !f.getStep().empty()) {
      Block &step = f.getStep().front();
      guardFrom(&step, step.begin(), brk, loc);
    }
  }
  return success();
}

// The `cir.condition(c)` ending `blk` -> `scf.condition(c && !brk)`.
void replaceCondition(Block *blk, Value brk) {
  auto cond = cast<cir::ConditionOp>(blk->getTerminator());
  OpBuilder b(cond);
  Location loc = cond.getLoc();
  Value c = castTo(b, loc, b.getI1Type(), cond.getCondition());
  if (brk) {
    cir::CIRBaseBuilderTy cb(b);
    Value broke = castTo(b, loc, b.getI1Type(), cb.createLoad(loc, brk));
    Value notBroke = arith::XOrIOp::create(
        b, loc, broke, arith::ConstantOp::create(b, loc, b.getBoolAttr(true)));
    c = arith::AndIOp::create(b, loc, c, notBroke);
  }
  scf::ConditionOp::create(b, loc, c, ValueRange{});
  cond.erase();
}

LogicalResult convertLoopToWhile(Operation *loop, Value brk) {
  OpBuilder b(loop);
  Location loc = loop->getLoc();
  auto sw = scf::WhileOp::create(b, loc, TypeRange{}, ValueRange{});
  Block *before = b.createBlock(&sw.getBefore());
  Block *after = b.createBlock(&sw.getAfter());
  b.setInsertionPointToEnd(after);
  auto afterYield = scf::YieldOp::create(b, loc);
  auto spliceCond = [&](Region &cond) -> LogicalResult {
    if (!cond.hasOneBlock() ||
        !isa<cir::ConditionOp>(cond.front().getTerminator()))
      return loop->emitError("unsupported loop condition");
    before->getOperations().splice(before->end(), cond.front().getOperations());
    replaceCondition(before, brk);
    return success();
  };
  auto spliceBefore = [&](Region &r) -> LogicalResult {
    // Body ops of a do-while go in front of the condition.
    OpBuilder tb = OpBuilder::atBlockEnd(before);
    auto ph = arith::ConstantOp::create(tb, loc, tb.getBoolAttr(false));
    LogicalResult res = spliceRegionBody(r, ph, loop);
    ph.erase();
    return res;
  };
  if (auto w = dyn_cast<cir::WhileOp>(loop)) {
    if (failed(spliceCond(w.getCond())) ||
        failed(spliceRegionBody(w.getBody(), afterYield, loop)))
      return failure();
  } else if (auto d = dyn_cast<cir::DoWhileOp>(loop)) {
    if (failed(spliceBefore(d.getBody())) || failed(spliceCond(d.getCond())))
      return failure();
  } else {
    auto f = cast<cir::ForOp>(loop);
    if (!f.getCleanup().empty())
      return loop->emitError("for loops with a cleanup region are not "
                             "supported");
    if (failed(spliceCond(f.getCond())) ||
        failed(spliceRegionBody(f.getBody(), afterYield, loop)) ||
        failed(spliceRegionBody(f.getStep(), afterYield, loop)))
      return failure();
  }
  loop->erase();
  return success();
}

// ---- switch, goto, early return --------------------------------------------
//
// Pallas has no switch, goto or return; a C++ kernel (or a helper it calls)
// may use them as long as every jump goes forward:
//   * switch -> an if / else-if chain when no case falls through (each case
//     ends with `break` or is the last one, several labels on one body are
//     or-ed together, `default` is the final else), the shape a nested
//     lax.cond would have; otherwise a `fall` flag and a `done` flag (C++
//     fall-through and break inside a case).
//   * goto L (L later in the same block or an enclosing one) and return in a
//     branch or loop set a flag; every statement the jump skips is wrapped in
//     `if (!flag)` and a loop it leaves gets `&& !flag` on its condition (and
//     its step is skipped), as for break. The value of an early `return v`
//     is already in the function's return slot (clang stores it there), so
//     the function ends with a single return of that slot.
// Backward goto (a loop written with goto) is rejected.

bool isLoopOp(Operation *op) {
  return isa<cir::WhileOp, cir::DoWhileOp, cir::ForOp>(op);
}

// The loop or switch a cir.break inside `op` leaves.
Operation *breakTarget(Operation *brk) {
  Operation *p = brk->getParentOp();
  while (p && !isLoopOp(p) && !isa<cir::SwitchOp>(p))
    p = p->getParentOp();
  return p;
}

// Ops a guard leaves in place: locals (mem2reg wants their allocas outside
// any branch), scoped_alloc calls (they must stay directly in their run_scoped
// block) and labels (still jump targets).
bool keepUnguarded(Operation &op) {
  return isa<cir::AllocaOp, cir::LabelOp>(op) ||
         isScopedAlloc(op);
}

// Wraps the ops [first, last) of `blk` in `if (!(flag0 || flag1 ...)) {...}`,
// one guard per run of ops between the ones keepUnguarded leaves alone.
void guardRange(Block *blk, Block::iterator first, Block::iterator last,
                ArrayRef<Value> flags, Location loc) {
  if (first == last || flags.empty())
    return;
  // An inlined helper has its locals in the middle of the calling expression.
  // They go in front when a value would be used in another guard than its own.
  llvm::DenseMap<Operation *, unsigned> runOf;
  unsigned run = 0;
  for (Operation &op : llvm::make_range(first, last))
    runOf[&op] = keepUnguarded(op) ? run++ : run;
  bool crosses = llvm::any_of(llvm::make_range(first, last), [&](Operation &op) {
    return !keepUnguarded(op) &&
           llvm::any_of(op.getUsers(), [&](Operation *user) {
             auto at = runOf.find(blk->findAncestorOpInBlock(*user));
             return at != runOf.end() && at->second != runOf[&op];
           });
  });
  if (crosses)
    for (Operation &op :
         llvm::make_early_inc_range(llvm::make_range(first, last)))
      if (auto a = dyn_cast<cir::AllocaOp>(op); a && !a.isDynamic()) {
        if (Block::iterator(op) == first)
          ++first;
        else
          op.moveBefore(blk, first);
      }
  cir::CIRBaseBuilderTy b(*blk->getParentOp()->getContext());
  Block::iterator it = first;
  while (it != last) {
    if (keepUnguarded(*it)) {
      ++it;
      continue;
    }
    Block::iterator runEnd = std::next(it);
    while (runEnd != last && !keepUnguarded(*runEnd))
      ++runEnd;
    b.setInsertionPoint(blk, it);
    Value any = b.createLoad(loc, flags.front());
    for (Value f : flags.drop_front())
      any = b.createOr(loc, any, b.createLoad(loc, f));
    auto guard = cir::IfOp::create(b, loc, b.createNot(loc, any),
                                   /*withElseRegion=*/false);
    Operation *yield = guard.getThenRegion().front().getTerminator();
    yield->getBlock()->getOperations().splice(Block::iterator(yield),
                                              blk->getOperations(), it,
                                              runEnd);
    it = runEnd;
  }
}

// The value `x` matches case `c` (null for default).
Value caseCondition(cir::CIRBaseBuilderTy &b, Location loc, Value x,
                    cir::CaseOp c) {
  auto eq = [&](Attribute a) -> Value {
    Value v = b.getConstant(loc, cast<TypedAttr>(a));
    return b.createCompare(loc, cir::CmpOpKind::eq, x, v);
  };
  ArrayAttr vals = c.getValue();
  switch (c.getKind()) {
  case cir::CaseOpKind::Default:
    return {};
  case cir::CaseOpKind::Equal:
  case cir::CaseOpKind::Anyof: {
    Value r = eq(vals[0]);
    for (Attribute a : vals.getValue().drop_front())
      r = b.createOr(loc, r, eq(a));
    return r;
  }
  case cir::CaseOpKind::Range: {
    Value lo = b.getConstant(loc, cast<TypedAttr>(vals[0]));
    Value hi = b.getConstant(loc, cast<TypedAttr>(vals[1]));
    return b.createAnd(loc, b.createCompare(loc, cir::CmpOpKind::ge, x, lo),
                       b.createCompare(loc, cir::CmpOpKind::le, x, hi));
  }
  }
  return {};
}

// Moves the body of case region `from` (minus its terminator) in front of
// `before`.
void spliceCaseBody(Region &from, Operation *before) {
  Block &blk = from.front();
  Block::iterator end = blk.end();
  if (!blk.empty() && isa<cir::YieldOp, cir::BreakOp>(blk.back()))
    end = Block::iterator(&blk.back());
  before->getBlock()->getOperations().splice(Block::iterator(before),
                                             blk.getOperations(), blk.begin(),
                                             end);
}

LogicalResult lowerSwitch(cir::SwitchOp sw) {
  SmallVector<cir::CaseOp> cases;
  if (!sw.isSimpleForm(cases))
    return sw.emitError("switch with statements outside of its case labels "
                        "is not supported in TPU kernels");
  Location loc = sw.getLoc();
  cir::CIRBaseBuilderTy b(*sw.getContext());
  b.setInsertionPoint(sw);
  Value x = sw.getCondition();

  // Breaks that leave this switch, other than a case's final terminator.
  bool nestedBreak = false;
  for (cir::CaseOp c : cases) {
    if (!c.getCaseRegion().hasOneBlock())
      return c.emitError("unstructured control flow in a switch case");
    Operation *term = c.getCaseRegion().front().getTerminator();
    c.walk([&](cir::BreakOp brk) {
      if (brk != term && breakTarget(brk) == sw.getOperation())
        nestedBreak = true;
    });
  }

  // Groups of labels sharing one body: every case but the group's last has
  // an empty body that falls through.
  struct Group {
    SmallVector<cir::CaseOp> labels;
    bool hasDefault = false;
    bool fallsThrough = false; // the body ends with cir.yield, not the last
  };
  SmallVector<Group> groups;
  bool prevEmpty = false;
  for (auto [idx, c] : llvm::enumerate(cases)) {
    if (groups.empty() || !prevEmpty)
      groups.emplace_back();
    Group &g = groups.back();
    g.labels.push_back(c);
    g.hasDefault |= c.getKind() == cir::CaseOpKind::Default;
    Block &blk = c.getCaseRegion().front();
    bool last = idx + 1 == cases.size();
    bool yields = isa<cir::YieldOp>(blk.getTerminator());
    prevEmpty = yields && !last && llvm::hasSingleElement(blk);
    g.fallsThrough = yields && !last && !prevEmpty;
  }
  // Fast path: no case body falls into the next one.
  bool chain = !nestedBreak &&
               llvm::none_of(groups, [](Group &g) { return g.fallsThrough; });

  // A case's condition, built at the current insertion point (inside the
  // else branch of the previous case, as a nested lax.cond evaluates it).
  auto condOf = [&](cir::CaseOp c) -> Value {
    if (Value v = caseCondition(b, loc, x, c))
      return v;
    Value any;
    for (cir::CaseOp o : cases)
      if (Value v = caseCondition(b, loc, x, o))
        any = any ? b.createOr(loc, any, v) : v;
    return any ? b.createNot(loc, any) : Value(b.getTrue(loc));
  };
  if (chain) {
    // if (g0) body0 else if (g1) body1 ... else default-body.
    SmallVector<Group *> ordered;
    Group *dflt = nullptr;
    for (Group &g : groups) {
      if (g.hasDefault)
        dflt = &g;
      else
        ordered.push_back(&g);
    }
    Operation *insertBefore = sw;
    for (auto [n, g] : llvm::enumerate(ordered)) {
      b.setInsertionPoint(insertBefore);
      Value c;
      for (cir::CaseOp label : g->labels) {
        Value ci = condOf(label);
        c = c ? b.createOr(loc, c, ci) : ci;
      }
      bool hasElse = n + 1 != ordered.size() || dflt;
      auto ifOp = cir::IfOp::create(b, loc, c, hasElse, cir::buildTerminatedBody,
                                    hasElse ? cir::buildTerminatedBody : nullptr);
      spliceCaseBody(g->labels.back().getCaseRegion(),
                     ifOp.getThenRegion().front().getTerminator());
      if (hasElse)
        insertBefore = ifOp.getElseRegion().front().getTerminator();
    }
    if (dflt)
      spliceCaseBody(dflt->labels.back().getCaseRegion(), insertBefore);
    sw.erase();
    return success();
  }

  // General form: fall / done flags.
  auto flag = [&](StringRef name) {
    Value f = b.createAlloca(loc, b.getPointerTo(b.getBoolTy()), name,
                             b.getI64IntegerAttr(1));
    b.createStore(loc, b.getFalse(loc), f);
    return f;
  };
  b.setInsertionPoint(sw);
  Value fall = flag("tuda.switch.fall");
  Value done = flag("tuda.switch.done");
  for (cir::CaseOp c : cases) {
    b.setInsertionPoint(sw);
    Value enter = b.createOr(loc, b.createLoad(loc, fall), condOf(c));
    enter = b.createAnd(loc, enter, b.createNot(loc, b.createLoad(loc, done)));
    auto ifOp = cir::IfOp::create(b, loc, enter, /*withElseRegion=*/false);
    Block &blk = c.getCaseRegion().front();
    // Breaks that leave this switch: done = true, skip the rest.
    SmallVector<cir::BreakOp> brks;
    c.walk([&](cir::BreakOp brk) {
      if (breakTarget(brk) == sw.getOperation())
        brks.push_back(brk);
    });
    for (cir::BreakOp brk : brks) {
      Location bl = brk.getLoc();
      Block *bb = brk->getBlock();
      if (brk->getNextNode())
        return brk.emitError("unreachable code after 'break'");
      b.setInsertionPoint(brk);
      b.createStore(bl, b.getTrue(bl), done);
      bool top = bb == &blk;
      if (!top)
        cir::YieldOp::create(b, bl);
      Operation *op = bb->getParentOp();
      brk.erase();
      while (!top && op != c.getOperation()) {
        Operation *parent = op->getParentOp();
        guardFrom(op->getBlock(), std::next(Block::iterator(op)), done,
                  op->getLoc());
        op = parent;
      }
    }
    Operation *yield = ifOp.getThenRegion().front().getTerminator();
    b.setInsertionPoint(yield);
    Operation *setFall = b.createStore(loc, b.getTrue(loc), fall);
    spliceCaseBody(c.getCaseRegion(), setFall);
    // A case that ends in continue, return or goto never falls through.
    if (Operation *prev = setFall->getPrevNode();
        prev && isa<cir::ContinueOp, cir::ReturnOp, cir::GotoOp>(prev)) {
      setFall->erase();
      dropYieldAfterJump(prev);
    }
  }
  sw.erase();
  return success();
}

LogicalResult lowerSwitches(cir::FuncOp f) {
  SmallVector<cir::SwitchOp> sws;
  f.walk([&](cir::SwitchOp sw) { sws.push_back(sw); }); // inner first
  for (cir::SwitchOp sw : sws)
    if (failed(lowerSwitch(sw)))
      return failure();
  return success();
}

// A jump that skips forward to a marker in region `target` (merged into one
// block): goto, a forward cir.br, or an early return.
struct ForwardJump {
  Operation *jump;   // cir.goto / cir.br / cir.return
  Region *target;
  Operation *marker; // first op that runs again (in target's block)
  std::string flagName;
};

// Adds `&& !flag` to the condition of `loop` and skips its step.
void addLoopExit(Operation *loop, Value flag) {
  Region *cond = nullptr;
  if (auto w = dyn_cast<cir::WhileOp>(loop))
    cond = &w.getCond();
  else if (auto d = dyn_cast<cir::DoWhileOp>(loop))
    cond = &d.getCond();
  else
    cond = &cast<cir::ForOp>(loop).getCond();
  auto c = cast<cir::ConditionOp>(cond->front().getTerminator());
  cir::CIRBaseBuilderTy b(*loop->getContext());
  b.setInsertionPoint(c);
  Location loc = c.getLoc();
  Value notSet = b.createNot(loc, b.createLoad(loc, flag));
  Value nc = b.createAnd(loc, c.getCondition(), notSet);
  c->setOperand(0, nc);
  if (auto f = dyn_cast<cir::ForOp>(loop); f && !f.getStep().empty()) {
    Block &step = f.getStep().front();
    guardFrom(&step, step.begin(), flag, loc);
  }
}

// The labels of `f` (after its regions are merged into single blocks).
llvm::StringMap<Operation *> collectLabels(cir::FuncOp f) {
  llvm::StringMap<Operation *> labels;
  f.walk([&](cir::LabelOp l) { labels[l.getLabel()] = l; });
  return labels;
}

// A bool local `name` declared at the top of `f`, initially false.
Value newEntryFlag(cir::CIRBaseBuilderTy &b, cir::FuncOp f, StringRef name,
                   Location loc) {
  Block &entry = f.getBody().front();
  b.setInsertionPointToStart(&entry);
  Value flag = b.createAlloca(loc, b.getPointerTo(b.getBoolTy()), name,
                              b.getI64IntegerAttr(1));
  b.setInsertionPointAfter(flag.getDefiningOp());
  b.createStore(loc, b.getFalse(loc), flag);
  return flag;
}

// The flag `into` is set: control enters `p` (and the statements nested in it)
// straight at `label`. Every statement in front of the path to the label is
// skipped, an if whose branch holds the label is taken (the other branch is
// not), a while / for loop holding it is entered whatever its condition says.
// The label clears the flag.
LogicalResult enterNested(Operation *p, Operation *label, Value into) {
  cir::CIRBaseBuilderTy b(*p->getContext());
  Operation *cur = p;
  while (cur != label) {
    Region *r = nullptr;
    for (Region &rr : cur->getRegions())
      if (rr.isAncestor(label->getParentRegion()))
        r = &rr;
    if (!r || !r->hasOneBlock())
      return label->emitError("internal: label not nested in its statement");
    Location loc = cur->getLoc();
    if (auto ifOp = dyn_cast<cir::IfOp>(cur)) {
      b.setInsertionPoint(ifOp);
      Value set = b.createLoad(loc, into);
      Value c = ifOp.getCondition();
      ifOp->setOperand(0, r == &ifOp.getThenRegion()
                              ? b.createOr(loc, c, set)
                              : b.createAnd(loc, c, b.createNot(loc, set)));
    } else if (isa<cir::WhileOp, cir::ForOp>(cur) && r == &loopBody(cur)) {
      Region &condR = isa<cir::WhileOp>(cur)
                          ? cast<cir::WhileOp>(cur).getCond()
                          : cast<cir::ForOp>(cur).getCond();
      auto c = cast<cir::ConditionOp>(condR.front().getTerminator());
      b.setInsertionPoint(c);
      c->setOperand(0, b.createOr(c.getLoc(), c.getCondition(),
                                  b.createLoad(c.getLoc(), into)));
    } else if (!isa<cir::ScopeOp>(cur) &&
               !(isa<cir::DoWhileOp>(cur) && r == &loopBody(cur))) {
      return label->emitError("a goto into this '")
             << cur->getName() << "' is not supported in TPU kernels";
    }
    Block &blk = r->front();
    Operation *next = blk.findAncestorOpInBlock(*label);
    // Skip the statements in front; the ops that compute values `next` uses
    // (its condition) still run. Allocas and labels stay unguarded anyway,
    // and a constant used further on moves down to the first op that runs.
    auto isConst = [](Operation &op) {
      return op.getNumOperands() == 0 && op.getNumRegions() == 0 &&
             op.getNumResults() == 1 && isMemoryEffectFree(&op);
    };
    auto usedFrom = [&](Operation &op, Operation *from) {
      return llvm::any_of(op.getUsers(), [&](Operation *u) {
        Operation *a = blk.findAncestorOpInBlock(*u);
        return a && (a == from || from->isBeforeInBlock(a));
      });
    };
    Operation *stop = next;
    for (bool moved = true; moved;) {
      moved = false;
      for (Operation &op : llvm::make_range(blk.begin(), Block::iterator(stop)))
        if (!keepUnguarded(op) && !isConst(op) && usedFrom(op, stop)) {
          stop = &op;
          moved = true;
          break;
        }
    }
    SmallVector<Operation *> consts;
    for (Operation &op : llvm::make_range(blk.begin(), Block::iterator(stop)))
      if (isConst(op) && usedFrom(op, stop))
        consts.push_back(&op);
    Operation *first = nullptr;
    for (Operation *c : consts) {
      // A copy right in front of `stop` for the uses from there on (the
      // ones in front, which get guarded, keep the original).
      b.setInsertionPoint(stop);
      Operation *copy = b.clone(*c);
      c->getResult(0).replaceUsesWithIf(copy->getResult(0), [&](OpOperand &u) {
        Operation *a = blk.findAncestorOpInBlock(*u.getOwner());
        return a && a != copy && (a == stop || stop->isBeforeInBlock(a));
      });
      if (c->use_empty())
        c->erase();
      if (!first)
        first = copy;
    }
    if (first)
      stop = first;
    guardRange(&blk, blk.begin(), Block::iterator(stop), {into}, loc);
    cur = next;
  }
  b.setInsertionPointAfter(label);
  b.createStore(label->getLoc(), b.getFalse(label->getLoc()), into);
  return success();
}

// The first of the ops right in front of `p` that only compute its operands
// (the loads and compares of an if's or switch's condition): a label put in
// front of P goes in front of them, so that a jump back to it computes the
// condition again and a guard never splits the condition from P.
Operation *conditionStart(Operation *p) {
  Operation *start = p;
  while (Operation *q = start->getPrevNode()) {
    if (q->getNumRegions() || q->getNumResults() == 0 ||
        isa<cir::LabelOp, cir::AllocaOp>(q))
      break;
    bool local = llvm::all_of(q->getUsers(), [&](Operation *u) {
      Operation *a = p->getBlock()->findAncestorOpInBlock(*u);
      return a && (a == p || start->isBeforeInBlock(a) || a == start);
    });
    if (!local)
      break;
    start = q;
  }
  return start;
}

// goto L where L sits in a block nested inside a statement P that does not
// hold the goto's block: the goto sets a flag `into` and jumps to a new label
// right in front of P (forward, or backward when the goto comes after P or
// is inside P); P is then entered straight at L (enterNested).
LogicalResult rewriteGotosIntoBlocks(cir::FuncOp f, bool &changed) {
  cir::CIRBaseBuilderTy b(*f.getContext());
  llvm::StringMap<Operation *> labels = collectLabels(f);
  llvm::StringMap<Value> intoFlags;
  llvm::DenseMap<Operation *, std::string> entryLabel; // P -> label before P
  llvm::DenseSet<std::pair<Operation *, Operation *>> entered; // (P, label)
  SmallVector<cir::GotoOp> gotos;
  f.walk([&](cir::GotoOp g) { gotos.push_back(g); });
  for (cir::GotoOp g : gotos) {
    auto it = labels.find(g.getLabel());
    if (it == labels.end())
      return g.emitError("goto to an unknown label");
    Operation *lab = it->second;
    Region *rl = lab->getParentRegion();
    if (rl->isAncestor(g->getParentRegion()))
      continue;
    Region *rc = rl;
    while (rc && !rc->isAncestor(g->getParentRegion()))
      rc = rc->getParentRegion();
    if (!rc || !rc->hasOneBlock())
      return g.emitError("internal: no common block for goto and label");
    Block &cb = rc->front();
    Operation *p = cb.findAncestorOpInBlock(*lab);
    // A goto inside P itself (e.g. from one branch of an if into the other)
    // becomes a backward goto to the label in front of P.
    std::string name = ("tuda.into." + g.getLabel()).str();
    Value &into = intoFlags[name];
    if (!into)
      into = newEntryFlag(b, f, name, f.getLoc());
    // The label goes in front of P before enterNested adds the test of the
    // flag to P's condition: a goto back to the label must test it again.
    auto [eit, isNew] = entryLabel.try_emplace(p);
    if (isNew) {
      eit->second = ("tuda.enter." + g.getLabel() + "." +
                     std::to_string(entryLabel.size()))
                        .str();
      b.setInsertionPoint(conditionStart(p));
      cir::LabelOp::create(b, p->getLoc(), eit->second);
    }
    if (entered.insert({p, lab}).second && failed(enterNested(p, lab, into)))
      return failure();
    b.setInsertionPoint(g);
    b.createStore(g.getLoc(), b.getTrue(g.getLoc()), into);
    g.setLabel(eit->second);
    changed = true;
  }
  return success();
}

// L: ... goto L (the goto after L, in its block or nested in a later
// statement) -> a do-while loop over the statements from L to the last such
// goto: do { again = false; ...; if (c) { again = true; goto end; } ...;
// end: } while (again); the goto end is then an ordinary forward jump.
LogicalResult loopBackwardGotos(cir::FuncOp f, bool &changed) {
  cir::CIRBaseBuilderTy b(*f.getContext());
  llvm::StringMap<Operation *> labels = collectLabels(f);
  llvm::MapVector<Operation *, SmallVector<cir::GotoOp>> back;
  f.walk([&](cir::GotoOp g) {
    auto it = labels.find(g.getLabel());
    if (it == labels.end())
      return;
    Operation *lab = it->second;
    Region *rl = lab->getParentRegion();
    if (!rl->isAncestor(g->getParentRegion()))
      return;
    Operation *gp = lab->getBlock()->findAncestorOpInBlock(*g);
    if (gp && lab->isBeforeInBlock(gp))
      back[lab].push_back(g);
  });
  for (auto &[lab, gotos] : back) {
    Block *blk = lab->getBlock();
    Operation *last = nullptr;
    for (cir::GotoOp g : gotos) {
      Operation *gp = blk->findAncestorOpInBlock(*g);
      if (!gp)
        return g.emitError("internal: goto left its label's block");
      if (!last || last->isBeforeInBlock(gp))
        last = gp;
    }
    Location loc = lab->getLoc();
    StringRef name = cast<cir::LabelOp>(lab).getLabel();
    Value again = newEntryFlag(b, f, ("tuda.again." + name).str(), loc);
    std::string endName = ("tuda.loop_end." + name).str();
    // The statements to repeat; their locals stay in front of the loop.
    SmallVector<Operation *> range;
    for (Operation *op = lab->getNextNode();; op = op->getNextNode()) {
      range.push_back(op);
      if (op == last)
        break;
    }
    // A break or continue in the range that leaves a loop around the label
    // would bind to the new loop: make it a forward goto to a label at the
    // end of that loop's body (continue) or after the loop (break).
    {
      llvm::DenseMap<Operation *, std::string> contLabel, brkLabel;
      auto freshLabel = [&](StringRef prefix) {
        for (unsigned n = 0;; ++n) {
          std::string s = (prefix + Twine(n)).str();
          if (!labels.count(s)) {
            labels[s] = nullptr;
            return s;
          }
        }
      };
      SmallVector<Operation *> jumps;
      for (Operation *op : range)
        op->walk([&](Operation *j) {
          if (isa<cir::BreakOp, cir::ContinueOp>(j))
            jumps.push_back(j);
        });
      for (Operation *j : jumps) {
        Operation *target = nullptr;
        if (isa<cir::BreakOp>(j)) {
          target = breakTarget(j);
        } else {
          for (Operation *p = j->getParentOp(); p; p = p->getParentOp())
            if (isLoopOp(p)) {
              target = p;
              break;
            }
        }
        if (!target || !target->isAncestor(lab))
          continue;
        std::string name;
        if (isa<cir::ContinueOp>(j)) {
          std::string &n = contLabel[target];
          if (n.empty()) {
            n = freshLabel("tuda.cont.");
            Block &tb = loopBody(target).front();
            b.setInsertionPoint(tb.getTerminator());
            cir::LabelOp::create(b, loc, n);
          }
          name = n;
        } else {
          std::string &n = brkLabel[target];
          if (n.empty()) {
            n = freshLabel("tuda.brk.");
            b.setInsertionPointAfter(target);
            cir::LabelOp::create(b, loc, n);
          }
          name = n;
        }
        b.setInsertionPoint(j);
        cir::GotoOp::create(b, j->getLoc(), name);
        j->erase();
      }
    }
    bool endsBlock = last == &blk->back();
    b.setInsertionPointAfter(lab);
    auto loop = b.createDoWhile(
        loc,
        /*condBuilder=*/
        [&](OpBuilder &ob, Location l) {
          cir::CIRBaseBuilderTy cb(ob);
          cb.createCondition(cb.createLoad(l, again));
        },
        /*bodyBuilder=*/
        [&](OpBuilder &ob, Location l) { cir::YieldOp::create(ob, l); });
    Block &body = loop.getBody().front();
    Operation *yield = body.getTerminator();
    b.setInsertionPoint(yield);
    b.createStore(loc, b.getFalse(loc), again);
    for (Operation *op : range) {
      if (isa<cir::AllocaOp>(op))
        op->moveBefore(loop);
      else
        op->moveBefore(yield);
    }
    b.setInsertionPoint(yield);
    cir::LabelOp::create(b, loc, endName);
    for (Operation *op : range)
      for (Value v : op->getResults())
        for (Operation *u : v.getUsers())
          if (!loop->isAncestor(u) && !isa<cir::AllocaOp>(op))
            return op->emitError("internal: a value defined inside the "
                                 "goto loop is used after it");
    if (endsBlock) {
      // The block ended with the goto; it now falls off the loop.
      b.setInsertionPointToEnd(blk);
      if (isa<cir::FuncOp>(blk->getParentOp()))
        return lab->emitError("internal: function ends with a goto");
      cir::YieldOp::create(b, loc);
    }
    for (cir::GotoOp g : gotos) {
      b.setInsertionPoint(g);
      b.createStore(g.getLoc(), b.getTrue(g.getLoc()), again);
      g.setLabel(endName);
    }
    // Later labels may have moved into the loop: collect again.
    changed = true;
    return success();
  }
  return success();
}

LogicalResult eliminateGotosAndReturns(cir::FuncOp f) {
  Region &body = f.getBody();
  if (body.empty())
    return success();
  bool anyLabel = false, anyNested = false;
  f.walk([&](Operation *op) {
    if (isa<cir::LabelOp, cir::GotoOp>(op))
      anyLabel = true;
    if (isa<cir::ReturnOp>(op) && op->getParentRegion() != &body)
      anyNested = true;
  });
  if (!anyLabel && !anyNested && body.hasOneBlock())
    return success();

  cir::CIRBaseBuilderTy b(*f.getContext());
  Location loc = f.getLoc();
  SmallVector<ForwardJump> jumps;

  // The function ends with one return; any other return jumps to it.
  Block &lastBlock = body.back();
  auto finalRet = dyn_cast<cir::ReturnOp>(lastBlock.getTerminator());
  if (!finalRet)
    return f.emitError("the function must end with a return");
  Operation *retMarker = finalRet;
  if (finalRet.getNumOperands()) {
    auto ld = finalRet.getOperand(0).getDefiningOp<cir::LoadOp>();
    if (!ld || ld->getNextNode() != finalRet)
      return finalRet.emitError("internal: unexpected return form");
    retMarker = ld;
  }

  // Merge the blocks of every multi-block region into its first block,
  // turning block terminators into jumps.
  llvm::StringMap<std::pair<Region *, Operation *>> labels;
  SmallVector<Operation *> markers;
  SmallVector<Region *> regions;
  f->walk([&](Operation *op) {
    for (Region &r : op->getRegions())
      if (!r.empty())
        regions.push_back(&r);
  });
  for (Region *r : regions) {
    for (Block &blk : *r)
      for (Operation &op : blk)
        if (auto l = dyn_cast<cir::LabelOp>(op))
          labels[l.getLabel()] = {r, &op};
    if (r->hasOneBlock())
      continue;
    SmallVector<Block *> blocks;
    for (Block &blk : *r)
      blocks.push_back(&blk);
    llvm::DenseMap<Block *, Operation *> markerOf;
    for (Block *blk : llvm::drop_begin(blocks)) {
      if (blk->getNumArguments())
        return f.emitError("unsupported control flow (block arguments)");
      b.setInsertionPointToStart(blk);
      // A marker that stays until guards are placed (erased below).
      markerOf[blk] = b.getFalse(loc);
      markers.push_back(markerOf[blk]);
    }
    for (auto [i, blk] : llvm::enumerate(blocks)) {
      if (i + 1 == blocks.size())
        break;
      Operation *term = blk->getTerminator();
      if (auto br = dyn_cast<cir::BrOp>(term)) {
        Block *dest = br.getDest();
        auto it = llvm::find(blocks, dest);
        size_t di = it - blocks.begin();
        if (it == blocks.end() || di <= i)
          return br.emitError("backward goto (a loop written with goto) is "
                              "not supported in TPU kernels; use a loop");
        if (di == i + 1) {
          br.erase();
          continue;
        }
        jumps.push_back({br, r, markerOf[dest],
                         "tuda.goto." + std::to_string(jumps.size())});
      } else if (!isa<cir::GotoOp, cir::ReturnOp>(term)) {
        return term->emitError("unsupported control flow ('")
               << term->getName() << "')";
      }
    }
    Block *first = blocks.front();
    for (Block *blk : llvm::drop_begin(blocks)) {
      first->getOperations().splice(first->end(), blk->getOperations());
      blk->erase();
    }
  }

  // Gotos into nested blocks, then backward gotos (loops), until only
  // forward gotos to an enclosing block remain.
  for (int iter = 0;; ++iter) {
    if (iter > 64)
      return f.emitError("goto structure too complex for a TPU kernel");
    bool changed = false;
    if (failed(rewriteGotosIntoBlocks(f, changed)))
      return failure();
    if (!changed && failed(loopBackwardGotos(f, changed)))
      return failure();
    if (!changed)
      break;
  }
  labels.clear();
  f.walk([&](cir::LabelOp l) {
    labels[l.getLabel()] = {l->getParentRegion(), l};
  });

  // Gotos and returns.
  WalkResult wr = f.walk([&](Operation *op) {
    if (auto g = dyn_cast<cir::GotoOp>(op)) {
      auto it = labels.find(g.getLabel());
      if (it == labels.end()) {
        g.emitError("goto to an unknown label");
        return WalkResult::interrupt();
      }
      auto [r, lab] = it->second;
      if (!r->isAncestor(g->getParentRegion())) {
        g.emitError("goto into a nested block is not supported in TPU "
                    "kernels");
        return WalkResult::interrupt();
      }
      jumps.push_back({g, r, lab, ("tuda.goto." + g.getLabel()).str()});
    } else if (auto ret = dyn_cast<cir::ReturnOp>(op)) {
      if (ret != finalRet)
        jumps.push_back({ret, &body, retMarker, "tuda.return"});
    }
    return WalkResult::advance();
  });
  if (wr.wasInterrupted())
    return failure();

  Block &entry = body.front();
  llvm::StringMap<Value> flags;
  llvm::DenseSet<std::pair<Operation *, Value>> loopExits;
  // Top-level ranges to guard: (first op after the jump's ancestor, marker).
  struct Range {
    Region *region;
    Operation *from; // the jump's top-level ancestor (exclusive)
    Operation *to;   // marker (exclusive)
    Value flag;
  };
  SmallVector<Range> ranges;
  for (ForwardJump &j : jumps) {
    Value &flag = flags[j.flagName];
    if (!flag) {
      b.setInsertionPointToStart(&entry);
      flag = b.createAlloca(loc, b.getPointerTo(b.getBoolTy()), j.flagName,
                            b.getI64IntegerAttr(1));
      // Reset each time the target block runs (a loop body).
      Block &tb = j.target->front();
      if (&tb == &entry)
        b.setInsertionPointAfter(flag.getDefiningOp());
      else
        b.setInsertionPointToStart(&tb);
      b.createStore(loc, b.getFalse(loc), flag);
    }
    Location jl = j.jump->getLoc();
    Block *jb = j.jump->getBlock();
    bool topLevel = jb->getParent() == j.target;
    b.setInsertionPoint(j.jump);
    Operation *store = b.createStore(jl, b.getTrue(jl), flag);
    if (!topLevel) {
      dropYieldAfterJump(j.jump);
      if (j.jump->getNextNode())
        return j.jump->emitError("unreachable code after the jump");
      cir::YieldOp::create(b, jl);
    }
    // The returned value is already in the return slot.
    SmallVector<Value> operands(j.jump->getOperands());
    j.jump->erase();
    for (Value v : operands)
      if (Operation *d = v.getDefiningOp(); d && d->use_empty() &&
                                            isa<cir::LoadOp>(d))
        d->erase();
    Operation *cur = store;
    while (cur->getParentRegion() != j.target) {
      guardFrom(cur->getBlock(), std::next(Block::iterator(cur)), flag,
                cur->getLoc());
      Operation *parent = cur->getParentOp();
      if (isLoopOp(parent) && loopExits.insert({parent, flag}).second)
        addLoopExit(parent, flag);
      cur = parent;
    }
    if (j.marker->getBlock() != cur->getBlock() ||
        !cur->isBeforeInBlock(j.marker))
      return store->emitError("backward goto (a loop written with goto) is "
                              "not supported in TPU kernels; use a loop");
    ranges.push_back({j.target, cur, j.marker, flag});
  }

  // Guard the skipped top-level ops: each op under the flags of the ranges
  // covering it, consecutive ops with the same flags share one guard.
  llvm::SetVector<Region *> targets;
  for (Range &r : ranges)
    targets.insert(r.region);
  for (Region *r : targets) {
    Block &blk = r->front();
    SmallVector<Operation *> ops;
    for (Operation &op : blk)
      ops.push_back(&op);
    llvm::DenseMap<Operation *, unsigned> pos;
    for (auto [i, op] : llvm::enumerate(ops))
      pos[op] = i;
    auto coverOf = [&](Operation *op) {
      SmallVector<Value> c;
      if (op->hasTrait<OpTrait::IsTerminator>() || op == retMarker)
        return c;
      for (Range &rg : ranges)
        if (rg.region == r && pos[rg.from] < pos[op] && pos[op] < pos[rg.to] &&
            !llvm::is_contained(c, rg.flag))
          c.push_back(rg.flag);
      return c;
    };
    // An op that holds a jump may set a flag; the ops after it need a new
    // guard that tests the flag again.
    llvm::DenseSet<Operation *> jumpers;
    for (Range &rg : ranges)
      if (rg.region == r)
        jumpers.insert(rg.from);
    // Allocas stay where they are (mem2reg needs them at the top).
    size_t i = 0;
    while (i < ops.size()) {
      SmallVector<Value> c = coverOf(ops[i]);
      if (c.empty() || isa<cir::AllocaOp>(ops[i])) {
        ++i;
        continue;
      }
      size_t e = i + 1;
      while (e < ops.size() && !isa<cir::AllocaOp>(ops[e]) &&
             !jumpers.contains(ops[e - 1]) && coverOf(ops[e]) == c)
        ++e;
      guardRange(&blk, Block::iterator(ops[i]),
                 e < ops.size() ? Block::iterator(ops[e]) : blk.end(), c,
                 ops[i]->getLoc());
      i = e;
    }
  }

  // Drop labels and block markers.
  SmallVector<Operation *> dead(markers);
  f.walk([&](cir::LabelOp l) { dead.push_back(l); });
  for (Operation *op : dead)
    op->erase();
  return success();
}

LogicalResult convertIf(cir::IfOp ifOp) {
  OpBuilder b(ifOp);
  Location loc = ifOp.getLoc();
  Value c = castTo(b, loc, b.getI1Type(), ifOp.getCondition());
  bool hasElse = !ifOp.getElseRegion().empty();
  auto sIf = scf::IfOp::create(b, loc, TypeRange{}, c, hasElse);
  if (failed(spliceRegionBody(ifOp.getThenRegion(),
                              sIf.thenBlock()->getTerminator(), ifOp)))
    return failure();
  if (hasElse && failed(spliceRegionBody(ifOp.getElseRegion(),
                                         sIf.elseBlock()->getTerminator(),
                                         ifOp)))
    return failure();
  ifOp.erase();
  return success();
}

// A ternary arm that is safe to evaluate when the condition says not to: one
// block of side-effect-free scalar ops (arithmetic, comparisons, casts,
// constants) ending in its yield. Integer division and remainder are left
// out (a zero divisor the condition guards against would trap).
bool isSpeculatableArm(Region &r) {
  if (!r.hasOneBlock())
    return false;
  for (Operation &op : r.front()) {
    if (isa<cir::YieldOp>(op))
      continue;
    if (op.getNumRegions() != 0 || isa<cir::DivOp, cir::RemOp>(op))
      return false;
    if (!isa<cir::CastOp, cir::CmpOp, cir::FCmpOp>(op) &&
        !isMemoryEffectFree(&op))
      return false;
    for (Type t : op.getResultTypes())
      if (isa<cir::VectorType, cir::PointerType, cir::RecordType>(t))
        return false;
  }
  return true;
}

// `c ? a : b` whose arms are only scalar arithmetic -> the arms hoisted in
// front, then cir.select (Pallas computes both sides of jnp.where / lax.select
// and selects; Mosaic: arith.select). Other non-trivial arms -> scf.if with
// one result.
LogicalResult convertTernary(cir::TernaryOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  if (op->getNumResults() == 1 && isSpeculatableArm(op.getTrueRegion()) &&
      isSpeculatableArm(op.getFalseRegion())) {
    SmallVector<Value, 2> arms;
    for (Region *r : {&op.getTrueRegion(), &op.getFalseRegion()}) {
      Block &blk = r->front();
      auto y = cast<cir::YieldOp>(blk.getTerminator());
      if (y->getNumOperands() != 1)
        return op.emitError("ternary arm must yield one value");
      arms.push_back(y->getOperand(0));
      for (Operation &inner : llvm::make_early_inc_range(blk.without_terminator()))
        inner.moveBefore(op);
    }
    Value sel = cir::SelectOp::create(b, loc, op.getCond(), arms[0], arms[1]);
    op->replaceAllUsesWith(ValueRange{sel});
    op.erase();
    return success();
  }
  Value c = castTo(b, loc, b.getI1Type(), op.getCond());
  auto sIf = scf::IfOp::create(b, loc, op->getResultTypes(), c,
                               /*withElseRegion=*/true);
  for (auto [from, to] : {std::pair(&op.getTrueRegion(), &sIf.getThenRegion()),
                          std::pair(&op.getFalseRegion(), &sIf.getElseRegion())}) {
    if (to->empty())
      to->emplaceBlock();
    SmallVector<Value> yielded;
    Block &dst = to->front();
    // Splice before a placeholder, then build the scf.yield.
    OpBuilder tb = OpBuilder::atBlockEnd(&dst);
    auto ph = arith::ConstantOp::create(tb, loc, tb.getBoolAttr(false));
    if (failed(spliceRegionBody(*from, ph, op, &yielded)))
      return failure();
    tb.setInsertionPoint(ph);
    scf::YieldOp::create(tb, loc, yielded);
    ph.erase();
  }
  op->replaceAllUsesWith(sIf->getResults());
  op.erase();
  return success();
}

// break / continue -> flags, blocks inlined into their parent.
LogicalResult flattenBlocks(cir::FuncOp func, LoopFlags &breakFlags) {
  WalkResult wr = func.walk([&](Operation *op) {
    if (isa<cir::SwitchOp, cir::GotoOp, cir::TryOp>(op)) {
      op->emitError("'") << op->getName()
                         << "' is not supported in TPU kernels (use if/else "
                            "and loops)";
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (wr.wasInterrupted())
    return failure();
  if (failed(eliminateJumps(func, breakFlags)))
    return failure();
  return inlineScopes(func);
}

// The remaining cir loops and branches -> scf.
LogicalResult convertControlFlow(cir::FuncOp func,
                                 const LoopFlags &breakFlags) {
  SmallVector<Operation *> ops;
  func.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (isa<cir::ForOp, cir::WhileOp, cir::DoWhileOp, cir::IfOp,
            cir::TernaryOp>(op))
      ops.push_back(op);
  });
  for (Operation *op : ops) {
    LogicalResult r = success();
    if (auto f = dyn_cast<cir::ForOp>(op)) {
      Value brk = breakFlags.lookup(op);
      bool notCanonical = brk != nullptr;
      if (!notCanonical)
        r = convertFor(f, notCanonical);
      if (notCanonical)
        r = convertLoopToWhile(op, brk);
    } else if (isa<cir::WhileOp, cir::DoWhileOp>(op)) {
      r = convertLoopToWhile(op, breakFlags.lookup(op));
    } else if (auto i = dyn_cast<cir::IfOp>(op)) {
      r = convertIf(i);
    } else {
      r = convertTernary(cast<cir::TernaryOp>(op));
    }
    if (failed(r))
      return failure();
  }
  return success();
}

// mem2reg also routes temporaries (e.g. by-value VmemRef copies made inside a
// loop body) through scf.for iter_args seeded with #cir.undef. Drop carried
// values nobody reads and results nobody uses, then dead ops, to a fixpoint.
bool pruneDeadForCarried(scf::ForOp forOp) {
  auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
  llvm::BitVector drop(forOp.getNumResults());
  for (unsigned i = 0, e = forOp.getNumResults(); i < e; ++i) {
    BlockArgument arg = forOp.getRegionIterArg(i);
    bool argDead = llvm::all_of(arg.getUsers(), [&](Operation *u) {
      return u == yield.getOperation() &&
             llvm::all_of(llvm::enumerate(yield.getOperands()),
                          [&](auto it) {
                            return it.value() != arg || it.index() == i;
                          });
    });
    if (argDead && forOp.getResult(i).use_empty())
      drop.set(i);
  }
  if (drop.none())
    return false;
  SmallVector<Value> inits, yields;
  for (unsigned i = 0, e = forOp.getNumResults(); i < e; ++i)
    if (!drop.test(i)) {
      inits.push_back(forOp.getInitArgs()[i]);
      yields.push_back(yield.getOperand(i));
    }
  OpBuilder b(forOp);
  auto newFor = scf::ForOp::create(b, forOp.getLoc(), forOp.getLowerBound(),
                                   forOp.getUpperBound(), forOp.getStep(),
                                   inits);
  newFor->setAttrs(forOp->getAttrs());
  newFor.getRegion().getBlocks().clear();
  newFor.getRegion().takeBody(forOp.getRegion());
  Block *body = newFor.getBody();
  OpBuilder yb(yield);
  scf::YieldOp::create(yb, yield.getLoc(), yields);
  yield.erase();
  llvm::BitVector argDrop(body->getNumArguments());
  for (unsigned i : drop.set_bits())
    argDrop.set(i + 1); // skip the induction variable
  body->eraseArguments(argDrop);
  unsigned j = 0;
  for (unsigned i = 0, e = forOp.getNumResults(); i < e; ++i)
    if (!drop.test(i))
      forOp.getResult(i).replaceAllUsesWith(newFor.getResult(j++));
  forOp.erase();
  return true;
}

// Same for scf.while: carried value i is dead when its result is unused, the
// before-region argument only feeds scf.condition operand i and the
// after-region argument only feeds scf.yield operand i.
bool pruneDeadWhileCarried(scf::WhileOp w) {
  Block &before = w.getBefore().front(), &after = w.getAfter().front();
  auto cond = cast<scf::ConditionOp>(before.getTerminator());
  auto yield = cast<scf::YieldOp>(after.getTerminator());
  unsigned n = w.getNumResults();
  if (before.getNumArguments() != n || after.getNumArguments() != n ||
      w.getInits().size() != n)
    return false;
  auto onlyFeeds = [](Value arg, Operation *term, unsigned i) {
    return llvm::all_of(arg.getUses(), [&](OpOperand &use) {
      if (use.getOwner() != term)
        return false;
      unsigned idx = use.getOperandNumber();
      if (isa<scf::ConditionOp>(term))
        --idx; // operand 0 is the condition itself
      return idx == i;
    });
  };
  llvm::BitVector drop(n);
  for (unsigned i = 0; i < n; ++i)
    if (w.getResult(i).use_empty() &&
        onlyFeeds(before.getArgument(i), cond, i) &&
        onlyFeeds(after.getArgument(i), yield, i))
      drop.set(i);
  if (drop.none())
    return false;
  SmallVector<Value> inits, condArgs, yields;
  SmallVector<Type> types;
  for (unsigned i = 0; i < n; ++i)
    if (!drop.test(i)) {
      inits.push_back(w.getInits()[i]);
      condArgs.push_back(cond.getArgs()[i]);
      yields.push_back(yield.getOperand(i));
      types.push_back(w.getResult(i).getType());
    }
  OpBuilder cb(cond);
  scf::ConditionOp::create(cb, cond.getLoc(), cond.getCondition(), condArgs);
  cond.erase();
  OpBuilder yb(yield);
  scf::YieldOp::create(yb, yield.getLoc(), yields);
  yield.erase();
  before.eraseArguments(drop);
  after.eraseArguments(drop);
  OpBuilder b(w);
  auto nw = scf::WhileOp::create(b, w.getLoc(), types, inits);
  nw->setAttrs(w->getAttrs());
  nw.getBefore().takeBody(w.getBefore());
  nw.getAfter().takeBody(w.getAfter());
  unsigned j = 0;
  for (unsigned i = 0; i < n; ++i)
    if (!drop.test(i))
      w.getResult(i).replaceAllUsesWith(nw.getResult(j++));
  w.erase();
  return true;
}

bool pruneDeadIfResults(scf::IfOp ifOp) {
  llvm::BitVector drop(ifOp.getNumResults());
  for (unsigned i = 0, e = ifOp.getNumResults(); i < e; ++i)
    if (ifOp.getResult(i).use_empty())
      drop.set(i);
  if (drop.none())
    return false;
  SmallVector<Type> types;
  for (unsigned i = 0, e = ifOp.getNumResults(); i < e; ++i)
    if (!drop.test(i))
      types.push_back(ifOp.getResult(i).getType());
  OpBuilder b(ifOp);
  auto newIf = scf::IfOp::create(b, ifOp.getLoc(), types, ifOp.getCondition(),
                                 /*withElseRegion=*/false);
  for (auto [from, to] : {std::pair(&ifOp.getThenRegion(),
                                    &newIf.getThenRegion()),
                          std::pair(&ifOp.getElseRegion(),
                                    &newIf.getElseRegion())}) {
    to->getBlocks().clear();
    to->takeBody(*from);
    if (to->empty())
      continue;
    auto y = cast<scf::YieldOp>(to->front().getTerminator());
    SmallVector<Value> kept;
    for (unsigned i = 0, e = y.getNumOperands(); i < e; ++i)
      if (!drop.test(i))
        kept.push_back(y.getOperand(i));
    y->setOperands(kept);
  }
  unsigned j = 0;
  for (unsigned i = 0, e = ifOp.getNumResults(); i < e; ++i)
    if (!drop.test(i))
      ifOp.getResult(i).replaceAllUsesWith(newIf.getResult(j++));
  ifOp.erase();
  return true;
}

bool pruneDeadExecuteRegionResults(scf::ExecuteRegionOp op) {
  llvm::BitVector drop(op.getNumResults());
  for (unsigned i = 0, e = op.getNumResults(); i < e; ++i)
    if (op.getResult(i).use_empty())
      drop.set(i);
  if (drop.none())
    return false;
  SmallVector<Type> types;
  for (unsigned i = 0, e = op.getNumResults(); i < e; ++i)
    if (!drop.test(i))
      types.push_back(op.getResult(i).getType());
  OpBuilder b(op);
  auto newOp = scf::ExecuteRegionOp::create(b, op.getLoc(), types);
  newOp->setAttrs(op->getAttrs());
  newOp.getRegion().takeBody(op.getRegion());
  for (Block &blk : newOp.getRegion())
    if (auto y = dyn_cast<scf::YieldOp>(blk.getTerminator())) {
      SmallVector<Value> kept;
      for (unsigned i = 0, e = y.getNumOperands(); i < e; ++i)
        if (!drop.test(i))
          kept.push_back(y.getOperand(i));
      y->setOperands(kept);
    }
  unsigned j = 0;
  for (unsigned i = 0, e = op.getNumResults(); i < e; ++i)
    if (!drop.test(i))
      op.getResult(i).replaceAllUsesWith(newOp.getResult(j++));
  op.erase();
  return true;
}

void pruneDeadCarriedValues(Operation *func) {
  for (bool changed = true; changed;) {
    changed = false;
    SmallVector<Operation *> ops;
    func->walk([&](Operation *op) {
      if (isa<scf::ForOp, scf::WhileOp, scf::IfOp, scf::ExecuteRegionOp>(op))
        ops.push_back(op);
    });
    for (Operation *op : ops) {
      if (auto f = dyn_cast<scf::ForOp>(op))
        changed |= pruneDeadForCarried(f);
      else if (auto w = dyn_cast<scf::WhileOp>(op))
        changed |= pruneDeadWhileCarried(w);
      else if (auto er = dyn_cast<scf::ExecuteRegionOp>(op))
        changed |= pruneDeadExecuteRegionResults(er);
      else
        changed |= pruneDeadIfResults(cast<scf::IfOp>(op));
    }
    SmallVector<Operation *> dead;
    func->walk<WalkOrder::PostOrder>([&](Operation *op) {
      if (op != func && isOpTriviallyDead(op))
        dead.push_back(op);
    });
    for (Operation *op : dead) {
      op->erase();
      changed = true;
    }
  }
}

// Every scoped_alloc sits directly in a run_scoped region, which allocates
// its buffers first (in source order, as Pallas does) and returns no buffer.
LogicalResult checkRunScoped(cir::FuncOp func) {
  WalkResult wr = func.walk([&](Operation *op) {
    if (isScopedAlloc(*op) && !isRunScoped(op->getParentOp())) {
      op->emitError("tuda::intrin::scoped_alloc must be called by "
                    "tuda::run_scoped (directly inside its body block)");
      return WalkResult::interrupt();
    }
    if (!isRunScoped(op))
      return WalkResult::advance();
    for (Type t : op->getResultTypes())
      if (decodeBlockRef(t)) {
        op->emitError("a tuda::run_scoped buffer must not outlive the "
                      "run_scoped body (it is returned or assigned to a "
                      "variable declared outside it)");
        return WalkResult::interrupt();
      }
    Block &blk = op->getRegion(0).front();
    SmallVector<Operation *> allocs;
    for (Operation &o : blk)
      if (isScopedAlloc(o))
        allocs.push_back(&o);
    for (Operation *a : llvm::reverse(allocs))
      a->moveBefore(&blk.front());
    return WalkResult::advance();
  });
  return failure(wr.wasInterrupted());
}

//===----------------------------------------------------------------------===//
// Index-map functions (tuda::Window<Ref, &fn>)
//===----------------------------------------------------------------------===//

// "fa::kv_map(int, int)" -> "fa::kv_map": drops the last parenthesized group
// (the parameter list; "(anonymous namespace)" stays).
std::string demangledBaseName(StringRef sym) {
  std::string d = llvm::demangle(sym.str());
  StringRef s(d);
  if (!s.ends_with(")"))
    return d;
  int depth = 0;
  for (size_t i = s.size(); i-- > 0;) {
    if (s[i] == ')')
      ++depth;
    else if (s[i] == '(' && --depth == 0)
      return s.take_front(i).str();
  }
  return d;
}

FailureOr<cir::FuncOp> resolveMapFn(ModuleOp module, StringRef name,
                                    cir::FuncOp kernel) {
  name.consume_front("::");
  cir::FuncOp found;
  for (auto f : module.getOps<cir::FuncOp>()) {
    if (f.getBody().empty() || f == kernel)
      continue;
    if (demangledBaseName(f.getSymName()) != name)
      continue;
    if (found)
      return kernel.emitError("index map function '")
             << name << "' is overloaded; give it a unique name";
    found = f;
  }
  if (!found)
    return kernel.emitError("index map function '")
           << name << "' is not in the module (declare it TUDA_INDEX_MAP so "
           << "that the compiler emits it)";
  return found;
}

std::optional<int64_t> constIndex(Value v) {
  if (auto c = v.getDefiningOp<cir::ConstantOp>())
    if (auto i = dyn_cast<cir::IntAttr>(c.getValue()))
      return i.getSInt();
  return std::nullopt;
}

// An index-map function returns a small int vector (tuda::BlockIndex<N>).
// Mosaic transforms return N i32 scalars, so every int-vector local
// (including the return slot) becomes N scalar locals that mem2reg promotes:
// a load becomes cir.vec.create of N loads, a store N stores of the lanes,
// vec.insert / vec.extract with a constant lane pick lanes. The return is
// left as cir.return of a cir.vec.create, which tpu-opt splits.
LogicalResult scalarizeIndexVectors(cir::FuncOp f) {
  cir::CIRBaseBuilderTy b(*f.getContext());
  llvm::DenseMap<Value, SmallVector<Value>> lanesOfSlot;
  SmallVector<cir::AllocaOp> slots;
  f.walk([&](cir::AllocaOp a) {
    auto vt = dyn_cast<cir::VectorType>(a.getAllocaType());
    if (vt && isa<cir::IntType>(vt.getElementType()))
      slots.push_back(a);
  });
  for (cir::AllocaOp a : slots) {
    auto vt = cast<cir::VectorType>(a.getAllocaType());
    b.setInsertionPointAfter(a);
    SmallVector<Value> lanes;
    for (uint64_t i = 0; i < vt.getFixedSize(); ++i)
      lanes.push_back(b.createAlloca(
          a.getLoc(), b.getPointerTo(vt.getElementType()),
          (a.getName() + "." + Twine(i)).str(), b.getI64IntegerAttr(4)));
    lanesOfSlot[a.getResult()] = lanes;
  }
  // Lanes of a vector value, materialized before `at` where needed.
  std::function<FailureOr<SmallVector<Value>>(Value, Operation *)> lanesOf =
      [&](Value v, Operation *at) -> FailureOr<SmallVector<Value>> {
    auto vt = cast<cir::VectorType>(v.getType());
    if (auto c = v.getDefiningOp<cir::VecCreateOp>())
      return SmallVector<Value>(c.getElements());
    if (auto c = v.getDefiningOp<cir::ConstantOp>()) {
      SmallVector<Value> lanes;
      b.setInsertionPoint(at);
      auto cv = dyn_cast<cir::ConstVectorAttr>(c.getValue());
      for (uint64_t i = 0; i < vt.getFixedSize(); ++i) {
        TypedAttr e = cv ? cast<TypedAttr>(cv.getElts()[i])
                         : TypedAttr(cir::IntAttr::get(vt.getElementType(), 0));
        if (!cv && !isa<cir::ZeroAttr, cir::UndefAttr, cir::PoisonAttr>(
                       c.getValue()))
          return failure();
        lanes.push_back(b.getConstant(c.getLoc(), e));
      }
      return lanes;
    }
    return failure();
  };
  auto fail = [&](Operation *op) {
    return op->emitError(
        "unsupported use of a tuda::BlockIndex in an index map function: "
        "build it with {a, b, ...} and read or write single lanes with a "
        "constant index");
  };
  // Loads first, so that every vector value below is a vec.create.
  SmallVector<cir::LoadOp> loads;
  f.walk([&](cir::LoadOp l) {
    if (lanesOfSlot.count(l.getAddr()))
      loads.push_back(l);
  });
  for (cir::LoadOp l : loads) {
    b.setInsertionPoint(l);
    SmallVector<Value> vals;
    for (Value s : lanesOfSlot[l.getAddr()])
      vals.push_back(b.createLoad(l.getLoc(), s));
    auto c = cir::VecCreateOp::create(b, l.getLoc(), l.getType(), vals);
    l.replaceAllUsesWith(c.getResult());
    l.erase();
  }
  // vec.insert / vec.extract with constant lanes, in program order.
  SmallVector<Operation *> vecOps;
  f.walk([&](Operation *op) {
    if (isa<cir::VecInsertOp, cir::VecExtractOp>(op))
      vecOps.push_back(op);
  });
  for (Operation *op : vecOps) {
    if (auto ins = dyn_cast<cir::VecInsertOp>(op)) {
      auto lanes = lanesOf(ins.getVec(), op);
      std::optional<int64_t> i = constIndex(ins.getIndex());
      if (failed(lanes) || !i || *i < 0 || *i >= (int64_t)lanes->size())
        return fail(op);
      (*lanes)[*i] = ins.getValue();
      b.setInsertionPoint(op);
      auto c = cir::VecCreateOp::create(b, op->getLoc(), ins.getType(), *lanes);
      ins.replaceAllUsesWith(c.getResult());
      ins.erase();
    } else if (auto ex = dyn_cast<cir::VecExtractOp>(op)) {
      if (!isa<cir::IntType>(ex.getType()))
        continue;
      auto lanes = lanesOf(ex.getVec(), op);
      std::optional<int64_t> i = constIndex(ex.getIndex());
      if (failed(lanes) || !i || *i < 0 || *i >= (int64_t)lanes->size())
        return fail(op);
      ex.replaceAllUsesWith((*lanes)[*i]);
      ex.erase();
    }
  }
  SmallVector<cir::StoreOp> stores;
  f.walk([&](cir::StoreOp s) {
    if (lanesOfSlot.count(s.getAddr()))
      stores.push_back(s);
  });
  for (cir::StoreOp s : stores) {
    auto lanes = lanesOf(s.getValue(), s);
    if (failed(lanes))
      return fail(s.getValue().getDefiningOp() ? s.getValue().getDefiningOp()
                                               : s.getOperation());
    b.setInsertionPoint(s);
    for (auto [lane, slot] : llvm::zip(*lanes, lanesOfSlot[s.getAddr()]))
      b.createStore(s.getLoc(), lane, slot);
    s.erase();
  }
  for (cir::AllocaOp a : slots) {
    if (!a->use_empty())
      return fail(*a->getUsers().begin());
    a.erase();
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Locals -> SSA values
//===----------------------------------------------------------------------===//

// Whether every local is gone and no buffer reference depends on the path
// (libtpu cannot select between memrefs).
bool allPromoted(cir::FuncOp func) {
  WalkResult wr = func.walk([&](Operation *op) {
    if (isa<cir::GetGlobalOp>(op))
      return WalkResult::interrupt();
    bool isScf = isa<scf::SCFDialect>(op->getDialect());
    auto bad = [&](Type t) {
      if (isa<cir::PointerType, cir::ArrayType>(t))
        return true;
      if (!isa<cir::RecordType>(t))
        return false;
      return !(decodeBlockRef(t) && !isScf && !isa<cir::SelectOp>(op)) &&
             !decodePackedTile(t);
    };
    if (llvm::any_of(op->getResultTypes(), bad))
      return WalkResult::interrupt();
    if (isScf)
      for (Region &r : op->getRegions())
        for (Block &blk : r)
          if (llvm::any_of(blk.getArgumentTypes(), bad))
            return WalkResult::interrupt();
    return WalkResult::advance();
  });
  return !wr.wasInterrupted();
}

// The locals of most kernels are scalars, Tiles and refs that mem2reg
// promotes (plus closures whose captures are stored once). Tries that on a
// copy, quietly: when anything is left, `func` is unchanged.
bool promoteDirectly(cir::FuncOp func, bool isKernel) {
  bool hasGlobals = func.walk([](cir::GetGlobalOp) {
                          return WalkResult::interrupt();
                        }).wasInterrupted();
  if (hasGlobals)
    return false;
  uint64_t thread = llvm::get_threadid();
  ScopedDiagnosticHandler quiet(func.getContext(), [&](Diagnostic &) {
    return success(llvm::get_threadid() == thread);
  });
  OpBuilder b(func);
  auto trial = cast<cir::FuncOp>(b.clone(*func));
  sinkTemporaries(trial);
  promoteAllocas(trial);
  // A RemoteDma inside run_scoped may copy refs captured by the lambda.
  // Promoting those refs exposes the descriptor's own field stores. Each
  // successful forwarding round removes at least one record alloca.
  while (isKernel && forwardClosureFields(trial))
    promoteAllocas(trial);
  LoopFlags breakFlags;
  bool ok = succeeded(flattenBlocks(trial, breakFlags)) &&
            succeeded(convertControlFlow(trial, breakFlags));
  if (ok) {
    promoteAllocas(trial);
    pruneDeadCarriedValues(trial);
    ok = (!isKernel || succeeded(checkRunScoped(trial))) && allPromoted(trial);
  }
  if (ok)
    func.getBody().takeBody(trial.getBody());
  trial.erase();
  return ok;
}

// The general way: structs, arrays, pointers and constant tables too
// (LocalMemory.cpp). Blocks are flattened first, since mem2reg does not
// promote a slot that a cir.scope stores to.
LogicalResult promoteLocals(cir::FuncOp func, bool isKernel) {
  LoopFlags breakFlags;
  if (failed(flattenBlocks(func, breakFlags)))
    return failure();
  sinkTemporaries(func);
  simplifyLocals(func);
  sinkTemporaries(func);
  if (failed(convertControlFlow(func, breakFlags)) ||
      failed(lowerLocals(func)))
    return failure();
  pruneDeadCarriedValues(func);
  return isKernel ? checkRunScoped(func) : success();
}

struct ExtractTpuKernelsPass
    : PassWrapper<ExtractTpuKernelsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExtractTpuKernelsPass)

  ExtractTpuKernelsPass() = default;
  ExtractTpuKernelsPass(const ExtractTpuKernelsPass &other)
      : PassWrapper(other) {}
  explicit ExtractTpuKernelsPass(const ExtractTpuKernelsOptions &o) {
    kernel = o.kernel;
    mayAlias = o.optimize.mayAlias;
  }

  StringRef getArgument() const final { return "tuda-extract-tpu-kernels"; }
  StringRef getDescription() const final {
    return "Extract the tpu_global kernel from CIR, inline helpers, "
           "structure control flow (scf) and promote locals (mem2reg)";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, arith::ArithDialect>();
  }

  Option<std::string> kernel{*this, "kernel",
                             llvm::cl::desc("Kernel to extract (needed when "
                                            "the module has several)")};
  Option<bool> mayAlias{*this, "may-alias", llvm::cl::init(false)};

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<cir::FuncOp> kernels;
    for (auto f : module.getOps<cir::FuncOp>())
      if (getKernelAnnotation(f))
        kernels.push_back(f);
    if (kernels.empty()) {
      module.emitError("no TPU kernel (cir.func annotated \"tpu_global\", "
                       "i.e. TUDA_KERNEL) in the module");
      return signalPassFailure();
    }
    // A module that SplitTpuKernelsPass made for one kernel names it.
    std::string kernel = this->kernel;
    if (kernel.empty())
      if (auto a = module->getAttrOfType<StringAttr>(kSplitKernelAttr))
        kernel = a.str();
    cir::FuncOp k;
    if (!kernel.empty()) {
      for (cir::FuncOp f : kernels)
        if (f.getSymName() == kernel)
          k = f;
      if (!k) {
        module.emitError("kernel '") << kernel << "' not found";
        return signalPassFailure();
      }
    } else if (kernels.size() == 1) {
      k = kernels.front();
    } else {
      auto diag = module.emitError("module has several kernels; pick one "
                                   "with kernel=<name>:");
      for (cir::FuncOp f : kernels)
        diag << " " << f.getSymName();
      return signalPassFailure();
    }

    FailureOr<KernelSpec> spec =
        parseKernelAnnotation(getKernelAnnotation(k), k);
    if (failed(spec) || failed(indexMapFromTypes(k, *spec)))
      return signalPassFailure();
    if (!k.getFunctionType().getReturnTypes().empty() &&
        !isa<cir::VoidType>(k.getFunctionType().getReturnType())) {
      k.emitError("TPU kernels must return void");
      return signalPassFailure();
    }

    // Index maps written as functions: find each one's cir.func, record its
    // symbol in the spec, and prepare it like the kernel below.
    SmallVector<cir::FuncOp> mapFns;
    for (auto &entry : spec->indexMap)
      for (IndexAtom &a : entry) {
        if (a.fn.empty())
          continue;
        FailureOr<cir::FuncOp> fn = resolveMapFn(module, a.fn, k);
        if (failed(fn))
          return signalPassFailure();
        a.fn = fn->getSymName().str();
        if (!llvm::is_contained(mapFns, *fn))
          mapFns.push_back(*fn);
      }
    SmallVector<cir::FuncOp> roots{k};
    llvm::append_range(roots, mapFns);

    for (cir::FuncOp f : roots)
      if (failed(rejectRecursion(f)))
        return signalPassFailure();

    // switch / goto / early return, in the kernel, the index-map functions
    // and every helper they call (before inlining: a helper must end in its
    // single return).
    {
      SmallVector<cir::FuncOp> todo(roots);
      llvm::DenseSet<Operation *> seen;
      for (cir::FuncOp f : roots)
        seen.insert(f);
      while (!todo.empty()) {
        cir::FuncOp f = todo.pop_back_val();
        if (failed(normalizeExits(f)) || failed(lowerSwitches(f)) ||
            failed(eliminateGotosAndReturns(f)))
          return signalPassFailure();
        forEachCallee(f, [&](cir::FuncOp callee) {
          if (seen.insert(callee).second)
            todo.push_back(callee);
        });
      }
    }
    for (cir::FuncOp f : roots)
      if (failed(inlineHelpers(f)))
        return signalPassFailure();

    // Keep only the kernel, its index-map functions and the intrinsic
    // declarations they call; the globals until the locals are gone.
    llvm::DenseSet<Operation *> keep;
    for (cir::FuncOp f : roots) {
      keep.insert(f);
      f.walk([&](cir::CallOp call) {
        if (cir::FuncOp callee = lookupCallee(call))
          keep.insert(callee);
      });
    }
    for (Operation &op :
         llvm::make_early_inc_range(module.getBody()->getOperations()))
      if (!keep.contains(&op) && !isa<cir::GlobalOp>(op))
        op.erase();

    for (cir::FuncOp f : mapFns)
      if (failed(scalarizeIndexVectors(f)))
        return signalPassFailure();
    for (cir::FuncOp f : roots) {
      bool isKernel = f == k;
      if (!promoteDirectly(f, isKernel) && failed(promoteLocals(f, isKernel)))
        return signalPassFailure();
    }
    for (Operation &op :
         llvm::make_early_inc_range(module.getBody()->getOperations()))
      if (isa<cir::GlobalOp>(op))
        op.erase();
    for (cir::FuncOp f : mapFns) {
      for (NamedAttribute a : llvm::to_vector(f->getDiscardableAttrs()))
        f->removeDiscardableAttr(a.getName());
      f.removeAnnotationsAttr();
      f.removeArgAttrsAttr();
      f->setAttr(kIndexMapFnAttr, UnitAttr::get(f.getContext()));
    }

    // Strip CIR / target attributes; record the kernel spec.
    for (NamedAttribute a : llvm::to_vector(module->getAttrs()))
      module->removeAttr(a.getName());
    module.setSymName(k.getSymName());
    for (NamedAttribute a : llvm::to_vector(k->getDiscardableAttrs()))
      k->removeDiscardableAttr(a.getName());
    k.removeAnnotationsAttr();
    spec->mayAlias |= mayAlias;
    writeKernelSpec(k, *spec);
  }
};

// Several kernels in one run: one nested builtin.module per kernel, a copy
// of the whole CIR module marked with the kernel's name, so that the rest of
// the pipeline runs on each (nested) as it does on a module of one kernel.
struct SplitTpuKernelsPass
    : PassWrapper<SplitTpuKernelsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SplitTpuKernelsPass)

  SplitTpuKernelsPass() = default;
  SplitTpuKernelsPass(const SplitTpuKernelsPass &other)
      : PassWrapper(other) {}
  explicit SplitTpuKernelsPass(ArrayRef<std::string> names) {
    kernels = SmallVector<std::string>(names);
  }

  StringRef getArgument() const final { return "tuda-split-tpu-kernels"; }
  StringRef getDescription() const final {
    return "Copy the CIR module into one nested module per kernel (for "
           "compiling several kernels in one run)";
  }

  ListOption<std::string> kernels{
      *this, "kernels",
      llvm::cl::desc("Kernels to compile; '*' (or none) for all")};

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<cir::FuncOp> all;
    for (auto f : module.getOps<cir::FuncOp>())
      if (getKernelAnnotation(f))
        all.push_back(f);
    if (all.empty()) {
      module.emitError("no TPU kernel (cir.func annotated \"tpu_global\", "
                       "i.e. TUDA_KERNEL) in the module");
      return signalPassFailure();
    }
    SmallVector<std::string> names;
    if (kernels.empty() || (kernels.size() == 1 && kernels[0] == "*")) {
      for (cir::FuncOp f : all)
        names.push_back(f.getSymName().str());
    } else {
      for (const std::string &n : kernels) {
        if (!llvm::any_of(all, [&](cir::FuncOp f) {
              return f.getSymName() == n;
            })) {
          module.emitError("kernel '") << n << "' not found";
          return signalPassFailure();
        }
        if (llvm::is_contained(names, n)) {
          module.emitError("kernel '") << n << "' named twice";
          return signalPassFailure();
        }
        names.push_back(n);
      }
    }
    OpBuilder b(module.getContext());
    Block *body = module.getBody();
    SmallVector<Operation *> old;
    for (Operation &op : *body)
      old.push_back(&op);
    b.setInsertionPointToEnd(body);
    for (const std::string &n : names) {
      auto sub = ModuleOp::create(b, module.getLoc(), StringRef(n));
      for (NamedAttribute a : module->getAttrs())
        if (a.getName() != SymbolTable::getSymbolAttrName())
          sub->setAttr(a.getName(), a.getValue());
      sub->setAttr(kSplitKernelAttr, b.getStringAttr(n));
      IRMapping map;
      OpBuilder sb = OpBuilder::atBlockEnd(sub.getBody());
      for (Operation *op : old)
        sb.clone(*op, map);
    }
    for (Operation *op : old)
      op->erase();
    for (NamedAttribute a : llvm::to_vector(module->getAttrs()))
      module->removeAttr(a.getName());
  }
};

} // namespace

std::unique_ptr<Pass>
createSplitTpuKernelsPass(ArrayRef<std::string> kernels) {
  return std::make_unique<SplitTpuKernelsPass>(kernels);
}

std::unique_ptr<Pass>
createExtractTpuKernelsPass(ExtractTpuKernelsOptions options) {
  return std::make_unique<ExtractTpuKernelsPass>(options);
}

} // namespace tuda
