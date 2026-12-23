// Structs, arrays, pointers and constant tables in a kernel.
//
// A TPU kernel has no stack: every C++ local has to become SSA values. MLIR's
// mem2reg does that for a scalar slot that is only loaded and stored. This
// file brings everything else into that form. An object is a cir.alloca or a
// constant cir.global; its leaves are the scalars of its type (numbers,
// Tiles, pointers, VmemRef-like records) with their byte offsets, so that
// get_member, get_element, pointer arithmetic, base-class casts and memcpy
// are all the same thing: an object, a constant offset and, for run-time
// indices, terms index * stride.
//
//   normalizeAggregates  loads, stores and copies of whole structs / arrays
//                        become one load or store per leaf
//   forwardPointers      a pointer slot stored once (this, a reference, a
//                        closure's capture) is replaced by the stored pointer
//   splitObjects         an object whose accesses all have constant offsets
//                        becomes one scalar slot per leaf; loads of constant
//                        tables become constants
//   promoteScalars       mem2reg on the scalar slots
//   unrollLoops          (scf) a loop with a constant trip count whose
//                        variables reach an address is unrolled, as a Python
//                        loop over a list is in Pallas
//   lowerDynamic         (scf) what still has a run-time address: a load
//                        selects among the leaves the address can reach, a
//                        store selects per leaf between the new and the old
//                        value. Pointers that differ by path become i32
//                        addresses; every object gets its own range of them
//   lowerRefs            (scf) a VmemRef (SmemRef, semaphore ...) that differs
//                        by path: libtpu has no select of buffers, so each
//                        use becomes an scf.if per buffer it can be

#include "LocalMemory.h"
#include "Common.h"

#include "clang/CIR/Dialect/Builder/CIRBaseBuilder.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Iterators.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Transforms/Mem2Reg.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Demangle/Demangle.h"

using namespace mlir;

namespace tuda {
namespace {

// Limits that keep the compiler's time and memory bounded: an object of more
// leaves is reported; a loop with more iterations, or that would become more
// ops (with the loops in it), or that would make the kernel larger than
// kMaxKernelOps, is not unrolled (its accesses become selects); an access with
// more elements to select from, or more selects in one kernel, is reported.
constexpr size_t kMaxLeaves = 8192;
constexpr int64_t kMaxTrip = 1024;
constexpr int64_t kMaxUnrolledOps = 16384;
constexpr int64_t kMaxKernelOps = 65536;
constexpr size_t kMaxCandidates = 1024;
constexpr size_t kMaxSelects = 16384;

Type pointeeOf(Type t) { return cast<cir::PointerType>(t).getPointee(); }

bool isDataPointer(Type t) {
  auto p = dyn_cast<cir::PointerType>(t);
  return p && !isa<cir::FuncType>(p.getPointee());
}

// What one SSA value holds. A VmemRef (Window, semaphore ...) and a fp8 Tile
// are records in C++ but one value here.
bool isLeafType(Type t) {
  if (isa<cir::ArrayType, cir::UnionType>(t))
    return false;
  if (isa<cir::StructType>(t))
    return decodeBlockRef(t) || decodePackedTile(t);
  return true;
}

bool isRefType(Type t) {
  return isa<cir::StructType>(t) && decodeBlockRef(t).has_value();
}

bool isScfRegionOp(Operation *op) {
  return isa<scf::IfOp, scf::ForOp, scf::WhileOp, scf::ExecuteRegionOp>(op);
}

struct Leaf {
  int64_t offset;
  Type type;
  SmallVector<unsigned, 4> path; // member / element numbers from the object
};

class Layout {
public:
  explicit Layout(Operation *scope) : dl(DataLayout::closest(scope)) {}

  int64_t size(Type t) const {
    if (isa<cir::VoidType, cir::FuncType>(t))
      return 1;
    return dl.getTypeSize(t).getFixedValue();
  }

  int64_t memberOffset(Type record, unsigned idx) const {
    return cast<cir::RecordType>(record).getElementOffset(dl, idx);
  }

  // The leaves of t in offset order; null for a type this file cannot split
  // (a bit-field, an incomplete or huge type).
  const SmallVector<Leaf> *leaves(Type t) {
    auto [it, isNew] = cache.try_emplace(t);
    if (isNew) {
      auto out = std::make_unique<SmallVector<Leaf>>();
      SmallVector<unsigned, 4> path;
      if (flatten(t, 0, path, *out))
        cache[t] = std::move(out);
    }
    return cache[t].get();
  }

private:
  bool flatten(Type t, int64_t offset, SmallVector<unsigned, 4> &path,
               SmallVector<Leaf> &out) {
    if (isLeafType(t)) {
      if (isa<cir::VoidType, cir::FuncType>(t) || out.size() >= kMaxLeaves)
        return false;
      out.push_back({offset, t, path});
      return true;
    }
    if (auto a = dyn_cast<cir::ArrayType>(t)) {
      if (a.getSize() > kMaxLeaves)
        return false;
      int64_t stride = size(a.getElementType());
      for (uint64_t i = 0; i < a.getSize(); ++i) {
        path.push_back(i);
        bool ok = flatten(a.getElementType(), offset + i * stride, path, out);
        path.pop_back();
        if (!ok)
          return false;
      }
      return true;
    }
    auto rec = cast<cir::RecordType>(t);
    if (rec.isIncomplete())
      return false;
    ArrayRef<Type> members = rec.getMembers();
    ArrayRef<cir::RecordMemberKind> kinds = rec.getMemberKinds();
    auto skip = [&](size_t i) {
      return i < kinds.size() && (kinds[i] == cir::RecordMemberKind::Pad ||
                                  kinds[i] == cir::RecordMemberKind::Empty);
    };
    if (isa<cir::UnionType>(t)) {
      // The largest member stands for the union; the others are the same
      // bits read with another type.
      std::optional<unsigned> best;
      for (size_t i = 0; i < members.size(); ++i)
        if (!skip(i) && (!best || size(members[i]) > size(members[*best])))
          best = i;
      if (!best)
        return true;
      path.push_back(*best);
      bool ok = flatten(members[*best], offset, path, out);
      path.pop_back();
      return ok;
    }
    for (size_t i = 0; i < members.size(); ++i) {
      if (skip(i))
        continue;
      if (i < kinds.size() && kinds[i] == cir::RecordMemberKind::BitField)
        return false;
      path.push_back(i);
      bool ok = flatten(members[i], offset + memberOffset(t, i), path, out);
      path.pop_back();
      if (!ok)
        return false;
    }
    return true;
  }

  DataLayout dl;
  llvm::DenseMap<Type, std::unique_ptr<SmallVector<Leaf>>> cache;
};

//===----------------------------------------------------------------------===//
// Constant evaluation
//===----------------------------------------------------------------------===//

// A compile-time integer, or the address of a known object plus an offset
// (object null: the null pointer; a cir.func: a function's address).
struct Const {
  enum Kind { Unknown, Int, Ptr } kind = Unknown;
  APInt value{1, 0};
  Operation *object = nullptr;
  int64_t offset = 0;

  explicit operator bool() const { return kind != Unknown; }
  static Const integer(APInt v) {
    Const c;
    c.kind = Int;
    c.value = std::move(v);
    return c;
  }
  static Const pointer(Operation *object, int64_t offset) {
    Const c;
    c.kind = Ptr;
    c.object = object;
    c.offset = offset;
    return c;
  }
};

unsigned intWidth(Type t) {
  if (auto i = dyn_cast<cir::IntType>(t))
    return i.getWidth();
  if (isa<cir::BoolType>(t))
    return 1;
  if (auto i = dyn_cast<IntegerType>(t))
    return i.getWidth();
  if (isa<IndexType>(t))
    return 64;
  return 0;
}

bool isSignedInt(Type t) {
  if (auto i = dyn_cast<cir::IntType>(t))
    return i.isSigned();
  return false;
}

Operation *lookupGlobal(cir::GetGlobalOp g) {
  return SymbolTable::lookupNearestSymbolFrom(g, g.getNameAttr());
}

class Evaluator {
public:
  explicit Evaluator(Layout &layout) : layout(layout) {}

  // Values with a known content, e.g. a loop's variables in one iteration.
  void bind(Value v, Const c) { memo[v] = std::move(c); }

  Const eval(Value v) {
    if (auto it = memo.find(v); it != memo.end())
      return it->second;
    if (depth > 200)
      return {};
    ++depth;
    Const c = compute(v);
    --depth;
    memo[v] = c;
    return c;
  }

  std::optional<int64_t> evalInt(Value v) {
    Const c = eval(v);
    if (c.kind != Const::Int)
      return std::nullopt;
    if (!isSignedInt(v.getType()) && isa<cir::IntType>(v.getType()))
      return static_cast<int64_t>(c.value.getZExtValue());
    return c.value.getSExtValue();
  }

  std::optional<bool> evalBool(Value v) {
    Const c = eval(v);
    if (c.kind != Const::Int)
      return std::nullopt;
    return !c.value.isZero();
  }

private:
  Const fromAttr(Attribute a, Type t) {
    unsigned w = intWidth(t);
    if (auto i = dyn_cast<cir::IntAttr>(a))
      return Const::integer(i.getValue());
    if (auto b = dyn_cast<cir::BoolAttr>(a))
      return Const::integer(APInt(1, b.getValue()));
    if (auto b = dyn_cast<BoolAttr>(a))
      return Const::integer(APInt(1, b.getValue()));
    if (auto i = dyn_cast<IntegerAttr>(a))
      return Const::integer(i.getValue());
    if (isa<cir::ZeroAttr>(a) && w)
      return Const::integer(APInt(w, 0));
    if (isa<cir::PointerType>(t)) {
      if (isa<cir::ZeroAttr>(a))
        return Const::pointer(nullptr, 0);
      if (auto p = dyn_cast<cir::ConstPtrAttr>(a); p && p.isNullValue())
        return Const::pointer(nullptr, 0);
    }
    return {};
  }

  Const compute(Value v) {
    Operation *op = v.getDefiningOp();
    if (!op)
      return {};
    Type t = v.getType();
    if (auto c = dyn_cast<cir::ConstantOp>(op))
      return fromAttr(c.getValue(), t);
    if (auto c = dyn_cast<arith::ConstantOp>(op))
      return fromAttr(c.getValue(), t);
    if (isa<cir::AllocaOp>(op))
      return Const::pointer(op, 0);
    if (auto g = dyn_cast<cir::GetGlobalOp>(op)) {
      Operation *target = lookupGlobal(g);
      return target ? Const::pointer(target, 0) : Const();
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      unsigned n = cast<OpResult>(v).getResultNumber();
      auto yielded = [&](Block *blk) {
        return blk ? eval(blk->getTerminator()->getOperand(n)) : Const();
      };
      if (std::optional<bool> c = evalBool(ifOp.getCondition()))
        return yielded(*c ? ifOp.thenBlock() : ifOp.elseBlock());
      Const a = yielded(ifOp.thenBlock()), b = yielded(ifOp.elseBlock());
      return a && b && same(a, b) ? a : Const();
    }
    if (op->getNumRegions() || op->getNumResults() != 1)
      return {};
    if (isa<cir::GetMemberOp, cir::GetElementOp, cir::PtrStrideOp,
            cir::BaseClassAddrOp, cir::DerivedClassAddrOp>(op))
      return address(op);
    if (auto c = dyn_cast<cir::CastOp>(op))
      return castOf(c);
    if (auto c = dyn_cast<UnrealizedConversionCastOp>(op)) {
      if (c->getNumOperands() != 1 || !intWidth(t) ||
          intWidth(t) != intWidth(c.getOperand(0).getType()))
        return {};
      return eval(c.getOperand(0));
    }
    if (auto s = dyn_cast<cir::SelectOp>(op)) {
      if (!isa<cir::BoolType>(s.getCondition().getType()))
        return {};
      if (std::optional<bool> c = evalBool(s.getCondition()))
        return eval(*c ? s.getTrueValue() : s.getFalseValue());
      Const a = eval(s.getTrueValue()), b = eval(s.getFalseValue());
      return a && b && same(a, b) ? a : Const();
    }
    if (auto s = dyn_cast<arith::SelectOp>(op)) {
      std::optional<bool> c =
          intWidth(s.getCondition().getType()) ? evalBool(s.getCondition())
                                               : std::nullopt;
      return c ? eval(*c ? s.getTrueValue() : s.getFalseValue()) : Const();
    }
    if (auto c = dyn_cast<cir::CmpOp>(op))
      return compare(c.getKind(), c.getLhs(), c.getRhs());
    if (auto d = dyn_cast<cir::PtrDiffOp>(op)) {
      Const a = eval(d.getLhs()), b = eval(d.getRhs());
      if (a.kind != Const::Ptr || b.kind != Const::Ptr || a.object != b.object)
        return {};
      int64_t n = (a.offset - b.offset) /
                  layout.size(pointeeOf(d.getLhs().getType()));
      return Const::integer(APInt(intWidth(t), n, /*isSigned=*/true,
                                  /*implicitTrunc=*/true));
    }
    return integerOp(op, t);
  }

  static bool same(const Const &a, const Const &b) {
    if (a.kind != b.kind)
      return false;
    if (a.kind == Const::Int)
      return a.value.getBitWidth() == b.value.getBitWidth() &&
             a.value == b.value;
    return a.object == b.object && a.offset == b.offset;
  }

  Const address(Operation *op) {
    Const base = eval(op->getOperand(0));
    if (base.kind != Const::Ptr || !base.object)
      return {};
    if (auto m = dyn_cast<cir::GetMemberOp>(op)) {
      base.offset += layout.memberOffset(pointeeOf(m.getAddr().getType()),
                                         m.getIndex());
    } else if (auto c = dyn_cast<cir::BaseClassAddrOp>(op)) {
      base.offset += c.getOffset().getSExtValue();
    } else if (auto c = dyn_cast<cir::DerivedClassAddrOp>(op)) {
      base.offset -= c.getOffset().getSExtValue();
    } else {
      std::optional<int64_t> n = evalInt(op->getOperand(1));
      if (!n)
        return {};
      base.offset += *n * layout.size(pointeeOf(op->getResult(0).getType()));
    }
    return base;
  }

  Const castOf(cir::CastOp c) {
    Const v = eval(c.getSrc());
    if (!v)
      return {};
    Type from = c.getSrc().getType(), to = c.getType();
    switch (c.getKind()) {
    case cir::CastKind::integral:
      if (v.kind != Const::Int || !intWidth(to))
        return {};
      return Const::integer(isSignedInt(from)
                                ? v.value.sextOrTrunc(intWidth(to))
                                : v.value.zextOrTrunc(intWidth(to)));
    case cir::CastKind::int_to_bool:
      return v.kind == Const::Int ? Const::integer(APInt(1, !v.value.isZero()))
                                  : Const();
    case cir::CastKind::bool_to_int:
      return v.kind == Const::Int
                 ? Const::integer(v.value.zextOrTrunc(intWidth(to)))
                 : Const();
    case cir::CastKind::ptr_to_bool:
      return v.kind == Const::Ptr
                 ? Const::integer(APInt(1, v.object != nullptr))
                 : Const();
    case cir::CastKind::bitcast:
    case cir::CastKind::array_to_ptrdecay:
    case cir::CastKind::address_space:
      return v.kind == Const::Ptr ? v : Const();
    default:
      return {};
    }
  }

  Const compare(cir::CmpOpKind k, Value lhs, Value rhs) {
    Const a = eval(lhs), b = eval(rhs);
    if (!a || !b || a.kind != b.kind)
      return {};
    int order; // -1, 0, 1
    if (a.kind == Const::Ptr) {
      if (a.object != b.object) {
        if (k == cir::CmpOpKind::eq || k == cir::CmpOpKind::ne)
          return Const::integer(APInt(1, k == cir::CmpOpKind::ne));
        return {};
      }
      order = a.offset < b.offset ? -1 : a.offset > b.offset;
    } else if (isSignedInt(lhs.getType())) {
      order = a.value.slt(b.value) ? -1 : a.value.sgt(b.value);
    } else {
      order = a.value.ult(b.value) ? -1 : a.value.ugt(b.value);
    }
    bool r;
    switch (k) {
    case cir::CmpOpKind::lt: r = order < 0; break;
    case cir::CmpOpKind::le: r = order <= 0; break;
    case cir::CmpOpKind::gt: r = order > 0; break;
    case cir::CmpOpKind::ge: r = order >= 0; break;
    case cir::CmpOpKind::eq: r = order == 0; break;
    case cir::CmpOpKind::ne: r = order != 0; break;
    default: return {};
    }
    return Const::integer(APInt(1, r));
  }

  Const integerOp(Operation *op, Type t) {
    unsigned w = intWidth(t);
    if (!w || !isa<cir::CIRDialect, arith::ArithDialect>(op->getDialect()))
      return {};
    SmallVector<APInt, 2> v;
    for (Value o : op->getOperands()) {
      if (!intWidth(o.getType()))
        return {};
      Const c = eval(o);
      if (c.kind != Const::Int)
        return {};
      v.push_back(c.value);
    }
    bool sgn = isSignedInt(t);
    if (v.size() == 1) {
      if (isa<cir::MinusOp>(op))
        return Const::integer(-v[0]);
      if (isa<cir::NotOp>(op))
        return Const::integer(~v[0]);
      if (isa<cir::IncOp>(op))
        return Const::integer(v[0] + 1);
      if (isa<cir::DecOp>(op))
        return Const::integer(v[0] - 1);
      return {};
    }
    if (v.size() != 2)
      return {};
    if (auto s = dyn_cast<cir::ShiftOp>(op)) {
      uint64_t n = v[1].getLimitedValue(w);
      if (n >= w)
        return {};
      return Const::integer(s.getIsShiftleft() ? v[0].shl(n)
                            : sgn              ? v[0].ashr(n)
                                               : v[0].lshr(n));
    }
    if (v[0].getBitWidth() != w || v[1].getBitWidth() != w)
      return {};
    if (isa<cir::AddOp, arith::AddIOp>(op))
      return Const::integer(v[0] + v[1]);
    if (isa<cir::SubOp, arith::SubIOp>(op))
      return Const::integer(v[0] - v[1]);
    if (isa<cir::MulOp, arith::MulIOp>(op))
      return Const::integer(v[0] * v[1]);
    if (isa<cir::AndOp, arith::AndIOp>(op))
      return Const::integer(v[0] & v[1]);
    if (isa<cir::OrOp, arith::OrIOp>(op))
      return Const::integer(v[0] | v[1]);
    if (isa<cir::XorOp, arith::XOrIOp>(op))
      return Const::integer(v[0] ^ v[1]);
    if (isa<cir::MaxOp>(op))
      return Const::integer(sgn ? llvm::APIntOps::smax(v[0], v[1])
                                : llvm::APIntOps::umax(v[0], v[1]));
    if (isa<cir::MinOp>(op))
      return Const::integer(sgn ? llvm::APIntOps::smin(v[0], v[1])
                                : llvm::APIntOps::umin(v[0], v[1]));
    if (isa<cir::DivOp, cir::RemOp>(op)) {
      if (v[1].isZero() || (sgn && v[0].isMinSignedValue() && v[1].isAllOnes()))
        return {};
      if (isa<cir::DivOp>(op))
        return Const::integer(sgn ? v[0].sdiv(v[1]) : v[0].udiv(v[1]));
      return Const::integer(sgn ? v[0].srem(v[1]) : v[0].urem(v[1]));
    }
    return {};
  }

  Layout &layout;
  llvm::DenseMap<Value, Const> memo;
  int depth = 0;
};

//===----------------------------------------------------------------------===//
// Addresses
//===----------------------------------------------------------------------===//

struct Term {
  Value index;
  int64_t stride;
  int64_t count; // the index is in [0, count); 0: not known
};

// base + offset + sum(index * stride), in bytes.
struct Address {
  Value base;
  int64_t offset = 0;
  SmallVector<Term, 2> terms;
};

bool isAddressOp(Operation *op) {
  if (isa<cir::GetMemberOp, cir::GetElementOp, cir::PtrStrideOp,
          cir::BaseClassAddrOp, cir::DerivedClassAddrOp>(op))
    return true;
  auto c = dyn_cast<cir::CastOp>(op);
  return c && isDataPointer(c.getType()) && isDataPointer(c.getSrc().getType());
}

Address resolve(Value ptr, Layout &layout, Evaluator &ev) {
  Address a;
  while (true) {
    Operation *op = ptr.getDefiningOp();
    if (!op || !isAddressOp(op))
      break;
    if (auto m = dyn_cast<cir::GetMemberOp>(op)) {
      a.offset += layout.memberOffset(pointeeOf(m.getAddr().getType()),
                                      m.getIndex());
    } else if (auto c = dyn_cast<cir::BaseClassAddrOp>(op)) {
      a.offset += c.getOffset().getSExtValue();
    } else if (auto c = dyn_cast<cir::DerivedClassAddrOp>(op)) {
      a.offset -= c.getOffset().getSExtValue();
    } else if (!isa<cir::CastOp>(op)) {
      int64_t stride = layout.size(pointeeOf(op->getResult(0).getType()));
      if (std::optional<int64_t> n = ev.evalInt(op->getOperand(1))) {
        a.offset += *n * stride;
      } else {
        int64_t count = 0;
        if (auto e = dyn_cast<cir::GetElementOp>(op))
          count = cast<cir::ArrayType>(pointeeOf(e.getBase().getType()))
                      .getSize();
        a.terms.push_back({op->getOperand(1), stride, count});
      }
    }
    ptr = op->getOperand(0);
  }
  a.base = ptr;
  return a;
}

//===----------------------------------------------------------------------===//
// The rewriter
//===----------------------------------------------------------------------===//

class LocalMemory {
public:
  explicit LocalMemory(cir::FuncOp func)
      : func(func), layout(func), b(*func.getContext()) {}

  void simplify(bool structured);
  LogicalResult finish();
  bool resolveCalls();

private:
  void spellAddresses();
  bool normalizeAggregates();
  bool forwardPointers();
  bool splitObjects();
  bool promoteInBlocks();
  bool promoteScalars();
  bool foldConstants();
  bool unrollLoops();
  void eraseDead();
  LogicalResult lowerDynamic();
  LogicalResult lowerRefs();
  LogicalResult reportLeftovers();

  Type s32() { return b.getSIntNTy(32); }
  Value constS32(Location loc, int64_t v) {
    return b.getSignedInt(loc, v, 32);
  }
  Value toS32(Location loc, Value v);
  Value linear(Location loc, ArrayRef<Term> terms);
  Value convert(Location loc, Value v, Type to);
  static bool convertible(Type from, Type to);
  Value leafPointer(Location loc, Value ptr, ArrayRef<unsigned> path);
  bool constLeaves(Attribute init, int64_t offset,
                   llvm::DenseMap<int64_t, TypedAttr> &out);
  TypedAttr leafConstant(cir::GlobalOp g, const Leaf &leaf);
  Value materialize(Location loc, TypedAttr a, Type t);

  struct Piece {
    int64_t offset; // from the start of the copied range
    Type type;
    std::function<Value(Location)> pointer;
  };
  bool byteRange(Value ptr, int64_t n, SmallVectorImpl<Piece> &out);

  std::optional<int64_t> tripCount(Operation *loop);
  void unroll(Operation *loop, int64_t trips);
  void loopsBehind(Value v, SetVector<Operation *> &loops,
                   llvm::DenseSet<Value> &seen);

  cir::FuncOp func;
  Layout layout;
  cir::CIRBaseBuilderTy b;
  // An error that finish() reports once.
  InFlightDiagnostic error(Operation *op, const Twine &message) {
    reported = true;
    return op->emitError(message);
  }
  bool reported = false;
  // Why an object could not be split, for the error message.
  llvm::DenseMap<Operation *, std::string> reasons;
  llvm::DenseMap<Operation *, llvm::DenseMap<int64_t, TypedAttr>> globalLeaves;
};

Value LocalMemory::toS32(Location loc, Value v) {
  // An index that was widened from int (a[i] sign-extends i).
  if (auto c = v.getDefiningOp<cir::CastOp>();
      c && c.getKind() == cir::CastKind::integral &&
      intWidth(c.getSrc().getType()) == 32)
    v = c.getSrc();
  if (v.getType() == s32())
    return v;
  return cir::CastOp::create(b, loc, s32(), cir::CastKind::integral, v);
}

Value LocalMemory::linear(Location loc, ArrayRef<Term> terms) {
  Value sum;
  for (const Term &t : terms) {
    Value v = toS32(loc, t.index);
    if (t.stride != 1)
      v = cir::MulOp::create(b, loc, v, constS32(loc, t.stride));
    sum = sum ? Value(cir::AddOp::create(b, loc, sum, v)) : v;
  }
  return sum;
}

// Whether a slot of type "from" can be read as "to": the same type, two
// pointers, or numbers of one width (memcpy between float and int, a union).
bool LocalMemory::convertible(Type from, Type to) {
  if (from == to || (isDataPointer(from) && isDataPointer(to)))
    return true;
  auto width = [](Type t) -> unsigned {
    if (auto i = dyn_cast<cir::IntType>(t))
      return i.getWidth();
    if (isa<cir::SingleType>(t))
      return 32;
    return 0;
  };
  return width(from) && width(from) == width(to);
}

Value LocalMemory::convert(Location loc, Value v, Type to) {
  if (v.getType() == to)
    return v;
  bool ints = isa<cir::IntType>(v.getType()) && isa<cir::IntType>(to);
  return cir::CastOp::create(
      b, loc, to, ints ? cir::CastKind::integral : cir::CastKind::bitcast, v);
}

// The address of a leaf of *ptr, spelled with get_member / get_element.
Value LocalMemory::leafPointer(Location loc, Value ptr,
                               ArrayRef<unsigned> path) {
  for (unsigned i : path) {
    Type t = pointeeOf(ptr.getType());
    if (auto a = dyn_cast<cir::ArrayType>(t))
      ptr = cir::GetElementOp::create(b, loc,
                                      b.getPointerTo(a.getElementType()), ptr,
                                      b.getSignedInt(loc, i, 64));
    else
      ptr = cir::GetMemberOp::create(
          b, loc, b.getPointerTo(cast<cir::RecordType>(t).getMembers()[i]),
          ptr, "", i);
  }
  return ptr;
}

// The scalar constants of an initializer by byte offset; the leaves it does
// not list are zero. False for a constant this file cannot take apart.
bool LocalMemory::constLeaves(Attribute init, int64_t offset,
                              llvm::DenseMap<int64_t, TypedAttr> &out) {
  if (isa<cir::ZeroAttr>(init))
    return true;
  if (auto r = dyn_cast<cir::ConstRecordAttr>(init)) {
    bool isUnion = isa<cir::UnionType>(r.getType());
    for (auto [i, m] : llvm::enumerate(r.getMembers()))
      if (!constLeaves(
              m, offset + (isUnion ? 0 : layout.memberOffset(r.getType(), i)),
              out))
        return false;
    return true;
  }
  if (auto a = dyn_cast<cir::ConstArrayAttr>(init)) {
    Type et = cast<cir::ArrayType>(a.getType()).getElementType();
    int64_t stride = layout.size(et);
    if (auto s = dyn_cast<StringAttr>(a.getElts())) {
      for (auto [i, ch] : llvm::enumerate(s.getValue()))
        out[offset + i] = cir::IntAttr::get(
            et, APInt(8, static_cast<unsigned char>(ch)));
      return true;
    }
    for (auto [i, e] : llvm::enumerate(cast<ArrayAttr>(a.getElts())))
      if (!constLeaves(e, offset + i * stride, out))
        return false;
    return true;
  }
  auto t = dyn_cast<TypedAttr>(init);
  if (!t)
    return false;
  out[offset] = t;
  return true;
}

// The value of a constant table's leaf; null when it is not a plain constant.
TypedAttr LocalMemory::leafConstant(cir::GlobalOp g, const Leaf &leaf) {
  auto [it, isNew] = globalLeaves.try_emplace(g);
  if (isNew) {
    std::optional<Attribute> init = g.getInitialValue();
    if (!init || !*init || !constLeaves(*init, 0, it->second)) {
      it->second.clear();
      reasons[g] = "its initializer is not a list of plain constants";
    }
  }
  if (reasons.contains(g))
    return {};
  if (TypedAttr a = it->second.lookup(leaf.offset))
    return a;
  return b.getZeroInitAttr(leaf.type);
}

Value LocalMemory::materialize(Location loc, TypedAttr a, Type t) {
  if (auto view = dyn_cast<cir::GlobalViewAttr>(a)) {
    Operation *target =
        SymbolTable::lookupNearestSymbolFrom(func, view.getSymbol());
    ArrayAttr idx = view.getIndices();
    if (auto f = dyn_cast_or_null<cir::FuncOp>(target))
      return cir::GetGlobalOp::create(
          b, loc, b.getPointerTo(f.getFunctionType()), f.getSymName());
    auto g = dyn_cast_or_null<cir::GlobalOp>(target);
    if (!g)
      return {};
    Value p = cir::GetGlobalOp::create(b, loc, b.getPointerTo(g.getSymType()),
                                       g.getSymName());
    SmallVector<unsigned> path;
    if (idx)
      for (Attribute i : idx)
        path.push_back(cast<IntegerAttr>(i).getInt());
    p = leafPointer(loc, p, path);
    return convert(loc, p, t);
  }
  Value v = cir::ConstantOp::create(b, loc, a);
  return convertible(v.getType(), t) ? convert(loc, v, t) : Value();
}

// The typed leaves of the n bytes at ptr (a memcpy operand).
bool LocalMemory::byteRange(Value ptr, int64_t n,
                            SmallVectorImpl<Piece> &out) {
  Evaluator ev(layout);
  int64_t offset = 0;
  while (true) {
    Type t = pointeeOf(ptr.getType());
    if (!isa<cir::VoidType>(t) && offset + n <= layout.size(t)) {
      const SmallVector<Leaf> *leaves = layout.leaves(t);
      if (!leaves)
        return false;
      for (const Leaf &l : *leaves)
        if (l.offset >= offset && l.offset < offset + n)
          out.push_back({l.offset - offset, l.type, [=, this](Location loc) {
                           return leafPointer(loc, ptr, l.path);
                         }});
      return true;
    }
    Operation *op = ptr.getDefiningOp();
    if (op && isAddressOp(op)) {
      Value base = op->getOperand(0);
      if (auto m = dyn_cast<cir::GetMemberOp>(op)) {
        offset += layout.memberOffset(pointeeOf(base.getType()), m.getIndex());
        ptr = base;
        continue;
      }
      if (auto c = dyn_cast<cir::BaseClassAddrOp>(op)) {
        offset += c.getOffset().getSExtValue();
        ptr = base;
        continue;
      }
      if (isa<cir::CastOp>(op)) {
        ptr = base;
        continue;
      }
      if (!isa<cir::DerivedClassAddrOp>(op))
        if (std::optional<int64_t> i = ev.evalInt(op->getOperand(1))) {
          offset += *i * layout.size(t);
          ptr = base;
          continue;
        }
    }
    // Consecutive elements from a pointer into an array.
    if (isa<cir::VoidType>(t) || offset % layout.size(t) != 0 ||
        n % layout.size(t) != 0 || n / layout.size(t) > (int64_t)kMaxLeaves)
      return false;
    const SmallVector<Leaf> *leaves = layout.leaves(t);
    if (!leaves)
      return false;
    int64_t size = layout.size(t);
    for (int64_t k = 0; k < n / size; ++k)
      for (const Leaf &l : *leaves)
        out.push_back(
            {k * size + l.offset, l.type, [=, this](Location loc) {
               Value p = cir::PtrStrideOp::create(
                   b, loc, ptr, b.getSignedInt(loc, offset / size + k, 64));
               return leafPointer(loc, p, l.path);
             }});
    return true;
  }
}

// The address of a table written as a constant (the hidden range of a
// range-based for) -> cir.get_global.
void LocalMemory::spellAddresses() {
  SmallVector<cir::ConstantOp> views;
  func.walk([&](cir::ConstantOp c) {
    if (isa<cir::GlobalViewAttr>(c.getValue()))
      views.push_back(c);
  });
  for (cir::ConstantOp c : views) {
    b.setInsertionPoint(c);
    if (Value v = materialize(c.getLoc(), c.getValue(), c.getType())) {
      c.replaceAllUsesWith(v);
      c.erase();
    }
  }
}

// Whole-struct and whole-array loads, stores and copies -> one per leaf, and
// the ptr member of a VmemRef -> the ref itself.
bool LocalMemory::normalizeAggregates() {
  SmallVector<Operation *> ops;
  func.walk([&](Operation *op) {
    if (isa<cir::LoadOp, cir::StoreOp, cir::CopyOp, cir::MemCpyOp,
            cir::MemMoveOp, cir::MemSetOp>(op))
      ops.push_back(op);
  });
  bool changed = false;
  llvm::DenseMap<Value, SmallVector<Value>> parts; // aggregate load -> leaves
  Evaluator ev(layout);
  for (Operation *op : ops) {
    Location loc = op->getLoc();
    b.setInsertionPoint(op);
    // x.ptr of a VmemRef / Window: the pointer is only ever wrapped into
    // another ref, so it travels as an unrealized cast of the ref.
    auto refOfMember = [&](Value addr) -> Value {
      auto m = addr.getDefiningOp<cir::GetMemberOp>();
      if (m && isRefType(pointeeOf(m.getAddr().getType())))
        return m.getAddr();
      return {};
    };
    if (auto ld = dyn_cast<cir::LoadOp>(op)) {
      if (ld.isVolatileOrAtomic())
        continue;
      if (Value ref = refOfMember(ld.getAddr())) {
        Value r = cir::LoadOp::create(b, loc, ref);
        ld.replaceAllUsesWith(UnrealizedConversionCastOp::create(
                                  b, loc, ld.getType(), r)
                                  .getResult(0));
        ld.erase();
        changed = true;
        continue;
      }
      if (isLeafType(ld.getType()))
        continue;
      const SmallVector<Leaf> *leaves = layout.leaves(ld.getType());
      if (!leaves || !llvm::all_of(ld->getUsers(), [&](Operation *u) {
            auto st = dyn_cast<cir::StoreOp>(u);
            return st && !st.isVolatileOrAtomic();
          }))
        continue;
      SmallVector<Value> vals;
      for (const Leaf &l : *leaves)
        vals.push_back(cir::LoadOp::create(
            b, loc, leafPointer(loc, ld.getAddr(), l.path)));
      parts[ld.getResult()] = std::move(vals);
      changed = true;
      continue;
    }
    if (auto st = dyn_cast<cir::StoreOp>(op)) {
      if (st.isVolatileOrAtomic())
        continue;
      if (Value ref = refOfMember(st.getAddr())) {
        Value r = UnrealizedConversionCastOp::create(
                      b, loc, pointeeOf(ref.getType()), st.getValue())
                      .getResult(0);
        cir::StoreOp::create(b, loc, r, ref);
        st.erase();
        changed = true;
        continue;
      }
      Type t = st.getValue().getType();
      if (isLeafType(t))
        continue;
      const SmallVector<Leaf> *leaves = layout.leaves(t);
      if (!leaves)
        continue;
      SmallVector<Value> vals;
      if (auto it = parts.find(st.getValue()); it != parts.end()) {
        vals = it->second;
      } else if (auto c = st.getValue().getDefiningOp<cir::ConstantOp>()) {
        llvm::DenseMap<int64_t, TypedAttr> consts;
        bool undef = isa<cir::UndefAttr, cir::PoisonAttr>(c.getValue());
        if (!undef && !constLeaves(c.getValue(), 0, consts))
          continue;
        for (const Leaf &l : *leaves) {
          TypedAttr a = consts.lookup(l.offset);
          if (!a)
            a = undef ? TypedAttr(cir::UndefAttr::get(l.type))
                      : b.getZeroInitAttr(l.type);
          vals.push_back(materialize(loc, a, l.type));
        }
      }
      if (vals.size() != leaves->size() || llvm::is_contained(vals, Value()))
        continue;
      for (auto [l, v] : llvm::zip(*leaves, vals))
        cir::StoreOp::create(b, loc, v,
                             leafPointer(loc, st.getAddr(), l.path));
      st.erase();
      changed = true;
      continue;
    }
    if (auto cp = dyn_cast<cir::CopyOp>(op)) {
      Type t = pointeeOf(cp.getSrc().getType());
      if (cp.getIsVolatile())
        continue;
      const SmallVector<Leaf> *leaves = layout.leaves(t);
      if (!leaves)
        continue;
      SmallVector<Value> vals;
      for (const Leaf &l : *leaves)
        vals.push_back(cir::LoadOp::create(
            b, loc, leafPointer(loc, cp.getSrc(), l.path)));
      for (auto [l, v] : llvm::zip(*leaves, vals))
        cir::StoreOp::create(b, loc, v, leafPointer(loc, cp.getDst(), l.path));
      cp.erase();
      changed = true;
      continue;
    }
    if (isa<cir::MemCpyOp, cir::MemMoveOp>(op)) {
      auto mc = dyn_cast<cir::MemCpyOp>(op);
      Value dst = op->getOperand(0), src = op->getOperand(1);
      if (mc) {
        dst = mc.getDst();
        src = mc.getSrc();
      } else {
        dst = cast<cir::MemMoveOp>(op).getDst();
        src = cast<cir::MemMoveOp>(op).getSrc();
      }
      std::optional<int64_t> n =
          ev.evalInt(mc ? mc.getLen() : cast<cir::MemMoveOp>(op).getLen());
      SmallVector<Piece> from, to;
      if (!n || !byteRange(src, *n, from) || !byteRange(dst, *n, to) ||
          from.size() != to.size())
        continue;
      bool ok = true;
      for (auto [f, t] : llvm::zip(from, to))
        ok &= f.offset == t.offset && convertible(f.type, t.type);
      if (!ok)
        continue;
      SmallVector<Value> vals;
      for (auto [f, t] : llvm::zip(from, to))
        vals.push_back(convert(
            loc, cir::LoadOp::create(b, loc, f.pointer(loc)), t.type));
      for (auto [t, v] : llvm::zip(to, vals))
        cir::StoreOp::create(b, loc, v, t.pointer(loc));
      op->erase();
      changed = true;
      continue;
    }
    if (auto ms = dyn_cast<cir::MemSetOp>(op)) {
      std::optional<int64_t> n = ev.evalInt(ms.getLen()),
                             v = ev.evalInt(ms.getVal());
      SmallVector<Piece> to;
      if (!n || !v || !byteRange(ms.getDst(), *n, to))
        continue;
      if (*v != 0 && !llvm::all_of(to, [](const Piece &p) {
            return isa<cir::IntType>(p.type);
          }))
        continue;
      for (const Piece &p : to) {
        TypedAttr a = b.getZeroInitAttr(p.type);
        if (auto it = dyn_cast<cir::IntType>(p.type))
          a = cir::IntAttr::get(it,
                                APInt::getSplat(it.getWidth(), APInt(8, *v)));
        cir::StoreOp::create(b, loc, cir::ConstantOp::create(b, loc, a),
                             p.pointer(loc));
      }
      ms.erase();
      changed = true;
    }
  }
  for (auto &[v, vals] : parts) {
    Operation *def = v.getDefiningOp();
    if (def->use_empty())
      def->erase();
  }
  return changed;
}

// A slot holding a pointer that is stored once, before every load of it: a
// reference, this, a closure's captures, a function pointer parameter.
bool LocalMemory::forwardPointers() {
  bool changed = false;
  DominanceInfo dom(func);
  SmallVector<cir::AllocaOp> slots;
  func.walk([&](cir::AllocaOp a) {
    if (isa<cir::PointerType>(a.getAllocaType()))
      slots.push_back(a);
  });
  for (cir::AllocaOp a : slots) {
    cir::StoreOp store;
    SmallVector<cir::LoadOp> loads;
    bool ok = true;
    for (Operation *u : a->getUsers()) {
      auto st = dyn_cast<cir::StoreOp>(u);
      auto ld = dyn_cast<cir::LoadOp>(u);
      if (st && st.getAddr() == a.getAddr() && st.getValue() != a.getAddr() &&
          !store && !st.isVolatileOrAtomic())
        store = st;
      else if (ld && !ld.isVolatileOrAtomic() &&
               ld.getType() == a.getAllocaType())
        loads.push_back(ld);
      else
        ok = false;
    }
    if (!ok || !store ||
        !llvm::all_of(loads, [&](cir::LoadOp ld) {
          return dom.properlyDominates(store.getOperation(), ld);
        }))
      continue;
    for (cir::LoadOp ld : loads) {
      ld.replaceAllUsesWith(store.getValue());
      ld.erase();
    }
    store.erase();
    a.erase();
    changed = true;
  }
  return changed;
}

// Objects that only have accesses at constant offsets -> one slot per leaf.
bool LocalMemory::splitObjects() {
  Evaluator ev(layout);
  struct Access {
    Operation *op;
    int64_t offset;
    Type type;
  };
  struct Info {
    SmallVector<Access> accesses;
    bool whole = false; // the address itself is used: keep the object
  };
  llvm::MapVector<Operation *, Info> objects;
  func.walk([&](cir::AllocaOp a) { objects[a]; });
  bool changed = false;
  auto escape = [&](Value v) {
    Operation *def = resolve(v, layout, ev).base.getDefiningOp();
    if (def && isa<cir::AllocaOp>(def))
      objects[def].whole = true;
  };
  auto access = [&](Operation *op, Value addr, Type t) {
    Address a = resolve(addr, layout, ev);
    Operation *def = a.base.getDefiningOp();
    if (!def || !isa<cir::AllocaOp>(def))
      return;
    Info &info = objects[def];
    if (!a.terms.empty())
      info.whole = true;
    info.accesses.push_back({op, a.offset, t});
  };
  SmallVector<cir::LoadOp> tableLoads;
  func.walk([&](Operation *op) {
    if (auto ld = dyn_cast<cir::LoadOp>(op)) {
      if (ld.isVolatileOrAtomic())
        return escape(ld.getAddr());
      if (Operation *def = resolve(ld.getAddr(), layout, ev).base.getDefiningOp();
          def && isa<cir::GetGlobalOp>(def))
        tableLoads.push_back(ld);
      return access(op, ld.getAddr(), ld.getType());
    }
    if (auto st = dyn_cast<cir::StoreOp>(op)) {
      if (isa<cir::PointerType>(st.getValue().getType()))
        escape(st.getValue());
      if (st.isVolatileOrAtomic())
        return escape(st.getAddr());
      return access(op, st.getAddr(), st.getValue().getType());
    }
    if (isAddressOp(op))
      return;
    for (Value v : op->getOperands())
      if (isDataPointer(v.getType()))
        escape(v);
  });

  for (cir::LoadOp ld : tableLoads) {
    Address a = resolve(ld.getAddr(), layout, ev);
    auto g = dyn_cast_or_null<cir::GlobalOp>(
        lookupGlobal(a.base.getDefiningOp<cir::GetGlobalOp>()));
    if (!g || !g.getConstant() || !a.terms.empty())
      continue;
    const SmallVector<Leaf> *leaves = layout.leaves(g.getSymType());
    if (!leaves)
      continue;
    const Leaf *leaf = llvm::find_if(
        *leaves, [&](const Leaf &l) { return l.offset == a.offset; });
    if (leaf == leaves->end() || !convertible(leaf->type, ld.getType()))
      continue;
    TypedAttr c = leafConstant(g, *leaf);
    if (!c)
      continue;
    b.setInsertionPoint(ld);
    Value v = materialize(ld.getLoc(), c, ld.getType());
    if (!v)
      continue;
    ld.replaceAllUsesWith(v);
    ld.erase();
    changed = true;
  }

  for (auto &[op, info] : objects) {
    auto a = cast<cir::AllocaOp>(op);
    if (info.whole || info.accesses.empty() || a.isDynamic())
      continue;
    Type t = a.getAllocaType();
    // A scalar slot that mem2reg takes as it is.
    if (isLeafType(t) && llvm::all_of(info.accesses, [&](const Access &x) {
          Value addr = isa<cir::LoadOp>(x.op) ? cast<cir::LoadOp>(x.op).getAddr()
                                              : cast<cir::StoreOp>(x.op).getAddr();
          return addr == a.getAddr() && x.type == t;
        }))
      continue;
    const SmallVector<Leaf> *leaves = layout.leaves(t);
    if (!leaves) {
      reasons[op] = "it has a bit-field or is too large to keep in registers";
      continue;
    }
    llvm::DenseMap<int64_t, unsigned> at;
    for (auto [i, l] : llvm::enumerate(*leaves))
      at.try_emplace(l.offset, i);
    SmallVector<unsigned> leafOf;
    for (const Access &x : info.accesses) {
      auto it = at.find(x.offset);
      if (it == at.end() || !convertible((*leaves)[it->second].type, x.type)) {
        std::string s;
        llvm::raw_string_ostream(s)
            << "it is accessed at byte " << x.offset << " as another type";
        reasons[op] = s;
        break;
      }
      leafOf.push_back(it->second);
    }
    if (leafOf.size() != info.accesses.size())
      continue;
    llvm::DenseMap<unsigned, Value> cells;
    for (auto [x, i] : llvm::zip(info.accesses, leafOf)) {
      const Leaf &l = (*leaves)[i];
      Value &cell = cells[i];
      if (!cell) {
        b.setInsertionPoint(a);
        std::string name = a.getName().str();
        for (unsigned p : l.path)
          name += "." + std::to_string(p);
        cell = b.createAlloca(a.getLoc(), b.getPointerTo(l.type), name,
                              b.getI64IntegerAttr(layout.size(l.type)));
      }
      b.setInsertionPoint(x.op);
      if (auto ld = dyn_cast<cir::LoadOp>(x.op)) {
        Value v = cir::LoadOp::create(b, ld.getLoc(), cell);
        ld.replaceAllUsesWith(convert(ld.getLoc(), v, ld.getType()));
      } else {
        auto st = cast<cir::StoreOp>(x.op);
        cir::StoreOp::create(b, st.getLoc(),
                             convert(st.getLoc(), st.getValue(), l.type), cell);
      }
      x.op->erase();
    }
    changed = true;
  }
  if (changed)
    eraseDead();
  return changed;
}

// The slots with all their accesses in one block, in one pass over the block:
// mem2reg walks the block once per slot, too slow for the thousands of slots
// of an array.
bool LocalMemory::promoteInBlocks() {
  llvm::MapVector<Block *, SmallVector<cir::AllocaOp>> slots;
  func.walk([&](cir::AllocaOp a) {
    if (!isLeafType(a.getAllocaType()) || a.isDynamic() || a->use_empty())
      return;
    Block *blk = a->getUsers().begin()->getBlock();
    if (llvm::all_of(a->getUsers(), [&](Operation *u) {
          if (u->getBlock() != blk)
            return false;
          if (auto ld = dyn_cast<cir::LoadOp>(u))
            return !ld.isVolatileOrAtomic() && ld.getType() == a.getAllocaType();
          auto st = dyn_cast<cir::StoreOp>(u);
          return st && !st.isVolatileOrAtomic() &&
                 st.getValue() != a.getAddr() &&
                 st.getValue().getType() == a.getAllocaType();
        }))
      slots[blk].push_back(a);
  });
  auto slotOf = [](Operation &op) -> Value {
    if (auto ld = dyn_cast<cir::LoadOp>(op))
      return ld.getAddr();
    if (auto st = dyn_cast<cir::StoreOp>(op))
      return st.getAddr();
    return {};
  };
  bool changed = false;
  for (auto &[blk, allocas] : slots) {
    llvm::DenseMap<Value, Value> now; // slot -> what it holds
    for (cir::AllocaOp a : allocas)
      now[a.getAddr()] = {};
    // A slot from outside the block that is read first keeps its value from
    // one iteration to the next.
    llvm::DenseSet<Value> seen;
    for (Operation &op : *blk)
      if (Value s = slotOf(op); s && now.contains(s) && seen.insert(s).second &&
                                isa<cir::LoadOp>(op) &&
                                s.getParentBlock() != blk)
        now.erase(s);
    for (Operation &op : llvm::make_early_inc_range(*blk)) {
      Value s = slotOf(op);
      auto it = s ? now.find(s) : now.end();
      if (it == now.end())
        continue;
      if (auto st = dyn_cast<cir::StoreOp>(op)) {
        it->second = st.getValue();
      } else {
        if (!it->second) {
          b.setInsertionPoint(&op);
          it->second = cir::ConstantOp::create(
              b, op.getLoc(), cir::UndefAttr::get(op.getResult(0).getType()));
        }
        op.getResult(0).replaceAllUsesWith(it->second);
      }
      op.erase();
    }
    for (cir::AllocaOp a : allocas)
      if (a->use_empty()) {
        a.erase();
        changed = true;
      }
  }
  return changed;
}

bool LocalMemory::promoteScalars() {
  bool changed = promoteInBlocks();
  for (int i = 0; i < 16; ++i) {
    SmallVector<PromotableAllocationOpInterface> slots;
    func.walk([&](cir::AllocaOp a) {
      if (isLeafType(a.getAllocaType()))
        slots.push_back(a);
    });
    if (slots.empty())
      break;
    DominanceInfo dom(func);
    DataLayout dl = DataLayout::closest(func);
    OpBuilder ob = OpBuilder::atBlockBegin(&func.getBody().front());
    if (failed(tryToPromoteMemorySlots(slots, ob, dl, dom)))
      break;
    changed = true;
  }
  return changed;
}

// Ops without side effects whose results nobody uses.
void LocalMemory::eraseDead() {
  for (bool again = true; again;) {
    again = false;
    // Last op first, so that one walk removes a whole chain. CIR does not mark
    // get_element, the class casts, cast and cmp as Pure.
    func.walk<WalkOrder::PostOrder, ReverseIterator>([&](Operation *op) {
      if (op == func || !op->use_empty() || op->getNumRegions() ||
          op->getNumResults() == 0)
        return;
      bool pure = isa<cir::LoadOp, cir::AllocaOp, cir::CastOp, cir::CmpOp,
                      cir::GetGlobalOp, cir::ConstantOp,
                      UnrealizedConversionCastOp>(op) ||
                  isAddressOp(op) || isPure(op);
      if (auto ld = dyn_cast<cir::LoadOp>(op); ld && ld.isVolatileOrAtomic())
        pure = false;
      if (pure)
        op->erase();
    });
    // A slot that is only stored to.
    SmallVector<cir::AllocaOp> slots;
    func.walk([&](cir::AllocaOp a) { slots.push_back(a); });
    for (cir::AllocaOp a : slots) {
      if (a->use_empty() || !llvm::all_of(a->getUsers(), [&](Operation *u) {
            auto st = dyn_cast<cir::StoreOp>(u);
            return (st && st.getValue() != a.getAddr() &&
                    !st.isVolatileOrAtomic()) ||
                   isa<cir::LifetimeStartOp, cir::LifetimeEndOp>(u);
          }))
        continue;
      for (Operation *u : llvm::make_early_inc_range(a->getUsers()))
        u->erase();
      a.erase();
      again = true;
    }
  }
}

// Integer and bool results with a known value, and branches on them.
bool LocalMemory::foldConstants() {
  bool changed = false;
  Evaluator ev(layout);
  SmallVector<std::pair<Operation *, Const>> known;
  func.walk([&](Operation *op) {
    if (op->getNumRegions() || op->getNumResults() != 1 ||
        op->hasTrait<OpTrait::ConstantLike>() || op->use_empty() ||
        isa<cir::LoadOp, cir::CallOp, cir::ConstantOp>(op))
      return;
    Type t = op->getResult(0).getType();
    if (!isa<cir::IntType, cir::BoolType, IntegerType>(t))
      return;
    if (Const c = ev.eval(op->getResult(0)); c.kind == Const::Int)
      known.push_back({op, c});
  });
  for (auto &[op, c] : known) {
    b.setInsertionPoint(op);
    Type t = op->getResult(0).getType();
    Value v;
    if (auto it = dyn_cast<cir::IntType>(t))
      v = cir::ConstantOp::create(b, op->getLoc(),
                                  cir::IntAttr::get(it, c.value));
    else if (isa<cir::BoolType>(t))
      v = b.getBool(!c.value.isZero(), op->getLoc());
    else
      v = arith::ConstantOp::create(b, op->getLoc(),
                                    b.getIntegerAttr(t, c.value));
    op->getResult(0).replaceAllUsesWith(v);
    changed = true;
  }
  // VmemRef{x.ptr}: ref -> pointer -> ref.
  func.walk([&](UnrealizedConversionCastOp c) {
    if (c->getNumOperands() != 1 || !isRefType(c.getResult(0).getType()))
      return;
    Value src = c.getOperand(0);
    while (true) {
      Operation *def = src.getDefiningOp();
      if (def && isa<UnrealizedConversionCastOp>(def) &&
          def->getNumOperands() == 1 && isRefType(def->getOperand(0).getType()))
        src = def->getOperand(0);
      else if (def && isAddressOp(def) && isa<cir::CastOp>(def))
        src = def->getOperand(0);
      else
        break;
    }
    if (src == c.getOperand(0) || !isRefType(src.getType()))
      return;
    if (src.getType() == c.getResult(0).getType())
      c.getResult(0).replaceAllUsesWith(src);
    else
      c->setOperand(0, src);
    changed = true;
  });
  SmallVector<Operation *> ifs;
  func.walk([&](Operation *op) {
    if (isa<scf::IfOp, cir::IfOp, cir::SelectOp>(op))
      ifs.push_back(op);
  });
  for (Operation *op : ifs) {
    Evaluator fresh(layout);
    if (auto s = dyn_cast<cir::SelectOp>(op)) {
      if (!isa<cir::BoolType>(s.getCondition().getType()))
        continue;
      if (std::optional<bool> c = fresh.evalBool(s.getCondition())) {
        s.replaceAllUsesWith(*c ? s.getTrueValue() : s.getFalseValue());
        s.erase();
        changed = true;
      }
      continue;
    }
    std::optional<bool> c = fresh.evalBool(op->getOperand(0));
    if (!c)
      continue;
    Region &r = op->getRegion(*c ? 0 : 1);
    if (!r.empty()) {
      if (!r.hasOneBlock())
        continue;
      Block &blk = r.front();
      Operation *term = blk.getTerminator();
      if (!isa<scf::YieldOp, cir::YieldOp>(term))
        continue;
      SmallVector<Value> yielded(term->getOperands());
      term->erase();
      op->getBlock()->getOperations().splice(Block::iterator(op),
                                             blk.getOperations());
      op->replaceAllUsesWith(yielded);
    }
    op->erase();
    changed = true;
  }
  return changed;
}

//===----------------------------------------------------------------------===//
// Unrolling
//===----------------------------------------------------------------------===//

// The loops whose variables (or results) v is computed from.
void LocalMemory::loopsBehind(Value v, SetVector<Operation *> &loops,
                              llvm::DenseSet<Value> &seen) {
  if (!seen.insert(v).second)
    return;
  Operation *def = v.getDefiningOp();
  Operation *owner =
      def ? def : cast<BlockArgument>(v).getOwner()->getParentOp();
  if (isa<scf::ForOp, scf::WhileOp>(owner)) {
    loops.insert(owner);
    return;
  }
  if (!def)
    return;
  if (def->getNumRegions()) {
    unsigned n = cast<OpResult>(v).getResultNumber();
    for (Region &r : def->getRegions())
      if (r.hasOneBlock() && isa<scf::YieldOp>(r.front().getTerminator()) &&
          n < r.front().getTerminator()->getNumOperands())
        loopsBehind(r.front().getTerminator()->getOperand(n), loops, seen);
  }
  for (Value o : def->getOperands())
    loopsBehind(o, loops, seen);
}

// The number of iterations when every condition can be evaluated.
std::optional<int64_t> LocalMemory::tripCount(Operation *loop) {
  Evaluator ev(layout);
  if (auto f = dyn_cast<scf::ForOp>(loop)) {
    std::optional<int64_t> lb = ev.evalInt(f.getLowerBound()),
                           ub = ev.evalInt(f.getUpperBound()),
                           st = ev.evalInt(f.getStep());
    if (!lb || !ub || !st || *st <= 0)
      return std::nullopt;
    return *ub <= *lb ? 0 : (*ub - *lb + *st - 1) / *st;
  }
  auto w = cast<scf::WhileOp>(loop);
  SmallVector<Const> vars;
  for (Value v : w.getInits())
    vars.push_back(ev.eval(v));
  for (int64_t n = 0; n <= kMaxTrip; ++n) {
    Evaluator it(layout);
    for (auto [arg, c] : llvm::zip(w.getBeforeArguments(), vars))
      it.bind(arg, c);
    std::optional<bool> go = it.evalBool(w.getConditionOp().getCondition());
    if (!go)
      return std::nullopt;
    if (!*go)
      return n;
    for (auto [arg, v] :
         llvm::zip(w.getAfterArguments(), w.getConditionOp().getArgs()))
      it.bind(arg, it.eval(v));
    vars.clear();
    for (Value v : w.getYieldOp().getOperands())
      vars.push_back(it.eval(v));
  }
  return std::nullopt;
}

void LocalMemory::unroll(Operation *loop, int64_t trips) {
  OpBuilder ob(loop);
  auto clone = [&](Block &blk, ValueRange args) {
    IRMapping map;
    map.map(blk.getArguments(), args);
    for (Operation &op : blk.without_terminator())
      ob.clone(op, map);
    SmallVector<Value> out;
    for (Value v : blk.getTerminator()->getOperands())
      out.push_back(map.lookupOrDefault(v));
    return out;
  };
  SmallVector<Value> vars;
  if (auto f = dyn_cast<scf::ForOp>(loop)) {
    Evaluator ev(layout);
    int64_t lb = *ev.evalInt(f.getLowerBound()), st = *ev.evalInt(f.getStep());
    vars.assign(f.getInitArgs().begin(), f.getInitArgs().end());
    for (int64_t n = 0; n < trips; ++n) {
      SmallVector<Value> args{arith::ConstantOp::create(
          ob, loop->getLoc(),
          ob.getIntegerAttr(f.getInductionVar().getType(), lb + n * st))};
      llvm::append_range(args, vars);
      vars = clone(*f.getBody(), args);
    }
  } else {
    auto w = cast<scf::WhileOp>(loop);
    vars.assign(w.getInits().begin(), w.getInits().end());
    for (int64_t n = 0;; ++n) {
      vars = clone(w.getBefore().front(), vars);
      vars.erase(vars.begin()); // the condition
      if (n == trips)
        break;
      vars = clone(w.getAfter().front(), vars);
    }
  }
  loop->replaceAllUsesWith(vars);
  loop->erase();
}

// Unrolls the loops whose variables reach the address of a local (or carry a
// pointer or a ref). Outer loops first: an inner loop's bounds may depend on
// them, so the loops inside one that was unrolled wait for the next call.
bool LocalMemory::unrollLoops() {
  Evaluator ev(layout);
  SetVector<Operation *> loops;
  llvm::DenseSet<Value> seen;
  auto address = [&](Value ptr) {
    Address a = resolve(ptr, layout, ev);
    for (const Term &t : a.terms)
      loopsBehind(t.index, loops, seen);
    Operation *def = a.base.getDefiningOp();
    if (!def || !isa<cir::AllocaOp, cir::GetGlobalOp>(def))
      loopsBehind(a.base, loops, seen);
  };
  func.walk([&](Operation *op) {
    if (auto ld = dyn_cast<cir::LoadOp>(op))
      address(ld.getAddr());
    else if (auto st = dyn_cast<cir::StoreOp>(op))
      address(st.getAddr());
    else if (auto call = dyn_cast<cir::CallOp>(op)) {
      for (Value v : call.getArgOperands())
        if (isRefType(v.getType()) &&
            (!v.getDefiningOp() || isScfRegionOp(v.getDefiningOp()) ||
             isa<cir::SelectOp>(v.getDefiningOp())))
          loopsBehind(v, loops, seen);
    } else if (isa<scf::ForOp, scf::WhileOp>(op)) {
      for (Region &r : op->getRegions())
        for (BlockArgument arg : r.getArguments())
          if (isDataPointer(arg.getType()) || isRefType(arg.getType()))
            loops.insert(op);
    }
  });
  auto depth = [](Operation *op) {
    int d = 0;
    while ((op = op->getParentOp()))
      ++d;
    return d;
  };
  SmallVector<Operation *> order(loops.begin(), loops.end());
  llvm::stable_sort(order, [&](Operation *x, Operation *y) {
    return depth(x) < depth(y);
  });
  llvm::DenseMap<Operation *, std::optional<int64_t>> known;
  auto tripsOf = [&](Operation *loop) {
    auto [it, isNew] = known.try_emplace(loop);
    if (isNew)
      it->second = tripCount(loop);
    std::optional<int64_t> n = it->second;
    return n && *n <= kMaxTrip ? n : std::nullopt;
  };
  // The number of ops that op becomes when the loops in it are unrolled, too.
  std::function<int64_t(Operation *)> size = [&](Operation *op) {
    int64_t n = 0;
    for (Region &r : op->getRegions())
      for (Block &blk : r)
        for (Operation &o : blk)
          n = std::min(n + 1 + size(&o), 2 * kMaxUnrolledOps);
    if (!loops.contains(op))
      return n;
    std::optional<int64_t> trips = tripsOf(op);
    return trips ? std::min(n * std::max<int64_t>(*trips, 1),
                            2 * kMaxUnrolledOps)
                 : n;
  };
  int64_t total = 0;
  func.walk([&](Operation *) { ++total; });
  llvm::DenseSet<Operation *> done; // loops in an unrolled one are gone, too
  for (Operation *loop : order) {
    if (done.contains(loop))
      continue;
    std::optional<int64_t> trips = tripsOf(loop);
    if (!trips)
      continue;
    int64_t ops = size(loop);
    if (ops > kMaxUnrolledOps || total + ops > kMaxKernelOps)
      continue;
    total += ops;
    loop->walk([&](Operation *op) { done.insert(op); });
    unroll(loop, *trips);
  }
  return !done.empty();
}

//===----------------------------------------------------------------------===//
// Run-time addresses
//===----------------------------------------------------------------------===//

// Values that carry a pointer (or ref) from one path or iteration to another,
// and the operands that feed them.
void collectWeb(cir::FuncOp func, llvm::function_ref<bool(Type)> want,
                SmallVectorImpl<Value> &values,
                SmallVectorImpl<OpOperand *> &feeds) {
  func.walk([&](Operation *op) {
    if (isScfRegionOp(op)) {
      for (Value r : op->getResults())
        if (want(r.getType()))
          values.push_back(r);
      for (Region &r : op->getRegions())
        for (Block &blk : r)
          for (BlockArgument arg : blk.getArguments())
            if (want(arg.getType()))
              values.push_back(arg);
    } else if (auto s = dyn_cast<cir::SelectOp>(op)) {
      if (want(s.getType()))
        values.push_back(s.getResult());
    } else if (!isa<scf::YieldOp, scf::ConditionOp>(op)) {
      return;
    }
    for (OpOperand &o : op->getOpOperands())
      if (want(o.get().getType()))
        feeds.push_back(&o);
  });
}

// The web values that receive the operand.
SmallVector<Value, 2> receivers(OpOperand &o) {
  Operation *op = o.getOwner();
  unsigned n = o.getOperandNumber();
  if (isa<cir::SelectOp>(op))
    return {op->getResult(0)};
  if (auto f = dyn_cast<scf::ForOp>(op)) {
    unsigned i = n - f.getNumControlOperands();
    return {f.getRegionIterArg(i), f.getResult(i)};
  }
  if (auto w = dyn_cast<scf::WhileOp>(op))
    return {w.getBeforeArguments()[n]};
  if (isa<scf::ConditionOp>(op)) {
    auto w = cast<scf::WhileOp>(op->getParentOp());
    return {w.getAfterArguments()[n - 1], w.getResult(n - 1)};
  }
  Operation *parent = op->getParentOp();
  if (auto f = dyn_cast<scf::ForOp>(parent))
    return {f.getRegionIterArg(n), f.getResult(n)};
  if (auto w = dyn_cast<scf::WhileOp>(parent))
    return {w.getBeforeArguments()[n]};
  return {parent->getResult(n)}; // scf.if, scf.execute_region
}

LogicalResult LocalMemory::lowerDynamic() {
  struct Object {
    Operation *op; // cir.alloca or cir.global
    Type type;
    const SmallVector<Leaf> *leaves = nullptr;
    int64_t address = 0;
    llvm::DenseMap<unsigned, Value> cells; // alloca: leaf -> slot
    SetVector<Object *> pointers;          // what its pointer leaves hold
  };
  Evaluator ev(layout);
  llvm::MapVector<Operation *, std::unique_ptr<Object>> objects;
  auto objectOf = [&](Value base) -> Object * {
    Operation *def = base.getDefiningOp();
    if (!def)
      return nullptr;
    if (auto g = dyn_cast<cir::GetGlobalOp>(def))
      def = dyn_cast_or_null<cir::GlobalOp>(lookupGlobal(g));
    if (!def || !isa<cir::AllocaOp, cir::GlobalOp>(def))
      return nullptr;
    auto it = objects.find(def);
    return it == objects.end() ? nullptr : it->second.get();
  };

  // What has to go: every alloca still here, and the tables still read.
  int64_t next = 64;
  auto addObject = [&](Operation *op, Type t) {
    auto [it, isNew] = objects.try_emplace(op);
    if (!isNew)
      return;
    it->second = std::make_unique<Object>();
    Object &o = *it->second;
    o.op = op;
    o.type = t;
    o.leaves = layout.leaves(t);
    o.address = next;
    next += llvm::alignTo(layout.size(t), 64) + 64;
  };
  func.walk([&](Operation *op) {
    if (auto a = dyn_cast<cir::AllocaOp>(op)) {
      if (!a.isDynamic())
        addObject(a, a.getAllocaType());
    } else if (auto g = dyn_cast<cir::GetGlobalOp>(op)) {
      auto target = dyn_cast_or_null<cir::GlobalOp>(lookupGlobal(g));
      if (target && target.getConstant())
        addObject(target, target.getSymType());
    }
  });
  if (objects.empty())
    return success();
  for (auto &[op, o] : objects)
    if (!o->leaves) {
      reasons.try_emplace(
          op, "it has a bit-field or is too large to keep in registers");
      return failure();
    }

  // Points-to sets.
  SmallVector<Value> web;
  SmallVector<OpOperand *> feeds;
  collectWeb(func, isDataPointer, web, feeds);
  llvm::DenseMap<Value, SetVector<Object *>> pts;
  auto targets = [&](Value ptr) {
    SetVector<Object *> r;
    Value base = resolve(ptr, layout, ev).base;
    if (Object *o = objectOf(base))
      r.insert(o);
    else if (auto it = pts.find(base); it != pts.end())
      r = it->second;
    return r;
  };
  SmallVector<cir::LoadOp> loads;
  SmallVector<cir::StoreOp> stores;
  func.walk([&](cir::LoadOp l) { loads.push_back(l); });
  func.walk([&](cir::StoreOp s) { stores.push_back(s); });
  // Pointers inside constant tables.
  for (auto &[op, o] : objects)
    if (auto g = dyn_cast<cir::GlobalOp>(op))
      for (const Leaf &l : *o->leaves)
        if (isDataPointer(l.type))
          if (TypedAttr c = leafConstant(g, l); c && isa<cir::GlobalViewAttr>(c)) {
            reasons.try_emplace(op, "it is a table of pointers indexed at run "
                                    "time");
            return failure();
          }
  for (bool again = true; again;) {
    again = false;
    auto merge = [&](SetVector<Object *> &into, const SetVector<Object *> &from) {
      size_t n = into.size();
      into.insert(from.begin(), from.end());
      again |= into.size() != n;
    };
    for (OpOperand *o : feeds) {
      SetVector<Object *> t = targets(o->get());
      for (Value v : receivers(*o))
        merge(pts[v], t);
    }
    for (cir::StoreOp s : stores)
      if (isDataPointer(s.getValue().getType())) {
        SetVector<Object *> t = targets(s.getValue());
        for (Object *o : targets(s.getAddr()))
          merge(o->pointers, t);
      }
    for (cir::LoadOp l : loads)
      if (isDataPointer(l.getType()))
        for (Object *o : targets(l.getAddr()))
          merge(pts[l.getResult()], o->pointers);
  }

  // Every pointer that is stored or carried becomes an s32 address.
  llvm::DenseMap<Value, Value> intOf;
  SmallVector<UnrealizedConversionCastOp> webCasts;
  for (Value v : web) {
    if (auto arg = dyn_cast<BlockArgument>(v))
      b.setInsertionPointToStart(arg.getOwner());
    else
      b.setInsertionPointAfter(v.getDefiningOp());
    auto c = UnrealizedConversionCastOp::create(b, v.getLoc(), s32(), v);
    intOf[v] = c.getResult(0);
    webCasts.push_back(c);
  }
  Operation *foreign = nullptr; // a pointer that is not into a local
  auto addressOf = [&](Location loc, Value ptr) -> Value {
    Address a = resolve(ptr, layout, ev);
    Value base;
    int64_t offset = a.offset;
    if (Object *o = objectOf(a.base))
      offset += o->address;
    else if (Value v = intOf.lookup(a.base))
      base = v;
    else if (auto c = a.base.getDefiningOp<cir::ConstantOp>();
             !c || !isa<cir::ConstPtrAttr, cir::ZeroAttr, cir::UndefAttr,
                        cir::PoisonAttr>(c.getValue())) {
      foreign = a.base.getDefiningOp() ? a.base.getDefiningOp()
                                       : a.base.getParentBlock()->getParentOp();
      return {};
    }
    if (Value l = linear(loc, a.terms))
      base = base ? Value(cir::AddOp::create(b, loc, base, l)) : l;
    if (!base)
      return constS32(loc, offset);
    return offset ? Value(cir::AddOp::create(b, loc, base,
                                             constS32(loc, offset)))
                  : base;
  };

  for (auto &[op, o] : objects) {
    auto a = dyn_cast<cir::AllocaOp>(op);
    if (!a)
      continue;
    b.setInsertionPoint(a);
    for (auto [i, l] : llvm::enumerate(*o->leaves)) {
      Type t = isDataPointer(l.type) ? s32() : l.type;
      std::string name = a.getName().str();
      for (unsigned p : l.path)
        name += "." + std::to_string(p);
      o->cells[i] = b.createAlloca(a.getLoc(), b.getPointerTo(t), name,
                                   b.getI64IntegerAttr(layout.size(l.type)));
    }
  }

  // One leaf that an access may touch: it does when selector == key.
  struct Candidate {
    int64_t key;
    Object *object;
    unsigned leaf;
  };
  Value selector;
  SmallVector<Candidate> cands;
  auto candidates = [&](Operation *op, Value ptr, Type t) -> LogicalResult {
    Location loc = op->getLoc();
    cands.clear();
    selector = {};
    Address a = resolve(ptr, layout, ev);
    auto matches = [&](const Leaf &l) { return convertible(l.type, t); };
    if (Object *o = objectOf(a.base)) {
      bool single = a.terms.size() == 1;
      for (auto [i, l] : llvm::enumerate(*o->leaves)) {
        int64_t d = l.offset - a.offset;
        if (a.terms.empty()) {
          if (d == 0 && matches(l))
            cands.push_back({0, o, unsigned(i)});
          continue;
        }
        if (!matches(l))
          continue;
        if (single) {
          const Term &x = a.terms[0];
          if (d % x.stride != 0 ||
              (x.count && (d < 0 || d / x.stride >= x.count)))
            continue;
          cands.push_back({d / x.stride, o, unsigned(i)});
          continue;
        }
        // Reachable: d = sum(j * stride) with every j in range.
        std::function<bool(size_t, int64_t)> reach = [&](size_t k, int64_t r) {
          if (k == a.terms.size())
            return r == 0;
          const Term &x = a.terms[k];
          if (!x.count)
            return true;
          for (int64_t j = 0; j < x.count; ++j)
            if (reach(k + 1, r - j * x.stride))
              return true;
          return false;
        };
        if (reach(0, d))
          cands.push_back({d, o, unsigned(i)});
      }
      if (cands.empty())
        return error(op, "this index is outside of the array");
      if (cands.size() > 1)
        selector = single ? toS32(loc, a.terms[0].index)
                          : linear(loc, a.terms);
      return success();
    }
    SetVector<Object *> objs = targets(ptr);
    for (Object *o : objs)
      for (auto [i, l] : llvm::enumerate(*o->leaves))
        if (matches(l))
          cands.push_back({o->address + l.offset, o, unsigned(i)});
    selector = addressOf(loc, ptr);
    if (foreign)
      return failure();
    if (cands.empty())
      return error(op, "this pointer does not point into a local variable or "
                       "a constexpr table");
    return success();
  };
  size_t selects = 0;
  auto tooMany = [&](Operation *op) -> LogicalResult {
    selects += cands.size() > 1 ? cands.size() : 0;
    if (selects > kMaxSelects)
      return error(op, "this kernel indexes its local arrays at run time too "
                       "often to select each element; use smaller arrays, or a "
                       "scratch= operand");
    if (cands.size() <= kMaxCandidates)
      return success();
    return error(op, "a run-time index into an array of ")
           << cands.size()
           << " elements is not supported in TPU kernels (at most "
           << kMaxCandidates
           << "; pass a larger table as a kernel operand)";
  };
  auto hit = [&](Location loc, const Candidate &c) -> Value {
    return cir::CmpOp::create(b, loc, cir::CmpOpKind::eq, selector,
                              constS32(loc, c.key));
  };

  SmallVector<Operation *> ops;
  func.walk([&](Operation *op) {
    if (isa<cir::LoadOp, cir::StoreOp, cir::PtrDiffOp>(op))
      ops.push_back(op);
    else if (auto c = dyn_cast<cir::CmpOp>(op);
             c && isDataPointer(c.getLhs().getType()))
      ops.push_back(op);
    else if (auto c = dyn_cast<cir::CastOp>(op);
             c && isDataPointer(c.getSrc().getType()) &&
             c.getKind() == cir::CastKind::ptr_to_bool)
      ops.push_back(op);
  });
  for (Operation *op : ops) {
    Location loc = op->getLoc();
    b.setInsertionPoint(op);
    if (auto ld = dyn_cast<cir::LoadOp>(op)) {
      Type t = ld.getType();
      bool ptr = isDataPointer(t);
      if (failed(candidates(op, ld.getAddr(), t)) || failed(tooMany(op)))
        return failure();
      auto value = [&](const Candidate &c) -> Value {
        const Leaf &l = (*c.object->leaves)[c.leaf];
        if (auto g = dyn_cast<cir::GlobalOp>(c.object->op)) {
          TypedAttr k = leafConstant(g, l);
          if (!k)
            return {};
          return ptr ? constS32(loc, 0) : materialize(loc, k, t);
        }
        Value v = cir::LoadOp::create(b, loc, c.object->cells[c.leaf]);
        return ptr ? v : convert(loc, v, t);
      };
      auto constant = [&](const Candidate &c) -> Attribute {
        auto g = dyn_cast<cir::GlobalOp>(c.object->op);
        return g ? leafConstant(g, (*c.object->leaves)[c.leaf]) : TypedAttr();
      };
      // The most frequent constant needs no test; otherwise the last leaf.
      llvm::MapVector<Attribute, unsigned> uses;
      for (const Candidate &c : cands)
        if (Attribute k = constant(c))
          ++uses[k];
      Attribute common;
      for (auto &[k, n] : uses)
        if (!common || n > uses[common])
          common = k;
      const Candidate *rest = &cands.back();
      if (common)
        rest = llvm::find_if(
            cands, [&](const Candidate &c) { return constant(c) == common; });
      Value v = value(*rest);
      for (const Candidate &c : llvm::reverse(cands)) {
        if (&c == rest || !v || (common && constant(c) == common))
          continue;
        Value x = value(c);
        v = x ? Value(cir::SelectOp::create(b, loc, hit(loc, c), x, v)) : x;
      }
      if (!v)
        return failure();
      if (ptr) {
        auto back = UnrealizedConversionCastOp::create(b, loc, t, v);
        intOf[back.getResult(0)] = v;
        pts[back.getResult(0)] = pts.lookup(ld.getResult());
        v = back.getResult(0);
      }
      ld.replaceAllUsesWith(v);
      ld.erase();
      continue;
    }
    if (auto st = dyn_cast<cir::StoreOp>(op)) {
      Value v = st.getValue();
      bool ptr = isDataPointer(v.getType());
      if (failed(candidates(op, st.getAddr(), v.getType())) ||
          failed(tooMany(op)))
        return failure();
      if (ptr) {
        v = addressOf(loc, v);
        if (foreign)
          return failure();
      }
      for (const Candidate &c : cands) {
        if (!isa<cir::AllocaOp>(c.object->op))
          return error(op, "this writes to a constant");
        Value cell = c.object->cells[c.leaf];
        Value x = ptr ? v : convert(loc, v, pointeeOf(cell.getType()));
        if (cands.size() > 1)
          x = cir::SelectOp::create(b, loc, hit(loc, c), x,
                                    cir::LoadOp::create(b, loc, cell));
        cir::StoreOp::create(b, loc, x, cell);
      }
      st.erase();
      continue;
    }
    if (auto c = dyn_cast<cir::CastOp>(op)) {
      Value v = addressOf(loc, c.getSrc());
      if (foreign)
        return failure();
      c.replaceAllUsesWith(Value(cir::CmpOp::create(
          b, loc, cir::CmpOpKind::ne, v, constS32(loc, 0))));
      c.erase();
      continue;
    }
    Value l = addressOf(loc, op->getOperand(0)),
          r = addressOf(loc, op->getOperand(1));
    if (foreign)
      return failure();
    if (auto c = dyn_cast<cir::CmpOp>(op)) {
      c.replaceAllUsesWith(
          Value(cir::CmpOp::create(b, loc, c.getKind(), l, r)));
    } else {
      auto d = cast<cir::PtrDiffOp>(op);
      Value n = cir::SubOp::create(b, loc, l, r);
      n = cir::DivOp::create(
          b, loc, n,
          constS32(loc, layout.size(pointeeOf(d.getLhs().getType()))));
      d.replaceAllUsesWith(
          Value(cir::CastOp::create(b, loc, d.getType(),
                                    cir::CastKind::integral, n)));
    }
    op->erase();
  }

  for (OpOperand *o : feeds) {
    b.setInsertionPoint(o->getOwner());
    Value v = addressOf(o->getOwner()->getLoc(), o->get());
    if (foreign)
      return failure();
    o->set(v);
  }
  for (UnrealizedConversionCastOp c : webCasts) {
    Value v = c.getOperand(0);
    // Left users are address ops that nothing reads any more.
    v.setType(s32());
    c.getResult(0).replaceAllUsesWith(v);
    c.erase();
    for (OpOperand &use : llvm::make_early_inc_range(v.getUses()))
      if (isAddressOp(use.getOwner())) {
        Operation *u = use.getOwner();
        b.setInsertionPoint(u);
        u->replaceAllUsesWith(ValueRange{cir::ConstantOp::create(
            b, u->getLoc(),
            cir::UndefAttr::get(u->getResult(0).getType()))});
        u->erase();
      }
  }
  eraseDead();
  return success();
}

// VmemRef-like values that differ by path. Each use gets one branch per
// buffer; what selects the buffer is an s32 number.
LogicalResult LocalMemory::lowerRefs() {
  SmallVector<Value> web;
  SmallVector<OpOperand *> feeds;
  collectWeb(func, isRefType, web, feeds);
  if (web.empty())
    return success();
  llvm::DenseSet<Value> inWeb(web.begin(), web.end());
  llvm::MapVector<Value, int64_t> number; // the buffers, in order of use
  llvm::DenseMap<Value, SetVector<Value>> roots;
  auto isUndef = [](Value v) {
    auto c = v.getDefiningOp<cir::ConstantOp>();
    return c && isa<cir::UndefAttr, cir::PoisonAttr>(c.getValue());
  };
  for (OpOperand *o : feeds)
    if (!inWeb.contains(o->get()) && !isUndef(o->get()))
      number.insert({o->get(), number.size()});
  for (bool again = true; again;) {
    again = false;
    for (OpOperand *o : feeds)
      for (Value r : receivers(*o)) {
        SetVector<Value> &into = roots[r];
        size_t n = into.size();
        if (inWeb.contains(o->get())) {
          SetVector<Value> from = roots[o->get()];
          into.insert(from.begin(), from.end());
        } else if (!isUndef(o->get())) {
          into.insert(o->get());
        }
        again |= into.size() != n;
      }
  }
  // Which buffer: the number (an s32 value) and what it can be.
  struct Choice {
    Value number;
    SmallVector<std::pair<int64_t, Value>> buffers;
  };
  llvm::DenseMap<Value, Choice> choices;
  SmallVector<UnrealizedConversionCastOp> casts;
  for (Value v : web) {
    if (auto arg = dyn_cast<BlockArgument>(v))
      b.setInsertionPointToStart(arg.getOwner());
    else
      b.setInsertionPointAfter(v.getDefiningOp());
    auto c = UnrealizedConversionCastOp::create(b, v.getLoc(), s32(), v);
    casts.push_back(c);
    Choice &ch = choices[v];
    ch.number = c.getResult(0);
    for (Value r : roots[v])
      ch.buffers.push_back({number[r], r});
  }
  auto notStatic = [&](Operation *op) {
    return op->emitError(
        "which buffer this uses is only known at run time, and the buffer is "
        "made inside the loop or branch; TPU kernels cannot select between "
        "buffers (load the Tiles and select those, or index one buffer with "
        "tuda::at / tuda::slice)");
  };
  SmallVector<cir::CallOp> calls;
  func.walk([&](cir::CallOp c) { calls.push_back(c); });
  std::reverse(calls.begin(), calls.end());
  while (!calls.empty()) {
    cir::CallOp call = calls.pop_back_val();
    OpOperand *use = nullptr;
    for (OpOperand &o : call->getOpOperands())
      if (choices.contains(o.get())) {
        use = &o;
        break;
      }
    if (!use)
      continue;
    Location loc = call.getLoc();
    Choice ch = choices[use->get()];
    if (ch.buffers.empty())
      return call.emitError("uses a buffer reference that is never set");
    DominanceInfo dom(func);
    for (auto &[n, v] : ch.buffers)
      if (!dom.properlyDominates(v, call))
        return notStatic(call);
    unsigned at = use->getOperandNumber();
    if (ch.buffers.size() == 1) {
      use->set(ch.buffers[0].second);
      calls.push_back(call);
      continue;
    }
    b.setInsertionPoint(call);
    if (call->getNumResults() == 1 && isRefType(call.getResult().getType())) {
      // tuda::slice / at of a ref: one per buffer, and the same number.
      Choice derived;
      derived.number = ch.number;
      for (auto &[n, v] : ch.buffers) {
        auto c = cast<cir::CallOp>(b.clone(*call));
        c->setOperand(at, v);
        derived.buffers.push_back({n, c.getResult()});
        for (OpOperand &o : c->getOpOperands())
          if (choices.contains(o.get()))
            return notStatic(call);
      }
      for (OpOperand &o : call.getResult().getUses())
        if (!isa<cir::CallOp>(o.getOwner()))
          return notStatic(call);
      choices[call.getResult()] = std::move(derived);
      continue;
    }
    OpBuilder::InsertionGuard guard(b);
    scf::IfOp outer;
    for (size_t i = 0; i < ch.buffers.size(); ++i) {
      auto &[n, v] = ch.buffers[i];
      bool last = i + 1 == ch.buffers.size();
      scf::IfOp ifOp;
      if (!last) {
        Value c = cir::CmpOp::create(b, loc, cir::CmpOpKind::eq, ch.number,
                                     constS32(loc, n));
        c = UnrealizedConversionCastOp::create(b, loc, b.getI1Type(), c)
                .getResult(0);
        ifOp = scf::IfOp::create(b, loc, call->getResultTypes(), c,
                                 /*withElseRegion=*/true);
        if (!outer)
          outer = ifOp;
        else
          scf::YieldOp::create(b, loc, ifOp.getResults());
        b.setInsertionPointToStart(ifOp.thenBlock());
        if (!ifOp.thenBlock()->empty())
          ifOp.thenBlock()->back().erase();
        if (!ifOp.elseBlock()->empty())
          ifOp.elseBlock()->back().erase();
      }
      auto c = cast<cir::CallOp>(b.clone(*call));
      c->setOperand(at, v);
      scf::YieldOp::create(b, loc, c->getResults());
      calls.push_back(c);
      if (!last)
        b.setInsertionPointToStart(ifOp.elseBlock());
    }
    call->replaceAllUsesWith(outer.getResults());
    call.erase();
  }
  for (OpOperand *o : feeds) {
    Value v = o->get();
    b.setInsertionPoint(o->getOwner());
    if (auto it = choices.find(v); it != choices.end())
      o->set(it->second.number);
    else
      o->set(constS32(o->getOwner()->getLoc(),
                      isUndef(v) ? -1 : number[v]));
  }
  for (UnrealizedConversionCastOp c : casts) {
    Value v = c.getOperand(0);
    v.setType(s32());
    c.getResult(0).replaceAllUsesWith(v);
    c.erase();
  }
  eraseDead();
  return success();
}

LogicalResult LocalMemory::reportLeftovers() {
  WalkResult exceptions = func.walk([&](Operation *op) {
    if (!isa<cir::ThrowOp, cir::AllocExceptionOp>(op))
      return WalkResult::advance();
    op->emitError("a TPU kernel cannot throw an exception; store an error "
                  "code into an output instead");
    return WalkResult::interrupt();
  });
  if (exceptions.wasInterrupted())
    return failure();
  // The objects first: their pointers are the consequence.
  WalkResult wr = func.walk([&](Operation *op) {
    std::string why;
    auto reason = [&](Operation *object) {
      auto it = reasons.find(object);
      return it == reasons.end() ? std::string() : it->second;
    };
    if (auto a = dyn_cast<cir::AllocaOp>(op)) {
      why = reason(a);
      if (a.isDynamic())
        why = "it is a variable-length array";
      if (why.empty())
        why = "its address escapes";
      a.emitError("could not promote local '")
          << a.getName() << "' to an SSA value (" << why
          << "); TPU kernels need register-promotable locals";
      return WalkResult::interrupt();
    }
    if (auto g = dyn_cast<cir::GetGlobalOp>(op)) {
      Operation *target = lookupGlobal(g);
      auto global = dyn_cast_or_null<cir::GlobalOp>(target);
      std::string name = llvm::demangle(g.getName().str());
      InFlightDiagnostic d = op->emitError();
      if (global && !global.getConstant())
        d << "'" << name << "' is a global (or static) variable that is not constant: a TPU "
             "kernel has no global memory; make it constexpr, or pass it as "
             "an operand";
      else if (global && !reason(global).empty())
        d << "constant '" << name << "' cannot be read in a TPU kernel: " << reason(global);
      else
        d << "the address of '" << name << "' cannot be used in a TPU kernel";
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  if (wr.wasInterrupted())
    return failure();
  wr = func.walk([&](Operation *op) {
    if (auto c = dyn_cast<UnrealizedConversionCastOp>(op);
        c && c->getNumOperands() == 1 && c->getNumResults() == 1) {
      // A ref made from the pointer of another one.
      auto from = decodeBlockRef(c.getOperand(0).getType());
      auto to = decodeBlockRef(c.getResult(0).getType());
      if (from && to &&
          (from->shape != to->shape || from->space != to->space ||
           from->cirElementType != to->cirElementType)) {
        op->emitError("this makes a ref of another shape, element type or "
                      "memory from the pointer of a ref; use "
                      "tuda::ref_reshape, tuda::ref_bitcast or tuda::slice");
        return WalkResult::interrupt();
      }
    }
    for (Value r : op->getResults())
      if (isa<cir::PointerType>(r.getType())) {
        if (op->use_empty())
          continue;
        op->emitError("this pointer is not into a local variable; a TPU "
                      "kernel reads and writes its operands with tuda::load, "
                      "tuda::store and the DMA functions only");
        return WalkResult::interrupt();
      }
    return WalkResult::advance();
  });
  return failure(wr.wasInterrupted());
}

void LocalMemory::simplify(bool structured) {
  spellAddresses();
  for (int round = 0; round < 1000; ++round) {
    bool changed = normalizeAggregates();
    changed |= forwardPointers();
    changed |= splitObjects();
    changed |= promoteScalars();
    changed |= foldConstants();
    eraseDead();
    if (!changed && !(structured && unrollLoops()))
      return;
  }
}

LogicalResult LocalMemory::finish() {
  if (failed(lowerDynamic())) {
    if (!reported && succeeded(reportLeftovers()))
      return func.emitError("internal: could not lower the locals");
    return failure();
  }
  simplify(/*structured=*/true);
  if (failed(lowerRefs()))
    return failure();
  simplify(/*structured=*/true);
  return reportLeftovers();
}

bool LocalMemory::resolveCalls() {
  simplify(/*structured=*/false);
  Evaluator ev(layout);
  bool changed = false;
  func.walk([&](cir::CallOp call) {
    if (!call.isIndirect())
      return;
    Const c = ev.eval(call.getIndirectCall());
    auto target = c.kind == Const::Ptr && c.offset == 0
                      ? dyn_cast_or_null<cir::FuncOp>(c.object)
                      : cir::FuncOp();
    if (!target)
      return;
    call.setCalleeFromCallable(FlatSymbolRefAttr::get(target.getSymNameAttr()));
    changed = true;
  });
  eraseDead();
  return changed;
}

} // namespace

void simplifyLocals(cir::FuncOp func) {
  LocalMemory(func).simplify(/*structured=*/false);
}

LogicalResult lowerLocals(cir::FuncOp func) {
  LocalMemory m(func);
  m.simplify(/*structured=*/true);
  return m.finish();
}

bool resolveIndirectCalls(cir::FuncOp func) {
  return LocalMemory(func).resolveCalls();
}

} // namespace tuda
