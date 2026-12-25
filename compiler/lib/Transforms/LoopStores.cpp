// Stores in loops that libtpu drops (part of
// --tuda-mosaic-canonicalize-verify).
//
// libtpu 0.0.55 removes a store to a buffer of the kernel's own if no load can
// see it, and compares the addresses as if both belonged to the same iteration:
//
//   for (r = 0; r < 24; r += 8) { s = load a[r]; store a[r + 8], s + x; ... }
//
// r and r + 8 are never the same, so the store goes, and the next iteration loads
// what was there before the loop. Pallas kernels lose it the same way. A load at
// an address that has nothing to do with the store's keeps it, and so does one
// after the loop. The steps of the grid are such a loop, too: scratch buffers keep
// their contents. Here, the store's address gets a term that is 0, which libtpu
// does not find out: the lowest bit of v * (v + 1), where v is the index of the loop
// or grid that makes the address move.

#include "Legalize.h"
#include "OptUtil.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/TypeSwitch.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {
#ifdef TUDA_HAVE_MOSAIC
namespace {

// The values that v is a sum of, each times a factor, or none.
SmallVector<std::pair<Value, int64_t>, 2> summands(Value v) {
  Operation *def = v.getDefiningOp();
  APInt c;
  if (auto a = dyn_cast_or_null<arith::AddIOp>(def))
    return {{a.getLhs(), 1}, {a.getRhs(), 1}};
  if (auto s = dyn_cast_or_null<arith::SubIOp>(def))
    return {{s.getLhs(), 1}, {s.getRhs(), -1}};
  if (auto i = dyn_cast_or_null<arith::IndexCastOp>(def))
    return {{i.getIn(), 1}};
  if (auto m = dyn_cast_or_null<arith::MulIOp>(def)) {
    if (matchPattern(m.getRhs(), m_ConstantInt(&c)))
      return {{m.getLhs(), c.getSExtValue()}};
    if (matchPattern(m.getLhs(), m_ConstantInt(&c)))
      return {{m.getRhs(), c.getSExtValue()}};
  }
  if (auto s = dyn_cast_or_null<arith::ShLIOp>(def))
    if (matchPattern(s.getRhs(), m_ConstantInt(&c)) && c.ult(31))
      return {{s.getLhs(), int64_t(1) << c.getZExtValue()}};
  return {};
}

// A sum of values times factors, plus a constant.
struct Linear {
  llvm::SmallMapVector<Value, int64_t, 4> terms;
  int64_t constant = 0;

  // Visits every value once, after all that use it: x + x, taken n times over,
  // has 2^n paths.
  void add(Value sum, int64_t factor) {
    SmallVector<Value> order;
    SmallVector<std::pair<Value, bool>> todo{{sum, false}};
    llvm::SmallDenseSet<Value> seen;
    while (!todo.empty()) {
      auto [v, done] = todo.pop_back_val();
      if (done) {
        order.push_back(v);
      } else if (seen.insert(v).second) {
        todo.push_back({v, true});
        for (auto [part, k] : summands(v))
          todo.push_back({part, false});
      }
    }
    // Factors may wrap around.
    llvm::SmallDenseMap<Value, uint64_t> factors;
    factors[sum] = factor;
    for (Value v : llvm::reverse(order)) {
      uint64_t f = factors.lookup(v);
      auto parts = summands(v);
      APInt c;
      if (matchPattern(v, m_ConstantInt(&c)))
        constant = uint64_t(constant) + uint64_t(c.getSExtValue()) * f;
      else if (parts.empty())
        terms[v] = uint64_t(terms[v]) + f;
      for (auto [part, k] : parts)
        factors[part] += uint64_t(k) * f;
    }
  }
  // The difference to another sum, if it is the same number everywhere.
  std::optional<int64_t> minus(const Linear &o) const {
    llvm::SmallMapVector<Value, int64_t, 4> rest = terms;
    for (auto [v, k] : o.terms)
      rest[v] = uint64_t(rest[v]) - uint64_t(k);
    for (auto [v, k] : rest)
      if (k)
        return std::nullopt;
    return uint64_t(constant) - uint64_t(o.constant);
  }
};

// A view of a buffer: where it starts, and the distance of two elements that are
// neighbors along each of its dims, in elements of the buffer.
struct View {
  Linear start;
  SmallVector<int64_t> strides;
};

SmallVector<int64_t> contiguous(ArrayRef<int64_t> shape) {
  SmallVector<int64_t> strides(shape.size(), 1);
  for (int64_t d = int64_t(shape.size()) - 2; d >= 0; --d)
    strides[d] = strides[d + 1] * shape[d + 1];
  return strides;
}

std::optional<View> viewOf(Value ref) {
  auto type = dyn_cast<MemRefType>(ref.getType());
  if (!type || !type.hasStaticShape())
    return std::nullopt;
  Operation *def = ref.getDefiningOp();
  if (!def || isa<memref::AllocaOp>(def)) {
    View v;
    v.strides = contiguous(type.getShape());
    return v;
  }
  if (auto s = dyn_cast<tpu::MemRefSliceOp>(def)) {
    std::optional<View> v = viewOf(s.getMemRef());
    if (!v || v->strides.size() != s.getBaseIdx().size())
      return std::nullopt;
    for (auto [i, stride] : llvm::zip(s.getBaseIdx(), v->strides))
      v->start.add(i, stride);
    return v;
  }
  if (auto s = dyn_cast<tpu::MemRefSqueezeOp>(def)) {
    std::optional<View> v = viewOf(s.getInput());
    if (!v)
      return std::nullopt;
    SmallVector<int64_t> strides;
    ArrayRef<int64_t> from = cast<MemRefType>(s.getInput().getType()).getShape();
    for (int64_t d : type.getShape()) {
      while (from.size() && from.front() == 1 && d != 1) {
        from = from.drop_front();
        v->strides.erase(v->strides.begin());
      }
      if (from.empty() || from.front() != d)
        return std::nullopt;
      strides.push_back(v->strides.front());
      from = from.drop_front();
      v->strides.erase(v->strides.begin());
    }
    v->strides = strides;
    return v;
  }
  // Another element type, layout or shape, but the elements are where they were.
  auto s = dyn_cast<ViewLikeOpInterface>(def);
  auto from = s ? dyn_cast<MemRefType>(s.getViewSource().getType()) : MemRefType();
  if (!from || def->getNumOperands() != 1 || !from.hasStaticShape() ||
      from.getNumElements() != type.getNumElements())
    return std::nullopt;
  std::optional<View> v = viewOf(s.getViewSource());
  if (!v || from.getShape() == type.getShape())
    return v;
  if (ArrayRef(v->strides) != ArrayRef(contiguous(from.getShape())))
    return std::nullopt;
  v->strides = contiguous(type.getShape());
  return v;
}

struct Access {
  Operation *op;
  SmallVector<int64_t> shape;    // of the tile
  SmallVector<int64_t> strides;  // of a strided access
  Linear start;                  // of its first element
};

MutableOperandRange indicesOf(Operation *op) {
  return llvm::TypeSwitch<Operation *, MutableOperandRange>(op)
      .Case<vector::LoadOp, vector::StoreOp, tpu::VectorLoadOp, tpu::VectorStoreOp,
            tpu::StridedLoadOp, tpu::StridedStoreOp>(
          [](auto o) { return o.getIndicesMutable(); });
}

// A plain load or store of a tile, or a copy from a buffer.
std::optional<Access> accessOf(Operation *op) {
  Access a{op, {}, {}, {}};
  if (auto dma = dyn_cast<tpu::EnqueueDMAOp>(op)) {
    std::optional<View> v = viewOf(dma.getSource());
    if (!v)
      return std::nullopt;
    llvm::append_range(a.shape, cast<MemRefType>(dma.getSource().getType()).getShape());
    a.start = v->start;
    return a;
  }
  if (!isa<vector::LoadOp, vector::StoreOp, tpu::VectorLoadOp, tpu::VectorStoreOp,
           tpu::StridedLoadOp, tpu::StridedStoreOp>(op))
    return std::nullopt;
  Value load = loadedMemref(op), store = storedMemref(op);
  std::optional<View> v = viewOf(load ? load : store);
  Type tile = load ? op->getResult(0).getType() : op->getOperand(0).getType();
  OperandRange indices = indicesOf(op);
  if (!v || v->strides.size() != indices.size() || !isa<VectorType>(tile))
    return std::nullopt;
  for (auto [i, stride] : llvm::zip(indices, v->strides))
    v->start.add(i, stride);
  llvm::append_range(a.shape, cast<VectorType>(tile).getShape());
  if (auto s = dyn_cast<tpu::StridedLoadOp>(op))
    llvm::append_range(a.strides, s.getStrides());
  if (auto s = dyn_cast<tpu::StridedStoreOp>(op))
    llvm::append_range(a.strides, s.getStrides());
  a.start = v->start;
  return a;
}

// Whether a load that starts where the store does reads all that it writes.
bool covers(const Access &load, const Access &store) {
  size_t n = std::min(load.shape.size(), store.shape.size());
  auto l = ArrayRef(load.shape), s = ArrayRef(store.shape);
  auto one = [](int64_t d) { return d == 1; };
  return load.strides == store.strides && llvm::all_of(l.drop_back(n), one) &&
         llvm::all_of(s.drop_back(n), one) &&
         llvm::all_of(llvm::zip(l.take_back(n), s.take_back(n)),
                      [](auto d) { return std::get<0>(d) >= std::get<1>(d); });
}

// Whether libtpu keeps every register of a load: something other than a slice
// takes it, and not only in a branch.
bool usedWhole(Operation *load) {
  return isa<tpu::EnqueueDMAOp>(load) || llvm::any_of(load->getUsers(), [&](Operation *u) {
           return u->getBlock() == load->getBlock() &&
                  !isa<vector::ExtractStridedSliceOp, vector::ExtractOp>(u);
         });
}

// What makes an address move, and the index of the loop or grid behind it.
struct Moving {
  Value term;
  Value index;
};

// Whether the term of a store's address changes from one iteration to the next,
// or from one step of the grid to the next if the buffer outlives the step.
std::optional<Moving> movingBy(Value term, Operation *store, bool outlivesStep) {
  auto f = store->getParentOfType<func::FuncOp>();
  auto grid = f->getAttrOfType<DenseI64ArrayAttr>("iteration_bounds");
  Value step;
  SmallVector<Value> todo{term};
  llvm::SmallDenseSet<Value> seen;
  while (!todo.empty()) {
    Value v = todo.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      Operation *owner = arg.getOwner()->getParentOp();
      bool isIndex = v.getType().isIndex() || v.getType().isInteger(32);
      if (isIndex && isa<LoopLikeOpInterface>(owner) && owner->isProperAncestor(store))
        return Moving{term, v};
      if (isIndex && owner == f && outlivesStep && grid &&
          arg.getArgNumber() < grid.size() && grid[arg.getArgNumber()] != 1)
        step = v;
    } else if (seen.size() < 256) {
      llvm::append_range(todo, v.getDefiningOp()->getOperands());
    }
  }
  if (step)
    return Moving{term, step};
  // Read from memory in a loop, for example.
  for (Operation *p = term.getParentBlock()->getParentOp(); p && p != f; p = p->getParentOp())
    if (isa<LoopLikeOpInterface>(p) && p->isProperAncestor(store))
      return Moving{term, term};
  return std::nullopt;
}

// If libtpu may take the store for one that no iteration reads, what makes its
// address move. That is when a load is a fixed distance away or reads only part
// of the same place, and none reads it all. A load after the store does not
// count, as it is replaced by the stored value.
std::optional<Moving> mayBeDropped(const Access &store, ArrayRef<Access> loads,
                                   bool outlivesStep) {
  std::optional<Moving> moving;
  // Places that do not move are what they seem.
  for (auto [v, factor] : store.start.terms)
    if (factor && !moving)
      moving = movingBy(v, store.op, outlivesStep);
  if (!moving)
    return std::nullopt;
  bool apart = false;
  for (const Access &l : loads) {
    std::optional<int64_t> distance = store.start.minus(l.start);
    if (!distance)
      continue;
    if (*distance != 0 || !covers(l, store)) {
      apart = true;
      continue;
    }
    bool after = l.op->getBlock() == store.op->getBlock() && store.op->isBeforeInBlock(l.op);
    if (!after && usedWhole(l.op))
      return std::nullopt;
  }
  return apart ? moving : std::nullopt;
}

// The index of the store to add a multiple of its unit to, in elements: one that
// moves with v, or else one that is a multiple of the unit already, as libtpu
// has to know that rows and columns are.
std::optional<std::pair<unsigned, int64_t>> placeFor(Operation *store, Value v, Type e) {
  OperandRange indices = indicesOf(store);
  int64_t bits = std::max(e.isIntOrFloat() ? e.getIntOrFloatBitWidth() : 32, 1u);
  auto unit = [&](unsigned d) -> int64_t {
    if (d + 1 == indices.size())
      return 128;
    return d + 2 == indices.size() ? 8 * std::max<int64_t>(32 / bits, 1) : 1;
  };
  SmallVector<unsigned> order;  // rows, columns, outer dims
  if (indices.size() > 1)
    order.push_back(indices.size() - 2);
  if (indices.size())
    order.push_back(indices.size() - 1);
  for (int64_t d = int64_t(indices.size()) - 3; d >= 0; --d)
    order.push_back(d);
  std::optional<std::pair<unsigned, int64_t>> aligned;
  for (unsigned d : order) {
    Linear at;
    at.add(indices[d], 1);
    if (at.terms.lookup(v))
      return std::pair(d, unit(d));
    APInt c;
    if (!aligned && matchPattern(indices[d], m_ConstantInt(&c)) &&
        c.getSExtValue() % unit(d) == 0)
      aligned = std::pair(d, unit(d));
  }
  return aligned;
}

} // namespace

void keepLoopStores(func::FuncOp f) {
  if (f.isExternal())
    return;
  auto scratch = f->getAttrOfType<IntegerAttr>("scratch_operands");
  unsigned firstScratch = f.getNumArguments() - (scratch ? scratch.getInt() : 0);
  // The buffers of the kernel's own.
  auto isOwn = [&](Value root) {
    auto a = cast<MemRefType>(root.getType()).getMemorySpace();
    auto space = dyn_cast_or_null<tpu::MemorySpaceAttr>(a);
    if (!space || space.getValue() != tpu::MemorySpace::kVmem)
      return false;
    if (auto arg = dyn_cast<BlockArgument>(root))
      return arg.getOwner() == &f.getBody().front() && arg.getArgNumber() >= firstScratch;
    return root.getDefiningOp<memref::AllocaOp>() != nullptr;
  };
  llvm::MapVector<Value, SmallVector<Access>> loads, stores;
  f.walk([&](Operation *op) {
    auto dma = dyn_cast<tpu::EnqueueDMAOp>(op);
    Value to = storedMemref(op);
    Value ref = dma ? dma.getSource() : to ? to : loadedMemref(op);
    Value root = ref ? memrefRoot(ref) : Value();
    if (!root || !isa<MemRefType>(root.getType()) || !isOwn(root))
      return;
    if (std::optional<Access> a = accessOf(op))
      (to ? stores : loads)[root].push_back(*a);
  });
  for (auto &[root, all] : stores)
    for (const Access &s : all) {
      auto moving = mayBeDropped(s, loads[root], isa<BlockArgument>(root));
      if (!moving)
        continue;
      Value v = moving->index;
      auto place =
          placeFor(s.op, moving->term, cast<MemRefType>(root.getType()).getElementType());
      if (!place || !(v.getType().isIndex() || v.getType().isInteger(32))) {
        s.op->emitWarning("libtpu 0.0.55 drops this store if nothing reads the buffer "
                          "after the loop, although a later iteration reads it; use a "
                          "Tile variable instead of the buffer");
        continue;
      }
      OpBuilder b(s.op);
      Location loc = s.op->getLoc();
      Type i32 = b.getI32Type();
      auto constant = [&](int64_t c) -> Value {
        return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(c));
      };
      if (v.getType().isIndex())
        v = arith::IndexCastOp::create(b, loc, i32, v);
      Value next = arith::AddIOp::create(b, loc, v, constant(1));
      Value zero = arith::AndIOp::create(
          b, loc, arith::MulIOp::create(b, loc, v, next), constant(1));
      Value offset = arith::MulIOp::create(b, loc, zero, constant(place->second));
      // As i32 arithmetic, in which libtpu looks for multiples.
      OpOperand &index = indicesOf(s.op)[place->first];
      Value at = index.get();
      Type type = at.getType();
      APInt c;
      if (matchPattern(at, m_ConstantInt(&c)))
        at = constant(c.getSExtValue());
      else if (auto i = at.getDefiningOp<arith::IndexCastOp>())
        at = i.getIn();
      if (!at.getType().isInteger(32))
        offset = arith::IndexCastOp::create(b, loc, at.getType(), offset);
      at = arith::AddIOp::create(b, loc, at, offset);
      if (at.getType() != type)
        at = arith::IndexCastOp::create(b, loc, type, at);
      index.set(at);
    }
}
#else
void keepLoopStores(func::FuncOp) {}
#endif

} // namespace tuda
