// --tuda-mosaic-async-dma: blocking copies run beside the work around them.
//
// A blocking copy is tpu.region { sem_alloc; enqueue_dma; wait_dma }
// (tuda::sync_copy), or an enqueue_dma directly followed by its wait_dma.
//
// 1. Software pipeline. In an scf.for whose body copies HBM blocks into VMEM
//    buffers, computes and copies VMEM buffers back, iteration n
//      - starts the reads of iteration n + P,
//      - waits for its own reads where they were,
//      - computes on its own slot of every buffer,
//      - starts its writes where they were and waits for those of n - Q.
//    Every buffer becomes a ring of slots; P reads are started before the
//    loop and Q writes are waited for after it. This is what
//    include/tuda/pipeline.h writes by hand.
// 2. Straight-line code. The blocking copies that are left start as early and
//    are waited for as late as their block allows, when that overlaps them
//    with another copy or with vector work.
//
// Compute never moves against other compute; only copies move. So a rewrite
// is exact when no two overlapped copies touch the same HBM bytes unless both
// read them, and when no iteration reads a buffer byte that it did not write.
// Both are proved from affine offsets (mod 2^32, as the i32 offsets are);
// what cannot be proved stays blocking. docs/optimizer.md has the rules.
#include "Common.h"
#include "OptUtil.h"
#include "tuda/compiler/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/MathExtras.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {
namespace {

#ifdef TUDA_HAVE_MOSAIC

//===----------------------------------------------------------------------===//
// Memory references
//===----------------------------------------------------------------------===//

std::optional<tpu::MemorySpace> spaceOf(Value ref) {
  auto mt = dyn_cast<MemRefType>(ref.getType());
  if (!mt)
    return std::nullopt;
  if (auto a = dyn_cast_or_null<tpu::MemorySpaceAttr>(mt.getMemorySpace()))
    return a.getValue();
  return std::nullopt;
}
bool isHbm(Value ref) {
  auto s = spaceOf(ref);
  return s == tpu::MemorySpace::kHbm || s == tpu::MemorySpace::kAny;
}
bool isVmem(Value ref) { return spaceOf(ref) == tpu::MemorySpace::kVmem; }

Value viewRoot(Value ref) {
  while (auto view = ref.getDefiningOp<ViewLikeOpInterface>())
    ref = view.getViewSource();
  return ref;
}

bool isKernelArg(Value v) {
  auto arg = dyn_cast<BlockArgument>(v);
  return arg && isa_and_nonnull<func::FuncOp>(arg.getOwner()->getParentOp());
}

// A root that is one buffer. Others (a select of two) may be another one in
// every iteration.
bool isBuffer(Value root) {
  return isKernelArg(root) || root.getDefiningOp<memref::AllocaOp>();
}

// c + sum(coef * value), modulo 2^32.
struct Lin {
  uint32_t c = 0;
  llvm::MapVector<Value, uint32_t> terms;

  void add(const Lin &o, uint32_t k = 1) {
    c += o.c * k;
    for (auto &[v, a] : o.terms)
      if ((terms[v] += a * k) == 0)
        terms.erase(v);
  }
  std::optional<uint32_t> constant() const {
    return terms.empty() ? std::optional<uint32_t>(c) : std::nullopt;
  }
};

std::optional<int64_t> constInt(Value v) {
  APInt a;
  if (!matchPattern(v, m_ConstantInt(&a)) || a.getSignificantBits() > 64)
    return std::nullopt;
  return a.getSExtValue();
}

// What linOf made of the values it has seen: an address may use every value
// twice (a hash), which is 2^n paths.
using LinMemo = llvm::DenseMap<Value, Lin>;
Lin linOf(Value v, LinMemo &memo, int depth);
Lin linOf(Value v) {
  LinMemo memo;
  return linOf(v, memo, 0);
}

// An iter_arg that steps by a constant is the loop's iv in disguise:
// arg = init + (iv - lb) * scale.
struct Induction {
  scf::ForOp loop;
  Value init;
  int64_t scale;
};
std::optional<Induction> inductionOf(Value v) {
  auto arg = dyn_cast<BlockArgument>(v);
  if (!arg || !(v.getType().isInteger(32) || v.getType().isIndex()))
    return std::nullopt;
  auto loop = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
  if (!loop || arg.getArgNumber() == 0 ||
      loop.getInductionVar().getType() != v.getType())
    return std::nullopt;
  unsigned i = arg.getArgNumber() - 1;
  auto next = loop.getYieldedValues()[i].getDefiningOp<arith::AddIOp>();
  auto step = constInt(loop.getStep());
  if (!next || !step || *step <= 0)
    return std::nullopt;
  for (int k = 0; k < 2; ++k)
    if (next->getOperand(k) == v)
      if (auto by = constInt(next->getOperand(1 - k)); by && *by % *step == 0)
        return Induction{loop, loop.getInitArgs()[i], *by / *step};
  return std::nullopt;
}

Lin makeLin(Value v, LinMemo &memo, int depth) {
  Lin r;
  auto leaf = [&] {
    Lin l;
    l.terms[v] = 1;
    return l;
  };
  if (auto c = constInt(v)) {
    r.c = static_cast<uint32_t>(*c);
    return r;
  }
  if (depth > 24)
    return leaf();
  // Below 32 bits a sum wraps earlier than the offsets do.
  if (auto it = dyn_cast<IntegerType>(v.getType()); it && it.getWidth() < 32)
    return leaf();
  if (auto ind = inductionOf(v)) {
    r = linOf(ind->init, memo, depth + 1);
    r.add(linOf(ind->loop.getLowerBound(), memo, depth + 1),
          -static_cast<uint32_t>(ind->scale));
    Lin iv;
    iv.terms[ind->loop.getInductionVar()] = 1;
    if (static_cast<uint32_t>(ind->scale))
      r.add(iv, static_cast<uint32_t>(ind->scale));
    return r;
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return leaf();
  auto wide = [](Value x) {
    auto it = dyn_cast<IntegerType>(x.getType());
    return !it || it.getWidth() >= 32;
  };
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
          arith::ExtUIOp, arith::TruncIOp>(def))
    return wide(def->getOperand(0)) ? linOf(def->getOperand(0), memo, depth + 1)
                                    : leaf();
  if (isa<arith::AddIOp, arith::SubIOp>(def)) {
    r = linOf(def->getOperand(0), memo, depth + 1);
    r.add(linOf(def->getOperand(1), memo, depth + 1),
          isa<arith::SubIOp>(def) ? ~0u : 1u);
    return r;
  }
  if (isa<arith::MulIOp>(def)) {
    Lin a = linOf(def->getOperand(0), memo, depth + 1);
    Lin b = linOf(def->getOperand(1), memo, depth + 1);
    if (a.constant())
      std::swap(a, b);
    if (!b.constant())
      return leaf();
    if (*b.constant())
      r.add(a, *b.constant());
    return r;
  }
  if (auto shl = dyn_cast<arith::ShLIOp>(def)) {
    auto by = constInt(shl.getRhs());
    if (!by || *by < 0 || *by > 31)
      return leaf();
    r.add(linOf(shl.getLhs(), memo, depth + 1), 1u << *by);
    return r;
  }
  return leaf();
}

Lin linOf(Value v, LinMemo &memo, int depth) {
  if (auto it = memo.find(v); it != memo.end())
    return it->second;
  Lin r = makeLin(v, memo, depth);
  memo.try_emplace(v, r);
  return r;
}

// The part of its root buffer that a view covers: lo[d] .. lo[d] + size[d] in
// root dimension d. dims maps the view's dimensions to root dimensions.
struct Box {
  Value root;
  bool known = true;
  SmallVector<Lin, 4> lo;
  SmallVector<int64_t, 4> size;
  SmallVector<unsigned, 4> dims;
};

Box boxOf(Value ref) {
  auto view = ref.getDefiningOp<ViewLikeOpInterface>();
  auto mt = cast<MemRefType>(ref.getType());
  if (!view) {
    Box b;
    b.root = ref;
    b.known =
        isBuffer(ref) && mt.hasStaticShape() && mt.getLayout().isIdentity();
    for (auto [d, s] : llvm::enumerate(mt.getShape())) {
      b.lo.emplace_back();
      b.size.push_back(s);
      b.dims.push_back(d);
    }
    return b;
  }
  Box b = boxOf(view.getViewSource());
  if (!b.known)
    return b;
  if (auto slice = dyn_cast<tpu::MemRefSliceOp>(view.getOperation())) {
    if (!slice.getDynamicSizes().empty() || !mt.hasStaticShape() ||
        slice.getBaseIdx().size() != b.dims.size()) {
      b.known = false;
      return b;
    }
    for (auto [i, idx] : llvm::enumerate(slice.getBaseIdx())) {
      b.lo[b.dims[i]].add(linOf(idx));
      b.size[b.dims[i]] = mt.getDimSize(i);
    }
    return b;
  }
  if (isa<tpu::MemRefSqueezeOp>(view.getOperation())) {
    // Which unit dimension went away does not matter: their offsets are 0.
    auto src = cast<MemRefType>(view.getViewSource().getType());
    SmallVector<unsigned, 4> dims;
    int64_t o = mt.getRank() - 1;
    for (int64_t i = src.getRank() - 1; i >= 0; --i)
      if (o >= 0 && src.getDimSize(i) == mt.getDimSize(o)) {
        dims.push_back(b.dims[i]);
        --o;
      } else if (src.getDimSize(i) != 1) {
        b.known = false;
        return b;
      }
    b.known = o < 0;
    b.dims.assign(dims.rbegin(), dims.rend());
    return b;
  }
  b.known = false;
  return b;
}

std::optional<int64_t> constTrips(scf::ForOp loop) {
  auto lb = constInt(loop.getLowerBound()), ub = constInt(loop.getUpperBound()),
       st = constInt(loop.getStep());
  if (!lb || !ub || !st || *st <= 0 || loop.getUnsignedCmp())
    return std::nullopt;
  return *ub <= *lb ? 0 : (*ub - *lb + *st - 1) / *st;
}

// How offsets of two accesses compare. With loop set, the first access is
// distance iterations of loop later than the second; without, both are in the
// same execution of block.
struct Frame {
  Block *block;
  scf::ForOp loop;
  int64_t step = 0;
};

// One side's offset: base (common to both sides or moving with the iv) plus
// what the loops inside the frame add.
struct Offset {
  int64_t c = 0, ivCoef = 0, min = 0, max = 0;
  llvm::SmallDenseMap<Value, uint32_t, 4> common;
};

std::optional<Offset> split(const Lin &l, Frame f, bool sameIteration) {
  Offset o;
  o.c = static_cast<int32_t>(l.c);
  for (auto [v, a] : l.terms) {
    int64_t k = static_cast<int32_t>(a);
    if (f.loop && v == f.loop.getInductionVar()) {
      o.ivCoef = k;
      continue;
    }
    Region *def = v.getParentRegion();
    if (!f.block->getParent()->isAncestor(def)) {
      o.common[v] = a;  // from outside the frame
      continue;
    }
    // A loop inside the frame with constant bounds is a range.
    if (auto arg = dyn_cast<BlockArgument>(v))
      if (auto in = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
          in && in.getBody() != f.block && arg == in.getInductionVar())
        if (auto n = constTrips(in); n && *n > 0) {
          int64_t first = *constInt(in.getLowerBound());
          int64_t last = first + (*n - 1) * *constInt(in.getStep());
          int64_t far = std::max(std::abs(first), std::abs(last));
          if (far >= (1ll << 31) || std::abs(k) * far >= (1ll << 40))
            return std::nullopt;
          o.min += std::min(k * first, k * last);
          o.max += std::max(k * first, k * last);
          continue;
        }
    // A value of the frame itself is the same on both sides only within one
    // iteration, and only when no inner loop computes it again.
    if (!sameIteration)
      return std::nullopt;
    for (Operation *p = def->getParentOp(); p != f.block->getParentOp();
         p = p->getParentOp())
      if (!isa<tpu::RegionOp, scf::IfOp>(p))
        return std::nullopt;
    o.common[v] = a;
  }
  return o;
}

bool disjoint(const Box &a, const Box &b, int64_t distance, const Frame &f,
              bool mayAlias) {
  if (a.root != b.root) {
    if (!mayAlias)
      return true;
    if (a.root.getType() != b.root.getType())
      return false;
  }
  if (!a.known || !b.known)
    return false;
  bool same = distance == 0;
  for (size_t d = 0; d < a.lo.size(); ++d) {
    auto x = split(a.lo[d], f, same), y = split(b.lo[d], f, same);
    if (!x || !y || x->ivCoef != y->ivCoef || x->common != y->common)
      continue;
    constexpr int64_t kLimit = 1ll << 31;
    if (std::abs(x->ivCoef) * f.step >= kLimit)
      continue;
    int64_t delta = x->c - y->c + x->ivCoef * f.step * distance;
    int64_t lo = delta + x->min - y->max, hi = delta + x->max - y->min;
    // Offsets are inside the array, so a difference below 2^31 is exact.
    if (lo <= -kLimit || hi >= kLimit)
      continue;
    if (lo >= b.size[d] || hi <= -a.size[d])
      return true;
  }
  return false;
}

} // namespace

int64_t vmemBytes(MemRefType mt) {
  int64_t bits = mt.getElementTypeBitWidth(), n = 1;
  int64_t r = mt.getRank();
  for (int64_t d = 0; d < r; ++d) {
    int64_t s = mt.getDimSize(d);
    if (d == r - 1)
      s = llvm::alignTo(s, 128);
    else if (d == r - 2)
      s = llvm::alignTo(s, sublaneTile(bits));
    n *= s;
  }
  return n * bits / 8;
}

namespace {

int64_t tileBytes(Value v) {
  auto vt = dyn_cast<VectorType>(v.getType());
  if (!vt || vt.getRank() == 0 || vt.isScalable())
    return 0;
  // Constants and splats are made again, not kept.
  if (Operation *def = v.getDefiningOp())
    if (def->hasTrait<OpTrait::ConstantLike>() ||
        (isa<vector::BroadcastOp>(def) &&
         !isa<VectorType>(def->getOperand(0).getType())))
      return 0;
  Type elem = vt.getElementType();
  return vmemBytes(MemRefType::get(
      vt.getShape(), elem.isInteger(1) ? IntegerType::get(v.getContext(), 32)
                                       : elem));
}

// Bytes of tiles that are live between the ops of a block. Those defined
// outside of it count from its start if outside is set.
class LiveTiles {
public:
  explicit LiveTiles(Block &block, bool outside = true) {
    unsigned n = 0;
    for (Operation &op : block)
      index[&op] = n++;
    gaps.assign(n + 1, 0);
    llvm::MapVector<Value, unsigned> last;
    for (Operation &op : block)
      op.walk([&](Operation *o) {
        for (Value v : o->getOperands())
          if (isa<VectorType>(v.getType()) &&
              (v.getParentBlock() == &block ||
               (outside &&
                !op.isAncestor(v.getParentBlock()->getParentOp())))) {
            last[v] = index[&op];
            users.insert(&op);
          }
        if (o == &op && llvm::any_of(op.getResultTypes(),
                                     llvm::IsaPred<VectorType>))
          users.insert(&op);
      });
    for (auto [v, end] : last) {
      Operation *def =
          v.getParentBlock() == &block ? v.getDefiningOp() : nullptr;
      int64_t bytes = tileBytes(v);
      gaps[def ? index[def] + 1 : 0] += bytes;
      gaps[end + 1] -= bytes;
    }
    for (unsigned i = 1; i <= n; ++i)
      gaps[i] += gaps[i - 1];
  }
  int64_t before(Operation *op) const { return gaps[index.lookup(op)]; }
  int64_t after(Operation *op) const { return gaps[index.lookup(op) + 1]; }
  bool touches(Operation *op) const { return users.contains(op); }

private:
  llvm::DenseMap<Operation *, unsigned> index;
  llvm::DenseSet<Operation *> users;
  std::vector<int64_t> gaps;
};

} // namespace

// What is live across an op that is not done register by register along with
// its neighbours (a loop, a branch, a DMA, a matmul).
int64_t tileStackBytes(Block &block) {
  LiveTiles live(block, /*outside=*/false);
  int64_t most = 0;
  for (Operation &op : block) {
    if (op.getNumRegions()) {
      int64_t inner = 0;
      for (Region &r : op.getRegions())
        for (Block &b : r)
          inner = std::max(inner, tileStackBytes(b));
      most = std::max(most, live.before(&op) + inner);
      continue;
    }
    if (OpTrait::hasElementwiseMappableTraits(&op) ||
        isa<vector::LoadOp, vector::StoreOp, tpu::VectorStoreOp,
            vector::BroadcastOp, vector::ShapeCastOp>(op) ||
        (!live.touches(&op) && isMemoryEffectFree(&op)))
      continue;
    int64_t made = 0;
    for (Value v : op.getResults())
      made += v.use_empty() ? 0 : tileBytes(v);
    most = std::max(most, live.after(&op) - made);
  }
  return most;
}

// VMEM taken around and inside op: operands, live allocas.
static int64_t allocaBytes(Block &block) {
  int64_t here = 0, nested = 0;
  for (Operation &op : block) {
    if (auto a = dyn_cast<memref::AllocaOp>(op); a && isVmem(a))
      here += vmemBytes(a.getType());
    for (Region &r : op.getRegions())
      for (Block &b : r)
        nested = std::max(nested, allocaBytes(b));
  }
  return here + nested;
}
static int64_t vmemAround(Operation *op) {
  auto func = op->getParentOfType<func::FuncOp>();
  int64_t bytes = 0;
  auto windows = func->getAttrOfType<ArrayAttr>("window_params");
  auto scratch = func->getAttrOfType<IntegerAttr>("scratch_operands");
  unsigned n = func.getNumArguments();
  unsigned firstScratch = n - (scratch ? scratch.getInt() : 0);
  for (BlockArgument a : func.getArguments()) {
    if (!isVmem(a))
      continue;
    // libtpu keeps two blocks of a windowed operand.
    bool window = windows && a.getArgNumber() < firstScratch;
    bytes += vmemBytes(cast<MemRefType>(a.getType())) * (window ? 2 : 1);
  }
  for (Operation *p = op; p != func; p = p->getParentOp())
    for (auto a : p->getBlock()->getOps<memref::AllocaOp>())
      if (isVmem(a))
        bytes += vmemBytes(a.getType());
  int64_t nested = 0;
  for (Region &r : op->getRegions())
    for (Block &b : r)
      nested = std::max(nested, allocaBytes(b));
  return bytes + nested;
}

// libtpu may materialize all independent rotations before consuming
// any of them. A rotation of the previous iteration's result does not
// accumulate that way. This matters even without a grid to merge.
bool unrolledTilesFit(scf::ForOp loop, int64_t copies, int64_t limit) {
  int64_t bytes = 0;
  loop.getBody()->walk([&](Operation *op) {
    if (keepsTileWhole(op) && !dependsOnCarriedTile(op, loop))
      bytes += tileBytes(op->getResult(0));
  });
  if (!bytes)
    return true;
  int64_t room = limit - kVmemReserveBytes - vmemAround(loop);
  // An earlier unroll in this block may already have materialized a
  // sequence of rotations. Two back-to-back filters share the same budget.
  for (Operation &op : *loop->getBlock())
    if (keepsTileWhole(&op))
      room -= tileBytes(op.getResult(0));
  return bytes <= room / copies;
}

namespace {

//===----------------------------------------------------------------------===//
// Ops
//===----------------------------------------------------------------------===//

// A blocking copy. op is what stands for it in its block: the tpu.region, or
// the enqueue_dma whose wait_dma follows.
struct Copy {
  Operation *op = nullptr;
  tpu::EnqueueDMAOp start;
  tpu::WaitDMAOp wait;
  Value sem;  // the semaphore's root, when the copy is not a tpu.region

  Value src() { return start.getSource(); }
  Value dst() { return start.getTarget(); }
  bool reads() { return isHbm(src()) && isVmem(dst()); }   // HBM -> VMEM
  bool writes() { return isVmem(src()) && isHbm(dst()); }  // VMEM -> HBM
  Value hbm() { return reads() ? src() : dst(); }
  Value vmem() { return reads() ? dst() : src(); }
};

enum class Effect { None, Read, Write, ReadWrite, Nested, Unknown };

// What an op other than a copy does to memory; ref is the memref it does it to.
Effect effectOf(Operation *op, Value &ref) {
  if (auto l = dyn_cast<vector::LoadOp>(op))
    return ref = l.getBase(), Effect::Read;
  if (auto l = dyn_cast<memref::LoadOp>(op))
    return ref = l.getMemRef(), Effect::Read;
  if (auto l = dyn_cast<tpu::StridedLoadOp>(op))
    return ref = l.getBase(), Effect::Read;
  if (auto s = dyn_cast<vector::StoreOp>(op))
    return ref = s.getBase(), Effect::Write;
  if (auto s = dyn_cast<memref::StoreOp>(op))
    return ref = s.getMemRef(), Effect::Write;
  if (auto s = dyn_cast<tpu::StridedStoreOp>(op))
    return ref = s.getBase(), Effect::Write;
  if (auto s = dyn_cast<tpu::VectorStoreOp>(op))
    return ref = s.getBase(), s.getAdd() ? Effect::ReadWrite : Effect::Write;
  if (isa<scf::ForOp, scf::IfOp, scf::WhileOp, tpu::RegionOp>(op))
    return Effect::Nested;
  if (op->hasTrait<OpTrait::IsTerminator>() || isa<memref::AllocaOp>(op) ||
      isa<tpu::AllocaSemaphoreOp, tpu::TraceStartOp, tpu::TraceStopOp>(op))
    return Effect::None;
  if (op->getNumRegions() == 0 && isMemoryEffectFree(op))
    return Effect::None;
  return Effect::Unknown;
}

bool isPlainOp(Operation *op) {
  return op->getNumRegions() == 0 && isMemoryEffectFree(op) &&
         !op->hasTrait<OpTrait::IsTerminator>();
}

bool samePlainDma(tpu::EnqueueDMAOp s, tpu::WaitDMAOp w) {
  auto sem = s.getTargetSemaphore();
  return sem && !s.getSourceSemaphore() && !s.getDeviceId() && !s.getCoreId() &&
         !s.getSubcoreId() && !s.getStrictOrdering() && s.getPriority() == 0 &&
         isa<tpu::DMASemaphoreType>(
             cast<MemRefType>(sem.getType()).getElementType()) &&
         w.getSource() == s.getSource() && w.getTarget() == s.getTarget() &&
         w.getTargetSemaphore() == sem && !w.getSourceSemaphore() &&
         !w.getDeviceId() && !w.getCoreId() && !w.getSubcoreId() &&
         w.getWaitTarget();
}

std::optional<Copy> matchRegionCopy(tpu::RegionOp region) {
  if (region.getNumResults())
    return std::nullopt;
  Copy c;
  c.op = region;
  int sems = 0;
  for (Operation &op : region.getRegion().front()) {
    if (isa<tpu::AllocaSemaphoreOp>(op)) {
      ++sems;
    } else if (auto s = dyn_cast<tpu::EnqueueDMAOp>(op)) {
      if (c.start)
        return std::nullopt;
      c.start = s;
    } else if (auto w = dyn_cast<tpu::WaitDMAOp>(op)) {
      if (!c.start || c.wait)
        return std::nullopt;
      c.wait = w;
    } else if (!isPlainOp(&op) && !isa<tpu::YieldOp>(op)) {
      return std::nullopt;
    }
  }
  if (!c.wait || sems != 1 || !samePlainDma(c.start, c.wait) ||
      viewRoot(c.start.getTargetSemaphore()).getParentRegion() !=
          &region.getRegion())
    return std::nullopt;
  return c;
}

struct HbmAccess {
  Box box;
  bool write;
  unsigned item = 0;     // index of the item of the loop body it is in
  Copy *copy = nullptr;  // set when the item is this blocking copy itself
};

struct Use {
  Operation *op;
  Value ref;
  bool read, write;
  Copy *copy = nullptr;
};

// A VMEM buffer and every access to it.
struct Buffer {
  Value root;
  MemRefType type;
  SmallVector<Use> uses;
};

struct Ring {
  Buffer *buffer;
  bool in = false, out = false;
  int slots = 1;
  Value memory;
};

struct Plan {
  scf::ForOp loop;
  Block *body;
  Frame frame;
  std::optional<int64_t> lb, ub, trips;
  int64_t step;
  int ahead = 0;   // P: reads started this many iterations early
  int behind = 0;  // Q: writes waited for this many iterations late
  SmallVector<Copy *> in, out;
  llvm::MapVector<Value, Ring> rings;
  llvm::DenseMap<Copy *, Value> sems;
  std::vector<HbmAccess> accesses;
};

struct MosaicAsyncDmaPass
    : PassWrapper<MosaicAsyncDmaPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MosaicAsyncDmaPass)

  MosaicAsyncDmaPass() = default;
  explicit MosaicAsyncDmaPass(int64_t limit) {
    if (limit > 0)
      vmemLimit = limit;
  }
  MosaicAsyncDmaPass(const MosaicAsyncDmaPass &o) : PassWrapper(o) {}

  Option<int64_t> vmemLimit{
      *this, "vmem-limit-bytes",
      llvm::cl::desc("VMEM the kernel may use (tuda-pack --vmem-limit-bytes); "
                     "a quarter of it is left to libtpu"),
      llvm::cl::init(kDefaultVmemLimitBytes)};
  Option<int> aheadOpt{
      *this, "ahead",
      llvm::cl::desc("Iterations a read is started early (0: by size)"),
      llvm::cl::init(0)};
  Option<int> behindOpt{
      *this, "behind",
      llvm::cl::desc("Iterations a write is waited for late (0: by size)"),
      llvm::cl::init(0)};
  Option<bool> pipelineOpt{*this, "pipeline",
                           llvm::cl::desc("Pipeline loops"),
                           llvm::cl::init(true)};
  Option<bool> splitOpt{*this, "split",
                        llvm::cl::desc("Overlap copies within a block"),
                        llvm::cl::init(true)};

  StringRef getArgument() const final { return "tuda-mosaic-async-dma"; }
  StringRef getDescription() const final {
    return "Overlap blocking copies with the work around them";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, memref::MemRefDialect,
                    scf::SCFDialect, tpu::TPUDialect>();
  }

  func::FuncOp func;
  bool aliased = false;  // some operand shares its buffer with a result
  std::vector<std::unique_ptr<Copy>> copies;
  llvm::DenseMap<Operation *, Copy *> copyAt;  // by op, start and wait
  llvm::DenseMap<Operation *, std::vector<HbmAccess>> pipelines;

  void runOnOperation() override {
    bool changed = false;
    for (auto f : getOperation().getOps<func::FuncOp>()) {
      if (!f->hasAttr("scalar_prefetch") || !f.getBody().hasOneBlock())
        continue;  // a transform_* function
      func = f;
      aliased = f->hasAttr(kMayAliasAttr);
      findCopies();
      if (copies.empty())
        continue;
      if (pipelineOpt) {
        SmallVector<scf::ForOp> loops;
        f.walk<WalkOrder::PostOrder>([&](scf::ForOp l) { loops.push_back(l); });
        for (scf::ForOp l : loops)
          changed |= pipelineLoop(l);
      }
      if (splitOpt) {
        SmallVector<Block *> blocks;
        f.walk<WalkOrder::PreOrder>([&](Block *b) {
          if (!copyAt.contains(b->getParentOp()))
            blocks.push_back(b);
        });
        for (Block *b : blocks)
          changed |= splitCopies(*b);
      }
    }
    if (!changed)
      return;
    OpPassManager pm(ModuleOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    if (failed(runPipeline(pm, getOperation())))
      signalPassFailure();
  }

  //===--- copies ---------------------------------------------------------===//

  Copy *record(const Copy &c) {
    copies.push_back(std::make_unique<Copy>(c));
    Copy *p = copies.back().get();
    copyAt[c.op] = copyAt[c.start] = copyAt[c.wait] = p;
    return p;
  }

  void findCopies() {
    copies.clear();
    copyAt.clear();
    pipelines.clear();
    func.walk<WalkOrder::PreOrder>([&](tpu::RegionOp r) {
      if (auto c = matchRegionCopy(r)) {
        record(*c);
        return WalkResult::skip();
      }
      return WalkResult::advance();
    });
    // enqueue_dma ... wait_dma pairs. Their semaphore must serve nothing but
    // such pairs, or a wait could count another copy's bytes.
    SmallVector<Copy> pairs;
    llvm::DenseSet<Operation *> paired;
    func.walk([&](tpu::EnqueueDMAOp s) {
      if (copyAt.contains(s) || !s.getTargetSemaphore())
        return;
      Operation *n = s->getNextNode();
      while (n && isPlainOp(n))
        n = n->getNextNode();
      auto w = dyn_cast_or_null<tpu::WaitDMAOp>(n);
      if (!w || !samePlainDma(s, w))
        return;
      Copy c;
      c.op = c.start = s;
      c.wait = w;
      c.sem = viewRoot(s.getTargetSemaphore());
      pairs.push_back(c);
      paired.insert(s);
      paired.insert(w);
    });
    for (Copy &c : pairs) {
      bool ok = isKernelArg(c.sem) || c.sem.getDefiningOp<tpu::AllocaSemaphoreOp>();
      forEachUser(c.sem, [&](Operation *u, Value) {
        ok &= paired.contains(u);
      });
      if (ok)
        record(c);
    }
  }

  // Every op that uses ref or a view of it, views left out.
  static void forEachUser(Value ref,
                          llvm::function_ref<void(Operation *, Value)> fn) {
    for (OpOperand &u : ref.getUses()) {
      auto view = dyn_cast<ViewLikeOpInterface>(u.getOwner());
      if (view && view.getViewSource() == ref && view->getNumResults() == 1)
        forEachUser(view->getResult(0), fn);
      else
        fn(u.getOwner(), ref);
    }
  }

  // The ops of a block with the bodies of tpu.regions spliced in; a blocking
  // copy or a pipeline made here is one item.
  void flatten(Block &block, SmallVectorImpl<Operation *> &items) {
    for (Operation &op : block) {
      auto it = copyAt.find(&op);
      if (it != copyAt.end()) {
        if (it->second->op == &op)
          items.push_back(&op);
        continue;
      }
      if (isa<tpu::YieldOp>(op))
        continue;
      if (auto r = dyn_cast<tpu::RegionOp>(op); r && !pipelines.contains(r)) {
        flatten(r.getRegion().front(), items);
        continue;
      }
      items.push_back(&op);
    }
  }

  // Can two HBM references name the same bytes' buffer? Inputs may be one
  // array, but a kernel writes only to results and to operands tied to a
  // result by alias=; without alias= a written operand is on its own.
  bool mayAlias(const Box &a, const Box &b) {
    if (a.root == b.root || !isBuffer(a.root) || !isBuffer(b.root))
      return true;
    return aliased && isHbm(a.root) && isHbm(b.root);
  }

  // HBM accesses and unknown effects of one item. False: give up.
  bool collectHbm(Operation *op, unsigned item, bool top,
                  std::vector<HbmAccess> &out) {
    if (auto it = pipelines.find(op); it != pipelines.end()) {
      for (HbmAccess a : it->second) {
        a.item = item;
        a.copy = nullptr;
        out.push_back(a);
      }
      return true;
    }
    if (auto it = copyAt.find(op); it != copyAt.end()) {
      Copy *c = it->second;
      if (c->op != op)
        return true;
      if (!isVmem(c->src()) && !isHbm(c->src()))
        return false;
      if (!isVmem(c->dst()) && !isHbm(c->dst()))
        return false;
      if (isHbm(c->src()))
        out.push_back({boxOf(c->src()), false, item, top ? c : nullptr});
      if (isHbm(c->dst()))
        out.push_back({boxOf(c->dst()), true, item, top ? c : nullptr});
      return true;
    }
    Value ref;
    switch (effectOf(op, ref)) {
    case Effect::None:
      return true;
    case Effect::Read:
    case Effect::Write:
    case Effect::ReadWrite:
      return !isHbm(ref);
    case Effect::Unknown:
      return false;
    case Effect::Nested:
      for (Region &r : op->getRegions())
        for (Block &b : r)
          for (Operation &o : b)
            if (!collectHbm(&o, item, false, out))
              return false;
      return true;
    }
    return false;
  }

  //===--- buffers --------------------------------------------------------===//

  // All accesses to a buffer that may become a ring, or null: kernel-private
  // (an alloca or a scratch operand) and used only by known ops.
  std::unique_ptr<Buffer> analyzeBuffer(Value root) {
    auto b = std::make_unique<Buffer>();
    b->root = root;
    b->type = dyn_cast<MemRefType>(root.getType());
    if (!b->type || !b->type.hasStaticShape() || b->type.getRank() < 2 ||
        !b->type.getLayout().isIdentity() || !isVmem(root))
      return nullptr;
    if (isKernelArg(root)) {
      auto n = func->getAttrOfType<IntegerAttr>("scratch_operands");
      unsigned scratch = n ? n.getInt() : 0;
      if (cast<BlockArgument>(root).getArgNumber() + scratch <
          func.getNumArguments())
        return nullptr;
    } else if (!root.getDefiningOp<memref::AllocaOp>()) {
      return nullptr;
    }
    bool ok = true;
    forEachUser(root, [&](Operation *u, Value ref) {
      if (auto it = copyAt.find(u); it != copyAt.end()) {
        Copy *c = it->second;
        if (u == c->start.getOperation())
          b->uses.push_back({c->op, ref, viewRoot(c->src()) == root,
                             viewRoot(c->dst()) == root, c});
        return;
      }
      Value r;
      Effect e = effectOf(u, r);
      bool read = e == Effect::Read || e == Effect::ReadWrite;
      bool write = e == Effect::Write || e == Effect::ReadWrite;
      if (r != ref || !(read || write))
        ok = false;
      else
        b->uses.push_back({u, ref, read, write});
    });
    return ok ? std::move(b) : nullptr;
  }

  using Intervals = SmallVector<std::pair<int64_t, int64_t>, 4>;

  // The box a write fills in one execution of scope, when it always does.
  std::optional<Intervals> writtenBox(const Use &u, Block *scope) {
    Box box;
    if (u.copy) {
      box = boxOf(u.copy->dst());
    } else {
      box = boxOf(u.ref);
      if (!box.known)
        return std::nullopt;
      ValueRange idx;
      VectorType vt;
      if (auto s = dyn_cast<vector::StoreOp>(u.op)) {
        idx = s.getIndices();
        vt = s.getVectorType();
      } else if (auto s = dyn_cast<tpu::VectorStoreOp>(u.op)) {
        if (s.getMask() || s.getAdd() || !s.getStrides().empty())
          return std::nullopt;
        idx = s.getIndices();
        vt = cast<VectorType>(s.getValueToStore().getType());
      } else {
        return std::nullopt;
      }
      if (vt.isScalable() || idx.size() != box.dims.size() ||
          vt.getRank() > static_cast<int64_t>(idx.size()))
        return std::nullopt;
      int64_t skip = idx.size() - vt.getRank();
      for (auto [i, v] : llvm::enumerate(idx)) {
        unsigned d = box.dims[i];
        box.lo[d].add(linOf(v));
        box.size[d] = static_cast<int64_t>(i) < skip ? 1 : vt.getDimSize(i - skip);
      }
    }
    if (!box.known)
      return std::nullopt;
    // Loops between the write and scope; each must run at least once.
    llvm::SmallDenseMap<Value, scf::ForOp> ivs;
    for (Operation *p = u.op->getParentOp(); p != scope->getParentOp();
         p = p->getParentOp()) {
      if (isa<tpu::RegionOp>(p))
        continue;
      auto l = dyn_cast<scf::ForOp>(p);
      if (!l || constTrips(l).value_or(0) < 1)
        return std::nullopt;
      ivs[l.getInductionVar()] = l;
    }
    Intervals r;
    llvm::SmallDenseSet<Value> used;
    for (auto [lo, size] : llvm::zip(box.lo, box.size)) {
      int64_t first = static_cast<int32_t>(lo.c), reach = size;
      SmallVector<std::pair<int64_t, int64_t>> strides;  // stride, trips
      for (auto &[v, a] : lo.terms) {
        scf::ForOp l = ivs.lookup(v);
        int64_t k = static_cast<int32_t>(a);
        // An iv in two dimensions fills a diagonal, not a box.
        if (!l || k < 0 || !used.insert(v).second)
          return std::nullopt;
        first += k * *constInt(l.getLowerBound());
        strides.push_back({k * *constInt(l.getStep()), *constTrips(l)});
      }
      llvm::sort(strides);
      for (auto [s, n] : strides) {
        if (n > 1 && s > reach)
          return std::nullopt;
        reach += s * (n - 1);
      }
      r.push_back({first, first + reach});
    }
    return r;
  }

  static bool covers(ArrayRef<Intervals> boxes, ArrayRef<int64_t> shape) {
    for (size_t d = 0; d < shape.size(); ++d) {
      SmallVector<std::pair<int64_t, int64_t>> along;
      for (const Intervals &b : boxes) {
        bool full = true;
        for (size_t e = 0; e < shape.size(); ++e)
          full &= e == d || (b[e].first <= 0 && b[e].second >= shape[e]);
        if (full)
          along.push_back(b[d]);
      }
      llvm::sort(along);
      int64_t end = 0;
      for (auto [lo, hi] : along)
        if (lo <= end)
          end = std::max(end, hi);
      if (end >= shape[d])
        return true;
    }
    return false;
  }

  // True when one execution of scope never sees what b held before it: the
  // whole buffer is written before anything reads any of it.
  bool overwritesFirst(Block *scope, const Buffer &b) {
    SmallVector<Operation *> items;
    flatten(*scope, items);
    SmallVector<Intervals> boxes;
    for (Operation *item : items) {
      bool written = false;
      for (const Use &u : b.uses) {
        if (!item->isAncestor(u.op))
          continue;
        if (u.read)
          return false;
        if (auto box = writtenBox(u, scope)) {
          boxes.push_back(*box);
          written = true;
        }
      }
      if (written && covers(boxes, b.type.getShape()))
        return true;
    }
    return true;
  }

  // Nothing outside the loop reads what the loop leaves in b.
  bool deadOutside(scf::ForOp loop, const Buffer &b) {
    for (const Use &u : b.uses) {
      if (!u.read || loop->isAncestor(u.op))
        continue;
      bool ok = false;
      for (Block *s = u.op->getBlock(); s && !ok; ) {
        if (s->findAncestorOpInBlock(*loop.getOperation()))
          break;
        ok = overwritesFirst(s, b);
        Operation *p = s->getParentOp();
        s = p ? p->getBlock() : nullptr;
      }
      if (!ok)
        return false;
    }
    return true;
  }

  //===--- addresses of other iterations ----------------------------------===//

  // Can v be computed for another iteration of the loop, before that
  // iteration runs, in a few ops? smemWritten: the loop writes SMEM. seen: the
  // values already looked at.
  static bool canRecompute(Value v, scf::ForOp loop, bool smemWritten,
                           llvm::SmallDenseSet<Value> &seen) {
    if (!loop->isAncestor(v.getParentRegion()->getParentOp()) ||
        v == loop.getInductionVar() || !seen.insert(v).second)
      return true;
    if (seen.size() > kMaxAddressOps)
      return false;
    if (auto ind = inductionOf(v))
      return ind->loop == loop;
    Operation *def = v.getDefiningOp();
    if (!def)
      return false;
    if (isa<memref::AllocaOp>(def))
      return true;  // a ring by then
    // Only ops that run in every iteration.
    for (Operation *p = def->getParentOp(); p != loop; p = p->getParentOp())
      if (!isa<tpu::RegionOp>(p))
        return false;
    if (auto load = dyn_cast<memref::LoadOp>(def)) {
      if (spaceOf(load.getMemRef()) != tpu::MemorySpace::kSmem || smemWritten)
        return false;
    } else if (!isPlainOp(def)) {
      return false;
    }
    return llvm::all_of(def->getOperands(), [&](Value o) {
      return canRecompute(o, loop, smemWritten, seen);
    });
  }

  // v at the iteration (and buffer slots) that map describes.
  static Value recompute(OpBuilder &b, Value v, IRMapping &map,
                         scf::ForOp loop) {
    if (Value m = map.lookupOrNull(v))
      return m;
    bool inside = loop->isAncestor(v.getParentRegion()->getParentOp());
    Operation *def = v.getDefiningOp();
    if (!inside) {
      if (!isa_and_nonnull<ViewLikeOpInterface>(def) ||
          !map.contains(viewRoot(v)))
        return v;
    } else if (auto ind = inductionOf(v); ind && ind->loop == loop) {
      Location loc = v.getLoc();
      Value iv = map.lookup(loop.getInductionVar());
      Value n = arith::SubIOp::create(b, loc, iv, loop.getLowerBound());
      Value k = constantLike(b, loc, v.getType(), ind->scale);
      Value r = arith::AddIOp::create(
          b, loc, ind->init, arith::MulIOp::create(b, loc, n, k));
      map.map(v, r);
      return r;
    }
    for (Value o : def->getOperands())
      map.map(o, recompute(b, o, map, loop));
    Operation *c = b.clone(*def, map);
    for (auto [from, to] : llvm::zip(def->getResults(), c->getResults()))
      map.map(from, to);
    return map.lookup(v);
  }

  static Value constantLike(OpBuilder &b, Location loc, Type t, int64_t v) {
    return arith::ConstantOp::create(b, loc, b.getIntegerAttr(t, v));
  }

  //===--- the pipeline ---------------------------------------------------===//

  // tileStackBytes of a loop and of what is live around it.
  int64_t stackAround(scf::ForOp loop) {
    int64_t bytes = tileStackBytes(*loop.getBody());
    for (Operation *p = loop; p != func; p = p->getParentOp())
      bytes += LiveTiles(*p->getBlock(), /*outside=*/false).before(p);
    return bytes;
  }

  bool pipelineLoop(scf::ForOp loop) {
    Plan p;
    p.loop = loop;
    p.body = loop.getBody();
    auto step = constInt(loop.getStep());
    if (!step || *step <= 0 || *step >= (1ll << 24) || loop.getUnsignedCmp())
      return false;
    Type ivType = loop.getInductionVar().getType();
    if (!ivType.isInteger(32) && !ivType.isIndex())
      return false;
    p.step = *step;
    p.lb = constInt(loop.getLowerBound());
    p.ub = constInt(loop.getUpperBound());
    p.trips = constTrips(loop);
    if (p.trips && *p.trips < 2)
      return false;
    p.frame = Frame{p.body, loop, p.step};

    SmallVector<Operation *> items;
    flatten(*p.body, items);
    llvm::DenseMap<Operation *, unsigned> itemOf;
    SmallVector<Copy *> candidates;
    for (auto [i, op] : llvm::enumerate(items)) {
      itemOf[op] = i;
      if (!collectHbm(op, i, true, p.accesses))
        return false;
      if (Copy *c = copyAt.lookup(op); c && (c->reads() || c->writes()))
        candidates.push_back(c);
    }
    if (candidates.empty())
      return false;
    bool smemWritten = false;
    loop.walk([&](Operation *op) {
      Value ref;
      Effect e = effectOf(op, ref);
      if ((e == Effect::Write || e == Effect::ReadWrite) && !isVmem(ref))
        smemWritten = true;
    });

    // Which copies may move at all: a private buffer that every iteration
    // fills before it reads it, and addresses known ahead of time.
    std::vector<std::unique_ptr<Buffer>> storage;
    llvm::DenseMap<Value, Buffer *> buffers;
    auto bufferOf = [&](Value ref) -> Buffer * {
      Value root = viewRoot(ref);
      auto [it, fresh] = buffers.try_emplace(root, nullptr);
      if (fresh)
        if (auto b = analyzeBuffer(root);
            b && overwritesFirst(p.body, *b) && deadOutside(loop, *b)) {
          it->second = b.get();
          storage.push_back(std::move(b));
        }
      return it->second;
    };
    auto itemIndex = [&](Operation *op) {
      while (!itemOf.contains(op))
        op = op->getParentOp();
      return itemOf.lookup(op);
    };
    SmallVector<Copy *> ins, outs;
    for (Copy *c : candidates) {
      Buffer *b = bufferOf(c->vmem());
      llvm::SmallDenseSet<Value> seen;
      if (!b || !canRecompute(c->src(), loop, smemWritten, seen) ||
          !canRecompute(c->dst(), loop, smemWritten, seen))
        continue;
      unsigned at = itemOf.lookup(c->op);
      bool ok = true;
      for (const Use &u : b->uses) {
        if (u.op == c->op || !loop->isAncestor(u.op))
          continue;
        unsigned i = itemIndex(u.op);
        if (c->reads() && i < at)
          // Only reads into other parts of the buffer may come first.
          ok &= u.copy && u.copy->reads() && items[i] == u.op &&
                disjoint(boxOf(c->vmem()), boxOf(u.ref), 0, p.frame, false);
        if (c->writes() && i > at)
          ok &= !u.write;
      }
      if (ok)
        (c->reads() ? ins : outs).push_back(c);
    }

    choose(p, ins, outs, itemOf);
    if (p.in.empty() && p.out.empty())
      return false;
    if (!fitVmem(p, buffers))
      return false;
    emit(p);
    return true;
  }

  // Largest distance up to want at which moving a over the accesses of
  // earlier or later iterations is exact.
  int legalDistance(Plan &p, const HbmAccess &a, int want,
                    llvm::function_ref<bool(const HbmAccess &)> relevant,
                    llvm::function_ref<int(const HbmAccess &)> extra,
                    bool aIsLater) {
    int best = want;
    for (const HbmAccess &o : p.accesses) {
      if (!relevant(o) || (!a.write && !o.write))
        continue;
      bool alias = mayAlias(a.box, o.box);
      // Within one iteration only an access on the far side is crossed.
      bool crossed = aIsLater ? o.item < a.item : o.item > a.item;
      if (crossed && !disjoint(a.box, o.box, 0, p.frame, alias))
        return 0;
      for (int k = 1; k <= best + extra(o); ++k) {
        bool ok = aIsLater ? disjoint(a.box, o.box, k, p.frame, alias)
                           : disjoint(o.box, a.box, k, p.frame, alias);
        if (!ok) {
          best = std::max(0, k - 1 - extra(o));
          break;
        }
      }
    }
    return best;
  }

  static int64_t copyBytes(Copy *c) {
    return vmemBytes(cast<MemRefType>(c->dst().getType()));
  }

  void choose(Plan &p, ArrayRef<Copy *> ins, ArrayRef<Copy *> outs,
              const llvm::DenseMap<Operation *, unsigned> &itemOf) {
    auto accessOf = [&](Copy *c) -> const HbmAccess & {
      for (const HbmAccess &a : p.accesses)
        if (a.copy == c)
          return a;
      llvm_unreachable("a copy without an HBM access");
    };
    int64_t inBytes = 0, outBytes = 0;
    for (Copy *c : ins)
      inBytes += copyBytes(c);
    for (Copy *c : outs)
      outBytes += copyBytes(c);
    // Measured on a v5e (docs/optimizer.md): small blocks need several copies
    // in flight to hide the latency of one, and a ring of 2^k slots is cheaper
    // to index than one that needs a division.
    int wantAhead = inBytes >= 1024 * 1024 ? 1 : inBytes >= 128 * 1024 ? 3 : 7;
    int wantBehind = outBytes >= 64 * 1024 ? 1 : outBytes >= 16 * 1024 ? 3 : 7;
    if (aheadOpt > 0)
      wantAhead = aheadOpt;
    if (behindOpt > 0)
      wantBehind = behindOpt;
    if (p.trips) {
      wantAhead = std::min<int64_t>(wantAhead, *p.trips - 1);
      wantBehind = std::min<int64_t>(wantBehind, *p.trips - 1);
    }
    // Reads first: they cross every write of the iterations they skip.
    p.ahead = wantAhead;
    for (Copy *c : ins) {
      int d = legalDistance(
          p, accessOf(c), wantAhead,
          [](const HbmAccess &o) { return o.write; },
          [](const HbmAccess &) { return 0; }, /*aIsLater=*/true);
      if (d < 1)
        continue;
      p.in.push_back(c);
      p.ahead = std::min(p.ahead, d);
    }
    if (p.in.empty())
      p.ahead = 0;
    // A late write crosses whatever later iterations do until it is waited
    // for; the reads that start early reach p.ahead iterations further.
    p.behind = wantBehind;
    for (Copy *c : outs) {
      int d = legalDistance(
          p, accessOf(c), wantBehind, [](const HbmAccess &) { return true; },
          [&](const HbmAccess &o) {
            return o.copy && llvm::is_contained(p.in, o.copy) ? p.ahead : 0;
          },
          /*aIsLater=*/false);
      if (d < 1)
        continue;
      p.out.push_back(c);
      p.behind = std::min(p.behind, d);
    }
    if (p.out.empty())
      p.behind = 0;
  }

  // Fills in the rings. When VMEM or semaphores run short: fewer slots, then
  // only the reads or only the writes. False: no room for any second slot.
  bool fitVmem(Plan &p, llvm::DenseMap<Value, Buffer *> &buffers) {
    // A quarter is left to libtpu, or what it may keep on its stack.
    int64_t around = vmemAround(p.loop);
    int64_t budget =
        std::min(vmemLimit / 4 * 3, vmemLimit / 16 * 15 - stackAround(p.loop));
    auto fits = [&] {
      p.rings.clear();
      for (Copy *c : p.in)
        p.rings[viewRoot(c->vmem())].in = true;
      for (Copy *c : p.out)
        p.rings[viewRoot(c->vmem())].out = true;
      int64_t bytes = around;
      for (auto &[root, r] : p.rings) {
        r.buffer = buffers.lookup(root);
        int64_t slot = vmemBytes(r.buffer->type);
        r.slots = 1 + (r.in ? p.ahead : 0) + (r.out ? p.behind : 0);
        if (slot <= 64 * 1024)
          r.slots = llvm::PowerOf2Ceil(r.slots);
        bytes += r.slots * slot;
        // The ring replaces a buffer that only this loop uses.
        if (root.getDefiningOp() &&
            llvm::all_of(r.buffer->uses, [&](const Use &u) {
              return p.loop->isAncestor(u.op);
            }))
          bytes -= slot;
      }
      int64_t sems = p.in.size() * (p.ahead + 1) + p.out.size() * (p.behind + 1);
      return bytes <= budget && sems <= kMaxSemaphores;
    };
    auto fewer = [](int n) { return n > 3 ? 3 : n - 1; };
    while (!fits()) {
      if (p.ahead > 1 && p.ahead >= p.behind) {
        p.ahead = fewer(p.ahead);
      } else if (p.behind > 1) {
        p.behind = fewer(p.behind);
      } else {
        if (p.in.empty() || p.out.empty())
          return false;
        // One distance each and still too much: keep the reads, else the
        // writes. Dropping a copy never makes another one illegal.
        int behind = std::exchange(p.behind, 0);
        SmallVector<Copy *> out = std::exchange(p.out, {});
        if (fits())
          return true;
        p.in.clear();
        p.ahead = 0;
        p.out = out;
        p.behind = behind;
        return fits();
      }
    }
    return true;
  }

  // The view of one slot of a ring, or one semaphore of an array.
  static Value slotOf(OpBuilder &b, Location loc, Value ring, Value slot) {
    auto rt = cast<MemRefType>(ring.getType());
    SmallVector<int64_t> shape(rt.getShape());
    shape[0] = 1;
    SmallVector<Value> idx{slot};
    if (shape.size() > 1) {
      Value zero = constantLike(b, loc, b.getI32Type(), 0);
      idx.append(shape.size() - 1, zero);
    }
    auto st = MemRefType::get(shape, rt.getElementType(), AffineMap(),
                              rt.getMemorySpace());
    auto vt = MemRefType::get(ArrayRef<int64_t>(shape).drop_front(),
                              rt.getElementType(), AffineMap(),
                              rt.getMemorySpace());
    Value s = tpu::MemRefSliceOp::create(b, loc, st, ring, idx, ValueRange{});
    return tpu::MemRefSqueezeOp::create(b, loc, vt, s);
  }

  // n % slots as i32, for n >= 0.
  static Value wrap(OpBuilder &b, Location loc, Value n, int slots) {
    Type t = n.getType();
    Value r = llvm::isPowerOf2_32(slots)
                  ? Value(arith::AndIOp::create(
                        b, loc, n, constantLike(b, loc, t, slots - 1)))
                  : Value(arith::RemUIOp::create(
                        b, loc, n, constantLike(b, loc, t, slots)));
    if (t.isIndex())
      r = arith::IndexCastOp::create(b, loc, b.getI32Type(), r);
    return r;
  }

  // Everything one iteration needs: iv is its induction variable, n its
  // number counted from 0.
  struct Iteration {
    Value iv, n;
  };

  // Starts or waits for the DMA of c as iteration it does.
  void dma(OpBuilder &b, Plan &p, Copy *c, Iteration it, bool start) {
    Location loc = c->start.getLoc();
    IRMapping map;
    map.map(p.loop.getInductionVar(), it.iv);
    for (auto &[root, r] : p.rings)
      if (viewRoot(c->vmem()) == root)
        map.map(root, slotOf(b, loc, r.memory, wrap(b, loc, it.n, r.slots)));
    Value src = recompute(b, c->src(), map, p.loop);
    Value dst = recompute(b, c->dst(), map, p.loop);
    int depth = (c->reads() ? p.ahead : p.behind) + 1;
    Value sem = slotOf(b, loc, p.sems.lookup(c), wrap(b, loc, it.n, depth));
    if (start)
      tpu::EnqueueDMAOp::create(b, loc, src, Value(), dst, sem, Value(),
                                Value(), Value(), uint32_t(0), false);
    else
      tpu::WaitDMAOp::create(b, loc, src, Value(), dst, sem, Value(), Value(),
                             Value(), uint32_t(0), false, true);
  }

  static scf::IfOp guard(OpBuilder &b, Location loc, Value cond) {
    return scf::IfOp::create(b, loc, TypeRange{}, cond, /*else=*/false);
  }

  void emit(Plan &p) {
    scf::ForOp loop = p.loop;
    Location loc = loop.getLoc();
    OpBuilder b(loop);
    Type t = loop.getInductionVar().getType();
    Value lbv = loop.getLowerBound(), ubv = loop.getUpperBound();
    auto k = [&](OpBuilder &bb, int64_t v) { return constantLike(bb, loc, t, v); };
    auto cmp = [&](OpBuilder &bb, arith::CmpIPredicate pr, Value x, Value y) {
      return arith::CmpIOp::create(bb, loc, pr, x, y).getResult();
    };
    using Pred = arith::CmpIPredicate;

    auto region = tpu::RegionOp::create(b, loc, loop.getResultTypes());
    Block *outer = b.createBlock(&region.getRegion());
    b.setInsertionPointToStart(outer);
    for (auto &[root, r] : p.rings) {
      SmallVector<int64_t> shape(r.buffer->type.getShape());
      shape.insert(shape.begin(), r.slots);
      r.memory = memref::AllocaOp::create(
          b, loc, MemRefType::get(shape, r.buffer->type.getElementType(),
                                  AffineMap(), r.buffer->type.getMemorySpace()));
    }
    auto semaphores = [&](Copy *c, int n) {
      auto st = cast<MemRefType>(c->start.getTargetSemaphore().getType());
      p.sems[c] = tpu::AllocaSemaphoreOp::create(
          b, loc, MemRefType::get({n}, st.getElementType(), AffineMap(),
                                  st.getMemorySpace()));
    };
    for (Copy *c : p.in)
      semaphores(c, p.ahead + 1);
    for (Copy *c : p.out)
      semaphores(c, p.behind + 1);

    // Before the loop: the reads of the first P iterations.
    auto prologue = [&](OpBuilder &bb, int n) {
      Iteration it{arith::AddIOp::create(bb, loc, lbv, k(bb, n * p.step)),
                   k(bb, n)};
      for (Copy *c : p.in)
        dma(bb, p, c, it, /*start=*/true);
    };
    if (p.trips) {
      for (int n = 0; n < p.ahead; ++n)  // P < trips
        prologue(b, n);
    } else if (p.ahead) {
      OpBuilder::InsertionGuard g(b);
      b.setInsertionPointToStart(
          guard(b, loc, cmp(b, Pred::slt, lbv, ubv)).thenBlock());
      prologue(b, 0);
      if (p.ahead > 1) {
        Value span = arith::SubIOp::create(b, loc, ubv, lbv);
        for (int n = 1; n < p.ahead; ++n) {
          OpBuilder::InsertionGuard h(b);
          b.setInsertionPointToStart(
              guard(b, loc, cmp(b, Pred::ugt, span, k(b, n * p.step)))
                  .thenBlock());
          prologue(b, n);
        }
      }
    }
    b.setInsertionPointToEnd(outer);
    loop->moveBefore(outer, outer->end());

    // In the loop: number the iteration, then start the reads P ahead.
    Value iv = loop.getInductionVar();
    OpBuilder body = OpBuilder::atBlockBegin(p.body);
    Value n = iv;
    if (p.lb != 0)
      n = arith::SubIOp::create(body, loc, n, lbv);
    if (p.step > 1)
      n = llvm::isPowerOf2_64(p.step)
              ? Value(arith::ShRUIOp::create(body, loc, n,
                                             k(body, llvm::Log2_64(p.step))))
              : Value(arith::DivUIOp::create(body, loc, n, k(body, p.step)));
    IRMapping here;
    here.map(iv, iv);
    for (auto &[root, r] : p.rings)
      here.map(root, slotOf(body, loc, r.memory, wrap(body, loc, n, r.slots)));
    // Every use of a buffer in the loop, except by the copies that go, now
    // means this iteration's slot. Views made outside are made again here.
    SmallVector<OpOperand *> uses;
    loop.walk([&](Operation *op) {
      for (OpOperand &o : op->getOpOperands())
        if (isa<MemRefType>(o.get().getType()) &&
            p.rings.contains(viewRoot(o.get())))
          uses.push_back(&o);
    });
    // The moved copies recompute their addresses from the original values.
    auto emitStarts = [&](OpBuilder &bb) {
      Iteration it{arith::AddIOp::create(bb, loc, iv, k(bb, p.ahead * p.step)),
                   arith::AddIOp::create(bb, loc, n, k(bb, p.ahead))};
      for (Copy *c : p.in)
        dma(bb, p, c, it, /*start=*/true);
    };
    if (p.ahead) {
      Value more;
      if (p.lb && p.ub)
        more = cmp(body, Pred::slt, iv, k(body, *p.ub - p.ahead * p.step));
      else  // ub - iv > 0 fits an unsigned
        more = cmp(body, Pred::ugt, arith::SubIOp::create(body, loc, ubv, iv),
                   k(body, p.ahead * p.step));
      OpBuilder in(guard(body, loc, more).thenBlock()->getTerminator());
      emitStarts(in);
    }
    for (Copy *c : p.in) {
      OpBuilder at(c->op);
      dma(at, p, c, {iv, n}, /*start=*/false);
    }
    for (Copy *c : p.out) {
      OpBuilder at(c->op);
      dma(at, p, c, {iv, n}, /*start=*/true);
      Value old = p.trips
                      ? cmp(at, Pred::sge, iv, k(at, *p.lb + p.behind * p.step))
                      : cmp(at, Pred::uge, n, k(at, p.behind));
      OpBuilder in(guard(at, loc, old).thenBlock()->getTerminator());
      Iteration it{arith::SubIOp::create(in, loc, iv, k(in, p.behind * p.step)),
                   arith::SubIOp::create(in, loc, n, k(in, p.behind))};
      dma(in, p, c, it, /*start=*/false);
    }

    // After the loop: the writes of the last Q iterations, oldest first.
    b.setInsertionPointToEnd(outer);
    if (p.behind) {
      OpBuilder::InsertionGuard g(b);
      auto epilogue = [&](OpBuilder &bb, Value last, int q) {
        Value num = arith::SubIOp::create(bb, loc, last, k(bb, q));
        Value at = arith::AddIOp::create(
            bb, loc, lbv, arith::MulIOp::create(bb, loc, num, k(bb, p.step)));
        for (Copy *c : p.out)
          dma(bb, p, c, {at, num}, /*start=*/false);
      };
      if (p.trips) {
        Value last = k(b, *p.trips - 1);
        for (int q = p.behind - 1; q >= 0; --q)  // Q < trips
          epilogue(b, last, q);
      } else {
        b.setInsertionPointToStart(
            guard(b, loc, cmp(b, Pred::slt, lbv, ubv)).thenBlock());
        Value span = arith::SubIOp::create(b, loc, ubv, lbv);
        Value last = arith::DivUIOp::create(
            b, loc, arith::SubIOp::create(b, loc, span, k(b, 1)), k(b, p.step));
        for (int q = p.behind - 1; q > 0; --q) {
          OpBuilder::InsertionGuard h(b);
          b.setInsertionPointToStart(
              guard(b, loc, cmp(b, Pred::uge, last, k(b, q))).thenBlock());
          epilogue(b, last, q);
        }
        epilogue(b, last, 0);
      }
    }
    b.setInsertionPointToEnd(outer);
    tpu::YieldOp::create(b, loc, loop.getResults());
    for (auto [from, to] : llvm::zip(loop.getResults(), region.getResults()))
      from.replaceAllUsesExcept(to, outer->getTerminator());

    // Drop the blocking copies, then point the rest of the body at the slots.
    llvm::DenseSet<Operation *> gone;
    for (Copy *c : llvm::concat<Copy *>(p.in, p.out)) {
      if (c->op != c->start.getOperation())
        c->op->walk([&](Operation *o) { gone.insert(o); });
      gone.insert(c->start);
      gone.insert(c->wait);
    }
    for (OpOperand *o : uses) {
      Operation *user = o->getOwner();
      Value v = o->get();
      if (gone.contains(user))
        continue;
      bool made = loop->isAncestor(v.getParentRegion()->getParentOp());
      if (made && !p.rings.contains(v))
        continue;  // a view in the loop; its source is replaced
      o->set(recompute(body, v, here, loop));
    }
    for (Copy *c : llvm::concat<Copy *>(p.in, p.out))
      dropCopy(c);
    for (auto &[root, r] : p.rings)
      eraseUnusedBuffer(root);
    pipelines[region] = std::move(p.accesses);
  }

  static void eraseUnusedViews(Value ref) {
    for (Operation *u : llvm::make_early_inc_range(ref.getUsers()))
      if (isa<ViewLikeOpInterface>(u) && u->getNumResults() == 1 &&
          isMemoryEffectFree(u)) {
        eraseUnusedViews(u->getResult(0));
        if (u->use_empty())
          u->erase();
      }
  }
  static void eraseUnusedSemaphore(Value sem) {
    eraseUnusedViews(sem);
    if (sem.use_empty())
      if (auto a = sem.getDefiningOp<tpu::AllocaSemaphoreOp>())
        a.erase();
  }
  static void eraseUnusedBuffer(Value root) {
    eraseUnusedViews(root);
    if (root.use_empty())
      if (auto a = root.getDefiningOp<memref::AllocaOp>())
        a.erase();
  }

  //===--- straight-line code ---------------------------------------------===//

  // An op of a block, or the start or the wait of a blocking copy in it.
  struct Node {
    Operation *op = nullptr;
    Copy *copy = nullptr;
    bool start = false;
  };
  struct Touch {
    Box box;
    bool write;
  };

  bool mayOverlap(const Box &a, const Box &b, const Frame &f) {
    return !disjoint(a, b, 0, f, mayAlias(a, b));
  }

  // Everything op reads or writes in memory. False: more than that.
  bool collectTouches(Operation *op, std::vector<Touch> &out,
                      bool inPipeline = false) {
    if (auto it = copyAt.find(op); it != copyAt.end()) {
      if (it->second->op == op) {
        out.push_back({boxOf(it->second->src()), false});
        out.push_back({boxOf(it->second->dst()), true});
      }
      return true;
    }
    if (auto it = pipelines.find(op); it != pipelines.end()) {
      for (const HbmAccess &a : it->second)
        out.push_back({a.box, a.write});
      inPipeline = true;
    }
    // The pipeline's own copies: listed above, or into its private rings.
    if (inPipeline && isa<tpu::EnqueueDMAOp, tpu::WaitDMAOp>(op))
      return true;
    if (isa<tpu::TraceStartOp, tpu::TraceStopOp>(op))
      return false;  // a copy stays in its trace scope
    Value ref;
    Effect e = effectOf(op, ref);
    if (e == Effect::Unknown)
      return false;
    if (e == Effect::Read || e == Effect::ReadWrite)
      out.push_back({boxOf(ref), false});
    if (e == Effect::Write || e == Effect::ReadWrite)
      out.push_back({boxOf(ref), true});
    for (Region &r : op->getRegions())
      for (Block &b : r)
        for (Operation &o : b)
          if (!collectTouches(&o, out, inPipeline))
            return false;
    return true;
  }

  // May node run while c is in flight?
  bool independent(Copy *c, const Node &node, const Frame &f) {
    std::vector<Touch> touched;
    if (node.copy) {
      touched.push_back({boxOf(node.copy->src()), false});
      touched.push_back({boxOf(node.copy->dst()), true});
    } else if (!collectTouches(node.op, touched)) {
      return false;
    }
    Box src = boxOf(c->src()), dst = boxOf(c->dst());
    return llvm::none_of(touched, [&](const Touch &t) {
      return (t.write && mayOverlap(t.box, src, f)) || mayOverlap(t.box, dst, f);
    });
  }

  bool splitCopies(Block &block) {
    SmallVector<Node> seq;
    int found = 0;
    for (Operation &op : block.without_terminator()) {
      Copy *c = copyAt.lookup(&op);
      if (!c) {
        seq.push_back({&op});
        continue;
      }
      found += c->op == &op;
      if (&op != c->wait.getOperation())
        seq.push_back({nullptr, c, true});
      if (&op != c->start.getOperation())
        seq.push_back({nullptr, c, false});
    }
    if (!found)
      return false;
    // Splitting a copy can join the vector work on its two sides. A later
    // widening pass may then remove the last loop boundary between two
    // whole-tile computations. Leave the original scheduling boundaries
    // in place when even the buffers alone eat into the spill reserve.
    // (The separate ring-buffer budget above only covers pipelined loops.)
    auto first = llvm::find_if(seq, [](const Node &x) { return x.copy; });
    if (vmemAround(first->copy->op) > vmemLimit - kVmemReserveBytes)
      return false;
    Frame f{&block, nullptr};

    // A start or a wait ends the run of ops that libtpu makes one loop over
    // registers of, and spills what is live there as whole tiles.
    LiveTiles live(block);
    // A DMA between two loads can also defeat store forwarding or CSE:
    // max(x, x) keeps subnormals and NaN payloads, but max of two separate
    // loads of the same x does not. Still overlap independent copies, but
    // do not introduce a barrier through live tiles in such a block.
    int64_t maxCut = llvm::any_of(block, [](Operation &op) {
      return isa<arith::MaximumFOp, arith::MinimumFOp, arith::MaxNumFOp,
                 arith::MinNumFOp>(op);
    }) ? 0 : kMaxCutBytes;

    // Starts go up, in order, with the address computations they need.
    for (size_t i = 0; i < seq.size(); ++i) {
      if (!seq[i].copy || !seq[i].start)
        continue;
      Copy *c = seq[i].copy;
      llvm::SmallPtrSet<Operation *, 8> needed;
      auto need = [&](Operation *user) {
        user->walk([&](Operation *o) {
          for (Value v : o->getOperands())
            if (Operation *d = v.getDefiningOp(); d && d->getBlock() == &block)
              needed.insert(d);
        });
      };
      need(c->op);
      size_t to = i;
      bool cuts = false;
      for (size_t j = i; j > 0; --j) {
        const Node &x = seq[j - 1];
        if (x.copy && x.start)
          break;
        if (!x.copy && needed.contains(x.op)) {
          if (!isPlainOp(x.op) && !isa<tpu::AllocaSemaphoreOp>(x.op))
            break;
          need(x.op);
        } else if (!independent(c, x, f)) {
          break;
        }
        if (!x.copy && live.touches(x.op))
          cuts = live.before(x.op) > maxCut;
        if (!cuts)
          to = j - 1;
      }
      auto at = std::stable_partition(
          seq.begin() + to, seq.begin() + i, [&](const Node &x) {
            return !x.copy && needed.contains(x.op);
          });
      std::rotate(at, seq.begin() + i, seq.begin() + i + 1);
    }
    // Waits go down, in order.
    for (size_t i = seq.size(); i-- > 0;) {
      if (!seq[i].copy || seq[i].start)
        continue;
      size_t to = i;
      bool cuts = false;
      for (size_t j = i; j + 1 < seq.size(); ++j) {
        const Node &x = seq[j + 1];
        if ((x.copy && !x.start) || !independent(seq[i].copy, x, f))
          break;
        if (!x.copy && live.touches(x.op))
          cuts = live.after(x.op) > maxCut;
        if (!cuts)
          to = j + 1;
      }
      std::rotate(seq.begin() + i, seq.begin() + i + 1, seq.begin() + to + 1);
    }

    // Split the copies that now overlap another copy or vector work.
    auto heavy = [](Operation *op) {
      auto vec = [](Type t) { return isa<VectorType>(t); };
      return op->getNumRegions() ||
             (!op->hasTrait<OpTrait::ConstantLike>() &&
              (llvm::any_of(op->getOperandTypes(), vec) ||
               llvm::any_of(op->getResultTypes(), vec)));
    };
    llvm::SmallSetVector<Copy *, 8> split, open;
    size_t deepest = 0;
    for (const Node &x : seq) {
      if (x.copy ? !open.empty() && x.start : heavy(x.op))
        split.insert(open.begin(), open.end());
      if (x.copy && x.start) {
        if (!open.empty())
          split.insert(x.copy);
        open.insert(x.copy);
      } else if (x.copy) {
        open.remove(x.copy);
      }
      deepest = std::max(deepest, open.size());
    }
    if (split.empty() || deepest > kMaxSemaphores)
      return false;

    Operation *scope = block.getParentOp();
    while (!isa<tpu::RegionOp, func::FuncOp>(scope))
      scope = scope->getParentOp();
    Block *semBlock = &scope->getRegion(0).front();
    Operation *end = block.getTerminator();
    SmallVector<Value> freeSems;
    llvm::DenseMap<Copy *, Value> semOf;
    for (const Node &x : seq) {
      if (!x.copy) {
        x.op->moveBefore(end);
        continue;
      }
      Copy *c = x.copy;
      bool inRegion = c->op != c->start.getOperation();
      if (!split.contains(c)) {
        if (x.start && inRegion) {
          c->op->moveBefore(end);
        } else if (x.start) {
          c->start->moveBefore(end);
          c->wait->moveBefore(end);
        }
        continue;
      }
      OpBuilder b(end);
      Location loc = c->start.getLoc();
      if (x.start) {
        if (inRegion)
          hoistAddress(c, end);
        if (freeSems.empty()) {
          auto st = cast<MemRefType>(c->start.getTargetSemaphore().getType());
          OpBuilder sb = OpBuilder::atBlockBegin(semBlock);
          freeSems.push_back(tpu::AllocaSemaphoreOp::create(
              sb, loc, MemRefType::get({}, st.getElementType(), AffineMap(),
                                       st.getMemorySpace())));
        }
        semOf[c] = freeSems.pop_back_val();
        tpu::EnqueueDMAOp::create(b, loc, c->src(), Value(), c->dst(), semOf[c],
                                  Value(), Value(), Value(), uint32_t(0),
                                  false);
        continue;
      }
      tpu::WaitDMAOp::create(b, loc, c->src(), Value(), c->dst(), semOf[c],
                             Value(), Value(), Value(), uint32_t(0), false,
                             true);
      freeSems.push_back(semOf[c]);
      dropCopy(c);
    }
    return true;
  }

  // Moves what the tpu.region of a copy computes, but for views of its
  // semaphore, in front of `before`.
  static void hoistAddress(Copy *c, Operation *before) {
    auto region = cast<tpu::RegionOp>(c->op);
    for (Operation &o : llvm::make_early_inc_range(region.getRegion().front()))
      if (isPlainOp(&o) && llvm::none_of(o.getOperandTypes(), [](Type t) {
            auto mt = dyn_cast<MemRefType>(t);
            return mt && isa<tpu::DMASemaphoreType>(mt.getElementType());
          }))
        o.moveBefore(before);
  }

  // Erases a blocking copy that has been replaced.
  void dropCopy(Copy *c) {
    copyAt.erase(c->op);
    copyAt.erase(c->start);
    copyAt.erase(c->wait);
    if (c->op != c->start.getOperation()) {
      // The HBM boxes of a pipeline name values computed here.
      hoistAddress(c, c->op);
      c->op->erase();
      return;
    }
    Value sem = c->sem;
    c->wait->erase();
    c->start->erase();
    eraseUnusedSemaphore(sem);
  }

  // DMA semaphores one pipeline may take.
  static constexpr int64_t kMaxSemaphores = 32;
  // Values made again for every start and wait of a copy.
  static constexpr size_t kMaxAddressOps = 64;
  // Tiles that may be live where a start or a wait is put: 32 registers.
  static constexpr int64_t kMaxCutBytes = 128 * 1024;
};

#else  // !TUDA_HAVE_MOSAIC: no tpu ops to look at

struct MosaicAsyncDmaPass
    : PassWrapper<MosaicAsyncDmaPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MosaicAsyncDmaPass)
  MosaicAsyncDmaPass() = default;
  explicit MosaicAsyncDmaPass(int64_t) {}
  StringRef getArgument() const final { return "tuda-mosaic-async-dma"; }
  StringRef getDescription() const final {
    return "Overlap blocking copies with the work around them";
  }
  void runOnOperation() override {}
};

#endif

} // namespace

std::unique_ptr<Pass> createMosaicAsyncDmaPass(int64_t vmemLimitBytes) {
  return std::make_unique<MosaicAsyncDmaPass>(vmemLimitBytes);
}

} // namespace tuda
