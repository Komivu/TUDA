// --tuda-mosaic-merge-steps: one grid step does the work of several.
//
//   grid 4096, blocks of 8 rows       grid 64, blocks of 512 rows
//   body(pid)                   -->   for n in 0..64: body(pid * 64 + n)
//
// with the block of old step pid * 64 + n being a slice of the new one. Every
// step costs about 0.15 us beside its work, a block that does not change from
// one step to the next is not copied again, and copies that the body makes
// itself are now in a loop, where --tuda-mosaic-async-dma overlaps them. In
// return the pipeline has fewer steps to overlap (libtpu copies the first
// blocks before it computes anything) and larger blocks take more VMEM.
//
// The work is done in the same order and the same tiles, so the result has the
// same bits. Needed for that, along the merged dimension:
//   - it is the innermost one that is left (then the order is the old one),
//   - an index map either does not use it, or one index is
//     pid + (something that is a multiple of the factor),
//   - with parallel steps, a block that is written changes with every step.
#include "Common.h"
#include "OptUtil.h"
#include "tuda/compiler/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/StringMap.h"

#ifdef TUDA_HAVE_MOSAIC
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"
#endif

using namespace mlir;

namespace tuda {
namespace {

#ifdef TUDA_HAVE_MOSAIC

// Measured on a v5e with libtpu 0.0.55.
constexpr double kStepUs = 0.15;
constexpr double kBytesPerUs = 640e3;
// Merging has to be worth it: this much of the time the kernel takes at least.
constexpr double kMinGain = 0.03;
// Steps that are left, for libtpu to overlap copies and work.
constexpr int64_t kMinSteps = 8;

// coeff . pid + constant, or some function of the grid indices in `uses`.
struct Index {
  SmallVector<int64_t> coeff;
  int64_t constant = 0;
  bool affine = true;
  llvm::SmallBitVector uses;
};

struct Window {
  unsigned entry;       // in window_params
  BlockArgument block;
  func::FuncOp map;
  SmallVector<int64_t> shape;
  SmallVector<Index> index;
  bool vmem = false, written = false, synchronous = false;
};

struct Kernel {
  func::FuncOp f;
  SmallVector<int64_t> grid;
  SmallVector<bool> parallel;
  SmallVector<Window> windows;
  int64_t otherBytes = 0;  // scratch, allocations, stack
  double copyUs = 0;       // blocking copies of the body
};

bool isVmem(MemRefType t) {
  auto a = dyn_cast_or_null<tpu::MemorySpaceAttr>(t.getMemorySpace());
  return a && a.getValue() == tpu::MemorySpace::kVmem;
}
bool isHbm(Value ref) {
  auto t = dyn_cast<MemRefType>(ref.getType());
  auto a = t ? dyn_cast_or_null<tpu::MemorySpaceAttr>(t.getMemorySpace())
             : tpu::MemorySpaceAttr();
  return a && (a.getValue() == tpu::MemorySpace::kHbm ||
               a.getValue() == tpu::MemorySpace::kAny);
}

std::optional<SmallVector<Index>> indicesOf(func::FuncOp map, unsigned ngrid) {
  if (!map || !map.getBody().hasOneBlock())
    return std::nullopt;
  llvm::DenseMap<Value, Index> known;
  auto opaque = [&] {
    Index i;
    i.coeff.assign(ngrid, 0);
    i.uses.resize(ngrid);
    return i;
  };
  for (BlockArgument a : map.getArguments()) {
    Index i = opaque();
    if (a.getArgNumber() < ngrid) {
      if (!a.getType().isInteger(32))
        return std::nullopt;
      i.coeff[a.getArgNumber()] = 1;
      i.uses.set(a.getArgNumber());
    } else {
      i.affine = false;
    }
    known[a] = i;
  }
  for (Operation &op : map.getBody().front()) {
    if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      SmallVector<Index> r;
      for (Value v : ret.getOperands())
        r.push_back(known.lookup(v));
      return r;
    }
    Index i = opaque();
    for (Value v : op.getOperands()) {
      if (!known.contains(v))
        return std::nullopt;
      i.uses |= known[v].uses;
      i.affine &= known[v].affine;
    }
    APInt c;
    auto combine = [&](int64_t ka, const Index &a, int64_t kb, const Index &b) {
      // Block indices are i32. Reduce a wrapped coefficient *before*
      // dividing by the merge factor, not when emitting the smaller map.
      auto wrap = [](int64_t n) { return static_cast<int32_t>(uint32_t(n)); };
      for (unsigned d = 0; d < ngrid; ++d)
        i.coeff[d] = wrap(ka * a.coeff[d] + kb * b.coeff[d]);
      i.constant = wrap(ka * a.constant + kb * b.constant);
    };
    auto isConst = [](const Index &a) { return a.affine && a.uses.none(); };
    if (op.getNumResults() != 1 || op.getNumRegions())
      return std::nullopt;
    if (!op.getResult(0).getType().isInteger(32))
      i.affine = false;
    else if (matchPattern(&op, m_ConstantInt(&c)))
      i.constant = c.getSExtValue();
    else if (i.affine && isa<arith::AddIOp>(op))
      combine(1, known[op.getOperand(0)], 1, known[op.getOperand(1)]);
    else if (i.affine && isa<arith::SubIOp>(op))
      combine(1, known[op.getOperand(0)], -1, known[op.getOperand(1)]);
    else if (i.affine && isa<arith::MulIOp>(op) && isConst(known[op.getOperand(1)]))
      combine(known[op.getOperand(1)].constant, known[op.getOperand(0)], 0, i);
    else if (i.affine && isa<arith::MulIOp>(op) && isConst(known[op.getOperand(0)]))
      combine(known[op.getOperand(0)].constant, known[op.getOperand(1)], 0, i);
    else
      i.affine = false;
    known[op.getResult(0)] = i;
  }
  return std::nullopt;
}

// VMEM for the tiles that libtpu keeps whole. It makes all of them that do not
// depend on each other before it uses the first, so that those of a loop that
// will be unrolled add up. (Unlike them, those of a loop that rotates what it
// carries take turns.) Widening may make small ones as large as 32 registers.
int64_t wholeTileBytes(func::FuncOp f) {
  int64_t bytes = 0;
  f.walk([&](Operation *op) {
    if (!keepsTileWhole(op))
      return;
    auto t = cast<VectorType>(op->getResult(0).getType());
    int64_t copies = 1;
    for (auto l = op->getParentOfType<scf::ForOp>(); l;
         l = l->getParentOfType<scf::ForOp>()) {
      APInt lb, ub, step;
      if (dependsOnCarriedTile(op, l) ||
          !matchPattern(l.getLowerBound(), m_ConstantInt(&lb)) ||
          !matchPattern(l.getUpperBound(), m_ConstantInt(&ub)) ||
          !matchPattern(l.getStep(), m_ConstantInt(&step)) || !step.isStrictlyPositive())
        continue;
      int64_t trips = llvm::divideCeilSigned(ub.getSExtValue() - lb.getSExtValue(),
                                             step.getSExtValue());
      if (trips > 1 && trips <= 64)
        copies = std::min<int64_t>(copies * trips, 1 << 16);
    }
    bytes += copies * std::max<int64_t>(
                          vmemBytes(MemRefType::get(t.getShape(), t.getElementType())),
                          kWholeTileRegisters * 4096);
  });
  return bytes;
}

// The kernel's grid and windows; none if the pass cannot handle it.
std::optional<Kernel> analyze(func::FuncOp f) {
  Kernel k;
  k.f = f;
  auto grid = f->getAttrOfType<DenseI64ArrayAttr>("iteration_bounds");
  auto sem = f->getAttrOfType<ArrayAttr>("dimension_semantics");
  auto windows = f->getAttrOfType<ArrayAttr>("window_params");
  auto prefetch = f->getAttrOfType<IntegerAttr>("scalar_prefetch");
  auto scratch = f->getAttrOfType<IntegerAttr>("scratch_operands");
  if (!grid || !sem || !windows || sem.size() != size_t(grid.size()) ||
      !f.getBody().hasOneBlock() || f.getNumResults())
    return std::nullopt;
  k.grid.assign(grid.asArrayRef().begin(), grid.asArrayRef().end());
  for (Attribute a : sem) {
    auto d = dyn_cast<tpu::DimensionSemanticsAttr>(a);
    k.parallel.push_back(d && d.getValue() == tpu::DimensionSemantics::parallel);
  }
  unsigned first = k.grid.size() + (prefetch ? prefetch.getInt() : 0);
  unsigned last = f.getNumArguments() - (scratch ? scratch.getInt() : 0);
  if (first + windows.size() != last)
    return std::nullopt;

  Block &body = f.getBody().front();
  for (auto [n, attr] : llvm::enumerate(windows)) {
    auto params = cast<DictionaryAttr>(attr);
    auto map = params.getAs<FlatSymbolRefAttr>("transform_indices");
    if (!map)
      continue;  // the whole array, in HBM
    Window w;
    w.entry = n;
    w.block = body.getArgument(first + n);
    w.map = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(f, map);
    auto type = dyn_cast<MemRefType>(w.block.getType());
    auto index = indicesOf(w.map, k.grid.size());
    if (!type || !type.hasStaticShape() || !type.getLayout().isIdentity() ||
        !index || int64_t(index->size()) != type.getRank())
      return std::nullopt;
    w.shape.assign(type.getShape().begin(), type.getShape().end());
    w.index = std::move(*index);
    w.vmem = isVmem(type);
    w.synchronous = params.contains("pipeline_mode");
    k.windows.push_back(std::move(w));
  }

  bool hbm = false, known = true;
  llvm::DenseSet<Value> written;
  f.walk([&](Operation *op) {
    if (Value m = storedMemref(op)) {
      written.insert(memrefRoot(m));
    } else if (auto dma = dyn_cast<tpu::EnqueueDMAOp>(op)) {
      written.insert(memrefRoot(dma.getTarget()));
      hbm = true;
    } else if (!loadedMemref(op) && op->getNumRegions() == 0 &&
               llvm::any_of(op->getOperandTypes(), llvm::IsaPred<MemRefType>) &&
               !isa<tpu::MemRefSliceOp, tpu::MemRefSqueezeOp, tpu::WaitDMAOp>(op)) {
      known = false;  // may write anything
    }
    if (isa<tpu::WaitDMAOp>(op) && op->getPrevNode() &&
        isa<tpu::EnqueueDMAOp>(op->getPrevNode()) &&
        !op->getParentOfType<scf::ForOp>() && !op->getParentOfType<scf::WhileOp>()) {
      auto dma = cast<tpu::EnqueueDMAOp>(op->getPrevNode());
      Value vmem = isHbm(dma.getSource()) ? dma.getTarget() : dma.getSource();
      if (isHbm(dma.getSource()) != isHbm(dma.getTarget()))
        if (auto t = cast<MemRefType>(vmem.getType()); t.hasStaticShape())
          k.copyUs += vmemBytes(t) / kBytesPerUs;
    }
  });
  // The blocks of a kernel that updates its operand in place are copied while
  // the body may copy the same bytes: keep the distance between the two.
  if (!known || written.contains(Value()) || (hbm && f->hasAttr(kMayAliasAttr)))
    return std::nullopt;
  for (Window &w : k.windows)
    w.written = written.contains(w.block);

  for (unsigned n = last; n < f.getNumArguments(); ++n)
    if (auto t = dyn_cast<MemRefType>(f.getArgument(n).getType()); t && isVmem(t))
      k.otherBytes += vmemBytes(t);
  f.walk([&](memref::AllocaOp a) {
    if (isVmem(a.getType()))
      k.otherBytes += vmemBytes(a.getType());
  });
  k.otherBytes += std::max(tileStackBytes(body), wholeTileBytes(f));
  return k;
}

// Merges `factor` steps of dimension d in the description of the kernel.
bool merge(Kernel &k, unsigned d, int64_t factor) {
  if (k.grid[d] <= 0 || k.grid[d] % factor)
    return false;
  for (Window &w : k.windows) {
    int along = -1;
    for (auto [r, i] : llvm::enumerate(w.index)) {
      if (!i.uses.test(d) || (i.affine && i.coeff[d] == 0))
        continue;
      if (along >= 0 || !i.affine || i.coeff[d] != 1 || i.constant % factor)
        return false;
      for (unsigned e = 0; e < k.grid.size(); ++e)
        if (e != d && k.grid[e] != 1 && i.coeff[e] % factor)
          return false;
      along = r;
    }
    if (along < 0) {
      if (w.written && k.parallel[d])
        return false;
      continue;
    }
    // Slices of a block start at a tile.
    int64_t rank = w.shape.size();
    int64_t bits = cast<MemRefType>(w.block.getType()).getElementTypeBitWidth();
    if (!w.vmem || (along == rank - 1 && w.shape[along] % 128) ||
        (along == rank - 2 && w.shape[along] % sublaneTile(bits)))
      return false;
    Index &i = w.index[along];
    for (unsigned e = 0; e < k.grid.size(); ++e)
      if (e != d)
        i.coeff[e] = k.grid[e] == 1 ? 0 : i.coeff[e] / factor;
    i.constant /= factor;
    w.shape[along] *= factor;
  }
  k.grid[d] /= factor;
  return true;
}

int64_t blockBytes(const Window &w) {
  auto t = cast<MemRefType>(w.block.getType());
  return vmemBytes(MemRefType::get(w.shape, t.getElementType()));
}

// How often libtpu copies the block: it keeps one that the next step uses too.
int64_t copies(const Kernel &k, const Window &w) {
  int64_t n = 1, all = 1;
  for (unsigned d = 0; d < k.grid.size(); ++d) {
    all *= k.grid[d];
    if (k.grid[d] > 1 && llvm::any_of(w.index, [&](const Index &i) {
          return i.uses.test(d) && (!i.affine || i.coeff[d]);
        }))
      n = all;
  }
  return n;
}

bool fits(const Kernel &k, int64_t limit) {
  int64_t bytes = k.otherBytes + kVmemReserveBytes;
  for (const Window &w : k.windows)
    if (w.vmem)
      bytes += blockBytes(w) * (w.synchronous || copies(k, w) == 1 ? 1 : 2);
  return bytes <= limit;
}

// Time that depends on the size of the steps, in us.
double cost(const Kernel &k, int64_t factor) {
  int64_t steps = 1;
  for (int64_t g : k.grid)
    steps *= g;
  double hbm = 0;
  for (const Window &w : k.windows)
    if (w.vmem)
      hbm += double(copies(k, w)) * blockBytes(w) / kBytesPerUs;
  // Half of the time of blocking copies in a loop is hidden behind the work.
  double body = k.copyUs * steps * factor;
  return steps * kStepUs + hbm * (1 + 2.0 / steps) + body * (0.5 + 0.5 / factor);
}

// Changes the kernel: dimension d, `factor` steps in one.
void rewrite(const Kernel &before, const Kernel &after, unsigned d,
             int64_t factor) {
  func::FuncOp f = before.f;
  Block &body = f.getBody().front();
  Location loc = f.getLoc();
  Value pid = body.getArgument(d);
  Operation *ret = body.getTerminator();

  // What stays in front of the loop: constants and buffers.
  SmallVector<Operation *> inner;
  for (Operation &op : body.without_terminator())
    if (!op.hasTrait<OpTrait::ConstantLike>() &&
        !isa<memref::AllocaOp, tpu::AllocaSemaphoreOp>(op))
      inner.push_back(&op);
  OpBuilder b(ret);
  auto i32 = [&](int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(v));
  };
  Value zero = i32(0), one = i32(1), n = i32(factor);
  // libtpu knows the index of an only step. Say so here as well, for the checks
  // of the later passes: x + 0 is x to libtpu, denormals and -0 included.
  Value first = after.grid[d] == 1 ? zero
                                   : arith::MulIOp::create(b, loc, pid, n).getResult();
  auto loop = scf::ForOp::create(b, loc, zero, n, one);
  b.setInsertionPointToStart(loop.getBody());
  Value step = arith::AddIOp::create(b, loc, first, loop.getInductionVar());
  pid.replaceAllUsesExcept(step, first.getDefiningOp());

  for (auto [w, wide] : llvm::zip(before.windows, after.windows)) {
    if (w.shape == wide.shape)
      continue;
    BlockArgument block = w.block;
    auto type = cast<MemRefType>(block.getType());
    block.setType(MemRefType::get(wide.shape, type.getElementType(), AffineMap(),
                                  type.getMemorySpace()));
    SmallVector<Value> offsets;
    for (auto [from, to] : llvm::zip(w.shape, wide.shape)) {
      if (from == to) {
        offsets.push_back(arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0)));
        continue;
      }
      Value size = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(from));
      offsets.push_back(
          arith::MulIOp::create(b, loc, loop.getInductionVar(), size));
    }
    auto slice = tpu::MemRefSliceOp::create(b, loc, type, block, offsets,
                                            ValueRange{});
    block.replaceAllUsesExcept(slice.getResult(), slice);
  }
  Operation *end = loop.getBody()->getTerminator();
  for (Operation *op : inner)
    op->moveBefore(end);
  f.setFunctionType(FunctionType::get(f.getContext(), body.getArgumentTypes(),
                                      f.getResultTypes()));

  // The attributes and the index maps.
  Builder attrs(f.getContext());
  f->setAttr("iteration_bounds", attrs.getDenseI64ArrayAttr(after.grid));
  auto params = llvm::to_vector(f->getAttrOfType<ArrayAttr>("window_params"));
  llvm::StringMap<int> uses;
  for (Attribute a : params)
    if (auto m = cast<DictionaryAttr>(a).getAs<FlatSymbolRefAttr>("transform_indices"))
      ++uses[m.getValue()];
  for (auto [w, wide] : llvm::zip(before.windows, after.windows)) {
    if (w.shape == wide.shape)
      continue;
    func::FuncOp map = w.map;
    if (uses[map.getSymName()]-- > 1) {
      std::string name = map.getSymName().str() + "_" + std::to_string(w.entry);
      OpBuilder at(f.getContext());
      at.setInsertionPointAfter(map);
      map = cast<func::FuncOp>(at.clone(*map));
      map.setSymName(name);
    }
    Operation *mapRet = map.getBody().front().getTerminator();
    OpBuilder mb(mapRet);
    for (auto [r, i] : llvm::enumerate(wide.index)) {
      if (w.shape[r] == wide.shape[r])
        continue;
      Value sum;
      auto add = [&](Value v) {
        sum = sum ? Value(arith::AddIOp::create(mb, loc, sum, v)) : v;
      };
      Type t = mapRet->getOperand(r).getType();
      auto constant = [&](int64_t v) -> Value {
        return arith::ConstantOp::create(mb, loc, mb.getIntegerAttr(t, v));
      };
      for (unsigned e = 0; e < after.grid.size(); ++e) {
        if (!i.coeff[e] || !i.affine)
          continue;
        Value p = map.getArgument(e);
        if (p.getType() != t)
          p = arith::IndexCastOp::create(mb, loc, t, p);
        add(i.coeff[e] == 1 ? p
                            : Value(arith::MulIOp::create(mb, loc, p,
                                                          constant(i.coeff[e]))));
      }
      if (i.constant || !sum)
        add(constant(i.constant));
      mapRet->setOperand(r, sum);
    }
    NamedAttrList entry(cast<DictionaryAttr>(params[w.entry]));
    entry.set("transform_indices", FlatSymbolRefAttr::get(map.getSymNameAttr()));
    entry.set("window_bounds", attrs.getDenseI64ArrayAttr(wide.shape));
    params[w.entry] = entry.getDictionary(f.getContext());
  }
  f->setAttr("window_params", attrs.getArrayAttr(params));
}

// The innermost dimension with more than one step.
int innermost(const Kernel &k) {
  for (int d = int(k.grid.size()) - 1; d >= 0; --d)
    if (k.grid[d] != 1)
      return d;
  return -1;
}

int64_t stepsOf(const Kernel &k) {
  int64_t s = 1;
  for (int64_t g : k.grid) {
    if (g <= 0 || g > INT32_MAX || s > INT64_MAX / g)
      return 0;  // dynamic or not representable
    s *= g;
  }
  return s;
}

void mergeSteps(func::FuncOp f, int64_t wanted, int64_t limit) {
  std::optional<Kernel> k = analyze(f);
  if (!k || stepsOf(*k) < 2)
    return;
  // Whole inner dimensions, then part of the next one.
  struct Choice {
    Kernel kernel;
    SmallVector<std::pair<unsigned, int64_t>> merges;
  };
  Choice best{*k, {}}, now = best;
  double start = cost(*k, 1), least = start * (1 - kMinGain);
  int64_t before = stepsOf(*k), least_factor = 1;
  for (int d = innermost(now.kernel); d >= 0; d = innermost(now.kernel)) {
    // Only divisors can work. A large prime grid should not require
    // visiting every step at compile time.
    int64_t all = now.kernel.grid[d];
    SmallVector<int64_t> factors;
    for (int64_t n = 1; n <= all / n; ++n) {
      if (all % n)
        continue;
      if (n != 1)
        factors.push_back(n);
      if (all / n != n)
        factors.push_back(all / n);
    }
    llvm::sort(factors);
    for (int64_t n : factors) {
      Choice c = now;
      if (!merge(c.kernel, d, n))
        continue;
      c.merges.push_back({unsigned(d), n});
      int64_t factor = before / stepsOf(c.kernel);
      if (wanted > 1) {
        // As many as asked for, or as many as there are and fit up to that.
        if (factor <= wanted && factor > least_factor && fits(c.kernel, limit)) {
          least_factor = factor;
          best = c;
        }
        continue;
      }
      if (stepsOf(c.kernel) < kMinSteps || !fits(c.kernel, limit))
        continue;
      if (double us = cost(c.kernel, factor); us < least) {
        least = us;
        best = c;
      }
    }
    if (!merge(now.kernel, d, all))
      break;
    now.merges.push_back({unsigned(d), all});
  }
  Kernel from = *k;
  for (auto [d, n] : best.merges) {
    Kernel to = from;
    merge(to, d, n);
    rewrite(from, to, d, n);
    from = to;
  }
}

struct MosaicMergeStepsPass
    : PassWrapper<MosaicMergeStepsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MosaicMergeStepsPass)
  MosaicMergeStepsPass() = default;
  MosaicMergeStepsPass(int64_t steps, int64_t limit) {
    stepsOpt = steps;
    if (limit > 0)
      vmemLimit = limit;
  }
  MosaicMergeStepsPass(const MosaicMergeStepsPass &o) : PassWrapper(o) {}
  Option<int64_t> stepsOpt{
      *this, "steps",
      llvm::cl::desc("Grid steps to merge into one (0: by the cost model)"),
      llvm::cl::init(0)};
  Option<int64_t> vmemLimit{*this, "vmem-limit-bytes",
                            llvm::cl::desc("VMEM the kernel may use"),
                            llvm::cl::init(kDefaultVmemLimitBytes)};
  StringRef getArgument() const final { return "tuda-mosaic-merge-steps"; }
  StringRef getDescription() const final {
    return "Let one grid step do the work of several, on larger blocks";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, scf::SCFDialect, tpu::TPUDialect>();
  }
  void runOnOperation() override {
    if (stepsOpt == 1)
      return;
    for (func::FuncOp f :
         llvm::make_early_inc_range(getOperation().getOps<func::FuncOp>()))
      if (f->hasAttr("window_params"))
        mergeSteps(f, stepsOpt, vmemLimit);
  }
};

#else // !TUDA_HAVE_MOSAIC

struct MosaicMergeStepsPass
    : PassWrapper<MosaicMergeStepsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MosaicMergeStepsPass)
  MosaicMergeStepsPass(int64_t = 0, int64_t = 0) {}
  StringRef getArgument() const final { return "tuda-mosaic-merge-steps"; }
  StringRef getDescription() const final {
    return "Let one grid step do the work of several, on larger blocks";
  }
  void runOnOperation() override {}
};

#endif

} // namespace

std::unique_ptr<Pass> createMosaicMergeStepsPass(int64_t steps,
                                                 int64_t vmemLimitBytes) {
  return std::make_unique<MosaicMergeStepsPass>(steps, vmemLimitBytes);
}

} // namespace tuda
