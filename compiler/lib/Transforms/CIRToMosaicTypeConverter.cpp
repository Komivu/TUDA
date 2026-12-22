#include "CIRToMosaicTypeConverter.h"

#include "Common.h"

#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;

namespace tuda {

//===----------------------------------------------------------------------===//
// TileShapeAnalysis
//===----------------------------------------------------------------------===//

static bool isTile(Value v) { return isa<cir::VectorType>(v.getType()); }

Value TileShapeAnalysis::find(Value v) const {
  auto it = parent.find(v);
  if (it == parent.end() || it->second == v)
    return v;
  Value root = find(it->second);
  parent[v] = root;
  return root;
}

void TileShapeAnalysis::unite(Value a, Value b) {
  if (!isTile(a) || !isTile(b) || a.getType() != b.getType())
    return;
  Value ra = find(a), rb = find(b);
  if (ra != rb)
    parent[ra] = rb;
}

LogicalResult TileShapeAnalysis::seed(Value v, ArrayRef<int64_t> shape,
                                      Operation *diagOp) {
  auto vt = dyn_cast<cir::VectorType>(v.getType());
  if (!vt)
    return success();
  int64_t n = 1;
  for (int64_t d : shape)
    n *= d;
  if (static_cast<uint64_t>(n) != vt.getSize().getFixedValue())
    return diagOp->emitError("Tile has ")
           << vt.getSize().getFixedValue() << " elements but the intrinsic says "
           << shape.size() << "-D shape with " << n;
  auto [it, inserted] =
      shapes.try_emplace(v, SmallVector<int64_t, 2>(shape.begin(), shape.end()));
  if (!inserted && ArrayRef<int64_t>(it->second) != shape)
    return diagOp->emitError("Tile value used with two different 2-D shapes");
  return success();
}

LogicalResult TileShapeAnalysis::run(Operation *root) {
  parent.clear();
  shapes.clear();
  // 1. Seeds from the intrinsics.
  WalkResult wr = root->walk([&](cir::CallOp call) {
    auto info = getIntrinsicForCall(call);
    if (!info)
      return WalkResult::advance();
    auto refShape = [&](Value ref) -> std::optional<SmallVector<int64_t>> {
      if (auto r = decodeBlockRef(ref.getType()))
        return r->shape;
      return std::nullopt;
    };
    LogicalResult r = success();
    auto ops = call.getArgOperands();
    auto &ti = info->templateInts;
    auto last2 = [](ArrayRef<int64_t> s) -> SmallVector<int64_t> {
      return s.size() >= 2 ? SmallVector<int64_t>(s.take_back(2))
                           : SmallVector<int64_t>(s);
    };
    auto tmn = [&]() -> std::optional<SmallVector<int64_t>> {
      if (ti.size() >= 2)
        return SmallVector<int64_t>{ti[0], ti[1]};
      return std::nullopt;
    };
    switch (info->kind) {
    case IntrinsicKind::Load:
      if (ops.size() == 1) {
        if (auto s = refShape(ops[0]))
          r = seed(call->getResult(0), last2(*s), call);
      } else if (ti.size() >= 3) { // load<A, B, C>: a 3-D Tile
        r = seed(call->getResult(0), {ti[0], ti[1], ti[2]}, call);
      } else if (auto s = tmn()) {
        r = seed(call->getResult(0), *s, call);
      }
      break;
    case IntrinsicKind::Store:
      if (ops.size() == 2) {
        if (auto s = refShape(ops[0]))
          r = seed(ops[1], last2(*s), call);
      } else if (ti.size() >= 3 && ops.size() >= 2) { // store<A, B, C>
        r = seed(ops[1], {ti[0], ti[1], ti[2]}, call);
      } else if (auto s = tmn(); s && ops.size() >= 2) {
        r = seed(ops[1], *s, call);
      }
      break;
    case IntrinsicKind::StoreMasked:
      if (ti.size() >= 3 && ops.size() >= 3) { // store_masked<A, B, C>
        SmallVector<int64_t> s3{ti[0], ti[1], ti[2]};
        if (failed(seed(ops[1], s3, call)) || failed(seed(ops[2], s3, call)))
          r = failure();
      } else if (auto s = tmn(); s && ops.size() >= 3)
        if (failed(seed(ops[1], *s, call)) || failed(seed(ops[2], *s, call)))
          r = failure();
      break;
    case IntrinsicKind::Iota:
      if (ti.size() >= 4) // iota<A, B, C, D>: a 3-D Tile
        r = seed(call->getResult(0), {ti[0], ti[1], ti[2]}, call);
      else if (auto s = tmn())
        r = seed(call->getResult(0), *s, call);
      break;
    case IntrinsicKind::StridedLoad:
      if (auto s = tmn())
        r = seed(call->getResult(0), *s, call);
      break;
    case IntrinsicKind::Bitcast:
      if (auto s = tmn(); s && ops.size() == 1) {
        if (failed(seed(ops[0], *s, call)) ||
            failed(seed(call->getResult(0), *s, call)))
          r = failure();
      } else if (ops.size() == 1 && isTile(ops[0]) &&
                 isTile(call->getResult(0))) {
        // Shape-less bitcast<U>(x): same shape as its operand.
        Value ra = find(ops[0]), rb = find(call->getResult(0));
        if (ra != rb)
          parent[ra] = rb;
      }
      break;
    case IntrinsicKind::RowMax:
    case IntrinsicKind::RowSum:
      if (auto s = tmn(); s && ops.size() == 1) {
        // row_max_col / row_sum_col return the (M, 1) column.
        auto rt = cast<cir::VectorType>(call->getResult(0).getType());
        bool col = (*s)[1] != 1 &&
                   static_cast<int64_t>(rt.getSize().getFixedValue()) == (*s)[0];
        if (failed(seed(ops[0], *s, call)) ||
            failed(seed(call->getResult(0),
                        col ? SmallVector<int64_t>{(*s)[0], 1} : *s, call)))
          r = failure();
      }
      break;
    case IntrinsicKind::Broadcast:
      if (ti.size() >= 6 && ops.size() == 1) { // 3-D broadcast<A,B,C,SA,SB,SC>
        if (failed(seed(ops[0], {ti[3], ti[4], ti[5]}, call)) ||
            failed(seed(call->getResult(0), {ti[0], ti[1], ti[2]}, call)))
          r = failure();
      } else if (ti.size() >= 4 && ops.size() == 1)
        if (failed(seed(ops[0], {ti[2], ti[3]}, call)) ||
            failed(seed(call->getResult(0), {ti[0], ti[1]}, call)))
          r = failure();
      break;
    case IntrinsicKind::Transpose:
      if (ti.size() >= 6 && ops.size() == 1) { // transpose<P0,P1,P2,A,B,C>
        SmallVector<int64_t> in{ti[3], ti[4], ti[5]};
        if (failed(seed(ops[0], in, call)) ||
            failed(seed(call->getResult(0),
                        {in[ti[0]], in[ti[1]], in[ti[2]]}, call)))
          r = failure();
      } else if (ti.size() >= 2 && ops.size() == 1)
        if (failed(seed(ops[0], {ti[0], ti[1]}, call)) ||
            failed(seed(call->getResult(0), {ti[1], ti[0]}, call)))
          r = failure();
      break;
    case IntrinsicKind::Reshape:
      if (ti.size() >= 4 && ops.size() == 1) {
        if (failed(seed(ops[0], {ti[2], ti[3]}, call)) ||
            failed(seed(call->getResult(0), {ti[0], ti[1]}, call)))
          r = failure();
      } else if (ti.size() == 2 && ops.size() == 1) {
        // reshape<M2, N2>(x): x keeps the shape it has elsewhere.
        r = seed(call->getResult(0), {ti[0], ti[1]}, call);
      } else if (ti.size() == 3 && ops.size() == 1) {
        // reshape<A, B, C>(x): a 3-D Tile.
        r = seed(call->getResult(0), {ti[0], ti[1], ti[2]}, call);
      }
      break;
    case IntrinsicKind::Full:
      if (ti.size() >= 3) // full<T, A, B, C>: a 3-D Tile
        r = seed(call->getResult(0), {ti[0], ti[1], ti[2]}, call);
      else if (ti.size() >= 2)
        r = seed(call->getResult(0), {ti[0], ti[1]}, call);
      break;
    case IntrinsicKind::Matmul:
    case IntrinsicKind::MatmulNT:
      if (info->name == "matmul_batched" && ti.size() >= 4 &&
          ops.size() == 3) {
        int64_t b = ti[0], m = ti[1], k = ti[2], n = ti[3];
        if (failed(seed(ops[0], {b, m, k}, call)) ||
            failed(seed(ops[1], {b, k, n}, call)) ||
            failed(seed(ops[2], {b, m, n}, call)) ||
            failed(seed(call->getResult(0), {b, m, n}, call)))
          r = failure();
      } else if (ti.size() >= 3 && ops.size() == 3) {
        int64_t m = ti[0], k = ti[1], n = ti[2];
        bool nt = info->kind == IntrinsicKind::MatmulNT;
        bool tn = info->name == "matmul_tn";
        if (failed(seed(ops[0], tn ? SmallVector<int64_t>{k, m}
                                   : SmallVector<int64_t>{m, k},
                        call)) ||
            failed(seed(ops[1], nt ? SmallVector<int64_t>{n, k}
                                   : SmallVector<int64_t>{k, n},
                        call)) ||
            failed(seed(ops[2], {m, n}, call)) ||
            failed(seed(call->getResult(0), {m, n}, call)))
          r = failure();
      }
      break;
    case IntrinsicKind::MathUnary:
    case IntrinsicKind::Roll:
    case IntrinsicKind::Gather:
      // Shape-preserving: the result and every operand share one shape
      // (the element type may differ: is_finite).
      for (Value v : ops)
        if (isTile(v) && isTile(call->getResult(0)) &&
            cast<cir::VectorType>(v.getType()).getSize() ==
                cast<cir::VectorType>(call->getResult(0).getType()).getSize()) {
          Value ra = find(v), rb = find(call->getResult(0));
          if (ra != rb)
            parent[ra] = rb;
        }
      break;
    case IntrinsicKind::Extract:
      if (ti.size() >= 4 && ops.size() == 1) {
        r = seed(call->getResult(0), {ti[2], ti[3]}, call);
        if (succeeded(r) && ti.size() >= 6)
          r = seed(ops[0], {ti[4], ti[5]}, call);
      }
      break;
    case IntrinsicKind::Concatenate:
      if (ti.size() >= 3) {
        int64_t d = ti[0], m = ti[1], n = ti[2];
        r = seed(call->getResult(0), {m, n}, call);
        for (Value v : ops) {
          if (failed(r))
            break;
          auto vt = dyn_cast<cir::VectorType>(v.getType());
          if (!vt)
            continue;
          int64_t size = vt.getSize().getFixedValue();
          r = seed(v,
                   d == 0 ? SmallVector<int64_t>{size / n, n}
                          : SmallVector<int64_t>{m, size / m},
                   call);
        }
      }
      break;
    case IntrinsicKind::Reduce:
    case IntrinsicKind::ArgReduce:
    case IntrinsicKind::BoolReduce:
      if (ti.size() >= 3 && ops.size() == 1) {
        int64_t d = ti[0], m = ti[1], n = ti[2];
        if (failed(seed(ops[0], {m, n}, call)) ||
            failed(seed(call->getResult(0),
                        {d == 0 ? 1 : m, d == 0 ? n : 1}, call)))
          r = failure();
      }
      break;
    case IntrinsicKind::ReduceAll:
      if (auto s = tmn(); s && ops.size() == 1)
        r = seed(ops[0], *s, call);
      break;
    case IntrinsicKind::Element:
      if (ti.size() >= 4 && ops.size() == 1)
        r = seed(ops[0], {ti[2], ti[3]}, call);
      break;
    case IntrinsicKind::Stack:
      if (ti.size() >= 2) {
        int64_t m = ti[0], n = ti[1];
        r = seed(call->getResult(0), {m * int64_t(ops.size()), n}, call);
        for (Value v : ops)
          if (succeeded(r) && isTile(v))
            r = seed(v, {m, n}, call);
      }
      break;
    case IntrinsicKind::TopK:
      if (ti.size() >= 3 && ops.size() == 1)
        if (failed(seed(ops[0], {ti[1], ti[2]}, call)) ||
            failed(seed(call->getResult(0), {ti[1], ti[0]}, call)))
          r = failure();
      break;
    case IntrinsicKind::TpuOp: {
      StringRef nm = info->name;
      auto res = [&]() { return call->getNumResults() ? call->getResult(0)
                                                       : Value(); };
      if (nm == "reduce_precision" || nm == "stochastic_round" ||
          nm == "pack_elementwise_" || nm == "unpack_elementwise_") {
        // Elementwise: every Tile operand has the result's shape.
        for (Value v : ops)
          if (isTile(v) && res() && isTile(res()) &&
              cast<cir::VectorType>(v.getType()).getSize() ==
                  cast<cir::VectorType>(res().getType()).getSize()) {
            Value ra = find(v), rb = find(res());
            if (ra != rb)
              parent[ra] = rb;
          }
      } else if ((nm == "prng_random_bits" || nm == "matmul_pop_fifo") &&
                 ti.size() >= 2 && res()) {
        r = seed(res(), {ti[0], ti[1]}, call);
      } else if (nm == "conv" && ti.size() >= 3 && ops.size() == 3) {
        int64_t m = ti[0], k = ti[1], n = ti[2];
        if (failed(seed(ops[0], {m, k}, call)) ||
            failed(seed(ops[1], {k, n}, call)) ||
            failed(seed(ops[2], {m, n}, call)) ||
            failed(seed(res(), {m, n}, call)))
          r = failure();
      } else if (nm == "conv1d" && ti.size() >= 7 && ops.size() == 3) {
        int64_t b = ti[0], w = ti[1], ci = ti[2], kw = ti[3], co = ti[4];
        int64_t wo = w + ti[5] + ti[6] - kw + 1;
        if (failed(seed(ops[0], {b, w, ci}, call)) ||
            failed(seed(ops[1], {kw, ci, co}, call)) ||
            failed(seed(ops[2], {b, wo, co}, call)) ||
            failed(seed(res(), {b, wo, co}, call)))
          r = failure();
      } else if (nm == "convert_packed_" && ti.size() >= 2 && ops.size() == 1) {
        if (failed(seed(ops[0], {ti[0], ti[1]}, call)) ||
            failed(seed(res(), {ti[0], ti[1]}, call)))
          r = failure();
      } else if (nm == "unstack" && ti.size() >= 4 && ops.size() == 1) {
        if (failed(seed(ops[0], {ti[1] * ti[2], ti[3]}, call)) ||
            failed(seed(res(), {ti[2], ti[3]}, call)))
          r = failure();
      }
      break;
    }
    default:
      break;
    }
    return failed(r) ? WalkResult::interrupt() : WalkResult::advance();
  });
  if (wr.wasInterrupted())
    return failure();

  // 2. Equivalences: elementwise CIR ops and scf region plumbing.
  root->walk([&](Operation *op) {
    if (auto forOp = dyn_cast<scf::ForOp>(op)) {
      auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
      for (auto [init, arg, res, y] :
           llvm::zip(forOp.getInitArgs(), forOp.getRegionIterArgs(),
                     forOp.getResults(), yield.getOperands())) {
        unite(init, arg);
        unite(arg, res);
        unite(res, y);
      }
      return;
    }
    if (auto w = dyn_cast<scf::WhileOp>(op)) {
      auto cond = w.getConditionOp();
      auto yield = w.getYieldOp();
      for (unsigned i = 0; i < w.getInits().size(); ++i) {
        unite(w.getInits()[i], w.getBeforeArguments()[i]);
        unite(w.getBeforeArguments()[i], yield.getOperand(i));
      }
      for (unsigned i = 0; i < w.getNumResults(); ++i) {
        unite(cond.getArgs()[i], w.getAfterArguments()[i]);
        unite(w.getAfterArguments()[i], w.getResult(i));
      }
      return;
    }
    if (auto er = dyn_cast<scf::ExecuteRegionOp>(op)) {
      for (Block &blk : er.getRegion())
        if (auto y = dyn_cast<scf::YieldOp>(blk.getTerminator()))
          for (auto [res, v] : llvm::zip(er.getResults(), y.getOperands()))
            unite(res, v);
      return;
    }
    if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
      for (unsigned i = 0; i < ifOp.getNumResults(); ++i) {
        unite(ifOp.getResult(i), ifOp.thenYield().getOperand(i));
        if (ifOp.elseBlock())
          unite(ifOp.getResult(i), ifOp.elseYield().getOperand(i));
      }
      return;
    }
    if (!isa<cir::CIRDialect>(op->getDialect()) || isa<cir::CallOp>(op))
      return;
    for (Value res : op->getResults())
      if (isTile(res))
        for (Value operand : op->getOperands())
          if (auto ot = dyn_cast<cir::VectorType>(operand.getType());
              ot && ot.getSize() == cast<cir::VectorType>(res.getType()).getSize()) {
            // Same element count: elementwise op (possibly changing the
            // element type: compares, casts).
            Value ra = find(operand), rb = find(res);
            if (ra != rb)
              parent[ra] = rb;
          }
  });

  // 3. Resolve shapes per class.
  llvm::DenseMap<Value, SmallVector<int64_t, 2>> classShape;
  for (auto &[v, shape] : shapes) {
    Value r = find(v);
    auto [it, inserted] = classShape.try_emplace(r, shape);
    if (!inserted && it->second != shape) {
      Operation *where = v.getDefiningOp() ? v.getDefiningOp()
                                           : v.getParentBlock()->getParentOp();
      auto str = [](ArrayRef<int64_t> sh) {
        std::string out;
        for (int64_t d : sh)
          out += (out.empty() ? "" : "x") + std::to_string(d);
        return out;
      };
      return where->emitError("a Tile is used with two different shapes (")
             << str(it->second) << " vs " << str(shape)
             << "); use tuda::reshape to change a Tile's shape";
    }
  }
  shapes = std::move(classShape);

  // 4. Every Tile value must have a shape.
  wr = root->walk([&](Operation *op) {
    for (Value v : op->getResults())
      if (isTile(v) && !getShape(v)) {
        op->emitError("cannot infer the 2-D shape of this Tile value; "
                      "connect it to tuda::load/store/full/matmul");
        return WalkResult::interrupt();
      }
    return WalkResult::advance();
  });
  return failure(wr.wasInterrupted());
}

std::optional<SmallVector<int64_t, 2>>
TileShapeAnalysis::getShape(Value v) const {
  auto it = shapes.find(find(v));
  if (it == shapes.end())
    return std::nullopt;
  return it->second;
}

//===----------------------------------------------------------------------===//
// Type converter
//===----------------------------------------------------------------------===//

Attribute getTpuAttr(MLIRContext *ctx, StringRef text) {
  std::string full = ("#tpu." + text).str();
  return parseAttribute(full, ctx);
}

Type CIRToMosaicTypeConverter::convertRef(MLIRContext *ctx,
                                          const BlockRef &ref) {
  StringRef spaceName;
  switch (ref.space) {
  case RefSpace::Vmem: spaceName = "vmem"; break;
  case RefSpace::Smem: spaceName = "smem"; break;
  case RefSpace::Any: spaceName = "any"; break;
  case RefSpace::Hbm: spaceName = "hbm"; break;
  case RefSpace::Semaphore: spaceName = "semaphore_mem"; break;
  case RefSpace::VmemShared: spaceName = "vmem_shared"; break;
  }
  Attribute space = getTpuAttr(ctx, ("memory_space<" + spaceName + ">").str());
  Type elem = ref.isSemaphore()
                  ? parseType(ref.regularSemaphore ? "!tpu.semaphore"
                                                   : "!tpu.dma_semaphore",
                              ctx)
                                : convertScalar(ref.cirElementType);
  if (!elem || !space)
    return {};
  return MemRefType::get(ref.shape, elem, MemRefLayoutAttrInterface(), space);
}

Type CIRToMosaicTypeConverter::convertScalar(Type t) {
  MLIRContext *ctx = t.getContext();
  if (auto i = dyn_cast<cir::IntType>(t))
    return IntegerType::get(ctx, i.getWidth());
  if (isa<cir::BoolType>(t))
    return IntegerType::get(ctx, 1);
  if (isa<cir::SingleType>(t))
    return Float32Type::get(ctx);
  if (isa<cir::DoubleType>(t))
    return Float64Type::get(ctx);
  if (isa<cir::BF16Type>(t))
    return BFloat16Type::get(ctx);
  if (isa<cir::FP16Type>(t))
    return Float16Type::get(ctx);
  // fp8 / int4 tags (tuda::float8_e4m3fn, float8_e5m2, int4).
  if (auto rec = dyn_cast<cir::StructType>(t); rec && rec.getName()) {
    StringRef n = rec.getName().getValue();
    if (n == "tuda::float8_e4m3fn")
      return Float8E4M3FNType::get(ctx);
    if (n == "tuda::float8_e5m2")
      return Float8E5M2Type::get(ctx);
    if (n == "tuda::float4_e2m1fn")
      return Float4E2M1FNType::get(ctx);
    if (n == "tuda::int4")
      return IntegerType::get(ctx, 4);
  }
  return {};
}

bool CIRToMosaicTypeConverter::isMaskOnly(Value v) {
  if (!v.getDefiningOp<cir::VecCmpOp>() && !v.getDefiningOp<cir::VecFCmpOp>())
    return false;
  if (v.use_empty())
    return false;
  for (OpOperand &use : v.getUses()) {
    if (auto t = dyn_cast<cir::VecTernaryOp>(use.getOwner())) {
      if (use.getOperandNumber() != 0)
        return false;
      continue;
    }
    // The mask operand of tuda::store_masked (ref, value, mask, idx...).
    auto call = dyn_cast<cir::CallOp>(use.getOwner());
    auto info = call ? getIntrinsicForCall(call) : std::nullopt;
    if (!info || info->kind != IntrinsicKind::StoreMasked ||
        use.getOperandNumber() != 2)
      return false;
  }
  return true;
}

CIRToMosaicTypeConverter::CIRToMosaicTypeConverter(
    MLIRContext *ctx, const TileShapeAnalysis &shapes)
    : shapes(shapes) {
  // Builtin types are already legal. CIR types must match a rule below.
  addConversion([](Type t) -> std::optional<Type> {
    if (isa<cir::CIRDialect>(t.getDialect()))
      return std::nullopt;
    return t;
  });
  addConversion([](Type t) -> std::optional<Type> {
    if (Type s = convertScalar(t))
      return s;
    return std::nullopt;
  });
  addConversion([ctx](cir::StructType t) -> std::optional<Type> {
    if (auto pt = decodePackedTile(t)) {
      Type elem = convertScalar(pt->cirElementType);
      if (!elem)
        return Type();
      return VectorType::get(pt->shape, elem);
    }
    auto ref = decodeBlockRef(t);
    if (!ref)
      return std::nullopt;
    return convertRef(ctx, *ref);
  });
  // Context-aware (tried first): Tiles need their value for the 2-D shape.
  addConversion([this](Value v) -> std::optional<Type> {
    auto vt = dyn_cast<cir::VectorType>(v.getType());
    if (!vt)
      return std::nullopt;
    auto shape = this->shapes.getShape(v);
    Type elem = isMaskOnly(v) ? IntegerType::get(v.getContext(), 1)
                              : convertScalar(vt.getElementType());
    if (!shape || !elem)
      return Type();
    return VectorType::get(*shape, elem);
  });

  auto cast = [](OpBuilder &b, Type t, ValueRange in, Location loc) -> Value {
    return UnrealizedConversionCastOp::create(b, loc, t, in).getResult(0);
  };
  addSourceMaterialization(cast);
  addTargetMaterialization(cast);
}

} // namespace tuda
