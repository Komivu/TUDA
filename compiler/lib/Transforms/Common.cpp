#include "Common.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Demangle/Demangle.h"

#include "tuda/kernel_spelling.h"

using namespace mlir;

namespace tuda {

//===----------------------------------------------------------------------===//
// Kernel annotation
//===----------------------------------------------------------------------===//

cir::AnnotationAttr getKernelAnnotation(cir::FuncOp func) {
  ArrayAttr annots = func.getAnnotationsAttr();
  if (!annots)
    return {};
  for (Attribute a : annots)
    if (auto annot = dyn_cast<cir::AnnotationAttr>(a))
      if (annot.getName().getValue() == "tpu_global")
        return annot;
  return {};
}

static std::optional<int64_t> parseInt(StringRef s) {
  int64_t v;
  if (s.empty() || s.trim() != s || s.getAsInteger(10, v))
    return std::nullopt;
  return v;
}

FailureOr<KernelSpec> parseKernelAnnotation(cir::AnnotationAttr annot,
                                            Operation *diagOp) {
  KernelSpec spec;
  bool haveGrid = false, gridless = false;
  SmallVector<std::string> semantics;
  std::optional<std::string> indexMapText;
  // TUDA_GLOBAL writes one "template:tuda::grid<...>, ..." string; it reads
  // back as the "key=value" strings of TUDA_KERNEL (tuda/kernel_spelling.h).
  SmallVector<std::string> attrs;
  for (Attribute a : annot.getArgs()) {
    auto str = dyn_cast<StringAttr>(a);
    if (!str)
      return diagOp->emitError("tpu_global annotation arguments must be "
                               "\"key=value\" strings");
    std::string_view text(str.getValue().data(), str.getValue().size());
    if (text.substr(0, detail::kTemplateSpellingPrefix.size()) !=
        detail::kTemplateSpellingPrefix) {
      attrs.push_back(str.getValue().str());
      continue;
    }
    detail::KernelAttrs spelled = detail::to_kernel_attrs(text);
    if (spelled.error != detail::SpellingError::None)
      return diagOp->emitError("cannot read the TUDA_GLOBAL attributes '")
             << text.substr(detail::kTemplateSpellingPrefix.size()) << "'";
    for (int n = 0; n < spelled.count; ++n)
      attrs.push_back(std::string(spelled.attr(n)));
  }
  for (StringRef attrText : attrs) {
    auto [key, value] = attrText.split('=');
    if (key == "grid" && value == "none") {
      gridless = true; // Pallas with no grid: grid=()
      haveGrid = true;
    } else if (key == "grid") {
      SmallVector<StringRef> dims;
      value.split(dims, 'x');
      for (StringRef d : dims) {
        if (d == "?") { // run-time extent (Pallas dynamic grid)
          spec.grid.push_back(ShapedType::kDynamic);
          continue;
        }
        auto v = parseInt(d);
        if (!v || *v <= 0)
          return diagOp->emitError("bad grid extent '") << d << "'";
        spec.grid.push_back(*v);
      }
      haveGrid = true;
    } else if (key == "semantics") {
      SmallVector<StringRef> parts;
      value.split(parts, ',');
      for (StringRef p : parts) {
        if (p != "parallel" && p != "arbitrary" && p != "core_parallel" &&
            p != "subcore_parallel")
          return diagOp->emitError("bad dimension semantics '") << p << "'";
        semantics.push_back(p.str());
      }
    } else if (key == "index_map") {
      indexMapText = value.str();
    } else if (key == "core") {
      if (value != "tc")
        return diagOp->emitError("unsupported core '")
               << value << "' (only core=tc is supported)";
      spec.core = value.str();
    } else if (key == "scratch") {
      auto v = parseInt(value);
      if (!v || *v < 0)
        return diagOp->emitError("bad scratch count '")
               << value << "' (expected a non-negative integer)";
      spec.scratch = *v;
    } else if (key == "prefetch") {
      auto v = parseInt(value);
      if (!v || *v < 0)
        return diagOp->emitError("bad prefetch count '")
               << value << "' (expected a non-negative integer)";
      spec.prefetch = *v;
    } else if (key == "synchronous") {
      SmallVector<StringRef> parts;
      value.split(parts, ',');
      for (StringRef p : parts) {
        auto v = parseInt(p);
        if (!v || *v < 0)
          return diagOp->emitError("bad synchronous operand index '")
                 << p << "'";
        spec.synchronous.push_back(*v);
      }
    } else if (key == "alias") {
      // Operand/result buffer sharing belongs to the tpu_custom_call
      // (output_operand_aliases, written by tuda-pack), not to the Mosaic
      // kernel; only check the form here.
      SmallVector<StringRef> parts;
      value.split(parts, ',');
      for (StringRef p : parts) {
        auto [in, out] = p.split(':');
        auto i = parseInt(in), o = parseInt(out);
        if (!i || !o || *i < 0 || *o < 0)
          return diagOp->emitError("bad alias '")
                 << p << "' (expected IN:OUT operand and result indices)";
      }
      spec.mayAlias = true;
    } else if (key == "operands" || key == "results") {
      // Custom-call tensor types consumed by tuda-cc; Mosaic lowering reads
      // tile/window shapes from the kernel signature.
    } else {
      return diagOp->emitError("unknown tpu_global key '") << key << "'";
    }
  }
  if (!haveGrid || (!gridless && spec.grid.empty()) ||
      spec.grid.size() > 4)
    return diagOp->emitError(
        "tpu_global needs grid=A[xBxCxD] with 1-4 dims, or grid=none");
  if (gridless && !semantics.empty())
    return diagOp->emitError("semantics= needs a grid (the kernel has "
                             "grid=none)");
  if (semantics.empty())
    semantics.assign(spec.grid.size(), "arbitrary");
  if (semantics.size() != spec.grid.size())
    return diagOp->emitError("semantics= has ")
           << semantics.size() << " entries but the grid has "
           << spec.grid.size() << " dims";
  spec.semantics = std::move(semantics);
  if (indexMapText) {
    SmallVector<StringRef> entries;
    StringRef(*indexMapText).split(entries, ';');
    for (StringRef e : entries) {
      SmallVector<StringRef> atoms;
      e.split(atoms, ',');
      SmallVector<IndexAtom> parsed;
      for (StringRef atom : atoms) {
        std::optional<IndexAtom> ia = parseIndexAtom(atom);
        if (!ia)
          return diagOp->emitError("bad index_map atom '") << atom << "'";
        if (ia->gridDim >= static_cast<int>(spec.grid.size()))
          return diagOp->emitError("index_map uses '")
                 << atom << "' but the grid has only " << spec.grid.size()
                 << " dims";
        if (ia->prefetch >= spec.prefetch)
          return diagOp->emitError("index_map uses '")
                 << atom << "' but the kernel has only " << spec.prefetch
                 << " scalar-prefetch operands (prefetch=)";
        parsed.push_back(*ia);
      }
      spec.indexMap.push_back(std::move(parsed));
    }
  }
  return spec;
}

std::optional<IndexAtom> parseIndexAtom(StringRef atom) {
  IndexAtom ia;
  if (atom.consume_front("@")) {
    if (atom.empty())
      return std::nullopt;
    ia.fn = atom.str();
    return ia;
  }
  if (atom.size() >= 4 && atom.front() == 'p' && atom.back() == ']') {
    auto [n, rest] = atom.drop_front().split('[');
    unsigned v;
    if (n.getAsInteger(10, v))
      return std::nullopt;
    std::optional<IndexAtom> inner = parseIndexAtom(rest.drop_back());
    if (!inner || inner->prefetch >= 0)
      return std::nullopt;
    ia = *inner;
    ia.prefetch = v;
    return ia;
  }
  if (atom == "i" || atom == "j" || atom == "k" || atom == "l") {
    ia.gridDim = atom[0] - 'i';
    return ia;
  }
  uint64_t v;
  if (atom.empty() || atom.getAsInteger(10, v))
    return std::nullopt;
  ia.literal = v;
  return ia;
}

std::string printIndexAtom(const IndexAtom &a) {
  if (!a.fn.empty())
    return "@" + a.fn;
  std::string inner = a.gridDim >= 0 ? std::string(1, char('i' + a.gridDim))
                                     : std::to_string(a.literal);
  if (a.prefetch < 0)
    return inner;
  return "p" + std::to_string(a.prefetch) + "[" + inner + "]";
}

void writeKernelSpec(Operation *op, const KernelSpec &spec) {
  Builder b(op->getContext());
  op->setAttr(kKernelAttr, b.getUnitAttr());
  op->setAttr(kGridAttr, b.getDenseI64ArrayAttr(spec.grid));
  SmallVector<Attribute> sem;
  for (const std::string &s : spec.semantics)
    sem.push_back(b.getStringAttr(s));
  op->setAttr(kSemanticsAttr, b.getArrayAttr(sem));
  if (!spec.indexMap.empty()) {
    SmallVector<Attribute> entries;
    for (const auto &entry : spec.indexMap) {
      SmallVector<Attribute> atoms;
      for (const IndexAtom &a : entry)
        atoms.push_back(a.gridDim >= 0 || a.prefetch >= 0 || !a.fn.empty()
                            ? Attribute(b.getStringAttr(printIndexAtom(a)))
                            : Attribute(b.getI64IntegerAttr(a.literal)));
      entries.push_back(b.getArrayAttr(atoms));
    }
    op->setAttr(kIndexMapAttr, b.getArrayAttr(entries));
  }
  op->setAttr(kCoreAttr, b.getStringAttr(spec.core));
  if (spec.scratch)
    op->setAttr(kScratchAttr, b.getI64IntegerAttr(spec.scratch));
  if (spec.prefetch)
    op->setAttr(kPrefetchAttr, b.getI64IntegerAttr(spec.prefetch));
  if (!spec.synchronous.empty())
    op->setAttr(kSynchronousAttr, b.getDenseI64ArrayAttr(spec.synchronous));
  if (spec.mayAlias)
    op->setAttr(kMayAliasAttr, b.getUnitAttr());
}

FailureOr<KernelSpec> readKernelSpec(Operation *op) {
  KernelSpec spec;
  auto grid = op->getAttrOfType<DenseI64ArrayAttr>(kGridAttr);
  auto sem = op->getAttrOfType<ArrayAttr>(kSemanticsAttr);
  auto core = op->getAttrOfType<StringAttr>(kCoreAttr);
  if (!grid || !sem || !core)
    return op->emitError("missing tuda.* kernel attributes (run "
                         "--tuda-extract-tpu-kernels first)");
  spec.grid.assign(grid.asArrayRef().begin(), grid.asArrayRef().end());
  for (Attribute a : sem)
    spec.semantics.push_back(cast<StringAttr>(a).str());
  spec.core = core.str();
  if (auto n = op->getAttrOfType<IntegerAttr>(kScratchAttr))
    spec.scratch = n.getInt();
  if (auto n = op->getAttrOfType<IntegerAttr>(kPrefetchAttr))
    spec.prefetch = n.getInt();
  if (auto s = op->getAttrOfType<DenseI64ArrayAttr>(kSynchronousAttr))
    spec.synchronous.assign(s.asArrayRef().begin(), s.asArrayRef().end());
  spec.mayAlias = op->hasAttr(kMayAliasAttr);
  if (auto im = op->getAttrOfType<ArrayAttr>(kIndexMapAttr)) {
    for (Attribute e : im) {
      SmallVector<IndexAtom> atoms;
      for (Attribute a : cast<ArrayAttr>(e)) {
        IndexAtom ia;
        if (auto s = dyn_cast<StringAttr>(a)) {
          std::optional<IndexAtom> p = parseIndexAtom(s.getValue());
          if (!p)
            return op->emitError("bad tuda.index_map atom ") << s;
          ia = *p;
        } else {
          ia.literal = cast<IntegerAttr>(a).getInt();
        }
        atoms.push_back(ia);
      }
      spec.indexMap.push_back(std::move(atoms));
    }
  }
  return spec;
}

//===----------------------------------------------------------------------===//
// Intrinsics
//===----------------------------------------------------------------------===//

static IntrinsicKind kindFromName(StringRef name) {
  return llvm::StringSwitch<IntrinsicKind>(name)
      .Case("load", IntrinsicKind::Load)
      .Case("store", IntrinsicKind::Store)
      .Case("store_masked", IntrinsicKind::StoreMasked)
      .Case("sload", IntrinsicKind::SLoad)
      .Case("sstore", IntrinsicKind::SStore)
      .Case("full", IntrinsicKind::Full)
      .Case("iota", IntrinsicKind::Iota)
      .Case("row_max", IntrinsicKind::RowMax)
      .Case("row_sum", IntrinsicKind::RowSum)
      .Case("broadcast", IntrinsicKind::Broadcast)
      .Case("transpose", IntrinsicKind::Transpose)
      .Case("reshape", IntrinsicKind::Reshape)
      .Case("trace_start", IntrinsicKind::TraceStart)
      .Case("trace_stop", IntrinsicKind::TraceStop)
      .Case("program_id", IntrinsicKind::ProgramId)
      .Case("num_programs", IntrinsicKind::NumPrograms)
      .Case("matmul", IntrinsicKind::Matmul)
      .Case("matmul_nt", IntrinsicKind::MatmulNT)
      .Cases({"matmul_tn", "matmul_highest", "matmul_batched"},
             IntrinsicKind::Matmul)
      .Case("slice", IntrinsicKind::Slice)
      .Case("at", IntrinsicKind::At)
      .Case("dma_start", IntrinsicKind::DmaStart)
      .Case("dma_wait", IntrinsicKind::DmaWait)
      .Case("sync_copy", IntrinsicKind::SyncCopy)
      .Case("scoped_alloc", IntrinsicKind::ScopedAlloc)
      .Case("strided_load", IntrinsicKind::StridedLoad)
      .Case("strided_store", IntrinsicKind::StridedStore)
      .Case("empty_ref", IntrinsicKind::EmptyRef)
      .Case("bitcast", IntrinsicKind::Bitcast)
      .Case("ref_bitcast", IntrinsicKind::RefBitcast)
      .Case("ref_reshape", IntrinsicKind::RefReshape)
      .Case("device_id", IntrinsicKind::DeviceId)
      .Case("barrier_semaphore", IntrinsicKind::BarrierSemaphore)
      .Case("sem_signal", IntrinsicKind::SemSignal)
      .Case("sem_wait", IntrinsicKind::SemWait)
      .Case("remote_dma_start", IntrinsicKind::RemoteDmaStart)
      .Case("remote_dma_wait", IntrinsicKind::RemoteDmaWait)
      .Case("remote_dma_wait_send", IntrinsicKind::RemoteDmaWaitSend)
      .Case("remote_dma_wait_recv", IntrinsicKind::RemoteDmaWaitRecv)
      .Cases({"reciprocal", "reciprocal_approx", "rsqrt", "erf", "exp2",
              "log1p", "tan", "round_even", "clz", "popcount", "atan2", "pow",
              "copysign",
              "mulhi", "is_finite"},
             IntrinsicKind::MathUnary)
      .Case("roll", IntrinsicKind::Roll)
      .Case("extract", IntrinsicKind::Extract)
      .Case("concatenate", IntrinsicKind::Concatenate)
      .Cases({"reduce_sum", "reduce_max", "reduce_min"}, IntrinsicKind::Reduce)
      .Cases({"reduce_sum_all", "reduce_max_all", "reduce_min_all"},
             IntrinsicKind::ReduceAll)
      .Cases({"argmax", "argmin"}, IntrinsicKind::ArgReduce)
      .Case("gather", IntrinsicKind::Gather)
      .Case("element", IntrinsicKind::Element)
      .Case("stack", IntrinsicKind::Stack)
      .Cases({"reduce_and", "reduce_or"}, IntrinsicKind::BoolReduce)
      .Cases({"reduce_precision", "stochastic_round", "pack_elementwise_",
              "unpack_elementwise_", "delay", "multiple_of", "prng_seed",
              "prng_random_bits", "semaphore_read", "matmul_push_rhs",
              "matmul_lhs_fifo", "matmul_lhs_fifo_reuse", "matmul_pop_fifo",
              "trace_value", "debug_print", "conv", "conv1d", "unstack",
              "convert_packed_", "has_memory_space"},
             IntrinsicKind::TpuOp)
      .Cases({"top_k_values", "top_k_indices"}, IntrinsicKind::TopK)
      .Default(IntrinsicKind::Unknown);
}

// Integer template args `Li<N>E` that follow "<len><name>I" in the mangling.
static SmallVector<int64_t> mangledTemplateInts(StringRef mangled,
                                                StringRef name) {
  SmallVector<int64_t> ints;
  std::string key = std::to_string(name.size()) + name.str() + "I";
  size_t pos = mangled.find(key);
  if (pos == StringRef::npos)
    return ints;
  StringRef rest = mangled.drop_front(pos + key.size());
  // Template args end at the matching 'E'; scanning for Li..E up to the first
  // non-template-arg suffix is enough for the intrinsic manglings we emit.
  while (!rest.empty()) {
    size_t li = rest.find("Li");
    if (li == StringRef::npos)
      break;
    StringRef num = rest.drop_front(li + 2);
    size_t e = num.find('E');
    int64_t v;
    if (e == StringRef::npos || num.take_front(e).getAsInteger(10, v))
      break;
    ints.push_back(v);
    rest = num.drop_front(e + 1);
    // Stop at the end of the template argument list ("EE" / "E" + type).
    if (!rest.starts_with("Li") && !rest.starts_with("Dv") &&
        !rest.starts_with("ELi"))
      break;
  }
  return ints;
}

std::optional<IntrinsicInfo> getIntrinsic(cir::FuncOp callee) {
  if (!callee)
    return std::nullopt;
  std::optional<std::string> name;
  ArrayAttr annotArgs;
  if (ArrayAttr annots = callee.getAnnotationsAttr())
    for (Attribute a : annots)
      if (auto annot = dyn_cast<cir::AnnotationAttr>(a))
        if (annot.getName().getValue().starts_with("tpu_op:")) {
          name = annot.getName().getValue().drop_front(7).str();
          annotArgs = annot.getArgs();
        }
  StringRef sym = callee.getSymName();
  if (!name) {
    std::string demangled = llvm::demangle(sym.str());
    size_t pos = demangled.find("tuda::intrin::");
    if (pos == std::string::npos)
      return std::nullopt;
    StringRef rest = StringRef(demangled).drop_front(pos + 14);
    name = rest.take_while([](char c) { return llvm::isAlnum(c) || c == '_'; })
               .str();
  }
  IntrinsicInfo info;
  info.name = *name;
  info.kind = kindFromName(*name);
  // row_sum_col is annotated tpu_op:row_sum: take the name in the symbol.
  StringRef own = *name;
  if (size_t p = sym.find("6intrin"); p != StringRef::npos) {
    StringRef rest = sym.drop_front(p + 7);
    size_t len;
    if (!rest.consumeInteger(10, len) && len <= rest.size())
      own = rest.take_front(len);
  }
  info.templateInts = mangledTemplateInts(sym, own);
  info.annotationArgs = annotArgs;
  return info;
}

cir::FuncOp lookupCallee(cir::CallOp call) {
  auto calleeAttr = call.getCalleeAttr();
  if (!calleeAttr)
    return {};
  return SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(call, calleeAttr);
}

std::optional<IntrinsicInfo> getIntrinsicForCall(cir::CallOp call) {
  return getIntrinsic(lookupCallee(call));
}

//===----------------------------------------------------------------------===//
// VmemRef / SmemRef records
//===----------------------------------------------------------------------===//

// "(tuda::detail::PrefetchAt)1048577" -> p1[i] (layout in tuda/types.h).
static std::optional<IndexAtom> decodeTypeIndexAtom(StringRef text) {
  text = text.trim();
  IndexAtom a;
  if (text.consume_front("&")) {
    if (text.empty())
      return std::nullopt;
    a.fn = text.str();
    return a;
  }
  if (text.consume_front("tuda::Axis::")) {
    if (text.size() != 1 || text[0] < 'i' || text[0] > 'l')
      return std::nullopt;
    a.gridDim = text[0] - 'i';
    return a;
  }
  if (text.consume_front("(tuda::detail::PrefetchAt)")) {
    int64_t v;
    if (text.getAsInteger(10, v) || v < 0)
      return std::nullopt;
    constexpr int kShift = 20;
    a.prefetch = static_cast<int>(v >> kShift);
    int64_t code = v & ((int64_t(1) << kShift) - 1);
    if (code < 4)
      a.gridDim = static_cast<int>(code);
    else
      a.literal = code - 4;
    return a;
  }
  int64_t v;
  if (text.getAsInteger(10, v) || v < 0)
    return std::nullopt;
  a.literal = v;
  return a;
}

// Splits "A<B, C>, x, y" at top-level commas.
static SmallVector<StringRef> splitTopLevel(StringRef s) {
  SmallVector<StringRef> parts;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (c == '<' || c == '(')
      ++depth;
    else if (c == '>' || c == ')')
      --depth;
    else if (c == ',' && depth == 0) {
      parts.push_back(s.slice(start, i).trim());
      start = i + 1;
    }
  }
  parts.push_back(s.drop_front(start).trim());
  return parts;
}

static std::optional<BlockRef> decodeRefName(StringRef name, cir::StructType rec);

std::optional<BlockRef> decodeBlockRef(Type type) {
  auto rec = dyn_cast<cir::StructType>(type);
  if (!rec || !rec.getName() || rec.getMembers().size() != 1)
    return std::nullopt;
  StringRef name = rec.getName().getValue();
  if (name.consume_front("tuda::Window<")) {
    if (!name.consume_back(">"))
      return std::nullopt;
    SmallVector<StringRef> parts = splitTopLevel(name);
    std::optional<BlockRef> ref = decodeRefName(parts.front(), rec);
    if (!ref)
      return std::nullopt;
    ref->mapped = true;
    for (StringRef atom : ArrayRef<StringRef>(parts).drop_front()) {
      std::optional<IndexAtom> a = decodeTypeIndexAtom(atom);
      if (!a) {
        ref->mapError = atom.str();
        break;
      }
      ref->indexMap.push_back(*a);
    }
    return ref;
  }
  return decodeRefName(name, rec);
}

static std::optional<BlockRef> decodeRefName(StringRef name,
                                             cir::StructType rec) {
  BlockRef ref;
  bool hasElement = true;
  if (name.consume_front("tuda::VmemRef<")) {
    ref.space = RefSpace::Vmem;
  } else if (name.consume_front("tuda::SmemRef<")) {
    ref.space = RefSpace::Smem;
    ref.smem = true;
  } else if (name.consume_front("tuda::AnyRef<")) {
    ref.space = RefSpace::Any;
  } else if (name.consume_front("tuda::HbmRef<")) {
    ref.space = RefSpace::Hbm;
  } else if (name == "tuda::Sem") {
    ref.space = RefSpace::Semaphore;
    ref.regularSemaphore = true;
    return ref; // rank 0
  } else if (name == "tuda::DmaSem") {
    ref.space = RefSpace::Semaphore;
    return ref; // rank 0
  } else if (name.consume_front("tuda::DmaSemArray<")) {
    ref.space = RefSpace::Semaphore;
    hasElement = false;
  } else if (name.consume_front("tuda::SemArray<")) {
    ref.space = RefSpace::Semaphore;
    ref.regularSemaphore = true;
    hasElement = false;
  } else if (name.consume_front("tuda::VmemSharedRef<")) {
    ref.space = RefSpace::VmemShared;
  } else {
    return std::nullopt;
  }
  auto ptr = dyn_cast<cir::PointerType>(rec.getMembers()[0]);
  if (!ptr)
    return std::nullopt;
  if (hasElement)
    ref.cirElementType = ptr.getPointee();
  // "float, 1, 1, 128, 128>": everything after the element type is a dim.
  if (!name.consume_back(">"))
    return std::nullopt;
  SmallVector<StringRef> parts;
  name.split(parts, ',');
  ArrayRef<StringRef> dims = parts;
  if (hasElement)
    dims = dims.drop_front();
  if (dims.empty())
    return std::nullopt;
  for (StringRef p : dims) {
    int64_t v;
    if (p.trim().getAsInteger(10, v) || v <= 0)
      return std::nullopt;
    ref.shape.push_back(v);
  }
  return ref;
}

std::optional<PackedTileInfo> decodePackedTile(Type type) {
  auto rec = dyn_cast<cir::StructType>(type);
  if (!rec || !rec.getName() || rec.getMembers().size() != 1)
    return std::nullopt;
  StringRef name = rec.getName().getValue();
  if (!name.consume_front("tuda::PackedTile<") || !name.consume_back(">"))
    return std::nullopt;
  auto ptr = dyn_cast<cir::PointerType>(rec.getMembers()[0]);
  if (!ptr)
    return std::nullopt;
  PackedTileInfo info;
  info.cirElementType = ptr.getPointee();
  SmallVector<StringRef> parts;
  name.split(parts, ',');
  for (StringRef p : ArrayRef<StringRef>(parts).drop_front()) {
    int64_t v;
    if (p.trim().getAsInteger(10, v) || v <= 0)
      return std::nullopt;
    info.shape.push_back(v);
  }
  if (info.shape.size() != 2)
    return std::nullopt;
  return info;
}

LogicalResult indexMapFromTypes(cir::FuncOp kernel, KernelSpec &spec) {
  ArrayRef<Type> params = kernel.getFunctionType().getInputs();
  int64_t nparams = params.size();
  bool anyMapped = false;
  SmallVector<SmallVector<IndexAtom>> maps;
  for (auto [idx, t] : llvm::enumerate(params)) {
    std::optional<BlockRef> ref = decodeBlockRef(t);
    if (!ref)
      continue; // pass 3 reports non-ref parameters
    bool windowed = static_cast<int64_t>(idx) >= spec.prefetch &&
                    static_cast<int64_t>(idx) < nparams - spec.scratch &&
                    !ref->isUnwindowed();
    if (ref->mapped && !windowed)
      return kernel.emitError("parameter ")
             << idx << " is a tuda::Window, but "
             << (static_cast<int64_t>(idx) < spec.prefetch
                     ? "scalar-prefetch operands"
                     : "scratch operands")
             << " have no index map; use the plain VmemRef / SmemRef";
    if (!windowed)
      continue;
    if (!ref->mapError.empty())
      return kernel.emitError("parameter ")
             << idx << ": cannot decode tuda::Window index '" << ref->mapError
             << "'";
    bool fnMap = ref->indexMap.size() == 1 && !ref->indexMap[0].fn.empty();
    if (ref->mapped && !fnMap && ref->indexMap.size() != ref->shape.size())
      return kernel.emitError("parameter ")
             << idx << ": tuda::Window has " << ref->indexMap.size()
             << " indices but the block has rank " << ref->shape.size();
    for (const IndexAtom &a : ref->indexMap) {
      if (a.gridDim >= static_cast<int>(spec.grid.size()))
        return kernel.emitError("parameter ")
               << idx << ": tuda::Window uses grid id '"
               << char('i' + a.gridDim) << "' but the grid has only "
               << spec.grid.size() << " dims";
      if (a.prefetch >= spec.prefetch)
        return kernel.emitError("parameter ")
               << idx << ": tuda::Window uses tuda::p<" << a.prefetch
               << "> but the kernel has only " << spec.prefetch
               << " scalar-prefetch operands (prefetch=)";
    }
    anyMapped |= ref->mapped;
    if (ref->mapped)
      maps.push_back(ref->indexMap);
    else
      maps.push_back(SmallVector<IndexAtom>(ref->shape.size(), IndexAtom{}));
  }
  if (!anyMapped)
    return success();
  if (!spec.indexMap.empty())
    return kernel.emitError("index_map= and tuda::Window parameters cannot be "
                            "mixed; write the index map on the types only");
  spec.indexMap = std::move(maps);
  return success();
}

int64_t sublaneTile(unsigned bitWidth) {
  return bitWidth >= 32 ? 8 : 8 * (32 / std::max(bitWidth, 1u));
}

} // namespace tuda
