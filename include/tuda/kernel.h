// TUDA frontend: kernel entry points.
//
//   TUDA_KERNEL("grid=4", "semantics=parallel")
//   void vector_add(tuda::Window<tuda::VmemRef<float, 8, 128>, tuda::i, 0> x,
//                   ...) { ... }
//
// expands to compile-time validation of the strings followed by
//
//   extern "C" __attribute__((annotate("tpu_global", "grid=4", ...)))
//
// The strings are copied verbatim into the CIR annotation
// #cir.annotation<"tpu_global", ["grid=4", ...]> that tpu-opt parses.
// TUDA_GLOBAL(tuda::grid<4>, tuda::semantics<tuda::parallel>) is the same
// kernel with the attributes written as template types (declared below; see
// tuda/kernel_spelling.h for how they reach tpu-opt).
// Keys (see docs/conventions.md, section 1):
//   grid=A[xBxCxD]      required, 1-4 positive extents, or "none": no grid
//                       (one invocation, every operand the whole array). An
//                       extent "?" is known only at run time (Pallas grid
//                       from a traced value): the custom call then takes one
//                       leading s32[] operand per "?", the extent
//   semantics=s[,s...]  optional, one of parallel|arbitrary per grid dim
//   index_map=e;e;...   optional, older form of tuda::Window<Ref, Index...>
//                       (tuda/types.h; not both in one kernel): one entry per
//                       windowed operand (VmemRef /
//                       SmemRef inputs and outputs; not prefetch, AnyRef,
//                       HbmRef or scratch), each a comma-separated list of
//                       i|j|k|l (grid ids), integers, or pN[a] (element a of
//                       scalar-prefetch operand N, a = i..l or an integer)
//   core=tc             optional
//   scratch=N           optional, the last N parameters are scratch buffers
//                       (VMEM/SMEM refs with no index_map entry; they keep
//                       their contents across grid steps, like Pallas
//                       scratch_shapes)
//   prefetch=N          optional, the first N parameters are scalar-prefetch
//                       SmemRefs (Pallas PrefetchScalarGridSpec)
//   synchronous=a,b     optional, windowed operands (0-based, index_map
//                       order) that are single-buffered (Pallas
//                       pipeline_mode=pl.Buffered(1); Pallas forces it for a
//                       VMEM block that covers the whole array at index 0)
//   alias=I:O[,I:O]     optional, custom-call operand I and result O share one
//                       HBM buffer (Pallas input_output_aliases={I: O}); the
//                       kernel is unchanged, tuda-cc passes it to tuda-pack
//                       (output_operand_aliases)
#ifndef TUDA_KERNEL_H
#define TUDA_KERNEL_H

#include <initializer_list>
#include <string_view>

#include "tuda/config.h"
#include "tuda/kernel_spelling.h"

namespace tuda {
namespace detail {

enum class KernelAttrError {
  None,
  NotKeyValue,
  UnknownKey,
  DuplicateKey,
  MissingGrid,
  BadGrid,
  BadSemantics,
  BadIndexMap,
  BadCore,
  BadScratch,
  BadPrefetch,
  BadSynchronous,
  BadAlias,
  BadOperands,
  BadResults,
  // TUDA_GLOBAL template spelling (tuda/kernel_spelling.h)
  SpellUnknownItem,
  SpellNotLiteral,
  SpellBadArity,
  SpellTooLong,
  SpellSyntax,
  SpellAliasApart,
  SpellOperandsApart,
  SpellResultsApart,
};

constexpr bool is_digits(std::string_view s) {
  if (s.empty())
    return false;
  for (char c : s)
    if (c < '0' || c > '9')
      return false;
  return true;
}

// Calls f(piece) for each piece of s split at sep; stops on the first false.
template <class F>
constexpr bool for_each_split(std::string_view s, char sep, F f) {
  while (true) {
    std::size_t pos = s.find(sep);
    if (!f(s.substr(0, pos)))
      return false;
    if (pos == std::string_view::npos)
      return true;
    s = s.substr(pos + 1);
  }
}

constexpr int grid_rank(std::string_view v) {
  if (v == "none") // no grid: one kernel invocation, whole arrays in VMEM
    return 0;
  int rank = 0;
  bool ok = for_each_split(v, 'x', [&](std::string_view d) {
    ++rank;
    return d == "?" || (is_digits(d) && !(d.size() == 1 && d[0] == '0'));
  });
  return ok && rank <= 4 ? rank : -1;
}

constexpr bool valid_semantics(std::string_view v, int rank) {
  int n = 0;
  bool ok = for_each_split(v, ',', [&](std::string_view s) {
    ++n;
    return s == "parallel" || s == "arbitrary" || s == "core_parallel" ||
           s == "subcore_parallel";
  });
  return ok && n == rank;
}

constexpr int to_int(std::string_view s) {
  int v = 0;
  for (char c : s)
    v = v * 10 + (c - '0');
  return v;
}

constexpr bool valid_plain_atom(std::string_view atom, int rank) {
  if (atom.size() == 1 && atom[0] >= 'i' && atom[0] <= 'l')
    return atom[0] - 'i' < rank;
  return is_digits(atom);
}

// An index_map atom: i|j|k|l, an integer, or pN[a] (element a, itself i..l
// or an integer, of scalar-prefetch operand N; Pallas `lambda i, idx:
// (idx[i], 0)`).
constexpr bool valid_index_map(std::string_view v, int rank, int prefetch) {
  return for_each_split(v, ';', [&](std::string_view entry) {
    return for_each_split(entry, ',', [&](std::string_view atom) {
      if (atom.size() >= 4 && atom[0] == 'p' && atom.back() == ']') {
        std::size_t open = atom.find('[');
        if (open == std::string_view::npos)
          return false;
        std::string_view n = atom.substr(1, open - 1);
        return is_digits(n) && to_int(n) < prefetch &&
               valid_plain_atom(atom.substr(open + 1, atom.size() - open - 2),
                                rank);
      }
      return valid_plain_atom(atom, rank);
    });
  });
}

constexpr bool valid_tensor_spec(std::string_view spec) {
  std::size_t lb = spec.find('[');
  if (lb == std::string_view::npos || lb == 0 || spec.back() != ']')
    return false;
  if (spelling::canonical_dtype(spec.substr(0, lb)).empty())
    return false;
  std::string_view dims = spec.substr(lb + 1, spec.size() - lb - 2);
  if (dims.empty())
    return true;
  int rank = 0;
  bool ok = for_each_split(dims, ',', [&](std::string_view d) {
    ++rank;
    return is_digits(d) && !(d.size() == 1 && d[0] == '0');
  });
  return ok && rank <= 8;
}

constexpr bool valid_tensor_specs(std::string_view v) {
  if (v.empty())
    return false;
  return for_each_split(v, ';', valid_tensor_spec);
}

template <class It>
constexpr KernelAttrError check_kernel_attr_range(It first, It last) {
  constexpr std::string_view keys[] = {"grid",    "semantics", "index_map",
                                       "core",    "scratch",   "prefetch",
                                       "synchronous", "alias", "operands",
                                       "results"};
  constexpr int nkeys = 10;
  std::string_view values[nkeys] = {};
  bool seen[nkeys] = {};
  for (; first != last; ++first) {
    std::string_view a = *first;
    std::size_t eq = a.find('=');
    if (eq == std::string_view::npos || eq == 0)
      return KernelAttrError::NotKeyValue;
    int k = 0;
    while (k < nkeys && keys[k] != a.substr(0, eq))
      ++k;
    if (k == nkeys)
      return KernelAttrError::UnknownKey;
    if (seen[k])
      return KernelAttrError::DuplicateKey;
    seen[k] = true;
    values[k] = a.substr(eq + 1);
  }
  if (!seen[0])
    return KernelAttrError::MissingGrid;
  int rank = grid_rank(values[0]);
  if (rank < 0)
    return KernelAttrError::BadGrid;
  if (seen[1] && (rank == 0 || !valid_semantics(values[1], rank)))
    return KernelAttrError::BadSemantics;
  if (seen[5] && !is_digits(values[5]))
    return KernelAttrError::BadPrefetch;
  if (seen[2] &&
      !valid_index_map(values[2], rank, seen[5] ? to_int(values[5]) : 0))
    return KernelAttrError::BadIndexMap;
  if (seen[3] && values[3] != "tc")
    return KernelAttrError::BadCore;
  if (seen[4] && !is_digits(values[4]))
    return KernelAttrError::BadScratch;
  if (seen[6] && !for_each_split(values[6], ',', is_digits))
    return KernelAttrError::BadSynchronous;
  // alias=IN:OUT[,IN:OUT]: custom-call operand IN and result OUT share one
  // buffer (Pallas input_output_aliases={IN: OUT}); each side at most once.
  if (seen[7]) {
    unsigned long long ins = 0, outs = 0;
    bool ok = for_each_split(values[7], ',', [&](std::string_view p) {
      std::size_t c = p.find(':');
      if (c == std::string_view::npos || !is_digits(p.substr(0, c)) ||
          !is_digits(p.substr(c + 1)) || c > 2 || p.size() - c - 1 > 2)
        return false;
      int in = to_int(p.substr(0, c)), out = to_int(p.substr(c + 1));
      if (in >= 64 || out >= 64 || (ins >> in & 1) || (outs >> out & 1))
        return false;
      ins |= 1ull << in;
      outs |= 1ull << out;
      return true;
    });
    if (!ok)
      return KernelAttrError::BadAlias;
  }
  if (seen[8] && !valid_tensor_specs(values[8]))
    return KernelAttrError::BadOperands;
  if (seen[9] && !valid_tensor_specs(values[9]))
    return KernelAttrError::BadResults;
  return KernelAttrError::None;
}

constexpr KernelAttrError
check_kernel_attrs(std::initializer_list<std::string_view> attrs) {
  return check_kernel_attr_range(attrs.begin(), attrs.end());
}

// TUDA_GLOBAL: the stringified template arguments, turned into the
// "key=value" strings of TUDA_KERNEL and checked the same way.
constexpr KernelAttrError check_template_spelling(std::string_view spelled) {
  KernelAttrs attrs = to_kernel_attrs(spelled);
  switch (attrs.error) {
  case SpellingError::None:
    break;
  case SpellingError::UnknownItem:
    return KernelAttrError::SpellUnknownItem;
  case SpellingError::NotLiteral:
    return KernelAttrError::SpellNotLiteral;
  case SpellingError::BadArity:
    return KernelAttrError::SpellBadArity;
  case SpellingError::TooLong:
    return KernelAttrError::SpellTooLong;
  case SpellingError::Syntax:
    return KernelAttrError::SpellSyntax;
  case SpellingError::AliasApart:
    return KernelAttrError::SpellAliasApart;
  case SpellingError::OperandsApart:
    return KernelAttrError::SpellOperandsApart;
  case SpellingError::ResultsApart:
    return KernelAttrError::SpellResultsApart;
  }
  std::string_view views[KernelAttrs::kMaxAttrs] = {};
  for (int n = 0; n < attrs.count; ++n)
    views[n] = attrs.attr(n);
  return check_kernel_attr_range(views, views + attrs.count);
}

// Only the attribute templates below may appear in TUDA_GLOBAL(...).
template <class T> struct is_kernel_attr_item {
  static constexpr bool value = false;
};
template <class... Items> constexpr bool kernel_attr_items() {
  return (true && ... && is_kernel_attr_item<Items>::value);
}

} // namespace detail

// Kernel attributes as types, for TUDA_GLOBAL (string form in brackets):
//   tuda::grid<A[, B, C, D]>     "grid=AxBxCxD"; an extent tuda::dyn is "?"
//   tuda::no_grid                "grid=none"
//   tuda::semantics<tuda::parallel | tuda::arbitrary, ...>
//                                "semantics=parallel,..."
//   tuda::alias<IN, OUT>         "alias=IN:OUT"; several are written next to
//                                each other and give "alias=I:O,I:O"
//   tuda::scratch<N>, tuda::prefetch<N>, tuda::synchronous<a, b, ...>,
//   tuda::core_tc                as the keys of the same names
// Index maps come from the parameter types (tuda::Window); index_map= has no
// template form. Arguments must be literals (see tuda/kernel_spelling.h).
inline constexpr int dyn = -1;
struct parallel {};
struct arbitrary {};
struct core_parallel {};
struct subcore_parallel {};
template <int... Extents> struct grid {};
struct no_grid {};
template <class... Semantics> struct semantics {};
template <int In, int Out> struct alias {};
template <int N> struct scratch {};
template <int N> struct prefetch {};
template <int... Operands> struct synchronous {};
template <class T, int... Dims> struct operand {};
template <class T, int... Dims> struct result {};
struct core_tc {};

namespace detail {
template <int... E> struct is_kernel_attr_item<grid<E...>> {
  static constexpr bool value = true;
};
template <> struct is_kernel_attr_item<no_grid> {
  static constexpr bool value = true;
};
template <class... S> struct is_kernel_attr_item<semantics<S...>> {
  static constexpr bool value = true;
};
template <int I, int O> struct is_kernel_attr_item<alias<I, O>> {
  static constexpr bool value = true;
};
template <int N> struct is_kernel_attr_item<scratch<N>> {
  static constexpr bool value = true;
};
template <int N> struct is_kernel_attr_item<prefetch<N>> {
  static constexpr bool value = true;
};
template <int... O> struct is_kernel_attr_item<synchronous<O...>> {
  static constexpr bool value = true;
};
template <class T, int... Dims> struct is_kernel_attr_item<operand<T, Dims...>> {
  static constexpr bool value = true;
};
template <class T, int... Dims> struct is_kernel_attr_item<result<T, Dims...>> {
  static constexpr bool value = true;
};
template <> struct is_kernel_attr_item<core_tc> {
  static constexpr bool value = true;
};
} // namespace detail
} // namespace tuda

#define TUDA_KERNEL_CHECK_(err, msg, ...)                                      \
  static_assert(::tuda::detail::check_kernel_attrs({__VA_ARGS__}) !=           \
                    ::tuda::detail::KernelAttrError::err,                      \
                "TUDA_KERNEL: " msg)

// The checks shared by TUDA_KERNEL and TUDA_GLOBAL; CHECK(err, msg, ...)
// asserts that the attributes are not rejected with KernelAttrError::err.
#define TUDA_ATTR_CHECKS_(CHECK, ...)                                          \
  CHECK(NotKeyValue, "arguments must be \"key=value\" strings",   \
                     __VA_ARGS__);                                             \
  CHECK(UnknownKey,                                               \
                     "unknown key (allowed: grid, semantics, index_map, core, " \
                     "scratch, prefetch, synchronous, alias, operands, results)", \
                     __VA_ARGS__);                                             \
  CHECK(DuplicateKey, "duplicate key", __VA_ARGS__);              \
  CHECK(MissingGrid, "\"grid=...\" is required", __VA_ARGS__);    \
  CHECK(BadGrid,                                                  \
                     "grid must be 1-4 positive extents, e.g. \"grid=4x2\", or none",   \
                     __VA_ARGS__);                                             \
  CHECK(BadSemantics,                                             \
                     "semantics needs one of parallel|arbitrary|core_parallel|" \
                     "subcore_parallel per grid dim",                          \
                     __VA_ARGS__);                                             \
  CHECK(BadIndexMap,                                              \
                     "index_map entries are ';'-separated lists of i|j|k|l "   \
                     "(within the grid rank), integers or pN[i] (N < "         \
                     "prefetch)",                                              \
                     __VA_ARGS__);                                             \
  CHECK(BadCore, "core must be \"tc\"", __VA_ARGS__);             \
  CHECK(BadScratch,                                               \
                     "scratch must be a non-negative integer, e.g. "           \
                     "\"scratch=1\"",                                          \
                     __VA_ARGS__);                                             \
  CHECK(BadPrefetch,                                              \
                     "prefetch must be a non-negative integer",                \
                     __VA_ARGS__);                                             \
  CHECK(BadSynchronous,                                           \
                     "synchronous must be a comma-separated list of operand "  \
                     "indices",                                                \
                     __VA_ARGS__);                                             \
  CHECK(BadAlias,                                                 \
                     "alias must be IN:OUT pairs, e.g. \"alias=0:0,2:1\" "     \
                     "(operand index:result index, each used once)",           \
                     __VA_ARGS__);                                             \
  CHECK(BadOperands,                                              \
                     "operands must be ';'-separated dtype[d0,d1,...] specs",  \
                     __VA_ARGS__);                                             \
  CHECK(BadResults,                                               \
                     "results must be ';'-separated dtype[d0,d1,...] specs",   \
                     __VA_ARGS__)

#define TUDA_KERNEL(...)                                                       \
  TUDA_ATTR_CHECKS_(TUDA_KERNEL_CHECK_, __VA_ARGS__);                          \
  extern "C" TUDA_ANNOTATE("tpu_global", __VA_ARGS__)

#define TUDA_GLOBAL_CHECK_(err, msg, spelled)                                  \
  static_assert(::tuda::detail::check_template_spelling(spelled) !=           \
                    ::tuda::detail::KernelAttrError::err,                      \
                "TUDA_GLOBAL: " msg)

#define TUDA_SPELLED_2_(...) "template:" #__VA_ARGS__
#define TUDA_SPELLED_(...) TUDA_SPELLED_2_(__VA_ARGS__)

// The template form of TUDA_KERNEL (see the attribute types above):
//
//   TUDA_GLOBAL(tuda::grid<4>, tuda::semantics<tuda::parallel>)
//   void vector_add(...) { ... }
//
// The arguments are checked as C++ types, then macro-expanded and stringified
// into one annotation string "template:tuda::grid<4>, ..." that tpu-opt and
// tuda-cc read back as "grid=4", "semantics=parallel" (tuda/kernel_spelling.h).
#define TUDA_GLOBAL(...)                                                       \
  static_assert(::tuda::detail::kernel_attr_items<__VA_ARGS__>(),              \
                "TUDA_GLOBAL: arguments must be tuda::grid<...>, "             \
                "tuda::no_grid, tuda::semantics<...>, tuda::alias<IN, OUT>, "  \
                "tuda::operand<T, Dims...>, tuda::result<T, Dims...>, "        \
                "tuda::scratch<N>, tuda::prefetch<N>, "                        \
                "tuda::synchronous<...> or tuda::core_tc");                    \
  TUDA_GLOBAL_CHECK_(SpellUnknownItem,                                         \
                     "write the tuda:: attribute templates directly (no "      \
                     "aliases or other names)",                                \
                     TUDA_SPELLED_(__VA_ARGS__));                              \
  TUDA_GLOBAL_CHECK_(SpellNotLiteral,                                          \
                     "template arguments must be literals (integers, "         \
                     "tuda::dyn, tuda::parallel, tuda::arbitrary, "            \
                     "tuda::core_parallel, tuda::subcore_parallel), not "      \
                     "constants or expressions",                               \
                     TUDA_SPELLED_(__VA_ARGS__));                              \
  TUDA_GLOBAL_CHECK_(SpellBadArity,                                            \
                     "wrong number of template arguments (grid and semantics " \
                     "take 1-4, alias takes IN, OUT)",                         \
                     TUDA_SPELLED_(__VA_ARGS__));                              \
  TUDA_GLOBAL_CHECK_(SpellTooLong, "too many attributes",                      \
                     TUDA_SPELLED_(__VA_ARGS__));                              \
  TUDA_GLOBAL_CHECK_(SpellSyntax, "cannot read the attribute list",            \
                     TUDA_SPELLED_(__VA_ARGS__));                              \
  TUDA_GLOBAL_CHECK_(SpellAliasApart,                                          \
                     "write the tuda::alias<> entries next to each other",     \
                     TUDA_SPELLED_(__VA_ARGS__));                              \
  TUDA_GLOBAL_CHECK_(SpellOperandsApart,                                       \
                     "write the tuda::operand<> entries next to each other",   \
                     TUDA_SPELLED_(__VA_ARGS__));                              \
  TUDA_GLOBAL_CHECK_(SpellResultsApart,                                        \
                     "write the tuda::result<> entries next to each other",    \
                     TUDA_SPELLED_(__VA_ARGS__));                              \
  TUDA_ATTR_CHECKS_(TUDA_GLOBAL_CHECK_, TUDA_SPELLED_(__VA_ARGS__));           \
  extern "C" TUDA_ANNOTATE("tpu_global", TUDA_SPELLED_(__VA_ARGS__))


// Optional CUDA-style qualifiers recognized by tuda-cc's single-file splitter.
#ifndef TUDA_HOST
#define TUDA_HOST
#endif
#ifndef TUDA_DEVICE
#define TUDA_DEVICE
#endif

#endif // TUDA_KERNEL_H
