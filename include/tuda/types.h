// TUDA frontend: element types, memory references and tiles.
//
//   VmemRef<T, D...>  block (window) of an operand or scratch, in VMEM.
//   SmemRef<T, D...>  scalar buffer in SMEM.
//   AnyRef<T, D...>   whole operand left in place (HBM), moved by DMA.
//   HbmRef<T, D...>   same, pinned to HBM.
//   VmemSharedRef<T, D...>  scratch in VMEM shared by the cores, moved by DMA.
//   DmaSem, DmaSemArray<N...>  DMA semaphores.
//   Sem, SemArray<N...>     regular (counting) semaphores.
//   Tile<T, M, N>     register value of an M x N block, row-major, flattened to
//                     a 1-D Clang ext_vector of M*N elements. Element-wise C++
//                     operators (+ - * / etc., scalar splats) work directly and
//                     become cir.binop on !cir.vector in ClangIR.
//
// All shape and memory-space rules are checked with static_assert when a type
// is named, so mistakes surface in the IDE rather than in libtpu.
#ifndef TUDA_TYPES_H
#define TUDA_TYPES_H

#include <cstdint>
#include <type_traits>
#include <utility>

#include "tuda/config.h"

namespace tuda {

using bf16 = __bf16;

// ---------------------------------------------------------------------------
// Element types
// ---------------------------------------------------------------------------

template <class T> struct is_element_type : std::false_type {};
template <> struct is_element_type<float> : std::true_type {};
template <> struct is_element_type<bf16> : std::true_type {};
template <> struct is_element_type<std::int32_t> : std::true_type {};
template <> struct is_element_type<std::uint32_t> : std::true_type {};
template <> struct is_element_type<std::int16_t> : std::true_type {};
template <> struct is_element_type<std::int8_t> : std::true_type {};
template <> struct is_element_type<std::uint8_t> : std::true_type {};

// IEEE half (Pallas jnp.float16; Mosaic f16).
using f16 = _Float16;
template <> struct is_element_type<f16> : std::true_type {};

// Narrow element types that C++ has no arithmetic type for: fp8
// (jnp.float8_e4m3fn, jnp.float8_e5m2) and int4 (jnp.int4). They are tags:
// a VmemRef<float8_e4m3fn, 32, 128> is a block of them, and a
// Tile<float8_e4m3fn, M, N> is an opaque PackedTile that only tuda::load,
// tuda::store and tuda::astype accept (TPUs have no fp8 / int4 vector
// arithmetic outside the MXU). Mosaic: f8E4M3FN, f8E5M2, i4.
struct float8_e4m3fn {
  unsigned char bits;
};
struct float8_e5m2 {
  unsigned char bits;
};
struct int4 {
  unsigned char bits;
};
// fp4 (jnp.float4_e2m1fn): Mosaic f4E2M1FN, a nibble like int4.
struct float4_e2m1fn {
  unsigned char bits;
};
template <class T> struct is_packed_element : std::false_type {};
template <> struct is_packed_element<float8_e4m3fn> : std::true_type {};
template <> struct is_packed_element<float8_e5m2> : std::true_type {};
template <> struct is_packed_element<int4> : std::true_type {};
template <> struct is_packed_element<float4_e2m1fn> : std::true_type {};
template <class T>
inline constexpr bool is_packed_element_v = is_packed_element<T>::value;
template <> struct is_element_type<float8_e4m3fn> : std::true_type {};
template <> struct is_element_type<float8_e5m2> : std::true_type {};
template <> struct is_element_type<int4> : std::true_type {};
template <> struct is_element_type<float4_e2m1fn> : std::true_type {};

template <class T>
inline constexpr bool is_element_type_v = is_element_type<T>::value;

// Bits per element (int4 is a nibble).
template <class T>
inline constexpr int element_bits_v =
    (std::is_same<T, int4>::value || std::is_same<T, float4_e2m1fn>::value)
        ? 4
        : 8 * int(sizeof(T));

// Rows per native (8,128) tile after sublane packing: 32-bit -> 8,
// 16-bit -> 16, 8-bit -> 32, 4-bit -> 64.
template <class T>
inline constexpr int sublane_tile_v = hw::kSublanes * (32 / element_bits_v<T>);

// The value of a fp8 / int4 block (see float8_e4m3fn): one handle, like the
// refs, that tpu-opt types as vector<MxN x elem>.
template <class T, int M, int N> struct PackedTile {
  static_assert(is_packed_element_v<T>, "TUDA: PackedTile is for fp8 / int4");
  static constexpr int rows = M;
  static constexpr int cols = N;
  using element_type = T;
  T *ptr;
};

// ---------------------------------------------------------------------------
// Tile
// ---------------------------------------------------------------------------

namespace detail {
#if TUDA_COMPILER_CLANG
// Clang accepts a dependent ext_vector_type size directly in an alias template.
template <class T, int M, int N>
using ext_tile_t = T __attribute__((ext_vector_type(M * N)));
#else
// GCC ignores vector attributes on a dependent alias; go through a typedef.
// Byte size must be a power of two here, which all common block shapes are.
template <class T, int M, int N> struct gcc_tile {
  typedef T type __attribute__((vector_size(sizeof(T) * M * N)));
};
template <class T, int M, int N>
using ext_tile_t = typename gcc_tile<T, M, N>::type;
#endif
// fp8 / int4 tiles are PackedTile handles; everything else a native vector.
template <class T, int M, int N, bool = is_packed_element_v<T>>
struct tile_sel {
  using type = ext_tile_t<T, M, N>;
};
template <class T, int M, int N> struct tile_sel<T, M, N, true> {
  using type = PackedTile<T, M, N>;
};
template <class T, int M, int N>
using tile_t = typename tile_sel<T, M, N>::type;

// Shared shape checks for blocks (VmemRef) and tiles.
template <class T, int M, int N> struct check_block {
  static_assert(is_element_type_v<T>,
                "TUDA: unsupported element type; use float, tuda::bf16, "
                "tuda::f16, int32_t, uint32_t, int16_t, int8_t, uint8_t, "
                "tuda::float8_e4m3fn, tuda::float8_e5m2, tuda::int4 or "
                "tuda::float4_e2m1fn");
  static_assert(M > 0 && N > 0, "TUDA: block dimensions must be positive");
  static_assert(N % hw::kLanes == 0,
                "TUDA: block last dimension must be a multiple of 128 (lanes)");
  static_assert(M % sublane_tile_v<T> == 0,
                "TUDA: block second-to-last dimension must be a multiple of 8 "
                "for 32-bit, 16 for 16-bit, 32 for 8-bit, 64 for 4-bit types "
                "(sublane packing)");
  static_assert(static_cast<long long>(M) * N * sizeof(T) <= hw::kMaxBlockBytes,
                "TUDA: block exceeds TUDA_MAX_BLOCK_BYTES (VMEM budget)");
  static constexpr bool ok = true;
};
// Tiles (register values) may have any positive shape: Mosaic pads a vreg
// that a (4, 64) or (M, 1) value does not fill. Only the element type and
// the size budget are checked.
template <class T, int M, int N> struct check_tile {
  static_assert(is_element_type_v<T>,
                "TUDA: unsupported element type; use float, tuda::bf16, "
                "tuda::f16, int32_t, uint32_t, int16_t, int8_t, uint8_t, "
                "tuda::float8_e4m3fn, tuda::float8_e5m2, tuda::int4 or "
                "tuda::float4_e2m1fn");
  static_assert(M > 0 && N > 0, "TUDA: tile dimensions must be positive");
  static_assert(static_cast<long long>(M) * N * sizeof(T) <= hw::kMaxBlockBytes,
                "TUDA: tile exceeds TUDA_MAX_BLOCK_BYTES (VMEM budget)");
  static constexpr bool ok = true;
};
} // namespace detail

// Tile<T, M, N> is a plain vector type (not a struct), so arithmetic on it is
// native and needs no inlining. The checks fire on first use of the alias.
template <class T, int M, int N,
          bool = detail::check_tile<T, M, N>::ok>
using Tile = detail::tile_t<T, M, N>;

// Recover (element type, element count) from a vector type.
template <class V, class = void> struct vector_traits {
  static constexpr bool is_vector = false;
};
template <class V>
struct vector_traits<V, std::void_t<decltype(std::declval<V &>()[0])>> {
  using element_type =
      std::remove_cv_t<std::remove_reference_t<decltype(std::declval<V &>()[0])>>;
  static constexpr bool is_vector =
      !std::is_pointer<V>::value && !std::is_array<V>::value &&
      !std::is_class<V>::value;
  // sizeof rounds a clang ext_vector_type up to a power of two (a 1536x128
  // tile takes 262144 elements' room), so count the elements themselves.
#if defined(__clang__) && __has_builtin(__builtin_vectorelements)
  static constexpr long long size = [] {
    if constexpr (is_vector)
      return static_cast<long long>(__builtin_vectorelements(V));
    else
      return sizeof(V) / sizeof(element_type);
  }();
#else
  static constexpr long long size = sizeof(V) / sizeof(element_type);
#endif
};

// True iff V is exactly Tile<T, M, N>.
template <class V, class T, int M, int N>
inline constexpr bool is_tile_v = [] {
  if constexpr (vector_traits<V>::is_vector)
    return std::is_same<typename vector_traits<V>::element_type, T>::value &&
           vector_traits<V>::size == static_cast<long long>(M) * N;
  else
    return false;
}();

// ---------------------------------------------------------------------------
// Memory references
// ---------------------------------------------------------------------------
//
// All references are trivially-copyable structs holding one pointer. The
// pointer is only a handle for ClangIR; device code never dereferences it
// (use tuda::load/store, tuda::sload/sstore, tuda::dma_start, ...). tpu-opt
// reads the element type and the shape from the CIR record name, e.g.
// "tuda::VmemRef<float, 1, 1, 128, 128>".

namespace detail {
template <int... D> inline constexpr long long dims_product = (1LL * ... * D);
template <int... D> inline constexpr bool dims_positive = ((D > 0) && ...);

// The I-th dimension of a pack (I counted from the front).
template <int I, int... D> struct nth_dim;
template <int I, int D0, int... D> struct nth_dim<I, D0, D...> {
  static constexpr int value = nth_dim<I - 1, D...>::value;
};
template <int D0, int... D> struct nth_dim<0, D0, D...> {
  static constexpr int value = D0;
};

// Shape rules of a VMEM block: rank >= 2, (8,128)-tileable last two dims.
// A block of one row (second-to-last dim 1) is also accepted: Pallas allows a
// block dim that equals the array's, and splash attention's (1, 1, 128)
// logsumexp rows rely on it. TUDA cannot see the array shape; Mosaic checks
// that the array's dim is 1 too.
// In a block of rank >= 3 the second-to-last dim may also be any divisor of
// the sublane tile (ragged paged attention's (16, 8, 128) bf16 q blocks, whose
// 8 is the whole array's dim, and its (.., 4, 128) kv page buffers); Mosaic
// then picks a smaller memref tiling. Rank-2 blocks keep the full rule.
template <class T, int... D> struct check_vmem_ref {
  static constexpr int rank = sizeof...(D);
  static_assert(rank >= 2,
                "TUDA: VmemRef needs at least two dimensions (rows, lanes)");
  static constexpr int rows_ = nth_dim<(rank >= 2 ? rank - 2 : 0), D..., 1, 1>::value;
  static constexpr bool few_rows_ =
      rows_ == 1 ||
      (rank >= 3 && rows_ > 0 && rows_ < sublane_tile_v<T> &&
       sublane_tile_v<T> % rows_ == 0);
  static constexpr bool ok =
      check_block<T, few_rows_ ? sublane_tile_v<T> : rows_,
                  nth_dim<(rank >= 2 ? rank - 1 : 0), D..., 1, 1>::value>::ok;
  static_assert(dims_positive<D...>, "TUDA: VmemRef dimensions must be positive");
  static_assert(dims_product<D...> * sizeof(T) <= hw::kMaxBlockBytes,
                "TUDA: VmemRef exceeds TUDA_MAX_BLOCK_BYTES (VMEM budget)");
};
} // namespace detail

// A block (window) of an operand, or a scratch buffer, resident in VMEM.
// Rank >= 2; the last two dims follow the (8,128) tiling rules. Pallas:
// a VMEM ref of shape (D...).
template <class T, int... Dims> struct VmemRef {
  static_assert(detail::check_vmem_ref<T, Dims...>::ok, "");
  using element_type = T;
  static constexpr int rank = sizeof...(Dims);
  static constexpr int rows = detail::nth_dim<rank - 2, Dims...>::value;
  static constexpr int cols = detail::nth_dim<rank - 1, Dims...>::value;
  T *ptr;

  template <int Z = 0> inline auto load() const;
  template <int M, int N, class... Idx> inline auto load(Idx... idx) const;
  template <int A, int B, int C, class... Idx> inline auto load(Idx... idx) const;
  template <class V> inline void store(V v) const;
  template <int M, int N, class V, class... Idx>
  inline void store(V v, Idx... idx) const;
  template <int A, int B, int C, class V, class... Idx>
  inline void store(V v, Idx... idx) const;
  template <int M, int N, class V, class Mask, class... Idx>
  inline void store_masked(V v, Mask m, Idx... idx) const;
  template <int A, int B, int C, class V, class Mask, class... Idx>
  inline void store_masked(V v, Mask m, Idx... idx) const;
  template <int... S, class... Off> inline auto slice(Off... off) const;
  template <class... Idx> inline auto at(Idx... idx) const;
  template <int M, int N, class... Idx> inline auto at(Idx... idx) const;
  template <class Idx, int R = rank,
            std::enable_if_t<(R >= 3) && std::is_integral<Idx>::value, int> = 0>
  inline auto operator[](Idx i) const;
};

// A scalar buffer in SMEM (scalar-prefetch operands, SMEM operands and SMEM
// scratch). Elements are 32-bit, or 8-bit integers (Pallas splash attention's
// int8 mask metadata; tuda::sload returns them sign- or zero-extended when
// used as int, Mosaic arith.extsi / extui). SMEM is word-addressed, so the
// size check counts 4 bytes per element.
template <class T, int... Dims> struct SmemRef {
  static_assert(is_element_type_v<T> &&
                    (sizeof(T) == 4 ||
                     (sizeof(T) == 1 && std::is_integral<T>::value)),
                "TUDA: SmemRef element type must be 32-bit (float, int32_t, "
                "uint32_t) or int8_t / uint8_t");
  static_assert(sizeof...(Dims) >= 1 && detail::dims_positive<Dims...>,
                "TUDA: SmemRef needs one or more positive dimensions");
  static_assert(detail::dims_product<Dims...> * 4 <= hw::kMaxSmemBytes,
                "TUDA: SmemRef exceeds TUDA_MAX_SMEM_BYTES");
  using element_type = T;
  static constexpr int rank = sizeof...(Dims);
  static constexpr int size = int(detail::dims_product<Dims...>);
  T *ptr;

  template <class... Idx> inline T load(Idx... idx) const;
  template <class... Idx> inline void store(T v, Idx... idx) const;
  template <class Idx, int R = rank,
            std::enable_if_t<(R == 1) && std::is_integral<Idx>::value, int> = 0>
  inline T operator[](Idx i) const;
};

// A whole operand left where the caller put it (usually HBM); the kernel
// moves data itself with tuda::dma_start / dma_wait / sync_copy. Pallas:
// BlockSpec(memory_space=pl.ANY). No window, no index_map entry.
template <class T, int... Dims> struct AnyRef {
  static_assert(is_element_type_v<T>, "TUDA: unsupported element type");
  static_assert(sizeof...(Dims) >= 1 && detail::dims_positive<Dims...>,
                "TUDA: AnyRef needs one or more positive dimensions");
  using element_type = T;
  static constexpr int rank = sizeof...(Dims);
  T *ptr;

  template <int... S, class... Off> inline auto slice(Off... off) const;
  template <class... Idx> inline auto at(Idx... idx) const;
  template <int M, int N, class... Idx> inline auto at(Idx... idx) const;
  template <class Idx, int R = rank,
            std::enable_if_t<(R >= 2) && std::is_integral<Idx>::value, int> = 0>
  inline auto operator[](Idx i) const;
};

// Same as AnyRef, but pinned to HBM. Pallas: memory_space=pltpu.HBM.
template <class T, int... Dims> struct HbmRef {
  static_assert(is_element_type_v<T>, "TUDA: unsupported element type");
  static_assert(sizeof...(Dims) >= 1 && detail::dims_positive<Dims...>,
                "TUDA: HbmRef needs one or more positive dimensions");
  using element_type = T;
  static constexpr int rank = sizeof...(Dims);
  T *ptr;

  template <int... S, class... Off> inline auto slice(Off... off) const;
  template <class... Idx> inline auto at(Idx... idx) const;
  template <int M, int N, class... Idx> inline auto at(Idx... idx) const;
  template <class Idx, int R = rank,
            std::enable_if_t<(R >= 2) && std::is_integral<Idx>::value, int> = 0>
  inline auto operator[](Idx i) const;
};

// One DMA semaphore (Pallas pltpu.SemaphoreType.DMA): a scratch parameter or
// a tuda::run_scoped buffer.
struct DmaSem {
  int *ptr;
};

// One regular (counting) semaphore (Pallas pltpu.SemaphoreType.REGULAR, or
// the barrier semaphore from tuda::barrier_semaphore()). Mosaic:
// memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>.
struct Sem {
  int *ptr;
};

// An array of DMA semaphores of shape (N...) (Pallas
// pltpu.SemaphoreType.DMA((N,)) or DMA((A, B))); pick one with
// tuda::at(sems, i) on a 1-D array, or tuda::at(sems, i, j) for all indices
// at once (Pallas sems.at[i, j]).
template <int... N> struct DmaSemArray {
  static_assert(sizeof...(N) >= 1 && detail::dims_positive<N...>,
                "TUDA: DmaSemArray sizes must be positive");
  static constexpr int size = (N * ...);
  int *ptr;

  template <class Idx, std::enable_if_t<std::is_integral<Idx>::value, int> = 0>
  inline auto operator[](Idx i) const;
  template <class... Idx> inline auto at(Idx... idx) const;
};

// The same for regular semaphores (Pallas pltpu.SemaphoreType.REGULAR((N,))).
// Mosaic: memref<N... x !tpu.semaphore, #tpu.memory_space<semaphore_mem>>.
template <int... N> struct SemArray {
  static_assert(sizeof...(N) >= 1 && detail::dims_positive<N...>,
                "TUDA: SemArray sizes must be positive");
  static constexpr int size = (N * ...);
  int *ptr;

  template <class Idx, std::enable_if_t<std::is_integral<Idx>::value, int> = 0>
  inline auto operator[](Idx i) const;
  template <class... Idx> inline auto at(Idx... idx) const;
};

// Pallas pltpu.VMEM_SHARED: VMEM shared by the TensorCores of a chip, used as
// scratch and moved by DMA only. Mosaic: #tpu.memory_space<vmem_shared>.
template <class T, int... Dims> struct VmemSharedRef {
  static_assert(is_element_type_v<T>, "TUDA: unsupported element type");
  static_assert(sizeof...(Dims) >= 1 && detail::dims_positive<Dims...>,
                "TUDA: VmemSharedRef needs one or more positive dimensions");
  using element_type = T;
  static constexpr int rank = sizeof...(Dims);
  T *ptr;
};

// Memory-space numbers for tuda::has_memory_space<Space>.
namespace space {
constexpr int vmem = 0, smem = 1, hbm = 3, vmem_shared = 5;
} // namespace space

namespace detail {
template <class R> struct ref_traits {
  static constexpr bool is_ref = false;
};
#define TUDA_REF_TRAITS_(Ref, space_)                                          \
  template <class T, int... D> struct ref_traits<Ref<T, D...>> {               \
    static constexpr bool is_ref = true;                                       \
    static constexpr int space = space_;                                       \
    using element_type = T;                                                    \
    static constexpr int rank = sizeof...(D);                                  \
    using dims = std::integer_sequence<int, D...>;                             \
    template <int... E> using with_dims = Ref<T, E...>;                        \
  };
// Memory spaces: 0 VMEM, 1 SMEM, 2 ANY, 3 HBM, 4 semaphores, 5 VMEM_SHARED.
TUDA_REF_TRAITS_(VmemRef, 0)
TUDA_REF_TRAITS_(SmemRef, 1)
TUDA_REF_TRAITS_(AnyRef, 2)
TUDA_REF_TRAITS_(HbmRef, 3)
TUDA_REF_TRAITS_(VmemSharedRef, 5)
#undef TUDA_REF_TRAITS_
template <int... N> struct ref_traits<DmaSemArray<N...>> {
  static constexpr bool is_ref = true;
  static constexpr int space = 4;
  static constexpr int rank = sizeof...(N);
  using element = DmaSem;
};
template <int... N> struct ref_traits<SemArray<N...>> {
  static constexpr bool is_ref = true;
  static constexpr int space = 4;
  static constexpr int rank = sizeof...(N);
  using element = Sem;
};
template <> struct ref_traits<Sem> {
  static constexpr bool is_ref = true;
  static constexpr int space = 4;
  static constexpr int rank = 0;
};
template <> struct ref_traits<DmaSem> {
  static constexpr bool is_ref = true;
  static constexpr int space = 4;
  static constexpr int rank = 0;
};
} // namespace detail

// Index maps on the parameter type (instead of an "index_map=" string):
//
//   TUDA_KERNEL("grid=4x2", "semantics=parallel,arbitrary")
//   void k(tuda::Window<tuda::VmemRef<float, 8, 128>, tuda::i, 0> x,     // (i, 0)
//          tuda::Window<tuda::VmemRef<float, 8, 128>, 0, tuda::j> y,     // (0, j)
//          tuda::Window<tuda::VmemRef<float, 8, 128>, tuda::p<0>[tuda::i], 0> z);
//
// Window<Ref, Index...> is a windowed operand (Ref is a VmemRef or SmemRef)
// whose block index along each dimension is one of tuda::i / j / k / l (grid
// ids 0..3), a non-negative int, or tuda::p<N>[a] (element a, itself a grid
// id or an int, of scalar-prefetch operand N; Pallas `lambda i, idx: (idx[i],
// 0)`).
//
// An index map that needs arithmetic or a condition is a function instead,
// the only index of the Window:
//
//   TUDA_INDEX_MAP tuda::BlockIndex<2> kv_map(int b, int q, int kv) {
//     return tuda::BlockIndex<2>{q >= kv ? kv : 0, 0};  // lax.select(...)
//   }
//   ... tuda::Window<tuda::VmemRef<float, 128, 128>, &kv_map> k ...
//
// It takes one int per grid dimension, then (optionally) every
// scalar-prefetch operand as the kernel declares it (read them with
// tuda::sload), and returns tuda::BlockIndex<rank>; tpu-opt compiles it into
// the operand's transform_<k>. The compiler checks the number of indices and their kinds; tpu-opt
// checks them against the grid and prefetch= (it reads them from the CIR
// record name, e.g. "tuda::Window<tuda::VmemRef<float, 8, 128>,
// tuda::Axis::i, 0>"). A Window works wherever its Ref does.
enum class Axis : int { i, j, k, l };
inline constexpr Axis i = Axis::i;
inline constexpr Axis j = Axis::j;
inline constexpr Axis k = Axis::k;
inline constexpr Axis l = Axis::l;

namespace detail {
// tuda::p<N>[a] as one integer: N << 20 | code, code 0..3 for i..l and
// 4 + c for the int c. tpu-opt decodes the same layout.
enum class PrefetchAt : long long {};
inline constexpr int kPrefetchShift = 20;

template <class A> constexpr bool valid_index_atom(A a) {
  if constexpr (std::is_same<A, Axis>::value)
    return true;
  else if constexpr (std::is_same<A, PrefetchAt>::value)
    return static_cast<long long>(a) >= 0;
  else if constexpr (std::is_same<A, int>::value)
    return a >= 0;
  else
    return false;
}
} // namespace detail

template <int N> struct PrefetchOperand {
  static_assert(N >= 0, "TUDA: prefetch operand number must be >= 0");
  constexpr detail::PrefetchAt operator[](Axis a) const {
    return detail::PrefetchAt((static_cast<long long>(N)
                               << detail::kPrefetchShift) |
                              static_cast<int>(a));
  }
  constexpr detail::PrefetchAt operator[](int c) const {
    return c < 0 || c >= (1 << detail::kPrefetchShift) - 4
               ? detail::PrefetchAt(-1)
               : detail::PrefetchAt((static_cast<long long>(N)
                                     << detail::kPrefetchShift) |
                                    (c + 4));
  }
};
// tuda::p<N>[a]: element a of scalar-prefetch operand N.
template <int N> inline constexpr PrefetchOperand<N> p{};

// The block index an index-map function returns: one int per block
// dimension, written tuda::BlockIndex<2>{a, b} (GCC rejects a bare {a, b}).
#if TUDA_COMPILER_CLANG
template <int N> using BlockIndex = int __attribute__((ext_vector_type(N)));
#else
namespace detail {
template <int N> struct gcc_block_index {
  static constexpr int bytes = sizeof(int) * (N <= 1 ? 1 : N <= 2 ? 2
                                              : N <= 4 ? 4 : 8);
  typedef int type __attribute__((vector_size(bytes)));
};
} // namespace detail
template <int N>
using BlockIndex = typename detail::gcc_block_index<N>::type;
#endif

namespace detail {
template <class F> struct index_map_fn : std::false_type {};
template <class R, class... Args>
struct index_map_fn<R (*)(Args...)> : std::true_type {
  using result = R;
};
template <auto... Index> struct window_fn_map : std::false_type {};
template <auto F>
struct window_fn_map<F> : index_map_fn<decltype(F)> {};
template <int Rank, auto... Index> constexpr bool window_fn_rank_ok() {
  if constexpr (window_fn_map<Index...>::value)
    return std::is_same<typename window_fn_map<Index...>::result,
                        BlockIndex<Rank>>::value;
  else
    return true;
}
} // namespace detail

template <class Ref, auto... Index> struct Window {
  static_assert(detail::ref_traits<Ref>::is_ref &&
                    (detail::ref_traits<Ref>::space == 0 ||
                     detail::ref_traits<Ref>::space == 1),
                "TUDA: tuda::Window wraps a VmemRef or SmemRef (AnyRef, "
                "HbmRef and semaphores have no window)");
  static constexpr bool function_map = detail::window_fn_map<Index...>::value;
  static_assert(function_map ||
                    sizeof...(Index) == detail::ref_traits<Ref>::rank,
                "TUDA: tuda::Window needs one index per dimension of the block");
  static_assert(detail::window_fn_rank_ok<detail::ref_traits<Ref>::rank,
                                          Index...>(),
                "TUDA: an index-map function must return "
                "tuda::BlockIndex<rank of the block>");
  static_assert(function_map || (detail::valid_index_atom(Index) && ...),
                "TUDA: a tuda::Window index is tuda::i/j/k/l, a non-negative "
                "int, or tuda::p<N>[i|j|k|l|int]; or the Window has one "
                "index, a TUDA_INDEX_MAP function");
  using ref_type = Ref;
  using element_type = typename detail::ref_traits<Ref>::element_type;
  static constexpr int rank = detail::ref_traits<Ref>::rank;
  element_type *ptr;

  template <int Z = 0, int Sp = detail::ref_traits<Ref>::space,
            std::enable_if_t<Sp == 0, int> = 0>
  inline auto load() const;
  template <int M, int N, class... Idx> inline auto load(Idx... idx) const;
  template <int A, int B, int C, class... Idx> inline auto load(Idx... idx) const;
  template <class... Idx, int Sp = detail::ref_traits<Ref>::space,
            std::enable_if_t<Sp == 1, int> = 0>
  inline element_type load(Idx... idx) const;
  template <class V, int Sp = detail::ref_traits<Ref>::space,
            std::enable_if_t<Sp == 0, int> = 0>
  inline void store(V v) const;
  template <class... Idx, int Sp = detail::ref_traits<Ref>::space,
            std::enable_if_t<Sp == 1, int> = 0>
  inline void store(element_type v, Idx... idx) const;
  template <int M, int N, class V, class... Idx>
  inline void store(V v, Idx... idx) const;
  template <int A, int B, int C, class V, class... Idx>
  inline void store(V v, Idx... idx) const;
  template <int M, int N, class V, class Mask, class... Idx>
  inline void store_masked(V v, Mask m, Idx... idx) const;
  template <int A, int B, int C, class V, class Mask, class... Idx>
  inline void store_masked(V v, Mask m, Idx... idx) const;
  template <int... S, class... Off> inline auto slice(Off... off) const;
  template <class... Idx> inline auto at(Idx... idx) const;
  template <int M, int N, class... Idx> inline auto at(Idx... idx) const;
  template <class Idx, int Sp = detail::ref_traits<Ref>::space, int R = rank,
            std::enable_if_t<Sp == 1 && R == 1 && std::is_integral<Idx>::value,
                             int> = 0>
  inline element_type operator[](Idx i) const;
  template <class Idx, int Sp = detail::ref_traits<Ref>::space, int R = rank,
            std::enable_if_t<Sp == 0 && R >= 3 && std::is_integral<Idx>::value,
                             int> = 0>
  inline auto operator[](Idx i) const;
};

namespace detail {
template <class Ref, auto... M>
struct ref_traits<Window<Ref, M...>> : ref_traits<Ref> {};
} // namespace detail

static_assert(std::is_trivially_copyable<VmemRef<float, 8, 128>>::value &&
                  sizeof(VmemRef<float, 8, 128>) == sizeof(void *),
              "VmemRef must stay a single trivially-copyable pointer");
static_assert(std::is_trivially_copyable<SmemRef<std::int32_t, 1>>::value &&
                  sizeof(SmemRef<std::int32_t, 1>) == sizeof(void *),
              "SmemRef must stay a single trivially-copyable pointer");
static_assert(sizeof(Window<VmemRef<float, 8, 128>, i, 0>) == sizeof(void *),
              "Window must stay a single trivially-copyable pointer");

} // namespace tuda

#endif // TUDA_TYPES_H
