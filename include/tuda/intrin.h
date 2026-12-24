// TUDA frontend: device intrinsics.
//
// Every intrinsic is a function template that is *declared, never defined* in
// device mode and carries __attribute__((annotate("tpu_op:<name>"))). In CIR a
// use becomes a cir.call to a declaration-only cir.func whose annotations list
// holds #cir.annotation<"tpu_op:<name>">; tpu-opt rewrites the call to Mosaic.
// ClangIR has no inliner; tpu-opt's pass 1 inlines ordinary helpers (and
// lambdas, as in tuda::run_scoped below) until only calls to these annotated
// declarations remain.
//
// With TUDA_HOST_COMPILE every intrinsic gets a body that fails a static_assert
// when instantiated, i.e. when host code calls it.
#ifndef TUDA_INTRIN_H
#define TUDA_INTRIN_H

#include "tuda/types.h"

#include <tuple>

#if TUDA_DEVICE_COMPILE
#define TUDA_INTRIN_BODY(name, dep) ;
#elif defined(__TUDA_HOST__) && !defined(TUDA_HOST_COMPILE)
#define TUDA_INTRIN_BODY(name, dep)                                            \
  { __builtin_trap(); }
#else
#define TUDA_INTRIN_BODY(name, dep)                                            \
  {                                                                            \
    static_assert(::tuda::detail::always_false<dep>::value,                    \
                  "TUDA: tuda::" name " is a device intrinsic; it cannot be "  \
                  "called in a host compile (TUDA_HOST_COMPILE). Kernels are " \
                  "compiled with clang -fclangir -emit-cir and launched "      \
                  "through the runtime.");                                     \
    __builtin_unreachable();                                                   \
  }
#endif

namespace tuda {
namespace detail {
template <class...> struct always_false : std::false_type {};
template <int D> using int_c = std::integral_constant<int, D>;

template <class R> struct is_block_ref : std::bool_constant<ref_traits<R>::is_ref> {};

template <class Ref, bool = ref_traits<Ref>::is_ref> struct scoped_space_ok
    : std::false_type {};
template <class Ref>
struct scoped_space_ok<Ref, true>
    : std::bool_constant<ref_traits<Ref>::space <= 1 ||
                         ref_traits<Ref>::space == 4> {};

template <class Ref> struct is_mapped_block : std::false_type {};
template <class Ref, auto... M>
struct is_mapped_block<Window<Ref, M...>> : std::true_type {};

template <class Ref> struct check_scoped_ref {
  static_assert(!is_mapped_block<Ref>::value,
                "TUDA: a run_scoped / scoped_alloc buffer has no index map; "
                "use the plain VmemRef / SmemRef");
  static_assert(scoped_space_ok<Ref>::value,
                "TUDA: run_scoped / scoped_alloc buffers must be "
                "tuda::VmemRef, tuda::SmemRef, tuda::DmaSem, "
                "tuda::DmaSemArray, tuda::Sem or tuda::SemArray");
  using type = Ref;
};

template <class T, int A, int B, int C, bool = (A > 0 && B > 0 && C > 0)>
struct tile3 {};
template <class T, int A, int B, int C> struct tile3<T, A, B, C, true> {
  using type = Tile<T, A * B, C>;
};
template <int D> struct check_grid_dim {
  static_assert(D >= 0 && D < 4, "TUDA: grid dimension must be 0..3");
  using type = int;
};

// Result type of matmul<M, K, N>(a, b, acc); the static_asserts give readable
// diagnostics instead of an overload-resolution failure.
template <int M, int K, int N, class A, class B, class C, bool NT = false,
          bool TN = false>
struct matmul_check {
  using T = typename vector_traits<A>::element_type;
  using U = typename vector_traits<B>::element_type;
  static constexpr bool fp_v = std::is_floating_point<T>::value ||
                               std::is_same<T, bf16>::value;
  using Acc = std::conditional_t<fp_v, float, std::int32_t>;
  static_assert(vector_traits<A>::is_vector && vector_traits<B>::is_vector &&
                    vector_traits<C>::is_vector,
                "TUDA: matmul operands must be tuda::Tile values");
  static_assert(std::is_same<T, float>::value || std::is_same<T, bf16>::value ||
                    std::is_same<T, std::int8_t>::value,
                "TUDA: matmul operands must be float, bf16 or int8");
  // The operands may differ between f32 and bf16 (Pallas: an f32 q against
  // bf16 pages, preferred_element_type=f32); int8 only meets int8.
  static_assert(std::is_same<T, U>::value ||
                    (fp_v && (std::is_same<U, float>::value ||
                              std::is_same<U, bf16>::value)),
                "TUDA: matmul rhs must have lhs' element type (or the other "
                "of float / bf16)");
  static_assert(TN ? is_tile_v<A, T, K, M> : is_tile_v<A, T, M, K>,
                "TUDA: matmul shape mismatch: lhs must be Tile<T, M, K> "
                "(matmul_tn: Tile<T, K, M>)");
  static_assert(NT ? is_tile_v<B, U, N, K> : is_tile_v<B, U, K, N>,
                "TUDA: matmul shape mismatch: rhs must be Tile<T, K, N> "
                "(matmul_nt: Tile<T, N, K>)");
  static_assert(is_tile_v<C, Acc, M, N>,
                "TUDA: matmul shape mismatch: acc must be Tile<Acc, M, N> "
                "(Acc = float for float/bf16, int32_t for int8)");
  // Any M, K, N: Mosaic pads a tile that is not a multiple of (8, 128).
  using type = C;
};
template <class Ref> struct vmem_ref_check {
  static_assert(ref_traits<Ref>::is_ref && ref_traits<Ref>::space == 0,
                "TUDA: expected a tuda::VmemRef");
  using T = typename ref_traits<Ref>::element_type;
};

// Whole-block load/store of an N-D VmemRef: every dim but the last two must
// be 1; the Tile is the last two dims.
template <class T, int... D> struct whole_block {
  static constexpr int rank = sizeof...(D);
  static constexpr int M = nth_dim<rank - 2, D...>::value;
  static constexpr int N = nth_dim<rank - 1, D...>::value;
  static_assert(dims_product<D...> == static_cast<long long>(M) * N,
                "TUDA: tuda::load/store(ref) of a VmemRef with more than two "
                "dims needs every leading dim to be 1; use "
                "tuda::load<M, N>(ref, i0, i1, ...) to pick a window");
  using tile = Tile<T, M, N>;
};

template <class Ref, class... Idx> struct check_indices {
  static_assert(sizeof...(Idx) == ref_traits<Ref>::rank,
                "TUDA: give one index per dimension of the ref");
  static_assert((std::is_integral<Idx>::value && ...),
                "TUDA: indices must be integers");
  using type = void;
};

template <class Ref, int... Sizes> struct slice_result {
  static_assert(ref_traits<Ref>::is_ref && ref_traits<Ref>::space != 4,
                "TUDA: tuda::slice takes a VmemRef/SmemRef/AnyRef/HbmRef");
  static_assert(sizeof...(Sizes) == ref_traits<Ref>::rank,
                "TUDA: tuda::slice<Sizes...> needs one size per dimension");
  using type = typename ref_traits<Ref>::template with_dims<Sizes...>;
};

template <class S> struct sem_check {
  static_assert(std::is_same<S, Sem>::value,
                "TUDA: semaphore_signal / semaphore_wait take a tuda::Sem");
  using type = void;
};

// tuda::at<D...>(ref, i, off...): ref[i, off0:off0+D0, ...]. On a
// semaphore array, tuda::at(sems, i, j, ...) with one index per dimension
// picks one semaphore (Pallas sems.at[i, j]).
template <class Ref, bool = (ref_traits<Ref>::space == 4)>
struct sem_element {};
template <class Ref> struct sem_element<Ref, true> {
  using type = typename ref_traits<Ref>::element;
};
template <class Ref, int... D>
struct at_window_result_ {
  using type = typename ref_traits<Ref>::template with_dims<D...>;
};
template <class Ref> struct at_window_result_<Ref> {
  using type = typename sem_element<Ref>::type;
};
template <class Ref, int... D> struct at_window_result {
  static constexpr bool sem_ = ref_traits<Ref>::is_ref &&
                               ref_traits<Ref>::space == 4 &&
                               sizeof...(D) == 0;
  static_assert(ref_traits<Ref>::is_ref &&
                    (ref_traits<Ref>::space != 4 || sizeof...(D) == 0),
                "TUDA: tuda::at<D...> takes a VmemRef/SmemRef/AnyRef/HbmRef; "
                "a semaphore array takes tuda::at(sems, i, j, ...)");
  static_assert(sem_ || sizeof...(D) + 1 == ref_traits<Ref>::rank,
                "TUDA: tuda::at<D...>(ref, i, off...) needs one size and one "
                "offset per dimension after the first");
  using type = typename at_window_result_<Ref, D...>::type;
};

// tuda::at(ref, i): drop the leading dimension.
template <class Ref> struct at_result;
template <template <class, int...> class R, class T, int D0, int... D>
struct at_result<R<T, D0, D...>> {
  static_assert(sizeof...(D) >= 1, "TUDA: tuda::at needs a ref of rank >= 2");
  using type = R<T, D...>;
};
template <class Ref, auto... M>
struct at_result<Window<Ref, M...>> : at_result<Ref> {};
template <int N> struct at_result<DmaSemArray<N>> {
  using type = DmaSem;
};
template <int N0, int N1, int... N> struct at_result<DmaSemArray<N0, N1, N...>> {
  using type = DmaSemArray<N1, N...>;
};
template <int N> struct at_result<SemArray<N>> {
  using type = Sem;
};
template <int N0, int N1, int... N> struct at_result<SemArray<N0, N1, N...>> {
  using type = SemArray<N1, N...>;
};

template <class Src, class Dst> struct dma_check {
  static_assert(ref_traits<Src>::is_ref && ref_traits<Dst>::is_ref &&
                    ref_traits<Src>::space != 4 && ref_traits<Dst>::space != 4,
                "TUDA: DMA source and target must be memory refs");
  static_assert(std::is_same<typename ref_traits<Src>::element_type,
                             typename ref_traits<Dst>::element_type>::value &&
                    std::is_same<typename ref_traits<Src>::dims,
                                 typename ref_traits<Dst>::dims>::value,
                "TUDA: DMA source and target must have the same element type "
                "and shape (use tuda::slice / tuda::at to pick a window)");
  using type = void;
};
// tuda::ref_reshape<D...>(ref): the same VMEM bytes as a ref of shape D.
template <class Ref, int... D> struct ref_reshape_result {
  static_assert(ref_traits<Ref>::is_ref && ref_traits<Ref>::space == 0,
                "TUDA: tuda::ref_reshape takes a VmemRef");
  template <class> struct count;
  template <int... E> struct count<std::integer_sequence<int, E...>> {
    static constexpr long long value = dims_product<E...>;
  };
  static_assert(count<typename ref_traits<Ref>::dims>::value ==
                    dims_product<D...>,
                "TUDA: tuda::ref_reshape must keep the number of elements");
  using type = typename ref_traits<Ref>::template with_dims<D...>;
};

// tuda::ref_bitcast<U>(VmemRef<T, M, N>): the same bytes read as U; the
// row count scales by sizeof(T) / sizeof(U) (Mosaic packs along rows).
template <class U, class Ref> struct ref_bitcast_result;
template <class U, class T, int M, int N>
struct ref_bitcast_result<U, VmemRef<T, M, N>> {
  static_assert(M * sizeof(T) % sizeof(U) == 0,
                "TUDA: tuda::ref_bitcast: rows * sizeof(T) must be a "
                "multiple of sizeof(U)");
  using type = VmemRef<U, static_cast<int>(M * sizeof(T) / sizeof(U)), N>;
};

template <class U, class V> struct tile_bitcast_check {
  using T = typename vector_traits<V>::element_type;
  static_assert(sizeof(T) == sizeof(U),
                "TUDA: tuda::bitcast needs element types of the same width");
  using type = void;
};
} // namespace detail

// Packed element codes for pack_elementwise / unpack_elementwise.
namespace detail {
template <class P> struct packed_code {
  static_assert(::tuda::detail::always_false<P>::value,
                "TUDA: packed type must be tuda::bf16, int8_t or int16_t");
};
template <> struct packed_code<bf16> { static constexpr int value = 1; };
template <> struct packed_code<std::int8_t> {
  static constexpr int value = 2;
};
template <> struct packed_code<std::int16_t> {
  static constexpr int value = 3;
};
} // namespace detail

namespace intrin {

// Tile<T,M,N> load(VmemRef<T,...,M,N>): read the whole block (leading dims
// must be 1). Mosaic: vector.load %ref[%c0, ...] (+ vector.shape_cast to
// vector<MxN> for rank > 2, as Pallas does for ref[0, 0]).
template <class T, int... D>
TUDA_ANNOTATE("tpu_op:load")
typename detail::whole_block<T, D...>::tile load(VmemRef<T, D...> /*ref*/)
    TUDA_INTRIN_BODY("load", detail::always_false<T>)

// Tile<T,M,N> load<M,N>(ref, i0, ..., i_{r-1}): the window of shape
// (1, ..., 1, M, N) at element offsets (i0, ..., i_{r-1}); offsets may be
// runtime values (Pallas: x_ref[i, pl.ds(s, M), :]).
// Mosaic: vector.load %ref[...] (+ vector.shape_cast for rank > 2).
template <int M, int N, class Ref, class... Idx,
          class = typename detail::check_indices<Ref, Idx...>::type>
TUDA_ANNOTATE("tpu_op:load")
Tile<typename detail::vmem_ref_check<Ref>::T, M, N> load(Ref /*ref*/,
                                                         Idx... /*idx*/)
    TUDA_INTRIN_BODY("load", Ref)

// Tile<T,A*B,C> load<A,B,C>(ref, i0, ..., i_{r-1}): the same for a 3-D window
// (1, ..., 1, A, B, C); the Tile keeps the 3-D shape (A, B, C) until a
// tuda::reshape<M, N> (Pallas: buf[slot] of a (2, A, B, C) buffer, then
// .reshape(-1, C)). Mosaic: vector.load + vector.shape_cast to vector<AxBxC>.
template <int A, int B, int C, class Ref, class... Idx,
          class = typename detail::check_indices<Ref, Idx...>::type>
TUDA_ANNOTATE("tpu_op:load")
Tile<typename detail::vmem_ref_check<Ref>::T, A * B, C> load(Ref /*ref*/,
                                                             Idx... /*idx*/)
    TUDA_INTRIN_BODY("load", Ref)

// Tile<T,M,N> strided_load<M, N, SM, SN>(ref, r, c): rows r, r + SM, ...
// and columns c, c + SN, ... of a 2-D VmemRef (Pallas: ref[r::SM, :]).
// Mosaic: tpu.strided_load {strides = [SM, SN]}.
template <int M, int N, int SM, int SN, class Ref, class... Idx,
          class = typename detail::check_indices<Ref, Idx...>::type>
TUDA_ANNOTATE("tpu_op:strided_load")
Tile<typename detail::vmem_ref_check<Ref>::T, M, N> strided_load(Ref /*ref*/,
                                                                 Idx... /*idx*/)
    TUDA_INTRIN_BODY("strided_load", Ref)

// strided_store<M, N, SM, SN>(ref, tile, r, c): write `tile` to rows r,
// r + SM, ... and columns c, c + SN, ... of a 2-D VmemRef (Pallas:
// ref[pl.ds(r, M, stride=SM), :] = v). Mosaic: tpu.strided_store.
template <int M, int N, int SM, int SN, class Ref, class... Idx,
          class = typename detail::check_indices<Ref, Idx...>::type>
TUDA_ANNOTATE("tpu_op:strided_store")
void strided_store(Ref /*ref*/,
                   Tile<typename detail::vmem_ref_check<Ref>::T, M, N> /*value*/,
                   Idx... /*idx*/)
    TUDA_INTRIN_BODY("strided_store", Ref)

// Tile<U,M,N> bitcast<U, M, N>(Tile<T,M,N>): the same bits as U, T and U of
// one width (Pallas: pltpu.bitcast(x, jnp.float32)). Mosaic: tpu.bitcast.
template <class U, int M, int N, class V,
          class = typename detail::tile_bitcast_check<U, V>::type>
TUDA_ANNOTATE("tpu_op:bitcast")
Tile<U, M, N> bitcast(V /*x*/)
    TUDA_INTRIN_BODY("bitcast", V)
// bitcast<U>(x): the same without the shape, which x's own gives (for
// helpers that work on Tiles of any shape).
template <class U, class V,
          class = typename detail::tile_bitcast_check<U, V>::type>
TUDA_ANNOTATE("tpu_op:bitcast")
Tile<U, 1, vector_traits<V>::size> bitcast(V /*x*/)
    TUDA_INTRIN_BODY("bitcast", V)

// The ref seen with another shape or element type (Pallas: ref.reshape(...),
// ref.bitcast(jnp.uint32)). Mosaic: tpu.memref_reshape / tpu.memref_bitcast.
template <int... D, class Ref>
TUDA_ANNOTATE("tpu_op:ref_reshape")
typename detail::ref_reshape_result<Ref, D...>::type ref_reshape(Ref /*ref*/)
    TUDA_INTRIN_BODY("ref_reshape", Ref)
template <class U, class Ref>
TUDA_ANNOTATE("tpu_op:ref_bitcast")
typename detail::ref_bitcast_result<U, Ref>::type ref_bitcast(Ref /*ref*/)
    TUDA_INTRIN_BODY("ref_bitcast", Ref)

// void store(VmemRef<T,...,M,N>, Tile<T,M,N>): write the whole block.
// Mosaic: tpu.vector_store (what Pallas emits for `ref[...] = v`).
template <class T, int... D>
TUDA_ANNOTATE("tpu_op:store")
void store(VmemRef<T, D...> /*ref*/,
           typename detail::whole_block<T, D...>::tile /*value*/)
    TUDA_INTRIN_BODY("store", detail::always_false<T>)

// The same for a tuda::Window (a VmemRef with its index map on the type).
template <class T, int... D, auto... Map>
TUDA_ANNOTATE("tpu_op:load")
typename detail::whole_block<T, D...>::tile
load(Window<VmemRef<T, D...>, Map...> /*ref*/)
    TUDA_INTRIN_BODY("load", detail::always_false<T>)
template <class T, int... D, auto... Map>
TUDA_ANNOTATE("tpu_op:store")
void store(Window<VmemRef<T, D...>, Map...> /*ref*/,
           typename detail::whole_block<T, D...>::tile /*value*/)
    TUDA_INTRIN_BODY("store", detail::always_false<T>)

// store<M,N>(ref, tile, i0, ..., i_{r-1}): write the (1,...,1,M,N) window at
// the given offsets (Pallas: o_ref[pl.ds(s, M), :] = v).
template <int M, int N, class Ref, class... Idx,
          class = typename detail::check_indices<Ref, Idx...>::type>
TUDA_ANNOTATE("tpu_op:store")
void store(Ref /*ref*/, Tile<typename detail::vmem_ref_check<Ref>::T, M, N> /*value*/,
           Idx... /*idx*/)
    TUDA_INTRIN_BODY("store", Ref)

// store<A,B,C>(ref, tile, i0, ..., i_{r-1}): write a 3-D Tile (from
// tuda::load<A, B, C>, iota<A, B, C, D> or reshape<A, B, C>) to the
// (1, ..., 1, A, B, C) window at the given offsets.
template <int A, int B, int C, class Ref, class... Idx,
          class = typename detail::check_indices<Ref, Idx...>::type>
TUDA_ANNOTATE("tpu_op:store")
void store(Ref /*ref*/,
           Tile<typename detail::vmem_ref_check<Ref>::T, A * B, C> /*value*/,
           Idx... /*idx*/)
    TUDA_INTRIN_BODY("store", Ref)

// Masked stores: only the elements where `mask` is true (nonzero) are written
// (Pallas: pltpu.store(ref, v, mask=m)). `mask` is a Tile comparison result
// (e.g. `iota < 64`). Mosaic: tpu.vector_store ... masked %mask.
template <int M, int N, class Ref, class V, class Mask, class... Idx,
          class = typename detail::check_indices<Ref, Idx...>::type>
TUDA_ANNOTATE("tpu_op:store_masked")
void store_masked(Ref /*ref*/, V /*value*/, Mask /*mask*/, Idx... /*idx*/)
    TUDA_INTRIN_BODY("store_masked", Ref)

// The same for a 3-D Tile (store_masked<A, B, C>).
template <int A, int B, int C, class Ref, class V, class Mask, class... Idx,
          class = typename detail::check_indices<Ref, Idx...>::type>
TUDA_ANNOTATE("tpu_op:store_masked")
void store_masked(Ref /*ref*/, V /*value*/, Mask /*mask*/, Idx... /*idx*/)
    TUDA_INTRIN_BODY("store_masked", Ref)

// Scalar SMEM access (Pallas: s = idx_ref[i]; cnt_ref[0] = s).
// Mosaic: memref.load / memref.store with index operands.
template <class T, int... D, class... Idx,
          class = typename detail::check_indices<SmemRef<T, D...>, Idx...>::type>
TUDA_ANNOTATE("tpu_op:sload")
T sload(SmemRef<T, D...> /*ref*/, Idx... /*idx*/)
    TUDA_INTRIN_BODY("sload", detail::always_false<T>)
template <class T, int... D, class... Idx,
          class = typename detail::check_indices<SmemRef<T, D...>, Idx...>::type>
TUDA_ANNOTATE("tpu_op:sstore")
void sstore(SmemRef<T, D...> /*ref*/, T /*value*/, Idx... /*idx*/)
    TUDA_INTRIN_BODY("sstore", detail::always_false<T>)
template <class T, int... D, auto... Map, class... Idx,
          class = typename detail::check_indices<SmemRef<T, D...>, Idx...>::type>
TUDA_ANNOTATE("tpu_op:sload")
T sload(Window<SmemRef<T, D...>, Map...> /*ref*/, Idx... /*idx*/)
    TUDA_INTRIN_BODY("sload", detail::always_false<T>)
template <class T, int... D, auto... Map, class... Idx,
          class = typename detail::check_indices<SmemRef<T, D...>, Idx...>::type>
TUDA_ANNOTATE("tpu_op:sstore")
void sstore(Window<SmemRef<T, D...>, Map...> /*ref*/, T /*value*/, Idx... /*idx*/)
    TUDA_INTRIN_BODY("sstore", detail::always_false<T>)

// Tile<T,M,N> filled with `value` (Pallas: jnp.full / jnp.zeros).
// Prefer this to `Tile<T,M,N> t{}` or `t = 0.0f`: ClangIR folds a constant
// splat initializer into a #cir.const_vector with all M*N elements spelled
// out, while full<>() stays one call. Mosaic: arith.constant dense<value>
// (constant value) or vector.broadcast.
template <class T, int M, int N>
TUDA_ANNOTATE("tpu_op:full")
Tile<T, M, N> full(T /*value*/)
    TUDA_INTRIN_BODY("full", detail::always_false<T>)

// A 3-D Tile filled with `value` (full<T, A, B, C>; used against 3-D Tiles).
template <class T, int A, int B, int C>
TUDA_ANNOTATE("tpu_op:full")
Tile<T, A * B, C> full(T /*value*/)
    TUDA_INTRIN_BODY("full", detail::always_false<T>)

// Tile<int32_t,M,N> whose element (r, c) is r (D = 0) or c (D = 1)
// (Pallas: jax.lax.broadcasted_iota(jnp.int32, (M, N), D)).
// Mosaic: tpu.iota {dimensions = [D]}.
template <int M, int N, int D>
TUDA_ANNOTATE("tpu_op:iota")
Tile<std::int32_t, M, N> iota()
    TUDA_INTRIN_BODY("iota", detail::int_c<D>)

// The 3-D iota<A, B, C, D> (Pallas: broadcasted_iota(int32, (A, B, C), D)).
// The return type goes through tile3 so that the 2-D iota<M, N, D> call
// (whose D would land in C here) drops this overload instead of failing.
template <int A, int B, int C, int D>
TUDA_ANNOTATE("tpu_op:iota")
typename ::tuda::detail::tile3<std::int32_t, A, B, C>::type iota()
    TUDA_INTRIN_BODY("iota", detail::int_c<D>)

// Row reductions, broadcast back to the tile's shape: element (r, c) of the
// result is max / sum over row r (Pallas: jnp.max(x, axis=1)[:, None] used
// against an (M, N) array). Mosaic: vector.multi_reduction <maximumf|add>
// [1] + vector.shape_cast to vector<Mx1> + vector.broadcast to vector<MxN>.
template <int M, int N, class V>
TUDA_ANNOTATE("tpu_op:row_max")
V row_max(V /*x*/)
    TUDA_INTRIN_BODY("row_max", V)
template <int M, int N, class V>
TUDA_ANNOTATE("tpu_op:row_sum")
V row_sum(V /*x*/)
    TUDA_INTRIN_BODY("row_sum", V)

// The same reductions kept as an (M, 1) column (Pallas: x.max(axis=-1)[:,
// None] used against arrays of two widths). Mosaic: vector.multi_reduction
// + vector.shape_cast to vector<Mx1>; tuda::broadcast widens it.
template <int M, int N, class V>
TUDA_ANNOTATE("tpu_op:row_max")
Tile<typename vector_traits<V>::element_type, M, 1> row_max_col(V /*x*/)
    TUDA_INTRIN_BODY("row_max", V)
template <int M, int N, class V>
TUDA_ANNOTATE("tpu_op:row_sum")
Tile<typename vector_traits<V>::element_type, M, 1> row_sum_col(V /*x*/)
    TUDA_INTRIN_BODY("row_sum", V)

// Tile<T,M,N> from a Tile<T,SM,SN> row (SM == 1) or column (SN == 1),
// repeated along the unit dimension (Pallas: a (1, N) or (M, 1) array used
// against an (M, N) one, jnp.broadcast_to). Mosaic: vector.broadcast.
template <int M, int N, int SM, int SN, class V,
          class = std::enable_if_t<(SM == 1 || SM == M) && (SN == 1 || SN == N)>>
TUDA_ANNOTATE("tpu_op:broadcast")
Tile<typename vector_traits<V>::element_type, M, N> broadcast(V /*x*/)
    TUDA_INTRIN_BODY("broadcast", V)

// 3-D form: a Tile<T,A,B,C> from a Tile<T,SA,SB,SC> with each source dim
// 1 or equal (Pallas jnp.broadcast_to on a (1, B, C) array, e.g. x[None]
// reshaped with tuda::reshape<1, B, C>). Mosaic: vector.broadcast.
template <int A, int B, int C, int SA, int SB, int SC, class V,
          class = std::enable_if_t<(SA == 1 || SA == A) && (SB == 1 || SB == B) &&
                                   (SC == 1 || SC == C)>>
TUDA_ANNOTATE("tpu_op:broadcast")
typename detail::tile3<typename vector_traits<V>::element_type, A, B, C>::type
broadcast(V /*x*/) TUDA_INTRIN_BODY("broadcast", V)

// Tile<T,N,M> from a Tile<T,M,N>: element (c, r) is x's (r, c) (Pallas:
// x.T / jnp.transpose). Mosaic: tpu.transpose x, [1, 0].
template <int M, int N, class V>
TUDA_ANNOTATE("tpu_op:transpose")
Tile<typename vector_traits<V>::element_type, N, M> transpose(V /*x*/)
    TUDA_INTRIN_BODY("transpose", V)

// 3-D transpose: x is a Tile<T,A,B,C>; the result's dim i is x's dim Pi
// (Pallas jnp.transpose(x, (P0, P1, P2))). Mosaic: tpu.transpose.
template <int P0, int P1, int P2, int A, int B, int C, class V,
          class = std::enable_if_t<(P0 + P1 + P2 == 3) && (P0 * P1 * P2 == 0) &&
                                   P0 != P1 && P1 != P2 && P0 != P2 &&
                                   P0 >= 0 && P1 >= 0 && P2 >= 0>>
TUDA_ANNOTATE("tpu_op:transpose")
typename detail::tile3<typename vector_traits<V>::element_type,
                       detail::nth_dim<P0, A, B, C>::value,
                       detail::nth_dim<P1, A, B, C>::value,
                       detail::nth_dim<P2, A, B, C>::value>::type
transpose(V /*x*/) TUDA_INTRIN_BODY("transpose", V)

// Tile<T,M2,N2> from a Tile<T,M,N> with the same elements in row-major order
// (Pallas: x.reshape(M2, N2), e.g. a (1, N) row as an (N, 1) column).
// Mosaic: vector.shape_cast.
template <int M2, int N2, int M, int N, class V,
          class = std::enable_if_t<M2 * N2 == M * N>>
TUDA_ANNOTATE("tpu_op:reshape")
Tile<typename vector_traits<V>::element_type, M2, N2> reshape(V /*x*/)
    TUDA_INTRIN_BODY("reshape", V)

// Tile<T,M2,N2> from a Tile of any shape with M2 * N2 elements, e.g. the
// 3-D Tile of tuda::load<A, B, C> (Pallas: x.reshape(-1, C)).
template <int M2, int N2, class V,
          class = std::enable_if_t<vector_traits<V>::size == M2 * N2>>
TUDA_ANNOTATE("tpu_op:reshape")
Tile<typename vector_traits<V>::element_type, M2, N2> reshape(V /*x*/)
    TUDA_INTRIN_BODY("reshape", V)

// Tile<T,A*B,C> holding x's elements as an (A, B, C) array (Pallas:
// x.reshape(A, B, C)); store it with store<A, B, C>. Mosaic:
// vector.shape_cast.
template <int A, int B, int C, class V,
          class = std::enable_if_t<vector_traits<V>::size == A * B * C>>
TUDA_ANNOTATE("tpu_op:reshape")
Tile<typename vector_traits<V>::element_type, A * B, C> reshape(V /*x*/)
    TUDA_INTRIN_BODY("reshape", V)

// Index of the current grid point along dimension D (0..2).
// Mosaic: the D-th leading i32 argument of the kernel function.
template <int D>
TUDA_ANNOTATE("tpu_op:program_id")
typename detail::check_grid_dim<D>::type program_id()
    TUDA_INTRIN_BODY("program_id", detail::int_c<D>)

// Grid extent along dimension D. Mosaic: arith.constant from "grid=".
template <int D>
TUDA_ANNOTATE("tpu_op:num_programs")
typename detail::check_grid_dim<D>::type num_programs()
    TUDA_INTRIN_BODY("num_programs", detail::int_c<D>)

// acc + a @ b with a: Tile<T,M,K>, b: Tile<T,K,N>, acc: Tile<Acc,M,N>.
// M, K, N must be given explicitly (a flat Tile does not carry its 2-D shape);
// they are the first three template arguments of the mangled callee name.
// Mosaic: tpu.matmul.
template <int M, int K, int N, class A, class B, class C>
TUDA_ANNOTATE("tpu_op:matmul")
typename detail::matmul_check<M, K, N, A, B, C>::type matmul(A /*a*/, B /*b*/, C /*acc*/)
    TUDA_INTRIN_BODY("matmul", A)

// acc + a @ b^T with a: Tile<T,M,K>, b: Tile<T,N,K> (Pallas:
// lax.dot_general(a, b, (((1,), (1,)), ((), ())))). Mosaic: tpu.matmul with
// rhs contracting dim 1.
template <int M, int K, int N, class A, class B, class C>
TUDA_ANNOTATE("tpu_op:matmul_nt")
typename detail::matmul_check<M, K, N, A, B, C, true>::type
matmul_nt(A /*a*/, B /*b*/, C /*acc*/)
    TUDA_INTRIN_BODY("matmul_nt", A)

// acc + a^T @ b with a: Tile<T,K,M>, b: Tile<T,K,N> (Pallas:
// lax.dot_general(a, b, (((0,), (0,)), ((), ())))). Mosaic: tpu.matmul with
// lhs contracting dim 0.
template <int M, int K, int N, class A, class B, class C>
TUDA_ANNOTATE("tpu_op:matmul_tn")
typename detail::matmul_check<M, K, N, A, B, C, false, true>::type
matmul_tn(A /*a*/, B /*b*/, C /*acc*/)
    TUDA_INTRIN_BODY("matmul_tn", A)

// Batched acc + a @ b with a: Tile<T,B,M,K>, b: Tile<T,B,K,N>,
// acc: Tile<Acc,B,M,N> (3-D Tiles; Pallas lax.dot_general(a, b,
// (((2,), (1,)), ((0,), (0,))))). Mosaic: tpu.matmul with batch dim 0.
template <int B, int M, int K, int N, class A, class Bv, class C,
          class = std::enable_if_t<std::is_same<
              Bv, typename detail::tile3<typename vector_traits<Bv>::element_type,
                                         B, K, N>::type>::value>>
TUDA_ANNOTATE("tpu_op:matmul_batched")
typename detail::matmul_check<B * M, K, N, A,
                              typename detail::tile3<
                                  typename vector_traits<Bv>::element_type, 1,
                                  K, N>::type,
                              C>::type
matmul_batched(A /*a*/, Bv /*b*/, C /*acc*/)
    TUDA_INTRIN_BODY("matmul_batched", A)

// matmul at full f32 precision (jnp.dot(..., precision=HIGHEST)): Mosaic
// tpu.matmul with precision = fp32.
template <int M, int K, int N, class A, class B, class C>
TUDA_ANNOTATE("tpu_op:matmul_highest")
typename detail::matmul_check<M, K, N, A, B, C>::type
matmul_highest(A /*a*/, B /*b*/, C /*acc*/)
    TUDA_INTRIN_BODY("matmul_highest", A)

// A fresh scratch buffer that lives until the end of the enclosing
// tuda::run_scoped body. Use tuda::run_scoped instead of calling this
// directly: tpu-opt only accepts it as an argument of a run_scoped body.
// Mosaic: memref.alloca at the start of a tpu.region.
template <class Ref>
TUDA_ANNOTATE("tpu_op:scoped_alloc")
typename detail::check_scoped_ref<Ref>::type scoped_alloc()
    TUDA_INTRIN_BODY("scoped_alloc", Ref)

// A fresh buffer that lives until the kernel returns, allocated where it is
// called (Pallas jax.empty_ref inside a kernel body).
// Mosaic: memref.alloca, or tpu.sem_alloc for a semaphore.
template <class Ref>
TUDA_ANNOTATE("tpu_op:empty_ref")
typename detail::check_scoped_ref<Ref>::type empty_ref()
    TUDA_INTRIN_BODY("empty_ref", Ref)

// ---- Refs and DMA (Pallas ref.at[...], make_async_copy, sync_copy) --------

// The sub-ref of shape (Sizes...) at element offsets (off...); offsets may be
// runtime values. Same memory space as `ref` (Pallas: x.at[pl.ds(s, 8)]).
// Mosaic: tpu.memref_slice (i32 offsets).
template <int... Sizes, class Ref, class... Off,
          class = typename detail::check_indices<Ref, Off...>::type>
TUDA_ANNOTATE("tpu_op:slice")
typename detail::slice_result<Ref, Sizes...>::type slice(Ref /*ref*/,
                                                         Off... /*off*/)
    TUDA_INTRIN_BODY("slice", Ref)

// ref[i] as a ref: drops the leading dimension (Pallas: buf.at[slot],
// sems.at[slot]). Mosaic: tpu.memref_slice + tpu.memref_squeeze.
template <class Ref>
TUDA_ANNOTATE("tpu_op:at")
typename detail::at_result<Ref>::type at(Ref /*ref*/, int /*i*/)
    TUDA_INTRIN_BODY("at", Ref)

// ref[i, off0 : off0 + D0, ...] as a ref of shape (D...), in one slice
// (Pallas: o_ref.at[slot, pl.ds(16, 16)]). Mosaic: tpu.memref_slice
// [i, off...] to 1 x D..., then tpu.memref_squeeze.
template <int... D, class Ref, class Off0, class... Off,
          class = typename detail::check_indices<Ref, int, Off0, Off...>::type>
TUDA_ANNOTATE("tpu_op:at")
typename detail::at_window_result<Ref, D...>::type at(Ref /*ref*/, int /*i*/,
                                                      Off0 /*off0*/,
                                                      Off... /*off*/)
    TUDA_INTRIN_BODY("at", Ref)

// Start an asynchronous copy src -> dst that signals `sem` when done
// (Pallas: pltpu.make_async_copy(src, dst, sem).start()).
// Mosaic: tpu.enqueue_dma source(src) target(dst) target_semaphore(sem).
template <class Src, class Dst>
TUDA_ANNOTATE("tpu_op:dma_start")
typename detail::dma_check<Src, Dst>::type dma_start(Src /*src*/, Dst /*dst*/,
                                                     DmaSem /*sem*/)
    TUDA_INTRIN_BODY("dma_start", Src)

// Wait until the copy src -> dst on `sem` is done (Pallas: .wait()).
// Mosaic: tpu.wait_dma source(src) target(dst) target_semaphore(sem)
// {wait_target = true}.
template <class Src, class Dst>
TUDA_ANNOTATE("tpu_op:dma_wait")
typename detail::dma_check<Src, Dst>::type dma_wait(Src /*src*/, Dst /*dst*/,
                                                    DmaSem /*sem*/)
    TUDA_INTRIN_BODY("dma_wait", Src)

// ---- Collectives (Pallas remote DMA and semaphores) ----------------------

// This chip's device id (Pallas: lax.axis_index on a 1-D mesh is
// device_id() / 1 % axis_size, unsigned). Mosaic: tpu.device_id.
template <int Z = 0>
TUDA_ANNOTATE("tpu_op:device_id")
int device_id() TUDA_INTRIN_BODY("device_id", detail::int_c<Z>)

// The barrier semaphore shared by the devices of the collective (Pallas:
// pltpu.get_barrier_semaphore(); the kernel needs a collective id, which
// tuda-pack --collective-id sets). Mosaic: tpu.sem_barrier.
template <int Z = 0>
TUDA_ANNOTATE("tpu_op:barrier_semaphore")
Sem barrier_semaphore()
    TUDA_INTRIN_BODY("barrier_semaphore", detail::int_c<Z>)

// Add `amount` to `sem` on device `device` (Pallas:
// pl.semaphore_signal(sem, amount, device_id=...)). Mosaic: tpu.sem_signal
// ... device_id.
template <class S>
TUDA_ANNOTATE("tpu_op:sem_signal")
typename detail::sem_check<S>::type sem_signal(S /*sem*/, int /*amount*/,
                                               int /*device*/)
    TUDA_INTRIN_BODY("sem_signal", S)

// Block until `sem` reaches `amount`, then subtract it (Pallas:
// pl.semaphore_wait(sem, amount)). Mosaic: tpu.sem_wait.
// Add `amount` to `sem` on this core (Pallas: pl.semaphore_signal(sem,
// amount)). Mosaic: tpu.sem_signal.
template <class S>
TUDA_ANNOTATE("tpu_op:sem_signal")
typename detail::sem_check<S>::type sem_signal(S /*sem*/, int /*amount*/)
    TUDA_INTRIN_BODY("sem_signal", S)

template <class S>
TUDA_ANNOTATE("tpu_op:sem_wait")
typename detail::sem_check<S>::type sem_wait(S /*sem*/, int /*amount*/)
    TUDA_INTRIN_BODY("sem_wait", S)

// Copy src (here) -> dst on device `device`; `send` is signalled here when
// the data has left, `recv` on `device` when it has arrived (Pallas:
// pltpu.make_async_remote_copy(src, dst, send, recv, device_id=...).start()).
// Mosaic: tpu.enqueue_dma ... source_semaphore(send) target_semaphore(recv)
// device_id(device).
template <class Src, class Dst>
TUDA_ANNOTATE("tpu_op:remote_dma_start")
typename detail::dma_check<Src, Dst>::type
remote_dma_start(Src /*src*/, Dst /*dst*/, DmaSem /*send*/, DmaSem /*recv*/,
                 int /*device*/) TUDA_INTRIN_BODY("remote_dma_start", Src)

// The matching .wait(): wait for the send, then for the receive. Mosaic: two
// tpu.wait_dma, {wait_target = false} with both semaphores, then
// {wait_target = true} with `recv`.
template <class Src, class Dst>
TUDA_ANNOTATE("tpu_op:remote_dma_wait")
typename detail::dma_check<Src, Dst>::type
remote_dma_wait(Src /*src*/, Dst /*dst*/, DmaSem /*send*/, DmaSem /*recv*/,
                int /*device*/) TUDA_INTRIN_BODY("remote_dma_wait", Src)

// Split completion: the local send semaphore guards reuse of the source,
// the local receive semaphore guards access to the incoming destination.
// Consume each once, instead of also calling remote_dma_wait.
template <class Src, class Dst>
TUDA_ANNOTATE("tpu_op:remote_dma_wait_send")
typename detail::dma_check<Src, Dst>::type
remote_dma_wait_send(Src /*src*/, Dst /*dst*/, DmaSem /*send*/, DmaSem /*recv*/,
                     int /*device*/) TUDA_INTRIN_BODY("remote_dma_wait_send", Src)

template <class Src, class Dst>
TUDA_ANNOTATE("tpu_op:remote_dma_wait_recv")
typename detail::dma_check<Src, Dst>::type
remote_dma_wait_recv(Src /*src*/, Dst /*dst*/, DmaSem /*send*/, DmaSem /*recv*/,
                     int /*device*/) TUDA_INTRIN_BODY("remote_dma_wait_recv", Src)

// Blocking copy with a temporary semaphore (Pallas: pltpu.sync_copy).
// Mosaic: tpu.region { tpu.sem_alloc; tpu.enqueue_dma; tpu.wait_dma }.
template <class Src, class Dst>
TUDA_ANNOTATE("tpu_op:sync_copy")
typename detail::dma_check<Src, Dst>::type sync_copy(Src /*src*/, Dst /*dst*/)
    TUDA_INTRIN_BODY("sync_copy", Src)

// ---------------------------------------------------------------------------
// Elementwise math with no Clang builtin that tpu-opt lowers (Pallas: the
// jax.lax primitive of the same name). The result has the operand's shape.
// ---------------------------------------------------------------------------
// reciprocal(x): 1 / x (pltpu.reciprocal(x)); reciprocal_approx(x): the
// hardware approximation (pltpu.reciprocal(x, approx=True)).
// Mosaic: tpu.reciprocal [{approx = true}].
#define TUDA_MATH_INTRIN_(NAME)                                                \
  template <class V>                                                           \
  TUDA_ANNOTATE("tpu_op:" #NAME) V NAME(V /*x*/) TUDA_INTRIN_BODY(#NAME, V)
TUDA_MATH_INTRIN_(reciprocal)
TUDA_MATH_INTRIN_(reciprocal_approx)
// rsqrt, erf, exp2, log1p (lax.rsqrt, lax.erf, jnp.exp2, lax.log1p).
// Mosaic: math.rsqrt, math.erf, math.exp2, math.log1p.
TUDA_MATH_INTRIN_(rsqrt)
TUDA_MATH_INTRIN_(erf)
TUDA_MATH_INTRIN_(exp2)
TUDA_MATH_INTRIN_(log1p)
// tan, round_even (jnp.tan, jnp.round: math.tan, math.roundeven); clz and
// popcount of integer Tiles (lax.clz, lax.population_count: math.ctlz,
// math.ctpop).
TUDA_MATH_INTRIN_(tan)
TUDA_MATH_INTRIN_(round_even)
TUDA_MATH_INTRIN_(clz)
TUDA_MATH_INTRIN_(popcount)
#undef TUDA_MATH_INTRIN_
// atan2(a, b), pow(a, b) (jnp.arctan2, lax.pow: math.atan2, math.powf);
// copysign(a, b): a with the sign of b (jnp.copysign);
// mulhi(a, b): the high 32 bits of the 64-bit product of int32 / uint32
// Tiles (lax.mulhi: arith.mulsi_extended / mului_extended).
#define TUDA_MATH_INTRIN2_(NAME)                                               \
  template <class V>                                                           \
  TUDA_ANNOTATE("tpu_op:" #NAME) V NAME(V /*a*/, V /*b*/)                      \
      TUDA_INTRIN_BODY(#NAME, V)
TUDA_MATH_INTRIN2_(atan2)
TUDA_MATH_INTRIN2_(pow)
TUDA_MATH_INTRIN2_(copysign)
TUDA_MATH_INTRIN2_(mulhi)
#undef TUDA_MATH_INTRIN2_
// is_finite(x): 1 where x is neither infinite nor NaN, else 0, as int32
// (jnp.isfinite(x).astype(int32)). Mosaic: tpu.weird + arith.xori + extui.
template <class V>
TUDA_ANNOTATE("tpu_op:is_finite")
Tile<std::int32_t, 1, vector_traits<V>::size> is_finite(V /*x*/)
    TUDA_INTRIN_BODY("is_finite", V)

// roll<D>(x, shift): x rotated by `shift` along dim D, element i moving to
// (i + shift) mod size (pltpu.roll(x, shift, axis=D)); shift may be a
// runtime value but, as in Pallas, not a negative one: pass size - s for -s.
// Mosaic: tpu.dynamic_rotate %x by %shift dim D.
template <int D, class V>
TUDA_ANNOTATE("tpu_op:roll")
V roll(V /*x*/, int /*shift*/) TUDA_INTRIN_BODY("roll", V)

// extract<R0, C0, SM, SN>(x): the SMxSN block of x starting at row R0,
// column C0 (Pallas: x[R0:R0+SM, C0:C0+SN] of a value). Add <..., M, N> to
// give x's own shape when nothing else does.
// Mosaic: vector.extract_strided_slice.
template <int R0, int C0, int SM, int SN, class V>
TUDA_ANNOTATE("tpu_op:extract")
Tile<typename vector_traits<V>::element_type, SM, SN> extract(V /*x*/)
    TUDA_INTRIN_BODY("extract", V)
template <int R0, int C0, int SM, int SN, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:extract")
Tile<typename vector_traits<V>::element_type, SM, SN> extract(V /*x*/)
    TUDA_INTRIN_BODY("extract", V)

// concatenate<D, M, N>(x0, x1, ...): the MxN Tile made of the operands side
// by side along dim D (jnp.concatenate([...], axis=D)). Each operand has the
// result's size in the other dim. Mosaic: tpu.concatenate ... in D.
template <int D, int M, int N, class... Vs>
TUDA_ANNOTATE("tpu_op:concatenate")
Tile<typename vector_traits<
         std::tuple_element_t<0, std::tuple<Vs...>>>::element_type,
     M, N>
concatenate(Vs... /*xs*/) TUDA_INTRIN_BODY("concatenate", Vs...)

// Reductions of an MxN Tile along dim D, keeping it as a unit dim: an Mx1
// column for D = 1, a 1xN row for D = 0 (jnp.sum / max / min(x, axis=D,
// keepdims=True)). Mosaic: vector.multi_reduction <add|maximumf|minimumf|
// maxsi|minsi|...> [D] + vector.shape_cast.
template <int D, int M, int N, class V>
using reduced_t = Tile<typename vector_traits<V>::element_type,
                       D == 0 ? 1 : M, D == 0 ? N : 1>;
template <int D, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:reduce_sum")
reduced_t<D, M, N, V> reduce_sum(V /*x*/) TUDA_INTRIN_BODY("reduce_sum", V)
template <int D, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:reduce_max")
reduced_t<D, M, N, V> reduce_max(V /*x*/) TUDA_INTRIN_BODY("reduce_max", V)
template <int D, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:reduce_min")
reduced_t<D, M, N, V> reduce_min(V /*x*/) TUDA_INTRIN_BODY("reduce_min", V)

// The same over the whole Tile, as a scalar (jnp.sum / max / min(x)).
// Mosaic: vector.multi_reduction [0, 1] to a scalar.
template <int M, int N, class V>
TUDA_ANNOTATE("tpu_op:reduce_sum_all")
typename vector_traits<V>::element_type reduce_sum_all(V /*x*/)
    TUDA_INTRIN_BODY("reduce_sum_all", V)
template <int M, int N, class V>
TUDA_ANNOTATE("tpu_op:reduce_max_all")
typename vector_traits<V>::element_type reduce_max_all(V /*x*/)
    TUDA_INTRIN_BODY("reduce_max_all", V)
template <int M, int N, class V>
TUDA_ANNOTATE("tpu_op:reduce_min_all")
typename vector_traits<V>::element_type reduce_min_all(V /*x*/)
    TUDA_INTRIN_BODY("reduce_min_all", V)

// argmax / argmin<D, M, N>(x): the int32 index of a largest / smallest element
// along dim D (of several equal ones not always the first, unlike jnp.argmax
// outside of a kernel; Pallas kernels do the same), kept as a unit dim (jnp.argmax(x, axis=D,
// keepdims=True)). Mosaic: tpu.reduce_index + tpu.reshape + shape_cast.
template <int D, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:argmax")
Tile<std::int32_t, D == 0 ? 1 : M, D == 0 ? N : 1> argmax(V /*x*/)
    TUDA_INTRIN_BODY("argmax", V)
template <int D, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:argmin")
Tile<std::int32_t, D == 0 ? 1 : M, D == 0 ? N : 1> argmin(V /*x*/)
    TUDA_INTRIN_BODY("argmin", V)

// gather<D>(x, idx): x's element at idx along dim D, for each position
// (jnp.take_along_axis with in-range indices). idx has x's shape. Mosaic:
// tpu.dynamic_gather.
template <int D, class V, class I>
TUDA_ANNOTATE("tpu_op:gather")
V gather(V /*x*/, I /*idx*/) TUDA_INTRIN_BODY("gather", V)

// element<R, C, M, N>(x): the scalar at (R, C) of an MxN Tile (x[R, C] on a
// value). Mosaic: a 1x1 vector.extract_strided_slice, then vector.extract.
template <int R, int C, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:element")
typename vector_traits<V>::element_type element(V /*x*/)
    TUDA_INTRIN_BODY("element", V)

// stack<M, N>(x0, x1, ...): MxN Tiles stacked along a new leading dim, then
// viewed as a (K*M)xN Tile (jnp.stack(xs).reshape(K*M, N)). Mosaic: each
// operand shape_cast to 1xMxN, tpu.concatenate in 0, shape_cast.
template <int M, int N, class... Vs>
TUDA_ANNOTATE("tpu_op:stack")
Tile<typename vector_traits<
         std::tuple_element_t<0, std::tuple<Vs...>>>::element_type,
     int(sizeof...(Vs)) * M, N>
stack(Vs... /*xs*/) TUDA_INTRIN_BODY("stack", Vs...)

// reduce_and / reduce_or<D, M, N>(mask): whether every / any element of a
// compare result is true along dim D, as an int32 0/1 with the dim kept
// (jnp.all / any(mask, axis=D, keepdims=True).astype(int32)).
template <int D, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:reduce_and")
Tile<std::int32_t, D == 0 ? 1 : M, D == 0 ? N : 1> reduce_and(V /*mask*/)
    TUDA_INTRIN_BODY("reduce_and", V)
template <int D, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:reduce_or")
Tile<std::int32_t, D == 0 ? 1 : M, D == 0 ? N : 1> reduce_or(V /*mask*/)
    TUDA_INTRIN_BODY("reduce_or", V)

// ---- Batch 4: rounding, packing, PRNG, MXU fifo, conv, top_k, hints ----

// lax.reduce_precision(x, exponent_bits=E, mantissa_bits=Mb): round to a
// narrower float format, kept in x's type. Mosaic: tpu.reduce_precision.
template <int E, int Mb, class V>
TUDA_ANNOTATE("tpu_op:reduce_precision")
V reduce_precision(V /*x*/) TUDA_INTRIN_BODY("reduce_precision", V)

// pltpu.stochastic_round(x, bits, target_dtype=U): f32 -> U rounded with
// the random bits `bits` (int32 / uint32, x's shape). Mosaic:
// tpu.stochastic_convert.
template <class U, class V, class B>
TUDA_ANNOTATE("tpu_op:stochastic_round")
Tile<U, 1, vector_traits<V>::size> stochastic_round(V /*x*/, B /*bits*/)
    TUDA_INTRIN_BODY("stochastic_round", V)


// pack_elementwise_<Code>(xs...): one uint32 per element holding each x
// narrowed to the packed type (Pallas pltpu.pack_elementwise). Use
// tuda::pack_elementwise<P>(xs...). Mosaic: tpu.pack_elementwise.
template <int Code, class... Vs>
TUDA_ANNOTATE("tpu_op:pack_elementwise_")
Tile<std::uint32_t, 1,
     vector_traits<std::tuple_element_t<0, std::tuple<Vs...>>>::size>
pack_elementwise_(Vs... /*xs*/) TUDA_INTRIN_BODY("pack_elementwise", Vs...)

// unpack_elementwise_<Code, Index, U>(x): the Index-th packed value of each
// uint32, widened to U (Pallas pltpu.unpack_elementwise). Mosaic:
// tpu.unpack_elementwise.
template <int Code, int Index, class U, class V>
TUDA_ANNOTATE("tpu_op:unpack_elementwise_")
Tile<U, 1, vector_traits<V>::size> unpack_elementwise_(V /*x*/)
    TUDA_INTRIN_BODY("unpack_elementwise", V)

// pl.delay(nanos): stall this core. Mosaic: tpu.delay.
template <int Z = 0>
TUDA_ANNOTATE("tpu_op:delay")
void delay(int /*nanos*/) TUDA_INTRIN_BODY("delay", detail::int_c<Z>)

// pl.multiple_of(v, K): v, with the promise that it is a multiple of K.
// Mosaic: tpu.assume_multiple.
template <int K>
TUDA_ANNOTATE("tpu_op:multiple_of")
int multiple_of(int /*v*/) TUDA_INTRIN_BODY("multiple_of", detail::int_c<K>)

// pltpu.prng_seed(s...): seed the core's hardware PRNG. Mosaic:
// tpu.prng_set_seed_32.
template <class... S>
TUDA_ANNOTATE("tpu_op:prng_seed")
void prng_seed(S... /*seeds*/) TUDA_INTRIN_BODY("prng_seed", S...)

// pltpu.prng_random_bits((M, N)): M x N int32 random bits from the
// hardware PRNG. Mosaic: tpu.prng_random_bits.
template <int M, int N>
TUDA_ANNOTATE("tpu_op:prng_random_bits")
Tile<std::int32_t, M, N> prng_random_bits()
    TUDA_INTRIN_BODY("prng_random_bits", detail::int_c<M>)

// has_memory_space<Space>(ref): whether `ref` (usually an AnyRef) sits in
// memory space Space (tuda::space::vmem, smem, hbm or vmem_shared); Mosaic
// resolves it when it compiles. Pallas pltpu has_memory_space.
// Mosaic: tpu.memref_memory_space_is.
template <int Space, class Ref,
          class = std::enable_if_t<detail::ref_traits<Ref>::is_ref>>
TUDA_ANNOTATE("tpu_op:has_memory_space")
bool has_memory_space(Ref /*ref*/)
    TUDA_INTRIN_BODY("has_memory_space", Ref)

// pl.semaphore_read(sem): the current value of a regular semaphore.
// Mosaic: tpu.sem_read.
template <class S>
TUDA_ANNOTATE("tpu_op:semaphore_read")
int semaphore_read(S /*sem*/) TUDA_INTRIN_BODY("semaphore_read", S)

// MXU fifo (pltpu.matmul_push_rhs / matmul_lhs_fifo / matmul_pop_fifo):
// push the rhs into staging register Staging of MXU Mxu, stream an lhs
// through it (loading the staged rhs first; the _reuse form keeps the
// loaded rhs), and pop the M x N result. Mosaic: tpu.matmul_push_rhs,
// tpu.matmul_lhs_fifo, tpu.matmul_pop_fifo.
template <int Mxu, int Staging = 0, class V>
TUDA_ANNOTATE("tpu_op:matmul_push_rhs")
void matmul_push_rhs(V /*rhs*/) TUDA_INTRIN_BODY("matmul_push_rhs", V)
template <int Mxu, int Staged = 0, class V>
TUDA_ANNOTATE("tpu_op:matmul_lhs_fifo")
void matmul_lhs_fifo(V /*lhs*/) TUDA_INTRIN_BODY("matmul_lhs_fifo", V)
template <int Mxu, class V>
TUDA_ANNOTATE("tpu_op:matmul_lhs_fifo_reuse")
void matmul_lhs_fifo_reuse(V /*lhs*/)
    TUDA_INTRIN_BODY("matmul_lhs_fifo_reuse", V)
template <int M, int N, int Mxu = 0, class T = float>
TUDA_ANNOTATE("tpu_op:matmul_pop_fifo")
Tile<T, M, N> matmul_pop_fifo() TUDA_INTRIN_BODY("matmul_pop_fifo", T)

// conv<M, K, N>(x, w, acc): a convolution with no spatial dims, x (M, K)
// "NC", w (K, N) "IO", acc (M, N) (pltpu.conv / lax.conv_general_dilated
// with dimension_numbers ("NC", "IO", "NC")). Mosaic: tpu.conv.
template <int M, int K, int N, class X, class W, class A>
TUDA_ANNOTATE("tpu_op:conv")
A conv(X /*x*/, W /*w*/, A /*acc*/) TUDA_INTRIN_BODY("conv", X)

// conv1d<B, W, Ci, KW, Co, PadLo, PadHi>(x, w, acc): 1-D convolution, stride
// 1, x the 3-D Tile (B, W, Ci) "NWC", w (KW, Ci, Co) "WIO", acc and result
// (B, W + PadLo + PadHi - KW + 1, Co) "NWC" (lax.conv_general_dilated(x, w,
// (1,), [(PadLo, PadHi)], dimension_numbers=("NWC", "WIO", "NWC"))).
// Load x / w with load<A, B, C>; reshape<M, N> the result. Mosaic: tpu.conv.
template <int B, int W, int Ci, int KW, int Co, int PadLo, int PadHi,
          class X, class Wt, class A>
TUDA_ANNOTATE("tpu_op:conv1d")
A conv1d(X /*x*/, Wt /*w*/, A /*acc*/) TUDA_INTRIN_BODY("conv1d", X)

// unstack<I, K, M, N>(x): the I-th (M, N) slab of a (K * M, N) Tile seen as
// (K, M, N) (jnp.unstack(x.reshape(K, M, N))[I]). Mosaic: vector.shape_cast,
// vector.extract_strided_slice, vector.shape_cast.
template <int I, int K, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:unstack")
Tile<typename vector_traits<V>::element_type, M, N> unstack(V /*x*/)
    TUDA_INTRIN_BODY("unstack", V)

// top_k_values / top_k_indices<K, M, N>(x): the K largest values of each
// row of a float (M, N) Tile, largest first, and their column indices
// (lax.top_k(x, K, is_stable=False), which Pallas unrolls into K rounds of
// argmax / max / mask). Both share the rounds. Mosaic: tpu.reduce_index,
// vector.multi_reduction, arith.select, tpu.concatenate.
template <int K, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:top_k_values")
Tile<typename vector_traits<V>::element_type, M, K> top_k_values(V /*x*/)
    TUDA_INTRIN_BODY("top_k_values", V)
template <int K, int M, int N, class V>
TUDA_ANNOTATE("tpu_op:top_k_indices")
Tile<std::int32_t, M, K> top_k_indices(V /*x*/)
    TUDA_INTRIN_BODY("top_k_indices", V)


} // namespace intrin

// Kernel code writes tuda::load(...) etc. These are using-declarations, not
// forwarding wrappers, so the call still targets the annotated declaration.
using intrin::at;
using intrin::barrier_semaphore;
using intrin::device_id;
using intrin::remote_dma_start;
using intrin::remote_dma_wait;
using intrin::remote_dma_wait_send;
using intrin::remote_dma_wait_recv;
using intrin::sem_signal;
using intrin::sem_wait;
using intrin::dma_start;
using intrin::dma_wait;
using intrin::full;
using intrin::iota;
using intrin::load;
using intrin::matmul;
using intrin::matmul_nt;
using intrin::matmul_tn;
using intrin::matmul_batched;
using intrin::matmul_highest;
using intrin::num_programs;
using intrin::program_id;
using intrin::row_max;
using intrin::row_max_col;
using intrin::row_sum;
using intrin::row_sum_col;
using intrin::broadcast;
using intrin::transpose;
using intrin::reshape;
using intrin::strided_load;
using intrin::strided_store;
using intrin::empty_ref;
using intrin::bitcast;
using intrin::ref_reshape;
using intrin::ref_bitcast;

// Named trace region (Pallas: jax.named_scope(msg) / pltpu.trace(msg, level)
// around kernel code). Mosaic: tpu.trace_start {message, level} ...
// tpu.trace_stop. The message must be a string literal; each
// TUDA_TRACE_START needs a matching tuda::trace_stop() in the same scope.
#define TUDA_TRACE_START(MSG, LEVEL)                                           \
  {                                                                            \
    struct tuda_trace_start_ {                                                 \
      TUDA_ANNOTATE("tpu_op:trace_start", MSG, LEVEL) static void start() {}   \
    };                                                                         \
    tuda_trace_start_::start();                                                \
  }
TUDA_ANNOTATE("tpu_op:trace_stop") inline void trace_stop() {}
using intrin::reciprocal;
using intrin::reciprocal_approx;
using intrin::rsqrt;
using intrin::erf;
using intrin::exp2;
using intrin::log1p;
using intrin::tan;
using intrin::round_even;
using intrin::clz;
using intrin::popcount;
using intrin::atan2;
using intrin::pow;
using intrin::copysign;
using intrin::mulhi;
using intrin::is_finite;
using intrin::roll;
using intrin::extract;
using intrin::concatenate;
using intrin::reduce_sum;
using intrin::reduce_max;
using intrin::reduce_min;
using intrin::reduce_sum_all;
using intrin::reduce_max_all;
using intrin::reduce_min_all;
using intrin::argmax;
using intrin::argmin;
using intrin::gather;
using intrin::element;
using intrin::stack;
using intrin::reduce_and;
using intrin::reduce_or;
using intrin::reduce_precision;
using intrin::stochastic_round;
using intrin::delay;
using intrin::multiple_of;
using intrin::prng_seed;
using intrin::prng_random_bits;
using intrin::semaphore_read;
using intrin::has_memory_space;
using intrin::matmul_push_rhs;
using intrin::matmul_lhs_fifo;
using intrin::matmul_lhs_fifo_reuse;
using intrin::matmul_pop_fifo;
using intrin::conv;
using intrin::conv1d;
using intrin::unstack;
using intrin::top_k_values;
using intrin::top_k_indices;

// Bind both ends of a transfer once. The descriptor only names the operation:
// construction does not enqueue it, and destruction does not consume a wait.
// After start(), use either wait() or one wait_send() and one wait_recv().
// Aggregate initialization lets CIR promote the fields like lambda captures.
template <class Src, class Dst> struct RemoteDma {
  const Src src;
  const Dst dst;
  const DmaSem send;
  const DmaSem recv;
  const int device;

  void start() const { remote_dma_start(src, dst, send, recv, device); }
  void wait_send() const { remote_dma_wait_send(src, dst, send, recv, device); }
  void wait_recv() const { remote_dma_wait_recv(src, dst, send, recv, device); }
  void wait() const { remote_dma_wait(src, dst, send, recv, device); }
};
template <class Src, class Dst>
RemoteDma(Src, Dst, DmaSem, DmaSem, int) -> RemoteDma<Src, Dst>;

// pack_elementwise<P>(xs...): each element of every x narrowed to P and
// packed into one uint32 (pltpu.pack_elementwise(xs, packed_dtype=P)).
template <class P, class... Vs>
inline auto pack_elementwise(Vs... xs)
    -> decltype(intrin::pack_elementwise_<detail::packed_code<P>::value>(
        xs...)) {
  return intrin::pack_elementwise_<detail::packed_code<P>::value>(xs...);
}

// unpack_elementwise<P, Index, U>(x): the Index-th P packed in each uint32,
// widened to U (pltpu.unpack_elementwise(x, index=Index, packed_dtype=P,
// unpacked_dtype=U)).
template <class P, int Index, class U = float, class V>
inline auto unpack_elementwise(V x)
    -> decltype(intrin::unpack_elementwise_<detail::packed_code<P>::value,
                                            Index, U>(x)) {
  return intrin::unpack_elementwise_<detail::packed_code<P>::value, Index,
                                     U>(x);
}

// pl.debug_check(cond, msg): Pallas drops it unless debug checks are on, so
// TUDA does the same.
#define TUDA_DEBUG_CHECK(COND, MSG) ((void)0)

// pltpu.touch(ref): only orders effects in Pallas; it emits no Mosaic op.
#define TUDA_TOUCH(REF) ((void)0)

// pltpu.trace_value(label, v): record a scalar (int32 / float) in the trace.
// LABEL must be a string literal. Mosaic: tpu.trace_value.
#define TUDA_TRACE_VALUE(LABEL, V)                                             \
  {                                                                            \
    auto tuda_tv0_ = (V);                                                      \
    struct tuda_trace_value_ {                                                 \
      TUDA_ANNOTATE("tpu_op:trace_value", LABEL)                               \
      static void f(decltype(tuda_tv0_)) {}                                    \
    };                                                                         \
    tuda_trace_value_::f(tuda_tv0_);                                           \
  }

// pl.debug_print(fmt, a...) with 0 to 3 scalar (int32 / uint32 / float)
// arguments; each "{}" in the string literal FMT is one argument. Mosaic:
// tpu.log, with "{}" as "$<f|s|u><index>".
#define TUDA_DP_STRUCT_(FMT, PARAMS, ARGS)                                     \
  struct tuda_debug_print_ {                                                   \
    TUDA_ANNOTATE("tpu_op:debug_print", FMT) static void f PARAMS {}           \
  };                                                                           \
  tuda_debug_print_::f ARGS;
#define TUDA_DP0_(FMT) { TUDA_DP_STRUCT_(FMT, (), ()) }
#define TUDA_DP1_(FMT, A)                                                      \
  {                                                                            \
    auto tuda_dp0_ = (A);                                                      \
    TUDA_DP_STRUCT_(FMT, (decltype(tuda_dp0_)), (tuda_dp0_))                   \
  }
#define TUDA_DP2_(FMT, A, B)                                                   \
  {                                                                            \
    auto tuda_dp0_ = (A);                                                      \
    auto tuda_dp1_ = (B);                                                      \
    TUDA_DP_STRUCT_(FMT, (decltype(tuda_dp0_), decltype(tuda_dp1_)),           \
                    (tuda_dp0_, tuda_dp1_))                                    \
  }
#define TUDA_DP3_(FMT, A, B, C)                                                \
  {                                                                            \
    auto tuda_dp0_ = (A);                                                      \
    auto tuda_dp1_ = (B);                                                      \
    auto tuda_dp2_ = (C);                                                      \
    TUDA_DP_STRUCT_(FMT,                                                       \
                    (decltype(tuda_dp0_), decltype(tuda_dp1_),                 \
                     decltype(tuda_dp2_)),                                     \
                    (tuda_dp0_, tuda_dp1_, tuda_dp2_))                         \
  }
#define TUDA_DP_PICK_(_0, _1, _2, _3, NAME, ...) NAME
#define TUDA_DEBUG_PRINT(...)                                                  \
  TUDA_DP_PICK_(__VA_ARGS__, TUDA_DP3_, TUDA_DP2_, TUDA_DP1_, TUDA_DP0_, )     \
  (__VA_ARGS__)
using intrin::slice;
using intrin::sload;
using intrin::sstore;
using intrin::store;
using intrin::store_masked;
using intrin::sync_copy;

// Elementwise math on Tiles (and scalars): jnp.exp and jnp.maximum (NaN
// propagating). Plain helpers over Clang's __builtin_elementwise_*, which
// tpu-opt inlines (math.exp, arith.maximumf); GCC, or a Clang without the
// builtin, only sees the declarations (enough for -fsyntax-only).
// astype<U, M, N>(x) converts a Tile<T, M, N> to Tile<U, M, N> (jnp astype;
// arith.truncf / extf / sitofp / fptosi ...).
#if TUDA_HAS_BUILTIN(__builtin_elementwise_exp)
template <class V> inline V exp(V x) { return __builtin_elementwise_exp(x); }
#else
template <class V> V exp(V x);
#endif
// log, sqrt and tanh (jnp.log, jnp.sqrt, jnp.tanh; math.log, math.sqrt,
// math.tanh) work the same way.
#define TUDA_ELEMENTWISE_UNARY_(NAME)                                          \
  template <class V> inline V NAME(V x) {                                      \
    return __builtin_elementwise_##NAME(x);                                    \
  }
#if TUDA_HAS_BUILTIN(__builtin_elementwise_log)
TUDA_ELEMENTWISE_UNARY_(log)
#else
template <class V> V log(V x);
#endif
#if TUDA_HAS_BUILTIN(__builtin_elementwise_sqrt)
TUDA_ELEMENTWISE_UNARY_(sqrt)
#else
template <class V> V sqrt(V x);
#endif
#if TUDA_HAS_BUILTIN(__builtin_elementwise_tanh)
TUDA_ELEMENTWISE_UNARY_(tanh)
#else
template <class V> V tanh(V x);
#endif
#undef TUDA_ELEMENTWISE_UNARY_
// astype to or from fp8 / int4 (a PackedTile on either side). Use
// tuda::astype; tpu-opt lowers this to the same arith casts.
template <class V> struct is_packed_tile : std::false_type {};
template <class T, int M, int N>
struct is_packed_tile<PackedTile<T, M, N>> : std::true_type {};
template <int M, int N, class U, class V>
TUDA_ANNOTATE("tpu_op:convert_packed_")
Tile<U, M, N> convert_packed_(V /*x*/)
    TUDA_INTRIN_BODY("convert_packed_", V)
#if TUDA_HAS_BUILTIN(__builtin_convertvector)
template <class U, int M, int N, class V,
          std::enable_if_t<!is_packed_element_v<U> && !is_packed_tile<V>::value,
                           int> = 0>
inline Tile<U, M, N> astype(V x) {
  return __builtin_convertvector(x, Tile<U, M, N>);
}
#else
template <class U, int M, int N, class V,
          std::enable_if_t<!is_packed_element_v<U> && !is_packed_tile<V>::value,
                           int> = 0>
Tile<U, M, N> astype(V x);
#endif
template <class U, int M, int N, class V,
          std::enable_if_t<is_packed_element_v<U> || is_packed_tile<V>::value,
                           int> = 0>
inline Tile<U, M, N> astype(V x) {
  return convert_packed_<M, N, U>(x);
}
// Shape-deducing astype<U>(x): avoids repeating <M, N> when converting a Tile
// or PackedTile to another element type.
#if TUDA_HAS_BUILTIN(__builtin_convertvector)
template <class U, class V,
          std::enable_if_t<!is_packed_element_v<U> && !is_packed_tile<V>::value &&
                               vector_traits<V>::is_vector,
                           int> = 0>
inline Tile<U, 1, static_cast<int>(vector_traits<V>::size)> astype(V x) {
  return __builtin_convertvector(
      x, Tile<U, 1, static_cast<int>(vector_traits<V>::size)>);
}
#else
template <class U, class V,
          std::enable_if_t<!is_packed_element_v<U> && !is_packed_tile<V>::value &&
                               vector_traits<V>::is_vector,
                           int> = 0>
Tile<U, 1, static_cast<int>(vector_traits<V>::size)> astype(V x);
#endif
template <class U, class T, int M, int N,
          std::enable_if_t<!is_packed_element_v<U>, int> = 0>
inline Tile<U, M, N> astype(PackedTile<T, M, N> x) {
  return convert_packed_<M, N, U>(x);
}

// Column/row broadcast helpers that deduce the source size from the Tile:
//   broadcast_cols<N>(col)  == broadcast<M, N, M, 1>(col)
//   broadcast_rows<M>(row)  == broadcast<M, N, 1, N>(row)
template <int N, class V, class = std::enable_if_t<vector_traits<V>::is_vector>>
inline auto broadcast_cols(V col) {
  constexpr int M = static_cast<int>(vector_traits<V>::size);
  return intrin::broadcast<M, N, M, 1>(col);
}
template <int M, class V, class = std::enable_if_t<vector_traits<V>::is_vector>>
inline auto broadcast_rows(V row) {
  constexpr int N = static_cast<int>(vector_traits<V>::size);
  return intrin::broadcast<M, N, 1, N>(row);
}

// Zero-accumulator 2-argument matmul wrappers.
namespace detail {
template <class A>
using matmul_acc_t = std::conditional_t<
    std::is_floating_point<typename vector_traits<A>::element_type>::value ||
        std::is_same<typename vector_traits<A>::element_type, bf16>::value,
    float, std::int32_t>;
} // namespace detail
template <int M, int K, int N, class A, class B>
inline auto matmul(A a, B b) {
  using Acc = detail::matmul_acc_t<A>;
  return intrin::matmul<M, K, N>(
      a, b, intrin::full<Acc, M, N>(static_cast<Acc>(0)));
}
template <int M, int K, int N, class A, class B>
inline auto matmul_nt(A a, B b) {
  using Acc = detail::matmul_acc_t<A>;
  return intrin::matmul_nt<M, K, N>(
      a, b, intrin::full<Acc, M, N>(static_cast<Acc>(0)));
}
template <int M, int K, int N, class A, class B>
inline auto matmul_tn(A a, B b) {
  using Acc = detail::matmul_acc_t<A>;
  return intrin::matmul_tn<M, K, N>(
      a, b, intrin::full<Acc, M, N>(static_cast<Acc>(0)));
}
template <int M, int K, int N, class A, class B>
inline auto matmul_highest(A a, B b) {
  using Acc = detail::matmul_acc_t<A>;
  return intrin::matmul_highest<M, K, N>(
      a, b, intrin::full<Acc, M, N>(static_cast<Acc>(0)));
}
#if TUDA_HAS_BUILTIN(__builtin_elementwise_maximum)
template <class V> inline V maximum(V a, V b) {
  return __builtin_elementwise_maximum(a, b);
}
#else
template <class V> V maximum(V a, V b);
#endif

// jax.nn.sigmoid / lax.logistic: 1 / (1 + exp(-x)), the form Pallas lowers
// lax.logistic to (arith.negf, math.exp, arith.addf, arith.divf).
template <class V> inline V sigmoid(V x) {
  return 1.0f / (1.0f + exp(-x));
}

// Integer max / min of scalars (lax.max / lax.min, lax.clamp: arith.maxsi,
// arith.minsi).
#if TUDA_HAS_BUILTIN(__builtin_elementwise_max)
template <class V> inline V max(V a, V b) {
  return __builtin_elementwise_max(a, b);
}
template <class V> inline V min(V a, V b) {
  return __builtin_elementwise_min(a, b);
}
#else
template <class V> V max(V a, V b);
template <class V> V min(V a, V b);
#endif

#if TUDA_HAS_BUILTIN(__builtin_elementwise_minimum)
template <class V> inline V minimum(V a, V b) {
  return __builtin_elementwise_minimum(a, b);
}
#else
template <class V> V minimum(V a, V b);
#endif

// More elementwise math as plain helpers: abs, ceil, floor, trunc, sin, cos and
// round (lax.round, half away from zero) over Clang's builtins (math.absf /
// absi, math.ceil, math.floor, math.trunc, math.sin, math.cos, math.round).
#define TUDA_ELEMENTWISE_UNARY_(NAME, BUILTIN)                                 \
  template <class V> inline V NAME(V x) { return BUILTIN(x); }
#if TUDA_HAS_BUILTIN(__builtin_elementwise_abs)
TUDA_ELEMENTWISE_UNARY_(abs, __builtin_elementwise_abs)
TUDA_ELEMENTWISE_UNARY_(ceil, __builtin_elementwise_ceil)
TUDA_ELEMENTWISE_UNARY_(floor, __builtin_elementwise_floor)
TUDA_ELEMENTWISE_UNARY_(sin, __builtin_elementwise_sin)
TUDA_ELEMENTWISE_UNARY_(cos, __builtin_elementwise_cos)
TUDA_ELEMENTWISE_UNARY_(round, __builtin_elementwise_round)
TUDA_ELEMENTWISE_UNARY_(trunc, __builtin_elementwise_trunc)
#else
template <class V> V abs(V x);
template <class V> V ceil(V x);
template <class V> V floor(V x);
template <class V> V sin(V x);
template <class V> V cos(V x);
template <class V> V round(V x);
template <class V> V trunc(V x);
#endif
#undef TUDA_ELEMENTWISE_UNARY_

#ifdef __TUDA_DEVICE__
// Elementwise builtins that ClangIR does not implement yet.
#define __builtin_elementwise_pow(...) (::tuda::pow(__VA_ARGS__))
#define __builtin_elementwise_copysign(...) (::tuda::copysign(__VA_ARGS__))
#define __builtin_elementwise_popcount(...) (::tuda::popcount(__VA_ARGS__))
#define __builtin_elementwise_maximumnum(...)                                  \
  __builtin_elementwise_maxnum(__VA_ARGS__)
#define __builtin_elementwise_minimumnum(...)                                  \
  __builtin_elementwise_minnum(__VA_ARGS__)
#endif

namespace detail {
template <class V> using elem_t = typename vector_traits<V>::element_type;
template <class V>
constexpr bool is_float_tile_v = !std::is_integral<elem_t<V>>::value;
} // namespace detail

// A Tile with every element `s` (a splat; jnp.full_like(x, s)).
#if defined(__clang__)
template <class V, class S> inline V splat(S s) {
  return (V)(detail::elem_t<V>)s;
}
#else
template <class V, class S> inline V splat(S s) { return V{} + s; }
#endif

// lax.neg: 0 - x (Pallas: arith.subf / subi from a zero splat). C++ -x is
// arith.negf for floats.
template <class V> inline V neg(V x) {
  V zero = {};
  return zero - x;
}
// lax.square: x * x.
template <class V> inline V square(V x) { return x * x; }
// lax.one_minus_square: (1 + x) * (1 - x).
template <class V> inline V one_minus_square(V x) {
  return ((detail::elem_t<V>)1 + x) * ((detail::elem_t<V>)1 - x);
}
// lax.fmuladd: a * b + c, as two ops (arith.mulf + arith.addf).
template <class V> inline V fmuladd(V a, V b, V c) { return a * b + c; }
// jnp.log2: log(x) * log2(e), the form Pallas lowers it to.
template <class V> inline V log2(V x) {
  return log(x) * 1.4426950408889634f;
}

// lax.clamp(lo, x, hi) with scalar bounds: maximum then minimum (floats,
// arith.maximumf / minimumf) or max then min (integers, maxsi / minsi).
template <class V, class S,
          std::enable_if_t<detail::is_float_tile_v<V>, int> = 0>
inline V clamp(S lo, V x, S hi) {
  V lower = maximum(x, splat<V>(lo));
  return minimum(lower, splat<V>(hi));
}
template <class V, class S,
          std::enable_if_t<!detail::is_float_tile_v<V>, int> = 0>
inline V clamp(S lo, V x, S hi) {
  V lower = max(x, splat<V>(lo));
  return min(lower, splat<V>(hi));
}

// lax.integer_pow(x, N) (x ** N) by repeated squaring, in the order
// lax._integer_pow multiplies: N = 3 is x * (x * x); N < 0 is 1 / x ** -N.
namespace detail {
template <int Y, bool Has> struct ipow_;
template <int Bit, bool Has> struct ipow_acc_ {
  template <class V> static V get(V acc, V) { return acc; }
};
template <> struct ipow_acc_<1, false> {
  template <class V> static V get(V, V x) { return x; }
};
template <> struct ipow_acc_<1, true> {
  template <class V> static V get(V acc, V x) { return acc * x; }
};
template <int Y, bool Has> struct ipow_sq_ {
  template <class V> static V run(V acc, V x) {
    V x2 = x * x;
    return ipow_<Y, Has>::run(acc, x2);
  }
};
template <bool Has> struct ipow_sq_<0, Has> {
  template <class V> static V run(V acc, V) { return acc; }
};
template <int Y, bool Has> struct ipow_ {
  template <class V> static V run(V acc, V x) {
    V a = ipow_acc_<(Y & 1), Has>::get(acc, x);
    return ipow_sq_<(Y >> 1), (Has || (Y & 1))>::run(a, x);
  }
};
} // namespace detail
template <int N, class V, std::enable_if_t<(N > 0), int> = 0>
inline V integer_pow(V x) {
  return detail::ipow_<N, false>::run(x, x);
}
template <int N, class V, std::enable_if_t<(N < 0), int> = 0>
inline V integer_pow(V x) {
  V p = detail::ipow_<-N, false>::run(x, x);
  return (detail::elem_t<V>)1 / p;
}

// lax.polynomial(x, [c0, c1, ..., cn]) = c0 + c1 x + ... + cn x^n by
// Horner's rule from cn (arith.mulf / addf); the coefficients are scalars
// or Tiles.
template <class V, class A, class B> inline V polynomial(V x, A c0, B c1) {
  return c1 * x + c0;
}
template <class V, class A, class B, class C, class... Cs>
inline V polynomial(V x, A c0, B c1, C c2, Cs... cs) {
  V rest = polynomial(x, c1, c2, cs...);
  return rest * x + c0;
}

// jnp.sign. Floats, as Pallas on TPU v4 and later: 1.0 with x's sign bit
// where |x| > 0, else x itself (+-0, NaN). Integers: (x > 0) - (x < 0).
template <class V, std::enable_if_t<detail::is_float_tile_v<V>, int> = 0>
inline V sign(V x) {
  auto ix = intrin::bitcast<std::uint32_t>(x);
  auto sign_bit = ix & 0x80000000u;
  auto sign_val_i = 0x3F800000u | sign_bit;
  V sign_val = intrin::bitcast<detail::elem_t<V>>(sign_val_i);
  return abs(x) > (detail::elem_t<V>)0 ? sign_val : x;
}
template <class V, std::enable_if_t<!detail::is_float_tile_v<V>, int> = 0>
inline V sign(V x) {
  V pos = (x > 0) & 1;
  V negv = (x < 0) & 1;
  return pos - negv;
}

// lax.nextafter(x, y) for float32 Tiles: the float after x in the direction
// of y, by the bit arithmetic Pallas lowers it to (pallas utils,
// nextafter_lowering_helper).
template <class V> inline V nextafter(V x, V y) {
  using U = Tile<std::uint32_t, 1, vector_traits<V>::size>;
  U x_as_int = intrin::bitcast<std::uint32_t>(x);
  U y_as_int = intrin::bitcast<std::uint32_t>(y);
  auto nan_input = (x != x) | (y != y);
  U result_for_nan = splat<U>(0x7FC00000u);
  const std::uint32_t sign_bit = 0x80000000u;
  U x_abs = x_as_int & ~sign_bit;
  U y_abs = y_as_int & ~sign_bit;
  auto x_and_y_are_equal = x == y;
  U zero = splat<U>(0u);
  auto x_is_zero = x_abs == zero;
  auto y_is_zero = y_abs == zero;
  U x_sign = x_as_int & sign_bit;
  U y_sign = y_as_int & sign_bit;
  U one = splat<U>(1u);
  U result_for_x_zero_y_non_zero = y_sign | one;
  auto signs_disagree = x_sign != y_sign;
  auto x_magnitude_larger_than_y = x_abs > y_abs;
  auto result_has_smaller_magnitude =
      x_magnitude_larger_than_y | signs_disagree;
  U minus_one = splat<U>(0xFFFFFFFFu);
  U magnitude_adjustment = result_has_smaller_magnitude ? minus_one : one;
  U result = x_as_int + magnitude_adjustment;
  U both = y_is_zero ? y_as_int : result_for_x_zero_y_non_zero;
  result = x_is_zero ? both : result;
  result = x_and_y_are_equal ? y_as_int : result;
  result = nan_input ? result_for_nan : result;
  return intrin::bitcast<detail::elem_t<V>>(result);
}

// lax.erf_inv for float32 Tiles, as jax evaluates it (lax/special.py,
// erf_inv_impl with erf.py's erf_inv_core, has_far_tail = False): a degree-8
// polynomial in w - 1.75 for w = -log((1 - |x|)(1 + |x|)) < 3.5, else in
// sqrt(w) - 3 with sqrt(w) split into a 12-bit head and a remainder.
template <class V> inline V erf_inv(V x) {
  using T = detail::elem_t<V>;
  V ax = abs(x);
  auto out_of_bounds = (ax > (T)1) | (x != x);
  auto is_one = ax == (T)1;
  V x_safe = (out_of_bounds | is_one) ? splat<V>((T)0) : x;
  V q_safe = (T)1 - abs(x_safe);
  // erf_inv_core(x_safe, q_safe)
  V ax2 = abs(x_safe);
  V w = (T)0 - log(q_safe * ((T)1 + ax2));
  auto cond = w < (T)3.5;
  auto idx = !cond;
  V w_safe = cond ? splat<V>((T)1) : w;
  V z = sqrt(w_safe);
  auto zi = intrin::bitcast<std::int32_t>(z) & (std::int32_t)-4096;
  V z_h = intrin::bitcast<T>(zi);
  V z_l = (w_safe - z_h * z_h) / (z + z_h);
  V shift = splat<V>((T)3);
  V t = cond ? w - (T)1.75 : z - shift;
#define TUDA_ERFINV_C_(A, B) V(idx ? splat<V>((T)(B)) : splat<V>((T)(A)))
  V c0 = TUDA_ERFINV_C_(0x1.508eb4p+0, -0x1.566be2p-3);
  V c1 = TUDA_ERFINV_C_(0x1.006e84p-2, 0x1.5cfceap-9);
  V c2 = TUDA_ERFINV_C_(-0x1.44d956p-11, 0x1.c06574p-8);
  V c3 = TUDA_ERFINV_C_(-0x1.f2946ep-10, -0x1.c3ce24p-9);
  V c4 = TUDA_ERFINV_C_(0x1.a737f8p-13, 0x1.2db682p-10);
  V c5 = TUDA_ERFINV_C_(0x1.026b3ap-16, -0x1.c6429ep-13);
  V c6 = TUDA_ERFINV_C_(-0x1.64551ep-18, -0x1.b5b046p-15);
  V c7 = TUDA_ERFINV_C_(0x1.5cd332p-24, 0x1.c345a0p-15);
  V c8 = TUDA_ERFINV_C_(0x1.938558p-24, -0x1.917454p-17);
#undef TUDA_ERFINV_C_
  V poly = polynomial(t, c0, c1, c2, c3, c4, c5, c6, c7, c8);
  V rem = (T)1 * z_l + poly;
  V tail_mag = (T)1 * z_h + rem;
  V sign_x = x_safe < (T)0 ? splat<V>((T)-1) : splat<V>((T)1);
  V central = x_safe * poly;
  V tail = sign_x * tail_mag;
  V res = cond ? central : tail;
  V inf = splat<V>(__builtin_huge_valf());
  V at_one = x * inf;
  V r1 = is_one ? at_one : res;
  return out_of_bounds ? splat<V>(__builtin_nanf("")) : r1;
}

// --- Shape helpers built from the intrinsics, in Pallas's lowering order --

namespace detail {
// Pads dim D of an MxN Tile with Lo / Hi copies of v (lowering.py,
// _pad_lowering_rule: concatenate the low pad, then the high pad).
template <int D, int M, int N, int Lo, int Hi, bool L = (Lo > 0),
          bool H = (Hi > 0)>
struct pad_ax_ {
  template <class V, class T> static V go(V x, T) { return x; }
};
template <int D, int M, int N, int Lo, int Hi>
struct pad_ax_<D, M, N, Lo, Hi, true, false> {
  template <class V, class T> static auto go(V x, T v) {
    return concatenate<D, D == 0 ? M + Lo : M, D == 0 ? N : N + Lo>(
        full<T, D == 0 ? Lo : M, D == 0 ? N : Lo>(v), x);
  }
};
template <int D, int M, int N, int Lo, int Hi>
struct pad_ax_<D, M, N, Lo, Hi, false, true> {
  template <class V, class T> static auto go(V x, T v) {
    return concatenate<D, D == 0 ? M + Hi : M, D == 0 ? N : N + Hi>(
        x, full<T, D == 0 ? Hi : M, D == 0 ? N : Hi>(v));
  }
};
template <int D, int M, int N, int Lo, int Hi>
struct pad_ax_<D, M, N, Lo, Hi, true, true> {
  template <class V, class T> static auto go(V x, T v) {
    return pad_ax_<D, D == 0 ? M + Lo : M, D == 0 ? N : N + Lo, 0, Hi>::go(
        pad_ax_<D, M, N, Lo, 0>::go(x, v), v);
  }
};
// Collects K copies of x, then concatenates them in one op.
template <int D, int M, int N, int K> struct tile_ {
  template <class V, class... Xs> static auto go(V x, Xs... xs) {
    return tile_<D, M, N, K - 1>::go(x, xs..., x);
  }
};
template <int D, int M, int N> struct tile_<D, M, N, 0> {
  template <class V, class... Xs> static auto go(V, Xs... xs) {
    return concatenate<D, D == 0 ? int(sizeof...(Xs)) * M : M,
                       D == 0 ? N : int(sizeof...(Xs)) * N>(xs...);
  }
};
} // namespace detail

// jnp.pad(x, ((LoR, HiR), (LoC, HiC)), constant_values=v) on an MxN Tile.
template <int LoR, int HiR, int LoC, int HiC, int M, int N, class V>
inline auto pad(V x, detail::elem_t<V> v) {
  static_assert(LoR >= 0 && HiR >= 0 && LoC >= 0 && HiC >= 0,
                "tuda::pad: negative padding is not supported");
  return detail::pad_ax_<1, M + LoR + HiR, N, LoC, HiC>::go(
      detail::pad_ax_<0, M, N, LoR, HiR>::go(x, v), v);
}

// jnp.tile(x, (K, 1)) for D = 0, (1, K) for D = 1, on an MxN Tile.
template <int D, int K, int M, int N, class V> inline auto tile(V x) {
  return detail::tile_<D, M, N, K>::go(x);
}

// jnp.take_along_axis(x, idx, axis=D) on an MxN Tile: negative indices
// count from the end, as in Pallas's gather lowering.
template <int D, int M, int N, class V, class I>
inline V take_along(V x, I idx) {
  return gather<D>(x, idx < 0 ? idx + (D == 0 ? M : N) : idx);
}

// lax.dynamic_slice(x, start, (SM, SN)) along dim D of an MxN Tile, the
// other dim starting at 0: the start is wrapped if negative and clamped,
// then the Tile is rotated so the slice comes first and extracted (Pallas's
// dynamic_slice lowering).
template <int D, int SM, int SN, int M, int N, class V>
inline auto dynamic_slice(V x, int start) {
  constexpr int dim = D == 0 ? M : N;
  constexpr int size = D == 0 ? SM : SN;
  int s = start < 0 ? start + dim : start;
  int c = min(max(s, 0), dim - size);
  return extract<0, 0, SM, SN, M, N>(roll<D>(x, dim - c));
}

// Pallas pl.run_scoped: calls `body` with one fresh buffer per type in Refs
// and returns what `body` returns (nothing, a scalar or a Tile; never one of
// the buffers, which die with the body).
//
//   tuda::store(o, tuda::run_scoped<tuda::VmemRef<float, 8, 128>>(
//       [&](tuda::VmemRef<float, 8, 128> tmp) {
//         tuda::store(tmp, tuda::load(x) * 2.0f);
//         return tuda::load(tmp) + tuda::load(x);
//       }));
//
// Mosaic: tpu.region { memref.alloca ...; <body>; tpu.yield }. This is an
// ordinary helper that tpu-opt inlines; the braces below make the C++ block
// (a cir.scope) that tpu-opt turns into the tpu.region.
// Two overloads instead of `if constexpr`: tpu-opt inlines only helpers whose
// return statement is at the top level of the function body.
template <class... Refs, class F>
inline auto run_scoped(F &&body) -> std::enable_if_t<
    std::is_void<decltype(body(std::declval<
                 typename detail::check_scoped_ref<Refs>::type>()...))>::value> {
  {
    body(intrin::scoped_alloc<Refs>()...);
  }
}

template <class... Refs, class F,
          class R = decltype(std::declval<F &>()(
              std::declval<typename detail::check_scoped_ref<Refs>::type>()...))>
inline auto run_scoped(F &&body) -> std::enable_if_t<!std::is_void<R>::value, R> {
  static_assert(!detail::is_block_ref<R>::value,
                "TUDA: a run_scoped buffer cannot be returned; it only lives "
                "while the run_scoped body runs");
  R result;
  {
    result = body(intrin::scoped_alloc<Refs>()...);
  }
  return result;
}

// ---- Fluent member method definitions on Ref / Window / SemArray ---------
// All wrappers are inline templates forwarding straight to tuda::intrin so
// tpu-opt inlines them cleanly with zero ABI change (sizeof == sizeof(void*)).

template <class T, int... Dims>
template <int Z>
inline auto VmemRef<T, Dims...>::load() const {
  return ::tuda::intrin::load(*this);
}
template <class T, int... Dims>
template <int M, int N, class... Idx>
inline auto VmemRef<T, Dims...>::load(Idx... idx) const {
  return ::tuda::intrin::load<M, N>(*this, idx...);
}
template <class T, int... Dims>
template <int A, int B, int C, class... Idx>
inline auto VmemRef<T, Dims...>::load(Idx... idx) const {
  return ::tuda::intrin::load<A, B, C>(*this, idx...);
}
template <class T, int... Dims>
template <class V>
inline void VmemRef<T, Dims...>::store(V v) const {
  ::tuda::intrin::store(*this, v);
}
template <class T, int... Dims>
template <int M, int N, class V, class... Idx>
inline void VmemRef<T, Dims...>::store(V v, Idx... idx) const {
  ::tuda::intrin::store<M, N>(*this, v, idx...);
}
template <class T, int... Dims>
template <int A, int B, int C, class V, class... Idx>
inline void VmemRef<T, Dims...>::store(V v, Idx... idx) const {
  ::tuda::intrin::store<A, B, C>(*this, v, idx...);
}
template <class T, int... Dims>
template <int M, int N, class V, class Mask, class... Idx>
inline void VmemRef<T, Dims...>::store_masked(V v, Mask m, Idx... idx) const {
  ::tuda::intrin::store_masked<M, N>(*this, v, m, idx...);
}
template <class T, int... Dims>
template <int A, int B, int C, class V, class Mask, class... Idx>
inline void VmemRef<T, Dims...>::store_masked(V v, Mask m, Idx... idx) const {
  ::tuda::intrin::store_masked<A, B, C>(*this, v, m, idx...);
}
template <class T, int... Dims>
template <int... S, class... Off>
inline auto VmemRef<T, Dims...>::slice(Off... off) const {
  return ::tuda::intrin::slice<S...>(*this, off...);
}
template <class T, int... Dims>
template <class... Idx>
inline auto VmemRef<T, Dims...>::at(Idx... idx) const {
  return ::tuda::intrin::at(*this, idx...);
}
template <class T, int... Dims>
template <int M, int N, class... Idx>
inline auto VmemRef<T, Dims...>::at(Idx... idx) const {
  return ::tuda::intrin::at<M, N>(*this, idx...);
}
template <class T, int... Dims>
template <class Idx, int R,
          std::enable_if_t<(R >= 3) && std::is_integral<Idx>::value, int>>
inline auto VmemRef<T, Dims...>::operator[](Idx i) const {
  return ::tuda::intrin::at(*this, i);
}

template <class T, int... Dims>
template <class... Idx>
inline T SmemRef<T, Dims...>::load(Idx... idx) const {
  return ::tuda::intrin::sload(*this, idx...);
}
template <class T, int... Dims>
template <class... Idx>
inline void SmemRef<T, Dims...>::store(T v, Idx... idx) const {
  ::tuda::intrin::sstore(*this, v, idx...);
}
template <class T, int... Dims>
template <class Idx, int R,
          std::enable_if_t<(R == 1) && std::is_integral<Idx>::value, int>>
inline T SmemRef<T, Dims...>::operator[](Idx i) const {
  return ::tuda::intrin::sload(*this, i);
}

template <class T, int... Dims>
template <int... S, class... Off>
inline auto AnyRef<T, Dims...>::slice(Off... off) const {
  return ::tuda::intrin::slice<S...>(*this, off...);
}
template <class T, int... Dims>
template <class... Idx>
inline auto AnyRef<T, Dims...>::at(Idx... idx) const {
  return ::tuda::intrin::at(*this, idx...);
}
template <class T, int... Dims>
template <int M, int N, class... Idx>
inline auto AnyRef<T, Dims...>::at(Idx... idx) const {
  return ::tuda::intrin::at<M, N>(*this, idx...);
}
template <class T, int... Dims>
template <class Idx, int R,
          std::enable_if_t<(R >= 2) && std::is_integral<Idx>::value, int>>
inline auto AnyRef<T, Dims...>::operator[](Idx i) const {
  return ::tuda::intrin::at(*this, i);
}

template <class T, int... Dims>
template <int... S, class... Off>
inline auto HbmRef<T, Dims...>::slice(Off... off) const {
  return ::tuda::intrin::slice<S...>(*this, off...);
}
template <class T, int... Dims>
template <class... Idx>
inline auto HbmRef<T, Dims...>::at(Idx... idx) const {
  return ::tuda::intrin::at(*this, idx...);
}
template <class T, int... Dims>
template <int M, int N, class... Idx>
inline auto HbmRef<T, Dims...>::at(Idx... idx) const {
  return ::tuda::intrin::at<M, N>(*this, idx...);
}
template <class T, int... Dims>
template <class Idx, int R,
          std::enable_if_t<(R >= 2) && std::is_integral<Idx>::value, int>>
inline auto HbmRef<T, Dims...>::operator[](Idx i) const {
  return ::tuda::intrin::at(*this, i);
}

template <int... N>
template <class Idx, std::enable_if_t<std::is_integral<Idx>::value, int>>
inline auto DmaSemArray<N...>::operator[](Idx i) const {
  return ::tuda::intrin::at(*this, i);
}
template <int... N>
template <class... Idx>
inline auto DmaSemArray<N...>::at(Idx... idx) const {
  return ::tuda::intrin::at(*this, idx...);
}

template <int... N>
template <class Idx, std::enable_if_t<std::is_integral<Idx>::value, int>>
inline auto SemArray<N...>::operator[](Idx i) const {
  return ::tuda::intrin::at(*this, i);
}
template <int... N>
template <class... Idx>
inline auto SemArray<N...>::at(Idx... idx) const {
  return ::tuda::intrin::at(*this, idx...);
}

template <class Ref, auto... Index>
template <int Z, int Sp, std::enable_if_t<Sp == 0, int>>
inline auto Window<Ref, Index...>::load() const {
  return ::tuda::intrin::load(*this);
}
template <class Ref, auto... Index>
template <int M, int N, class... Idx>
inline auto Window<Ref, Index...>::load(Idx... idx) const {
  return ::tuda::intrin::load<M, N>(*this, idx...);
}
template <class Ref, auto... Index>
template <int A, int B, int C, class... Idx>
inline auto Window<Ref, Index...>::load(Idx... idx) const {
  return ::tuda::intrin::load<A, B, C>(*this, idx...);
}
template <class Ref, auto... Index>
template <class... Idx, int Sp, std::enable_if_t<Sp == 1, int>>
inline typename Window<Ref, Index...>::element_type
Window<Ref, Index...>::load(Idx... idx) const {
  return ::tuda::intrin::sload(*this, idx...);
}
template <class Ref, auto... Index>
template <class V, int Sp, std::enable_if_t<Sp == 0, int>>
inline void Window<Ref, Index...>::store(V v) const {
  ::tuda::intrin::store(*this, v);
}
template <class Ref, auto... Index>
template <class... Idx, int Sp, std::enable_if_t<Sp == 1, int>>
inline void Window<Ref, Index...>::store(element_type v, Idx... idx) const {
  ::tuda::intrin::sstore(*this, v, idx...);
}
template <class Ref, auto... Index>
template <int M, int N, class V, class... Idx>
inline void Window<Ref, Index...>::store(V v, Idx... idx) const {
  ::tuda::intrin::store<M, N>(*this, v, idx...);
}
template <class Ref, auto... Index>
template <int A, int B, int C, class V, class... Idx>
inline void Window<Ref, Index...>::store(V v, Idx... idx) const {
  ::tuda::intrin::store<A, B, C>(*this, v, idx...);
}
template <class Ref, auto... Index>
template <int M, int N, class V, class Mask, class... Idx>
inline void Window<Ref, Index...>::store_masked(V v, Mask m, Idx... idx) const {
  ::tuda::intrin::store_masked<M, N>(*this, v, m, idx...);
}
template <class Ref, auto... Index>
template <int A, int B, int C, class V, class Mask, class... Idx>
inline void Window<Ref, Index...>::store_masked(V v, Mask m, Idx... idx) const {
  ::tuda::intrin::store_masked<A, B, C>(*this, v, m, idx...);
}
template <class Ref, auto... Index>
template <int... S, class... Off>
inline auto Window<Ref, Index...>::slice(Off... off) const {
  return ::tuda::intrin::slice<S...>(*this, off...);
}
template <class Ref, auto... Index>
template <class... Idx>
inline auto Window<Ref, Index...>::at(Idx... idx) const {
  return ::tuda::intrin::at(*this, idx...);
}
template <class Ref, auto... Index>
template <int M, int N, class... Idx>
inline auto Window<Ref, Index...>::at(Idx... idx) const {
  return ::tuda::intrin::at<M, N>(*this, idx...);
}
template <class Ref, auto... Index>
template <class Idx, int Sp, int R,
          std::enable_if_t<Sp == 1 && R == 1 && std::is_integral<Idx>::value,
                           int>>
inline typename Window<Ref, Index...>::element_type
Window<Ref, Index...>::operator[](Idx i) const {
  return ::tuda::intrin::sload(*this, i);
}
template <class Ref, auto... Index>
template <class Idx, int Sp, int R,
          std::enable_if_t<Sp == 0 && R >= 3 && std::is_integral<Idx>::value,
                           int>>
inline auto Window<Ref, Index...>::operator[](Idx i) const {
  return ::tuda::intrin::at(*this, i);
}

} // namespace tuda

#undef TUDA_INTRIN_BODY

#endif // TUDA_INTRIN_H
