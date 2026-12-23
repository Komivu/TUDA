// Shared by the C++ subset corpus (cxx_subset.py): block types, the grid and,
// with -DPROBE_HOST, definitions of the few intrinsics the kernels use, so that
// the host compiler builds the same kernels as the reference.
#ifndef TUDA_TEST_CXX_PROBE_H
#define TUDA_TEST_CXX_PROBE_H

#include <tuda/tuda.h>

using namespace tuda;

#define KERNEL TUDA_KERNEL("grid=4", "semantics=parallel")
using FB = Window<VmemRef<float, 8, 128>, i, 0>;
using IB = Window<VmemRef<std::int32_t, 8, 128>, i, 0>;
using F = Tile<float, 8, 128>;
using I = Tile<std::int32_t, 8, 128>;

inline F ff(float v) { return full<float, 8, 128>(v); }
inline I fi(int v) { return full<std::int32_t, 8, 128>(v); }
inline int pid() { return program_id<0>(); }

#ifdef PROBE_HOST
#include <cstdlib>
#include <cstring>

inline int probe_pid = 0;

namespace tuda::intrin {
template <int D> typename detail::check_grid_dim<D>::type program_id() {
  return probe_pid;
}
template <int D> typename detail::check_grid_dim<D>::type num_programs() {
  return 4;
}
template <class T, int M, int N> Tile<T, M, N> full(T value) {
  Tile<T, M, N> v = value;
  return v;
}
template <int M, int N, int D> Tile<std::int32_t, M, N> iota() {
  Tile<std::int32_t, M, N> v;
  for (int k = 0; k < M * N; ++k)
    v[k] = D == 0 ? k / N : k % N;
  return v;
}
template <class V> V copysign(V a, V b) {
  return __builtin_elementwise_copysign(a, b);
}
template <class T, int... D>
typename detail::whole_block<T, D...>::tile load(VmemRef<T, D...> ref) {
  typename detail::whole_block<T, D...>::tile v;
  std::memcpy(&v, ref.ptr, sizeof v);
  return v;
}
template <class T, int... D>
void store(VmemRef<T, D...> ref,
           typename detail::whole_block<T, D...>::tile value) {
  std::memcpy(ref.ptr, &value, sizeof value);
}
template <class T, int... D, auto... Map>
typename detail::whole_block<T, D...>::tile
load(Window<VmemRef<T, D...>, Map...> ref) {
  typename detail::whole_block<T, D...>::tile v;
  std::memcpy(&v, ref.ptr, sizeof v);
  return v;
}
template <class T, int... D, auto... Map>
void store(Window<VmemRef<T, D...>, Map...> ref,
           typename detail::whole_block<T, D...>::tile value) {
  std::memcpy(ref.ptr, &value, sizeof value);
}
// A buffer of the scoped / empty_ref kind; one test kernel frees nothing.
template <class Ref> typename detail::check_scoped_ref<Ref>::type scoped_alloc() {
  return {static_cast<typename detail::ref_traits<Ref>::element_type *>(
      std::calloc(1, 1 << 16))};
}
template <class Ref> typename detail::check_scoped_ref<Ref>::type empty_ref() {
  return scoped_alloc<Ref>();
}
} // namespace tuda::intrin
#endif

#endif // TUDA_TEST_CXX_PROBE_H
