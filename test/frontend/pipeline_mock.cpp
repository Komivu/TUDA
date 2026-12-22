// Exercise emit_pipeline's DMA schedule without a TPU or MLIR. Each DMA is
// deliberately deferred until wait: starting a second transfer in a slot,
// reading an in-flight input, or overwriting an in-flight output is an error.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <tuda/tuda.h>

#include <array>
#include <cassert>
#include <cstring>
#include <map>

namespace {
constexpr int rows = 8, cols = 128, block = rows * cols;
float tile_store[3][7 * block];
int sems[3][7], nbuf, nsem;
struct Pending { float *src, *dst; };
std::map<int *, Pending> transfers;

template <template <class, int...> class R, class T, int D, int... Tail>
constexpr int extent(R<T, D, Tail...>) { return D; }
} // namespace

namespace tuda::intrin {
template <class Ref> typename detail::check_scoped_ref<Ref>::type scoped_alloc() {
  if constexpr (detail::ref_traits<Ref>::space == 4) {
    assert(nsem < 3 && Ref::size <= 7);
    return {sems[nsem++]};
  } else {
    assert(nbuf < 3 && extent(Ref{}) <= 7);
    return {tile_store[nbuf++]};
  }
}

template <class Ref> typename detail::at_result<Ref>::type at(Ref ref, int i) {
  if constexpr (detail::ref_traits<Ref>::space == 4) {
    assert(i >= 0 && i < Ref::size);
    return {ref.ptr + i};
  } else {
    assert(i >= 0 && i < extent(ref));
    return {ref.ptr + i * block};
  }
}

template <int... Sizes, class Ref, class... Off, class>
typename detail::slice_result<Ref, Sizes...>::type slice(Ref ref, Off... off) {
  int offsets[] = {off...};
  assert(offsets[0] % rows == 0 && offsets[1] == 0);
  assert(offsets[0] >= 0 && offsets[0] + rows <= extent(ref));
  return {ref.ptr + offsets[0] * cols};
}

template <class Src, class Dst>
typename detail::dma_check<Src, Dst>::type dma_start(Src src, Dst dst, DmaSem sem) {
  for (auto &entry : transfers) assert(entry.second.dst != dst.ptr);
  bool inserted = transfers.emplace(sem.ptr, Pending{src.ptr, dst.ptr}).second;
  assert(inserted);
}

template <class Src, class Dst>
typename detail::dma_check<Src, Dst>::type dma_wait(Src src, Dst dst, DmaSem sem) {
  auto p = transfers.at(sem.ptr);
  assert(p.src == src.ptr && p.dst == dst.ptr);
  std::memcpy(dst.ptr, src.ptr, block * sizeof(float));
  transfers.erase(sem.ptr);
}

template <int M, int N, class Ref, class... Idx, class>
Tile<typename detail::vmem_ref_check<Ref>::T, M, N> load(Ref ref, Idx... idx) {
  int indices[] = {idx...};
  float *src = at(ref, indices[0]).ptr;
  for (auto &entry : transfers) assert(entry.second.dst != src);
  Tile<float, M, N> v;
  std::memcpy(&v, src, sizeof v);
  return v;
}

template <int M, int N, class Ref, class... Idx, class>
void store(Ref ref, Tile<typename detail::vmem_ref_check<Ref>::T, M, N> v,
           Idx... idx) {
  int indices[] = {idx...};
  float *dst = at(ref, indices[0]).ptr;
  for (auto &entry : transfers) assert(entry.second.src != dst);
  std::memcpy(dst, &v, sizeof v);
}
} // namespace tuda::intrin

template <int G, int X, int Y> void test() {
  nbuf = nsem = 0;
  std::array<float, G * block> x, y, o{};
  for (size_t i = 0; i < o.size(); ++i) {
    x[i] = float(2 * i + 1);
    y[i] = float(i);
  }
  using A = tuda::AnyRef<float, G * rows, cols>;
  // Subtraction exposes accidentally swapping the two streams.
  auto body = [](auto a, auto b) { return a - b; };
  if constexpr (X == Y)
    tuda::emit_pipeline<G, rows, X>(A{x.data()}, A{y.data()}, A{o.data()}, body);
  else
    tuda::emit_pipeline<G, rows, X, Y>(A{x.data()}, A{y.data()}, A{o.data()}, body);
  assert(transfers.empty());
  for (size_t i = 0; i < o.size(); ++i) assert(o[i] == x[i] - y[i]);
}

int main() {
  test<1, 2, 2>();
  test<2, 3, 2>();
  test<7, 2, 3>();
  test<8, 3, 3>();
  test<9, 4, 5>();
  test<14, 7, 6>();
}
