// C arrays, std::array and constant tables.
#include "probe.h"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <iterator>

//@ array_scalar_const_index
KERNEL void array_scalar_const_index(FB x, FB o) {
  int a[3] = {1, 2, pid()};
  a[1] += a[2];
  store(o, load(x) + float(a[0] + a[1] * 10));
}

//@ array_scalar_loop
KERNEL void array_scalar_loop(FB x, FB o) {
  int a[4];
  for (int k = 0; k < 4; ++k)
    a[k] = k * k + pid();
  int s = 0;
  for (int k = 0; k < 4; ++k)
    s = s * 2 + a[k];
  store(o, load(x) + float(s));
}

//@ array_scalar_runtime_index
KERNEL void array_scalar_runtime_index(FB x, FB o) {
  float w[4] = {0.5f, 1.5f, -2.0f, 4.0f};
  w[pid()] += 1.0f;
  store(o, load(x) * w[pid()] + w[3 - pid()]);
}

//@ array_tiles_const_index
KERNEL void array_tiles_const_index(FB x, FB y, FB o) {
  F t[3] = {load(x), load(y), ff(1.0f)};
  t[2] = t[0] * t[1] + t[2];
  t[0] = t[2] - t[0];
  store(o, t[0]);
}

//@ array_tiles_loop
KERNEL void array_tiles_loop(FB x, FB o) {
  F t[4];
  for (int k = 0; k < 4; ++k)
    t[k] = load(x) * float(k + 1);
  F s = ff(0.0f);
  for (int k = 0; k < 4; ++k)
    s = s * 0.5f + t[k];
  store(o, s);
}

//@ array_tiles_runtime_index
KERNEL void array_tiles_runtime_index(FB x, FB y, FB o) {
  F t[2] = {load(x), load(y)};
  t[pid() & 1] = t[pid() & 1] * 2.0f;
  store(o, t[0] - t[1]);
}

//@ std_array_scalars
KERNEL void std_array_scalars(FB x, FB o) {
  std::array<int, 4> a{3, 1, 4, 1};
  a[1] = pid();
  int s = 0;
  for (std::size_t k = 0; k < a.size(); ++k)
    s = s * 3 + a[k];
  store(o, load(x) + float(s));
}

//@ std_array_tiles
KERNEL void std_array_tiles(FB x, FB y, FB o) {
  std::array<F, 2> t{load(x), load(y)};
  t[0] = t[0] + t[1];
  std::get<1>(t) = t[0] * 2.0f;
  store(o, t.at(1) - t.front());
}

//@ std_array_range_for
KERNEL void std_array_range_for(FB x, FB o) {
  std::array<float, 3> c{0.5f, 0.25f, 2.0f};
  F t = load(x);
  for (float s : c)
    t = t * s + 1.0f;
  store(o, t);
}

//@ range_for_c_array
KERNEL void range_for_c_array(FB x, FB o) {
  const float c[] = {0.5f, 0.25f, 2.0f};
  F t = load(x);
  for (float s : c)
    t = t * s + 1.0f;
  store(o, t);
}

//@ range_for_modify
KERNEL void range_for_modify(FB x, FB o) {
  int a[3] = {1, 2, 3};
  for (int &v : a)
    v = v * 2 + pid();
  store(o, load(x) + float(a[0] * 100 + a[1] * 10 + a[2]));
}

//@ range_for_init_list
KERNEL void range_for_init_list(FB x, FB o) {
  F t = load(x);
  for (float s : {0.5f, 2.0f, 4.0f})
    t = t * s + 1.0f;
  store(o, t);
}

//@ constexpr_table_local
KERNEL void constexpr_table_local(FB x, FB o) {
  constexpr float table[4] = {1.0f, 0.5f, -2.0f, 8.0f};
  store(o, load(x) * table[pid()] + table[1]);
}

//@ constexpr_table_static_local
KERNEL void constexpr_table_static_local(FB x, FB o) {
  static constexpr int table[] = {7, 5, 3, 2};
  int s = 0;
  for (int k = 0; k <= pid(); ++k)
    s += table[k];
  store(o, load(x) + float(s));
}

//@ constexpr_table_global
constexpr float kGains[4] = {1.0f, 3.0f, 0.25f, -1.0f};
KERNEL void constexpr_table_global(FB x, FB o) {
  store(o, load(x) * kGains[pid()]);
}

//@ constexpr_std_array_global
constexpr std::array<int, 5> kPerm{4, 2, 0, 1, 3};
KERNEL void constexpr_std_array_global(FB x, FB o) {
  int p = pid();
  for (int k = 0; k < 3; ++k)
    p = kPerm[p];
  store(o, load(x) + float(p));
}

//@ constexpr_table_computed
constexpr auto make_squares() {
  std::array<int, 6> a{};
  for (int k = 0; k < 6; ++k)
    a[k] = k * k;
  return a;
}
inline constexpr auto kSquares = make_squares();
KERNEL void constexpr_table_computed(FB x, FB o) {
  store(o, load(x) + float(kSquares[pid() + 2]));
}

//@ constexpr_table_struct
struct StageDesc {
  int steps;
  float gain;
};
constexpr StageDesc kStages[] = {{1, 0.5f}, {2, 2.0f}, {3, -1.0f}, {0, 4.0f}};
KERNEL void constexpr_table_struct(FB x, FB o) {
  const StageDesc &s = kStages[pid()];
  F t = load(x);
  for (int k = 0; k < s.steps; ++k)
    t = t * s.gain + 1.0f;
  store(o, t);
}

//@ constexpr_table_2d
constexpr int kNext[2][4] = {{1, 2, 3, 0}, {3, 0, 1, 2}};
KERNEL void constexpr_table_2d(FB x, FB o) {
  int s = 0;
  for (int k = 0; k < 2; ++k)
    s = s * 10 + kNext[k][pid()];
  store(o, load(x) + float(s));
}

//@ array_2d
KERNEL void array_2d(FB x, FB o) {
  int m[2][3] = {{1, 2, 3}, {4, 5, 6}};
  int t[3][2];
  for (int r = 0; r < 2; ++r)
    for (int c = 0; c < 3; ++c)
      t[c][r] = m[r][c] + pid();
  store(o, load(x) + float(t[0][1] * 100 + t[2][0]));
}

//@ array_in_struct
struct Hist {
  int bins[3] = {0, 0, 0};
  void add(int v) { ++bins[v % 3]; }
};
KERNEL void array_in_struct(FB x, FB o) {
  Hist h;
  for (int k = 0; k <= pid() + 2; ++k)
    h.add(k);
  store(o, load(x) + float(h.bins[0] * 100 + h.bins[1] * 10 + h.bins[2]));
}

//@ array_of_structs
struct Head {
  F v;
  int n;
};
KERNEL void array_of_structs(FB x, FB y, FB o) {
  Head h[2] = {{load(x), 1}, {load(y), 2}};
  for (int k = 0; k < 2; ++k)
    h[k].v = h[k].v * float(h[k].n);
  store(o, h[0].v + h[1].v);
}

//@ array_param
template <int N> int total(const int (&a)[N]) {
  int s = 0;
  for (int k = 0; k < N; ++k)
    s += a[k];
  return s;
}
KERNEL void array_param(FB x, FB o) {
  int a[] = {1, 2, 3, pid()};
  store(o, load(x) + float(total(a) + int(std::size(a))));
}

//@ array_pointer_param
inline float dot(const float *a, const float *b, int n) {
  float s = 0.0f;
  for (int k = 0; k < n; ++k)
    s += a[k] * b[k];
  return s;
}
KERNEL void array_pointer_param(FB x, FB o) {
  float a[3] = {1.0f, 2.0f, 3.0f}, b[3] = {0.5f, float(pid()), 2.0f};
  store(o, load(x) * dot(a, b, 3));
}

//@ array_copy
KERNEL void array_copy(FB x, FB o) {
  std::array<int, 3> a{1, 2, 3};
  std::array<int, 3> b = a;
  b[0] = pid();
  a = b;
  a[2] = 9;
  store(o, load(x) + float(a[0] * 100 + b[2] * 10 + a[2]));
}

//@ array_zero_init
KERNEL void array_zero_init(FB x, FB o) {
  int a[8] = {};
  float f[4] = {1.0f};
  a[pid()] = 5;
  store(o, load(x) + float(a[0] + a[1] * 2 + a[7]) + f[0] + f[3]);
}

//@ array_of_refs
KERNEL void array_of_refs(FB x, FB y, FB o) {
  VmemRef<float, 8, 128> r[2] = {{x.ptr}, {y.ptr}};
  F t = ff(0.0f);
  for (int k = 0; k < 2; ++k)
    t = t * 2.0f + load(r[k]);
  store(o, t);
}

//@ array_pointer_walk
KERNEL void array_pointer_walk(FB x, FB o) {
  int a[4] = {1, 2, 3, 4};
  int s = 0;
  for (const int *p = a; p != a + 4; ++p)
    s = s * 2 + *p;
  store(o, load(x) + float(s));
}

//@ array_sort_network
KERNEL void array_sort_network(FB x, FB o) {
  int a[4] = {3, pid(), 2, 1};
  for (int n = 0; n < 4; ++n)
    for (int k = 0; k + 1 < 4; ++k)
      if (a[k] > a[k + 1]) {
        int t = a[k];
        a[k] = a[k + 1];
        a[k + 1] = t;
      }
  store(o, load(x) + float(a[0] * 1000 + a[1] * 100 + a[2] * 10 + a[3]));
}

//@ array_big_loop
KERNEL void array_big_loop(FB x, FB o) {
  int a[200];
  for (int k = 0; k < 200; ++k)
    a[k] = k * pid();
  int s = 0;
  for (int k = 199; k >= 0; k -= 3)
    s = s * 7 + a[k];
  store(o, load(x) + float(s & 1023));
}

//@ array_big_runtime_loop
KERNEL void array_big_runtime_loop(FB x, FB o) {
  int fib[40] = {1, 1};
  for (int k = 2; k < 20 + pid(); ++k)
    fib[k] = (fib[k - 1] + fib[k - 2]) & 4095;
  store(o, load(x) + float(fib[19 + pid()]));
}

//@ array_nested_loops
KERNEL void array_nested_loops(FB x, FB o) {
  int m[6][6] = {}, v[6] = {1, 2, 3, 4, 5, 6 + pid()};
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 6; ++c)
      for (int k = 0; k < 3; ++k)
        m[r][c] += (r + k) * v[c] - c;
  int s = 0;
  for (auto &row : m)
    for (int e : row)
      s = (s * 5 + e) & 0xffff;
  store(o, load(x) + float(s));
}

//@ array_loop_break
KERNEL void array_loop_break(FB x, FB o) {
  const int limits[5] = {1, 3, 5, 9, 99};
  int found = -1;
  for (int k = 0; k < 5; ++k)
    if (limits[k] > pid() * 2) {
      found = limits[k];
      break;
    }
  store(o, load(x) + float(found));
}

//@ constexpr_table_big
constexpr auto kSine = [] {
  std::array<float, 256> a{};
  for (int k = 0; k < 256; ++k)
    a[k] = float((k * 37) % 101) * 0.25f;
  return a;
}();
KERNEL void constexpr_table_big(FB x, FB o) {
  float s = 0.0f;
  for (int k = 0; k < 4; ++k)
    s += kSine[(pid() * 61 + k * 17) & 255];
  store(o, load(x) + s);
}

//@ constexpr_table_of_tables
struct Row {
  int n;
  float w[3];
};
constexpr Row kRows[2][2] = {{{1, {1, 2, 3}}, {2, {4, 5, 6}}},
                             {{3, {7, 8, 9}}, {1, {0.5f, 0.25f, 0.125f}}}};
KERNEL void constexpr_table_of_tables(FB x, FB o) {
  const Row &r = kRows[pid() >> 1][pid() & 1];
  F t = load(x);
  for (int k = 0; k < r.n; ++k)
    t = t * r.w[k] + 1.0f;
  store(o, t);
}

//@ constexpr_table_pointers
constexpr int kOdd[] = {1, 3, 5}, kEven[] = {2, 4, 6};
constexpr const int *kLists[] = {kOdd, kEven};
KERNEL void constexpr_table_pointers(FB x, FB o) {
  int s = 0;
  for (const int *list : kLists)
    for (int k = 0; k < 3; ++k)
      s = s * 10 + list[k];
  store(o, load(x) + float(s));
}

//@ string_table
KERNEL void string_table(FB x, FB o) {
  const char *name = "tuda";
  int s = 0;
  for (const char *p = name; *p; ++p)
    s = s * 3 + (*p - 'a');
  store(o, load(x) + float(s + name[pid()]));
}

//@ array_tile_history
KERNEL void array_tile_history(FB x, FB o) {
  F ring[3] = {load(x), ff(1.0f), ff(2.0f)};
  int head = 0;
  for (int k = 0; k < 5; ++k) {
    F next = ring[head] * 0.5f + ring[(head + 1) % 3];
    head = (head + 2) % 3;
    ring[head] = next;
  }
  store(o, ring[0] + ring[1] * 2.0f + ring[2] * 4.0f);
}

//@ array_std_algorithms
KERNEL void array_std_algorithms(FB x, FB o) {
  std::array<int, 6> a{};
  std::fill(a.begin(), a.end(), 2);
  a[pid()] = 9;
  std::array<int, 6> b{};
  std::copy(a.begin(), a.end(), b.begin());
  int s = 0;
  for (auto it = b.rbegin(); it != b.rend(); ++it)
    s = s * 3 + *it;
  store(o, load(x) + float(s));
}

//@ array_span_like
struct View {
  const float *data;
  int size;
  const float *begin() const { return data; }
  const float *end() const { return data + size; }
  float operator[](int k) const { return data[k]; }
};
inline float mean(View v) {
  float s = 0.0f;
  for (float e : v)
    s += e;
  return s * 0.25f + v[v.size - 1];
}
KERNEL void array_span_like(FB x, FB o) {
  float a[4] = {1.0f, 2.0f, float(pid()), 4.0f};
  store(o, load(x) + mean({a, 4}) + mean({a + 1, 2}));
}
