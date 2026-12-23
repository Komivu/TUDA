// Integer, bool and float scalar arithmetic.
#include "probe.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <type_traits>

// A 64-bit number that is only known at run time.
inline std::int64_t wide(I t, int r) {
  int hi = t[r * 128] * 40503 + pid(), lo = t[r * 128 + 1] * 1597334677;
  return std::int64_t((std::uint64_t(unsigned(hi)) << 32) | unsigned(lo));
}
inline int fold(std::int64_t v) { return int(v) ^ int(v >> 32) * 31; }

//@ int64_arithmetic
KERNEL void int64_arithmetic(FB x, FB o) {
  std::int64_t a = 100000 + pid();
  std::int64_t b = a * a; // needs 64 bits
  int lo = int(b % 1000), hi = int(b / 1000000000);
  store(o, load(x) + float(lo + hi));
}

//@ int64_small
KERNEL void int64_small(FB x, FB o) {
  long a = pid();
  long long b = a * 3 + 1;
  store(o, load(x) + float(b - a));
}

//@ int16_int8_arithmetic
KERNEL void int16_int8_arithmetic(FB x, FB o) {
  std::int16_t a = std::int16_t(30000 + pid());
  a = std::int16_t(a + 10000); // wraps
  std::int8_t b = std::int8_t(100 + pid() * 20);
  std::uint8_t c = std::uint8_t(b);
  store(o, load(x) + float(a / 100 + b + c));
}

//@ unsigned_arithmetic
KERNEL void unsigned_arithmetic(FB x, FB o) {
  unsigned a = unsigned(pid()) - 1u; // wraps at pid 0
  unsigned q = a / 1000000000u, r = a % 7u;
  unsigned s = a >> 28;
  store(o, load(x) + float(q * 100 + r * 10 + s) + (a > 5u ? 0.5f : 0.0f));
}

//@ signed_div_mod
KERNEL void signed_div_mod(FB x, FB o) {
  int a = pid() * 5 - 9;
  store(o, load(x) + float((a / 4) * 100 + (a % 4) * 10 + (a >> 1)));
}

//@ bool_arithmetic
KERNEL void bool_arithmetic(FB x, FB o) {
  bool a = pid() > 0, b = pid() < 3, c = pid();
  int n = a + b * 2 + !c * 4;
  bool d = a ^ b, e = a != c, f = a & b, g = a | c;
  store(o, load(x) + float(n * 10000 + d * 1000 + e * 100 + f * 10 + g));
}

//@ bool_compound
KERNEL void bool_compound(FB x, FB o) {
  bool any = false, all = true;
  for (int k = 0; k < 4; ++k) {
    any |= k == pid();
    all &= k >= pid();
  }
  store(o, load(x) + float(any * 10 + all));
}

//@ mixed_compare
KERNEL void mixed_compare(FB x, FB o) {
  std::int64_t a = pid();
  unsigned u = 2;
  int n = (a < 2) + (u > 1u) * 2 + (float(a) >= 1.5f) * 4 + (a == long(u)) * 8;
  store(o, load(x) + float(n));
}

//@ shift_mixed_types
KERNEL void shift_mixed_types(FB x, FB o) {
  int n = pid();
  std::int64_t a = std::int64_t(1) << (n + 3);
  unsigned b = 0x80000000u >> (n + 20);
  int c = 1 << std::uint8_t(n);
  c <<= 2;
  c >>= std::int64_t(1);
  store(o, load(x) + float(a + c) + float(b));
}

//@ inc_dec_values
KERNEL void inc_dec_values(FB x, FB o) {
  int n = pid();
  int a = n++, b = ++n, c = n--, d = --n;
  store(o, load(x) + float(a * 1000 + b * 100 + c * 10 + d));
}

//@ compound_assign_scalars
KERNEL void compound_assign_scalars(FB x, FB o) {
  int n = 100 + pid();
  n /= 3;
  n %= 20;
  n |= 32;
  n &= ~1;
  n ^= 5;
  n -= 2;
  float f = 1.0f;
  f *= 3.0f;
  f /= 4.0f;
  f -= 0.25f;
  store(o, load(x) * f + float(n));
}

//@ float_int_casts
KERNEL void float_int_casts(FB x, FB o) {
  float f = 2.75f * float(pid()) - 3.0f;
  int n = int(f);
  bool nz = f;
  store(o, load(x) + float(n * 10 + nz) + static_cast<float>(unsigned(n + 9)));
}

//@ scalar_math_builtin
KERNEL void scalar_math_builtin(FB x, FB o) {
  float f = float(pid()) - 1.5f;
  float g = __builtin_fabsf(f) + __builtin_floorf(f) + __builtin_fmaxf(f, 0.0f);
  store(o, load(x) * g);
}

//@ scalar_math_std
KERNEL void scalar_math_std(FB x, FB o) {
  float f = float(pid()) - 1.5f;
  float g = std::fabs(f) + std::floor(f) + std::sqrt(4.0f) + std::max(f, 0.0f);
  store(o, load(x) * g + float(std::abs(pid() - 2)));
}

//@ double_constants
KERNEL void double_constants(FB x, FB o) {
  constexpr double kPi = 3.14159265358979;
  const double half = 0.5;
  float s = float(kPi / 2);
  F t = load(x) * float(half);
  store(o, t + s * 2.0f);
}

//@ double_implicit
KERNEL void double_implicit(FB x, FB o) {
  float s = 1.0 / 4;
  s = s * 2.0;
  store(o, load(x) * s);
}

//@ numeric_limits
KERNEL void numeric_limits(FB x, FB o) {
  int lo = std::numeric_limits<int>::max();
  float best = -std::numeric_limits<float>::infinity();
  for (int k = 0; k < 4; ++k) {
    int v = (k * 7 + pid()) % 5;
    lo = std::min(lo, v);
    best = float(v) > best ? float(v) : best;
  }
  store(o, load(x) + float(lo * 10) + best);
}

//@ enum_arithmetic
enum Axis2 { ROW = 0, COL = 1, AXES };
KERNEL void enum_arithmetic(FB x, FB o) {
  int dims[AXES] = {8, 128};
  store(o, load(x) + float(dims[ROW] * COL + dims[COL] + AXES));
}

//@ sizeof_traits
template <class T> constexpr int bits = int(sizeof(T) * 8);
KERNEL void sizeof_traits(FB x, FB o) {
  int n = bits<float> + int(sizeof(F)) / 4 + std::is_same<F, F>::value;
  store(o, load(x) + float(n));
}

//@ char_size_types
KERNEL void char_size_types(FB x, FB o) {
  char c = 'a';
  c += char(pid());
  std::size_t n = 3;
  std::ptrdiff_t d = std::ptrdiff_t(n) - 5;
  store(o, load(x) + float(c - 'a' + d));
}

//@ global_constexpr
constexpr int kDepth = 3;
constexpr float kBias = 0.25f;
inline constexpr float kScaleInline = 2.0f;
const int kConst = 7;
KERNEL void global_constexpr(FB x, FB o) {
  store(o, load(x) * kScaleInline + kBias * float(kDepth) + float(kConst));
}

//@ namespaces
namespace model {
namespace detail {
constexpr float kEps = 0.5f;
inline F shift(F v) { return v + kEps; }
} // namespace detail
inline F block(F v) { return detail::shift(v) * 2.0f; }
} // namespace model
namespace m = model;
namespace {
F local_fn(F v) { return v - 1.0f; }
} // namespace
KERNEL void namespaces(FB x, FB o) {
  using model::block;
  store(o, local_fn(block(load(x))) + m::detail::kEps);
}

//@ variable_template
template <class T> constexpr T kHalf = T(0.5);
template <int N> constexpr int kPow2 = 2 * kPow2<N - 1>;
template <> constexpr int kPow2<0> = 1;
KERNEL void variable_template(FB x, FB o) {
  store(o, load(x) * kHalf<float> + float(kPow2<5>));
}

//@ int_tiles_scalars
KERNEL void int_tiles_scalars(IB a, IB o) {
  I t = load(a);
  t = t * 3 + pid();
  t = t / 7 - t % 5;
  t = (t << 2) ^ (t >> 1);
  store(o, t & 0xffff);
}

//@ int64_wide_arithmetic
KERNEL void int64_wide_arithmetic(IB a, IB o) {
  I t = load(a);
  std::int64_t p = wide(t, 0), q = wide(t, 1);
  int s = fold(p + q) + 3 * fold(p - q) + 5 * fold(-p);
  s += 7 * fold(p * q) + 11 * fold((p & q) | (p ^ ~q));
  store(o, t + s);
}

//@ int64_wide_division
KERNEL void int64_wide_division(IB a, IB o) {
  I t = load(a);
  std::int64_t p = wide(t, 0), q = wide(t, 1) >> 20;
  std::uint64_t u = std::uint64_t(p), v = std::uint64_t(q) >> 7;
  int s = fold(p / q) + 3 * fold(p % q);
  s += 5 * fold(std::int64_t(u / v)) + 7 * fold(std::int64_t(u % v));
  s += 11 * fold(p / 1000) + 13 * fold(p % -7);
  store(o, t + s);
}

//@ int64_wide_shifts
KERNEL void int64_wide_shifts(IB a, IB o) {
  I t = load(a);
  std::int64_t p = wide(t, 0);
  int n = pid() * 21; // 0, 21, 42, 63
  int s = fold(std::int64_t(std::uint64_t(p) << n)) + 3 * fold(p >> n);
  s += 5 * fold(std::int64_t(std::uint64_t(p) >> n)) + 7 * fold(p >> 32);
  store(o, t + s);
}

//@ int64_wide_compare
KERNEL void int64_wide_compare(IB a, IB o) {
  I t = load(a);
  std::int64_t p = wide(t, 0), q = wide(t, 1), r = (p & ~0xffLL) | (q & 0xff);
  std::uint64_t u = std::uint64_t(p), v = std::uint64_t(q);
  int s = (p < q) + (p <= r) * 2 + (p > r) * 4 + (p >= p) * 8 + (p == r) * 16 +
          (p != q) * 32 + (u < v) * 64 + (u >= std::uint64_t(r)) * 128;
  std::int64_t m = std::max(p, q) - std::min(p, r) + (p < 0 ? -p : p);
  store(o, t + s + fold(m));
}

//@ int64_float_conversions
KERNEL void int64_float_conversions(IB a, FB o) {
  I t = load(a);
  std::int64_t p = wide(t, 0) >> (pid() * 13);
  float f = float(p), g = float(std::uint64_t(p) >> 1);
  std::int64_t back = std::int64_t(f / 4.0f);
  store(o, ff(f) + g / 1024.0f + float(fold(back) & 1023));
}

//@ int64_loop_carried
KERNEL void int64_loop_carried(IB a, IB o) {
  I t = load(a);
  std::int64_t s = 1;
  long lo = 1000 + pid();
  for (long k = lo; k < lo + 3; ++k)
    s = s * k * 1000003 + t[1];
  std::uint64_t h = 1469598103934665603u;
  for (std::size_t k = 0; k < std::size_t(pid() + 2); ++k) {
    h ^= k;
    h *= 1099511628211u;
    if (h & 1)
      h >>= 3;
  }
  store(o, t + fold(s) + fold(std::int64_t(h)));
}

//@ int64_64bit_loop_bounds
KERNEL void int64_64bit_loop_bounds(IB a, IB o) {
  I t = load(a);
  std::int64_t begin = 0x100000000LL * (pid() + 1) - 2;
  int n = 0;
  for (std::int64_t k = begin; k < begin + 4; ++k)
    n = n * 10 + int(k >> 32);
  store(o, t + n);
}

//@ small_int_variables
KERNEL void small_int_variables(IB a, IB o) {
  I t = load(a);
  short s = short(t[0] * 77);
  signed char c = static_cast<signed char>(t[1]);
  unsigned char u = static_cast<unsigned char>(t[2]);
  unsigned short w = static_cast<unsigned short>(t[3] * 99);
  s += 30000;
  c = pid() & 1 ? c : static_cast<signed char>(u);
  u >>= 1;
  w ^= 0x5a5a;
  if (pid() > 1)
    s = short(-s);
  for (int k = 0; k < 3; ++k)
    c += k * 50;
  store(o, t + s + c * 3 + u * 5 + w * 7 + (c < static_cast<signed char>(s)));
}

//@ double_narrowed
KERNEL void double_narrowed(FB x, FB o) {
  F t = load(x);
  float f = t[0];
  float g = f * 0.5;
  float h = f - 0.25;
  if (f > 0.75)
    g = -g;
  int n = int(double(f)) + (double(f) < 0.1f);
  bool same = double(g) == double(h);
  store(o, t * g + h + float(n) + float(same));
}

//@ float_nan_compare
KERNEL void float_nan_compare(FB x, IB o) {
  float zero = load(x)[0] * 0.0f;
  float a = pid() & 1 ? std::sqrt(zero - 1.0f) : 1.0f;
  float b = pid() & 2 ? zero / zero : 2.0f;
  int s = (a < b) + (a <= b) * 2 + (a > b) * 4 + (a >= b) * 8 + (a == b) * 16 +
          (a != b) * 32 + !(a < b) * 64 + std::isnan(a) * 128 +
          std::isfinite(b) * 256 + std::isinf(1.0f / zero) * 512 + (a ? 1024 : 0);
  store(o, fi(s));
}

//@ float_fmax_nan
KERNEL void float_fmax_nan(FB x, FB o) {
  F t = load(x);
  float zero = t[0] * 0.0f;
  float a = pid() & 1 ? zero / zero : t[1];
  float b = pid() & 2 ? zero / zero : t[2];
  store(o, t + std::fmax(a, b) - std::fmin(a, b) * 8.0f + std::fmax(a, 0.5f));
}

//@ float_rounding
KERNEL void float_rounding(FB x, FB o) {
  F t = load(x);
  float f = t[0] * 0.75f;
  float g = std::floor(f) + std::ceil(f) * 2.0f + std::trunc(f) * 4.0f +
            std::round(f) * 8.0f + std::rint(f) * 16.0f +
            std::nearbyint(f) * 32.0f;
  g += float(std::lround(f) + std::lrint(f) * 3) * 64.0f;
  store(o, t + g + std::copysign(3.0f, f) + float(std::signbit(f)));
}

//@ float_math approx
KERNEL void float_math(FB x, FB o) {
  F t = load(x);
  float f = std::fabs(t[0]) + 0.5f;
  float g = std::sqrt(f) + std::exp(-f) + std::log(f) + std::sin(f) +
            std::cos(f) + std::tanh(f) + std::exp2(f * 0.25f) + std::log2(f);
  g += std::pow(f, 1.5f) + std::atan(f) + std::atan2(f, -2.0f) + std::tan(1.0f / f);
  store(o, t + g);
}

//@ float_division approx
KERNEL void float_division(FB x, FB o) {
  F t = load(x);
  float f = t[0] + 5.0f;
  store(o, t / 3.0f + 1.0f / f + f / 7.0f);
}

//@ bit_builtins
KERNEL void bit_builtins(IB a, IB o) {
  I t = load(a);
  unsigned u = unsigned(t[0]) * 2654435761u | 1u;
  int s = __builtin_popcount(u) + __builtin_clz(u) * 64 +
          __builtin_ctz(u & ~31u | 32u) * 4096;
  unsigned r = (u << 13 | u >> 19) ^ (u >> 5 | u << 27);
  store(o, t + s + int(r >> 8));
}

//@ likely_hints
KERNEL void likely_hints(FB x, FB o) {
  F t = load(x);
  if (__builtin_expect(pid() == 2, 0))
    t = -t;
  store(o, t);
}

//@ clamp_and_minmax
KERNEL void clamp_and_minmax(FB x, FB o) {
  F t = load(x);
  float f = std::clamp(t[0], -1.5f, 1.5f);
  float u = t[1], v = t[2];
  auto mm = std::minmax(u, v);
  int n = std::clamp(pid() * 3 - 4, -2, 2);
  store(o, t * f + mm.second - mm.first + float(n));
}
