// Tile expressions.
#include "probe.h"

//@ tile_compound_assign
KERNEL void tile_compound_assign(FB x, FB y, FB o) {
  F t = load(x);
  t += load(y);
  t *= 2.0f;
  t -= 1.0f;
  t /= 4.0f;
  store(o, t);
}

//@ tile_int_compound
KERNEL void tile_int_compound(IB a, IB b, IB o) {
  I t = load(a), u = load(b);
  t += u;
  t &= 1023;
  t |= 1;
  t ^= u;
  t <<= 1;
  t >>= 2;
  t %= 100;
  store(o, t);
}

//@ tile_unary
KERNEL void tile_unary(IB a, IB o) {
  I t = load(a);
  store(o, -t + ~t + (!t) + +t);
}

//@ tile_mask_logic
KERNEL void tile_mask_logic(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  auto m = (a > b) & (a > 0.0f);
  auto n = (a <= b) | (b == 1.0f);
  store(o, (m ? a : b) + (n ? ff(1.0f) : ff(2.0f)));
}

//@ tile_logical_operators
KERNEL void tile_logical_operators(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  store(o, (a > 0.0f && b > 0.0f) || a < -2.0f ? a : b);
}

//@ tile_mask_to_int
KERNEL void tile_mask_to_int(FB x, FB o) {
  I m = load(x) > 0.0f;
  store(o, __builtin_convertvector(m, F));
}

//@ tile_brace_init
KERNEL void tile_brace_init(FB x, FB o) {
  F z{};
  F one = 1.0f;
  F s = F(2.0f);
  store(o, load(x) * s + z + one);
}

//@ tile_uninitialized_then_assigned
KERNEL void tile_uninitialized_then_assigned(FB x, FB o) {
  F t;
  if (pid() > 1)
    t = load(x);
  else
    t = load(x) * 2.0f;
  store(o, t);
}

//@ tile_elementwise_builtins
KERNEL void tile_elementwise_builtins(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  F t = __builtin_elementwise_max(a, b) + __builtin_elementwise_min(a, b);
  t = t + __builtin_elementwise_abs(a) + __builtin_elementwise_floor(b);
  t = t + __builtin_elementwise_ceil(a) + __builtin_elementwise_trunc(b);
  store(o, t + __builtin_elementwise_copysign(a, b));
}

//@ tile_elementwise_pow approx
KERNEL void tile_elementwise_pow(FB x, FB o) {
  store(o, __builtin_elementwise_pow(load(x), ff(2.0f)));
}

//@ tile_elementwise_int
KERNEL void tile_elementwise_int(IB a, IB b, IB o) {
  I x = load(a), y = load(b);
  store(o, __builtin_elementwise_max(x, y) * 2 + __builtin_elementwise_abs(x) -
               __builtin_elementwise_min(x, y));
}

//@ tile_elementwise_bits
KERNEL void tile_elementwise_bits(IB a, IB o) {
  store(o, __builtin_elementwise_popcount(load(a)));
}

//@ tile_convert
KERNEL void tile_convert(IB a, FB x, FB o) {
  F t = __builtin_convertvector(load(a), F);
  I n = __builtin_convertvector(load(x) * 2.0f, I);
  store(o, t + __builtin_convertvector(n, F));
}

//@ tile_uint
KERNEL void tile_uint(IB a, IB o) {
  using U = Tile<std::uint32_t, 8, 128>;
  U u = (U)load(a);
  u = (u >> 3) + u / 5u;
  store(o, (I)u);
}

//@ tile_element_const
KERNEL void tile_element_const(FB x, FB o) {
  F t = load(x);
  store(o, t + t[5]);
}

//@ tile_scalar_on_left approx
KERNEL void tile_scalar_on_left(FB x, FB o) {
  store(o, 1.0f - 2.0f / (3.0f + load(x) * load(x)));
}

//@ tile_accumulate_loop
KERNEL void tile_accumulate_loop(FB x, FB y, FB o) {
  F acc{};
  for (int k = 0; k < 4; ++k) {
    F t = load(x) * float(k);
    if (k == pid())
      continue;
    acc += t;
  }
  store(o, acc - load(y));
}

//@ tile_auto_static_cast
KERNEL void tile_auto_static_cast(FB x, FB o) {
  auto t = static_cast<F>(load(x));
  const auto u = t * 2.f;
  store(o, u - 1);
}

//@ tile_iota
KERNEL void tile_iota(FB x, FB o) {
  auto col = iota<8, 128, 1>();
  auto row = iota<8, 128, 0>();
  store(o, col < 64 && row >= 2 ? load(x) : ff(0.0f));
}

//@ tile_float_max_nan
KERNEL void tile_float_max_nan(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  F z = a * 0.0f;
  F n = a > 2.0f ? z / z : a, m = b > 1.0f ? z / z : b;
  store(o, __builtin_elementwise_max(n, m) +
               __builtin_elementwise_min(n, 0.25f + z) + tuda::max(n, m));
}

//@ tile_copysign_trunc
KERNEL void tile_copysign_trunc(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  store(o, tuda::copysign(a, b) * 2.0f + tuda::trunc(b) +
               __builtin_elementwise_copysign(b, a - 1.0f));
}

//@ tile_element_runtime
KERNEL void tile_element_runtime(FB x, IB a, FB o) {
  F t = load(x);
  int k = pid() * 300 + 7;
  float s = t[k];
  for (int c = 0; c < 3; ++c)
    s = s * 2.0f + t[c * 129 + pid()];
  I n = load(a);
  store(o, t + s + float(n[1023 - k]));
}

//@ tile_element_assign
KERNEL void tile_element_assign(FB x, IB a, FB o) {
  F t = load(x);
  t[3] = 100.0f;
  t[pid() * 200 + 130] = 200.0f;
  t[1023] += 5.0f;
  I n = load(a);
  n[pid()] = -7;
  store(o, t + __builtin_convertvector(n, F));
}

//@ tile_elementwise_more approx
KERNEL void tile_elementwise_more(FB x, FB o) {
  F a = __builtin_elementwise_abs(load(x)) + 0.5f;
  F t = __builtin_elementwise_sqrt(a) + __builtin_elementwise_exp(-a) +
        __builtin_elementwise_log(a) + __builtin_elementwise_sin(a) +
        __builtin_elementwise_cos(a) + __builtin_elementwise_tanh(a) +
        __builtin_elementwise_exp2(a * 0.25f) + __builtin_elementwise_log2(a);
  store(o, t + __builtin_elementwise_rint(a * 1.25f) +
               __builtin_elementwise_round(a * 1.25f) +
               __builtin_elementwise_roundeven(a * 0.75f));
}

//@ tile_minmax_int_scalar
KERNEL void tile_minmax_int_scalar(IB a, IB o) {
  I t = load(a);
  I lo = fi(-100), hi = fi(100);
  store(o, tuda::min(tuda::max(t, lo), hi) + tuda::abs(t));
}
