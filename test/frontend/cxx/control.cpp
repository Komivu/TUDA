// Control flow.
#include "probe.h"

//@ helper_early_return
inline F early(F v, int n) {
  if (n == 0)
    return v;
  if (n == 1)
    return v * 2.0f;
  return v + 1.0f;
}
KERNEL void helper_early_return(FB x, FB o) { store(o, early(load(x), pid())); }

//@ helper_return_in_loop
inline int first_pow(int n) {
  for (int k = 0; k < 8; ++k)
    if ((1 << k) > n)
      return k;
  return -1;
}
KERNEL void helper_return_in_loop(FB x, FB o) {
  store(o, load(x) + float(first_pow(pid() * 3)));
}

//@ helper_return_void
inline void maybe(F &t, bool skip) {
  if (skip)
    return;
  t = t * 3.0f;
}
KERNEL void helper_return_void(FB x, FB o) {
  F t = load(x);
  maybe(t, pid() == 1);
  maybe(t, pid() == 2);
  store(o, t);
}

//@ helper_switch_return
inline float gain(int n) {
  switch (n) {
  case 0:
    return 1.0f;
  case 1:
  case 2:
    return 0.5f;
  default:
    return -1.0f;
  }
}
KERNEL void helper_switch_return(FB x, FB o) { store(o, load(x) * gain(pid())); }

//@ helper_return_all_branches
inline F both(F v, bool c) {
  if (c)
    return v * 2.0f;
  else
    return v - 1.0f;
}
KERNEL void helper_return_all_branches(FB x, FB o) {
  store(o, both(load(x), pid() > 1));
}

//@ helper_infinite_loop_return
inline int log2_floor(int n) {
  int k = 0;
  while (true) {
    n >>= 1;
    if (n == 0)
      return k;
    ++k;
  }
}
KERNEL void helper_infinite_loop_return(FB x, FB o) {
  store(o, load(x) + float(log2_floor(pid() * 5 + 1)));
}

//@ helper_early_return_in_loop_call
KERNEL void helper_early_return_in_loop_call(FB x, FB o) {
  auto f = [](F v, int k) {
    if (k & 1)
      return v + 1.0f;
    return v * 0.5f;
  };
  F t = load(x);
  for (int k = 0; k < 5; ++k)
    t = f(t, k + pid());
  store(o, t);
}

//@ short_circuit_side_effects
inline bool tick(int &n, bool r) {
  ++n;
  return r;
}
KERNEL void short_circuit_side_effects(FB x, FB o) {
  int n = 0;
  bool a = tick(n, pid() > 1) && tick(n, true) && tick(n, false);
  bool b = tick(n, pid() == 0) || tick(n, pid() == 1) || tick(n, true);
  store(o, load(x) + float(n * 100 + a * 10 + b));
}

//@ short_circuit_condition
KERNEL void short_circuit_condition(FB x, FB o) {
  int n = pid(), d = 0;
  if (n != 0 && 6 / n > 2)
    d = 1;
  if (n == 0 || 6 % n == 0)
    d += 2;
  while (n > 0 && d < 5) {
    --n;
    ++d;
  }
  store(o, load(x) + float(d));
}

//@ ternary_tiles
KERNEL void ternary_tiles(FB x, FB y, FB o) {
  F t = pid() > 1 ? load(x) : load(y);
  F u = pid() == 0 ? t * 2.0f : t;
  store(o, u);
}

//@ ternary_side_effects
KERNEL void ternary_side_effects(FB x, FB o) {
  int n = pid(), a = 0;
  int v = n > 1 ? (a = 5, n * 2) : (n == 0 ? ++a : a--);
  store(o, load(x) + float(v * 10 + a));
}

//@ comma_operator
KERNEL void comma_operator(FB x, FB o) {
  int a = 0, b = 0;
  for (int k = 0; k < 4; ++k, b += 2)
    a = (b++, b * 2);
  store(o, load(x) + float(a * 100 + b));
}

//@ do_while_continue
KERNEL void do_while_continue(FB x, FB o) {
  int k = 0, s = 0;
  do {
    ++k;
    if (k % 2 == 0)
      continue;
    s += k;
  } while (k < 5 + pid());
  store(o, load(x) + float(s));
}

//@ loop_count_down
KERNEL void loop_count_down(FB x, FB o) {
  F t = load(x);
  for (int k = 3; k >= 0; --k)
    t = t * 0.5f + float(k);
  store(o, t);
}

//@ loop_not_equal
KERNEL void loop_not_equal(FB x, FB o) {
  F t = load(x);
  for (int k = 0; k != 4; ++k)
    t = t * 0.5f + float(k);
  store(o, t);
}

//@ loop_two_variables
KERNEL void loop_two_variables(FB x, FB o) {
  int s = 0;
  for (int a = 0, b = 6 + pid(); a < b; ++a, --b)
    s = s * 2 + a * b;
  store(o, load(x) + float(s));
}

//@ loop_iv_modified
KERNEL void loop_iv_modified(FB x, FB o) {
  int s = 0;
  for (int k = 0; k < 10; ++k) {
    if (k == pid())
      k += 3;
    s += k;
  }
  store(o, load(x) + float(s));
}

//@ loop_step_multiply
KERNEL void loop_step_multiply(FB x, FB o) {
  int s = 0;
  for (int k = 1; k < 100; k *= 3)
    s += k;
  for (int k = 0; k < 10; k += pid() + 1)
    s += k;
  store(o, load(x) + float(s));
}

//@ loop_unsigned
KERNEL void loop_unsigned(FB x, FB o) {
  F t = load(x);
  for (unsigned k = 0; k < 3u; ++k)
    t = t + float(k);
  for (std::size_t k = 0; k < 3; ++k)
    t = t * 2.0f + float(k);
  for (unsigned k = 3; k-- > 0;)
    t = t + float(k);
  store(o, t);
}

//@ loop_int64
KERNEL void loop_int64(FB x, FB o) {
  F t = load(x);
  std::int64_t s = 0;
  for (std::int64_t k = 0; k < 4; ++k)
    s += k * k;
  store(o, t + float(s));
}

//@ loop_infinite_break
KERNEL void loop_infinite_break(FB x, FB o) {
  F t = load(x);
  int k = 0;
  for (;;) {
    if (k == 3)
      break;
    t = t + float(k);
    ++k;
  }
  while (true) {
    if (++k > 6)
      break;
    t = t * 0.5f;
  }
  store(o, t);
}

//@ loop_nested_break
KERNEL void loop_nested_break(FB x, FB o) {
  int s = 0;
  for (int a = 0; a < 4; ++a) {
    for (int b = 0; b < 4; ++b) {
      if (b > a)
        break;
      if (b == pid())
        continue;
      s += a * b + 1;
    }
    if (s > 12)
      break;
  }
  store(o, load(x) + float(s));
}

//@ loop_while_decrement
KERNEL void loop_while_decrement(FB x, FB o) {
  F t = load(x);
  int n = pid() + 1;
  while (n--)
    t = t * 2.0f - 1.0f;
  store(o, t + float(n));
}

//@ loop_condition_variable
KERNEL void loop_condition_variable(FB x, FB o) {
  int n = 5 + pid(), s = 0;
  while (int k = n / 2) {
    s = s * 10 + k;
    n = k;
  }
  store(o, load(x) + float(s));
}

//@ loop_float_iv
KERNEL void loop_float_iv(FB x, FB o) {
  F t = load(x);
  for (float s = 0.5f; s < 3.0f; s += 0.5f)
    t = t + s;
  store(o, t);
}

//@ loop_empty_body
KERNEL void loop_empty_body(FB x, FB o) {
  int n = 0;
  while (n * n < 10 + pid() * 5 && ++n < 100)
    ;
  store(o, load(x) + float(n));
}

//@ if_init_statement
KERNEL void if_init_statement(FB x, FB o) {
  F t = load(x);
  if (int n = pid() * 2; n > 2)
    t = t + float(n);
  else
    t = t - float(n);
  switch (int m = pid(); m) {
  case 1:
    t = t * 2.0f;
    break;
  default:
    t = t * float(m);
  }
  store(o, t);
}

//@ if_declaration
KERNEL void if_declaration(FB x, FB o) {
  F t = load(x);
  if (int n = pid() & 2)
    t = t + float(n);
  store(o, t);
}

//@ switch_enum_class
enum class Mode { Add, Mul, Neg = 5, None };
inline F run_mode(F v, Mode m) {
  switch (m) {
  case Mode::Add:
    return v + 1.0f;
  case Mode::Mul:
    return v * 2.0f;
  case Mode::Neg:
    return -v;
  case Mode::None:
    break;
  }
  return v;
}
KERNEL void switch_enum_class(FB x, FB o) {
  Mode m = pid() == 3 ? Mode::Neg : static_cast<Mode>(pid());
  store(o, run_mode(load(x), m));
}

//@ switch_enum_plain
enum Op : std::int8_t { OP_A, OP_B = 2, OP_C };
KERNEL void switch_enum_plain(FB x, FB o) {
  Op op = static_cast<Op>(pid());
  int v = 0;
  switch (op) {
  case OP_A:
    v = 1;
    break;
  case OP_B:
    v = 2;
    [[fallthrough]];
  case OP_C:
    v += 10;
  }
  store(o, load(x) + float(v + OP_C));
}

//@ kernel_early_return
KERNEL void kernel_early_return(FB x, FB o) {
  store(o, load(x));
  if (pid() == 1)
    return;
  F t = load(x) * 2.0f;
  if (pid() == 2) {
    store(o, t);
    return;
  }
  store(o, t + 1.0f);
}

//@ nested_helpers_early_return
inline int inner_(int n) {
  if (n > 2)
    return 1;
  return n;
}
inline int outer_(int n) {
  for (int k = 0; k < 3; ++k) {
    if (inner_(n + k) == 1)
      return k * 10 + n;
    if (n == 0 && k == 1)
      break;
  }
  return -n;
}
KERNEL void nested_helpers_early_return(FB x, FB o) {
  store(o, load(x) + float(outer_(pid())));
}

//@ statement_expression
#define SQ_PLUS(v, c) ({ auto t_ = (v); t_ * t_ + (c); })
KERNEL void statement_expression(FB x, FB o) {
  F t = SQ_PLUS(load(x), 1.0f);
  int n = ({ int k = pid(); k * 2 + 1; });
  store(o, t + float(n));
}

//@ block_scope_shadowing
KERNEL void block_scope_shadowing(FB x, FB o) {
  int v = pid();
  F t = load(x);
  {
    int v = 5;
    t = t + float(v++);
    { float v = 0.5f; t = t * v; }
    t = t + float(v);
  }
  store(o, t + float(v));
}

//@ goto_retry
KERNEL void goto_retry(FB x, FB o) {
  int n = 0;
again:
  ++n;
  if (n < 3 + pid())
    goto again;
  store(o, load(x) + float(n));
}

//@ zero_trip_loop
KERNEL void zero_trip_loop(FB x, FB o) {
  F t = load(x);
  int last = -1;
  for (int k = 0; k < pid(); ++k) {
    t = t + 1.0f;
    last = k;
  }
  store(o, t + float(last));
}

//@ statement_expression_break
KERNEL void statement_expression_break(FB x, FB o) {
  int s = 0;
  for (int k = 0; k < 3; ++k)
    s += ({
      if (k == pid())
        break;
      k + 1;
    });
  store(o, load(x) + float(s));
}
