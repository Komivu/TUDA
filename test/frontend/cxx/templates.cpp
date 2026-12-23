// Templates, lambdas and callables.
#include "probe.h"
#include <tuple>
#include <utility>

//@ rec_lambda_template
template <int K, class Fn> void rep(Fn f) {
  if constexpr (K > 0) {
    f();
    rep<K - 1>(f);
  }
}
KERNEL void rec_lambda_template(FB x, FB y, FB o) {
  F t = load(x), u = load(y);
  rep<4>([&] { t = t * u + 1.0f; });
  store(o, t);
}

//@ rec_lambda_index
template <int K, int N, class Fn> void unroll(Fn &&f) {
  if constexpr (K < N) {
    f(std::integral_constant<int, K>{});
    unroll<K + 1, N>(f);
  }
}
KERNEL void rec_lambda_index(FB x, FB o) {
  F t = load(x);
  unroll<0, 5>([&](auto k) {
    if constexpr (k % 2 == 0)
      t = t + float(k);
    else
      t = t * 0.5f;
  });
  store(o, t);
}

//@ lambda_by_ref_capture
KERNEL void lambda_by_ref_capture(FB x, FB o) {
  F t = load(x);
  int n = 0;
  auto step = [&](float s) {
    t = t * s;
    ++n;
  };
  step(2.0f);
  step(0.25f);
  store(o, t + float(n));
}

//@ lambda_value_capture
KERNEL void lambda_value_capture(FB x, FB o) {
  F t = load(x);
  float s = 2.0f + pid();
  auto f = [=](F v) { return v * s + t; };
  store(o, f(t) - f(ff(1.0f)));
}

//@ lambda_returns_lambda
KERNEL void lambda_returns_lambda(FB x, FB o) {
  auto scale = [](float s) { return [s](F v) { return v * s; }; };
  auto twice = scale(2.0f);
  store(o, twice(load(x)) + scale(0.5f)(load(x)));
}

//@ lambda_generic
KERNEL void lambda_generic(FB x, FB o) {
  auto add = [](auto a, auto b) { return a + b; };
  store(o, add(load(x), load(x)) + float(add(pid(), 3)));
}

//@ lambda_mutable
KERNEL void lambda_mutable(FB x, FB o) {
  F t = load(x);
  auto next = [n = 1]() mutable { return n *= 2; };
  for (int k = 0; k < 3; ++k)
    t = t + float(next());
  store(o, t);
}

//@ lambda_mutable_tile
KERNEL void lambda_mutable_tile(FB x, FB o) {
  auto acc = [t = load(x)](float s) mutable {
    t = t * s;
    return t;
  };
  F a = acc(2.0f);
  F b = acc(0.5f);
  store(o, a - b);
}

//@ lambda_nested
KERNEL void lambda_nested(FB x, FB o) {
  F t = load(x);
  auto outer = [&](int n) {
    auto inner = [&](float s) { t = t + s * float(n); };
    inner(1.0f);
    inner(2.0f);
  };
  outer(3);
  outer(pid());
  store(o, t);
}

//@ lambda_init_capture
KERNEL void lambda_init_capture(FB x, FB o) {
  F t = load(x);
  auto f = [u = t * 2.0f, &t](float s) { t = t + u * s; };
  f(1.0f);
  f(0.5f);
  store(o, t);
}

//@ lambda_early_return
KERNEL void lambda_early_return(FB x, FB o) {
  auto pick = [&](int n) {
    if (n == 0)
      return load(x);
    if (n == 1)
      return load(x) * 2.0f;
    return load(x) - 1.0f;
  };
  store(o, pick(pid()));
}

//@ lambda_table
KERNEL void lambda_table(FB x, FB o) {
  auto apply = [](F v, auto... fs) {
    ((v = fs(v)), ...);
    return v;
  };
  store(o, apply(load(x), [](F v) { return v * 2.0f; },
                 [](F v) { return v + 1.0f; }, [](F v) { return v * v; }));
}

//@ lambda_passed_twice
template <class Fn> F compose(Fn &&f, F v) { return f(f(v)); }
KERNEL void lambda_passed_twice(FB x, FB o) {
  float s = 0.5f * pid();
  store(o, compose([&](F v) { return v * s + 1.0f; }, load(x)));
}

//@ lambda_in_loop
KERNEL void lambda_in_loop(FB x, FB o) {
  F t = load(x);
  for (int k = 0; k < 4; ++k) {
    auto f = [&, k](F v) { return v + float(k); };
    t = f(t);
  }
  store(o, t);
}

//@ lambda_run_scoped
KERNEL void lambda_run_scoped(FB x, FB o) {
  F t = load(x);
  auto body = [&](VmemRef<float, 8, 128> tmp) {
    store(tmp, t * 2.0f);
    t = t + load(tmp);
  };
  run_scoped<VmemRef<float, 8, 128>>(body);
  store(o, t);
}

//@ variadic_fold
template <class... Ts> F sum(Ts... ts) { return (ts + ...); }
KERNEL void variadic_fold(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  store(o, sum(a, b, a, ff(1.0f)));
}

//@ variadic_recursive
template <class T> T max_of(T a) { return a; }
template <class T, class... Ts> T max_of(T a, Ts... rest) {
  T b = max_of(rest...);
  return a > b ? a : b;
}
KERNEL void variadic_recursive(FB x, FB o) {
  store(o, load(x) * float(max_of(1, pid(), 2)));
}

//@ index_sequence_fold
template <int... K> F poly(F x, std::integer_sequence<int, K...>) {
  F r = ff(0.0f);
  ((r = r * x + float(K + 1)), ...);
  return r;
}
KERNEL void index_sequence_fold(FB x, FB o) {
  store(o, poly(load(x), std::make_integer_sequence<int, 4>{}));
}

//@ if_constexpr_helper
template <bool Sq, class T> T maybe_square(T v) {
  if constexpr (Sq)
    return v * v;
  else
    return v;
}
KERNEL void if_constexpr_helper(FB x, FB o) {
  store(o, maybe_square<true>(load(x)) + maybe_square<false>(load(x)));
}

//@ constexpr_function
constexpr int gcd(int a, int b) { return b == 0 ? a : gcd(b, a % b); }
constexpr int fact(int n) {
  int r = 1;
  for (int k = 2; k <= n; ++k)
    r *= k;
  return r;
}
KERNEL void constexpr_function(FB x, FB o) {
  constexpr int g = gcd(48, 36);
  store(o, load(x) * float(g) + float(fact(pid())));
}

//@ function_pointer
inline F twice_fn(F v) { return v * 2.0f; }
template <class Fn> F call_fn(Fn f, F v) { return f(v); }
KERNEL void function_pointer(FB x, FB o) {
  store(o, call_fn(&twice_fn, load(x)) + call_fn(twice_fn, load(x)));
}

//@ function_nontype_param
inline F neg_fn(F v) { return -v; }
template <F (*Fn)(F)> F apply_fn(F v) { return Fn(v); }
KERNEL void function_nontype_param(FB x, FB o) {
  store(o, apply_fn<neg_fn>(load(x)));
}

//@ functor_object
struct Scale {
  float s;
  F operator()(F v) const { return v * s; }
};
template <class Op> F apply_op(F v, Op op) { return op(v); }
KERNEL void functor_object(FB x, FB o) {
  store(o, apply_op(load(x), Scale{0.5f + pid()}));
}

//@ tile_param_template
template <class T, int M, int N, class V> V axpy(V a, V x, T s) {
  return a + x * full<T, M, N>(s);
}
KERNEL void tile_param_template(FB x, FB y, FB o) {
  store(o, axpy<float, 8, 128>(load(x), load(y), 3.0f));
}

//@ default_args_overloads
inline F mix(F a, F b, float s = 0.5f) { return a * s + b * (1.0f - s); }
inline float mix(float a, float b) { return a + b; }
KERNEL void default_args_overloads(FB x, FB y, FB o) {
  store(o, mix(load(x), load(y)) + mix(1.0f, float(pid())));
}

//@ function_pointer_table
inline F stage_a(F v) { return v * 2.0f; }
inline F stage_b(F v) {
  if (pid() == 1)
    return v;
  return v + 1.0f;
}
using Stage = F (*)(F);
constexpr Stage kPipeline[] = {&stage_a, &stage_b, &stage_a};
KERNEL void function_pointer_table(FB x, FB o) {
  constexpr int kLast = int(std::size(kPipeline)) - 1;
  store(o, kPipeline[kLast](kPipeline[1](kPipeline[0](load(x)))));
}
