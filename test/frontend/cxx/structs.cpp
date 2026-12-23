// Structs, classes, pairs and tuples.
#include "probe.h"
#include <tuple>
#include <utility>

//@ struct_method_modifies
struct Accum {
  F sum;
  int count = 0;
  void add(F v) {
    sum = sum + v;
    ++count;
  }
};
KERNEL void struct_method_modifies(FB x, FB o) {
  Accum a{ff(0.0f)};
  a.add(load(x));
  a.add(load(x) * 2.0f);
  store(o, a.sum + float(a.count));
}

//@ struct_modified_in_loop
struct State {
  F t;
  float s;
  void step(F u) {
    t = t * s + u;
    s = s + 0.5f;
  }
};
KERNEL void struct_modified_in_loop(FB x, FB o) {
  State st{load(x), 0.5f};
  for (int k = 0; k < 3; ++k)
    st.step(load(x));
  store(o, st.t + st.s);
}

//@ struct_by_value
struct Pair2 {
  F a;
  F b;
};
inline Pair2 swap2(Pair2 p) { return Pair2{p.b, p.a}; }
KERNEL void struct_by_value(FB x, FB y, FB o) {
  Pair2 p = swap2(Pair2{load(x), load(y)});
  Pair2 q = swap2(p);
  store(o, p.a * 2.0f - q.a);
}

//@ struct_nested
struct Inner {
  F v;
  int n;
};
struct Outer {
  Inner in;
  float s;
};
KERNEL void struct_nested(FB x, FB o) {
  Outer q{{load(x), 1}, 2.0f};
  q.in.v = q.in.v * q.s;
  q.in.n += pid();
  Inner c = q.in;
  store(o, c.v + float(c.n));
}

//@ struct_constructor
class Interval {
public:
  explicit Interval(F lo, float width) : lo_(lo), hi_(lo + width) {}
  F mid() const { return (lo_ + hi_) * 0.5f; }

private:
  F lo_, hi_;
};
KERNEL void struct_constructor(FB x, FB o) {
  Interval v(load(x), 2.0f);
  store(o, v.mid());
}

//@ struct_operators
struct Complex {
  F re, im;
  Complex operator*(const Complex &r) const {
    return {re * r.re - im * r.im, re * r.im + im * r.re};
  }
  Complex &operator+=(const Complex &r) {
    re += r.re;
    im += r.im;
    return *this;
  }
};
inline Complex operator+(Complex a, const Complex &b) { return a += b; }
KERNEL void struct_operators(FB x, FB y, FB o) {
  Complex z{load(x), load(y)}, c{ff(0.5f), ff(0.25f)};
  for (int k = 0; k < 2; ++k)
    z = z * z + c;
  store(o, z.re - z.im);
}

//@ struct_static_constexpr
struct Config {
  static constexpr int kSteps = 3;
  static constexpr float kScale = 0.5f;
};
KERNEL void struct_static_constexpr(FB x, FB o) {
  F t = load(x);
  for (int k = 0; k < Config::kSteps; ++k)
    t = t * Config::kScale + 1.0f;
  store(o, t);
}

//@ struct_static_constexpr_ref
struct Limits {
  static constexpr float kMax = 2.0f;
};
inline F clip(F v, const float &hi) { return v > hi ? ff(hi) : v; }
KERNEL void struct_static_constexpr_ref(FB x, FB o) {
  store(o, clip(load(x), Limits::kMax));
}

//@ struct_assign
struct Span2 {
  int lo, hi;
};
KERNEL void struct_assign(FB x, FB o) {
  Span2 a{0, 4}, b{pid(), 2};
  if (pid() > 1)
    a = b;
  b = Span2{a.hi, a.lo};
  store(o, load(x) + float(a.lo * 10 + b.lo));
}

//@ struct_ref_param
struct Pos {
  int r, c;
};
inline void advance(Pos &p, int n) {
  p.c += n;
  if (p.c >= 4) {
    p.c -= 4;
    ++p.r;
  }
}
KERNEL void struct_ref_param(FB x, FB o) {
  Pos p{0, pid()};
  for (int k = 0; k < 3; ++k)
    advance(p, 2);
  store(o, load(x) + float(p.r * 10 + p.c));
}

//@ struct_inheritance
struct Base {
  float s;
  F scale(F v) const { return v * s; }
};
struct Derived : Base {
  float b;
  F run(F v) const { return scale(v) + b; }
};
KERNEL void struct_inheritance(FB x, FB o) {
  Derived d{{2.0f}, 1.0f + pid()};
  store(o, d.run(load(x)));
}

//@ struct_crtp
template <class D> struct Layer {
  F operator()(F v) const { return static_cast<const D *>(this)->forward(v); }
};
struct Relu : Layer<Relu> {
  F forward(F v) const { return v > 0.0f ? v : ff(0.0f); }
};
struct Bias : Layer<Bias> {
  float b;
  F forward(F v) const { return v + b; }
};
KERNEL void struct_crtp(FB x, FB o) {
  Relu r;
  Bias b;
  b.b = 1.5f;
  store(o, b(r(load(x))));
}

//@ struct_of_refs
struct Bufs {
  FB x;
  FB y;
};
inline F add_bufs(const Bufs &b) { return load(b.x) + load(b.y); }
KERNEL void struct_of_refs(FB x, FB y, FB o) {
  Bufs b{x, y};
  store(o, add_bufs(b));
}

//@ struct_template
template <class V, int K> struct Ring {
  V slot;
  int n = K;
  V rotate(V in) {
    V out = slot;
    slot = in;
    n = (n + 1) % (K + 1);
    return out;
  }
};
KERNEL void struct_template(FB x, FB o) {
  Ring<F, 3> r{load(x)};
  F t = r.rotate(ff(1.0f));
  t = t + r.rotate(ff(2.0f)) * float(r.n);
  store(o, t);
}

//@ struct_early_return
struct Pick {
  int n;
  F of(F a, F b) const {
    if (n > 1)
      return a;
    return b;
  }
};
KERNEL void struct_early_return(FB x, FB y, FB o) {
  store(o, Pick{pid()}.of(load(x), load(y)));
}

//@ struct_conditional_value
struct Win {
  int off, len;
};
inline Win window_of(int n) {
  if (n == 0)
    return {0, 1};
  if (n < 3)
    return {n, 2};
  return {n * 2, 3};
}
KERNEL void struct_conditional_value(FB x, FB o) {
  Win w = window_of(pid());
  Win v = pid() == 2 ? Win{7, 7} : w;
  store(o, load(x) + float(w.off * 10 + v.len));
}

//@ struct_destructor
struct Bump {
  int &n;
  ~Bump() { n += 10; }
};
KERNEL void struct_destructor(FB x, FB o) {
  int n = pid();
  {
    Bump b{n};
    n *= 2;
  }
  store(o, load(x) + float(n));
}

//@ struct_empty_tag
struct Fast {};
struct Slow {};
inline F tagged(F v, Fast) { return v * 2.0f; }
inline F tagged(F v, Slow) { return v * 3.0f; }
KERNEL void struct_empty_tag(FB x, FB o) {
  store(o, tagged(load(x), Fast{}) - tagged(load(x), Slow()));
}

//@ struct_member_pointer
struct Params {
  int a, b;
};
template <int Params::*Field> int get_field(const Params &p) { return p.*Field; }
KERNEL void struct_member_pointer(FB x, FB o) {
  Params p{pid(), 5};
  store(o, load(x) + float(get_field<&Params::a>(p) + get_field<&Params::b>(p)));
}

//@ pair_structured_binding
inline std::pair<F, F> split_sign(F v) {
  return {v > 0.0f ? v : ff(0.0f), v > 0.0f ? ff(0.0f) : v};
}
KERNEL void pair_structured_binding(FB x, FB o) {
  auto [p, n] = split_sign(load(x));
  store(o, p * 2.0f - n);
}

//@ pair_make
KERNEL void pair_make(FB x, FB o) {
  auto p = std::make_pair(pid(), 2.0f);
  p.first += 1;
  store(o, load(x) * p.second + float(p.first));
}

//@ struct_structured_binding
struct Two {
  int q, r;
};
inline Two divmod(int a, int b) { return {a / b, a % b}; }
KERNEL void struct_structured_binding(FB x, FB o) {
  auto [q, r] = divmod(pid() + 7, 3);
  auto &&[q2, r2] = divmod(q, 2);
  store(o, load(x) + float(q * 100 + r * 10 + q2 + r2));
}

//@ tuple_get
KERNEL void tuple_get(FB x, FB o) {
  std::tuple<int, float> t{pid(), 0.5f};
  std::get<0>(t) += 2;
  store(o, load(x) * std::get<1>(t) + float(std::get<0>(t)));
}

//@ tuple_structured_binding
inline std::tuple<F, int, float> three(F v) { return {v * 2.0f, pid(), 0.5f}; }
KERNEL void tuple_structured_binding(FB x, FB o) {
  auto [a, n, s] = three(load(x));
  store(o, a * s + float(n));
}

//@ tuple_tie
inline std::tuple<int, int> next(int a, int b) { return {b, a + b}; }
KERNEL void tuple_tie(FB x, FB o) {
  int a = 0, b = 1;
  for (int k = 0; k < 5; ++k)
    std::tie(a, b) = next(a, b);
  store(o, load(x) + float(a));
}
