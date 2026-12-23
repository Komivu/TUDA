// References, pointers and refs to buffers.
#include "probe.h"
#include <algorithm>
#include <utility>

//@ ref_const_tile
inline F lerp(const F &a, const F &b, const float &t) { return a + (b - a) * t; }
KERNEL void ref_const_tile(FB x, FB y, FB o) {
  store(o, lerp(load(x), load(y), 0.25f));
}

//@ ref_out_param
inline void split(F v, F &pos, F &neg) {
  pos = v > 0.0f ? v : ff(0.0f);
  neg = v - pos;
}
KERNEL void ref_out_param(FB x, FB o) {
  F p, n;
  split(load(x), p, n);
  store(o, p - n * 2.0f);
}

//@ ref_out_param_in_loop
inline void step(F &acc, int &n, const F &u) {
  acc += u;
  n += 1;
}
KERNEL void ref_out_param_in_loop(FB x, FB o) {
  F acc = ff(0.0f), u = load(x);
  int n = 0;
  while (n < 3 + pid())
    step(acc, n, u);
  store(o, acc);
}

//@ ref_alias_local
KERNEL void ref_alias_local(FB x, FB o) {
  F t = load(x);
  F &r = t;
  r = r * 2.0f;
  const F &c = r;
  store(o, c + t);
}

//@ ref_returned
inline F &pick(F &a, F &b, bool first) { return first ? a : b; }
KERNEL void ref_returned(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  pick(a, b, true) = a + 1.0f;
  store(o, a * b);
}

//@ ref_returned_runtime
inline F &pick_rt(F &a, F &b, bool first) { return first ? a : b; }
KERNEL void ref_returned_runtime(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  pick_rt(a, b, pid() > 1) = a + 1.0f;
  store(o, a * b);
}

//@ ref_conditional_lvalue
KERNEL void ref_conditional_lvalue(FB x, FB o) {
  int a = 1, b = 2;
  (pid() & 1 ? a : b) += 5;
  store(o, load(x) + float(a * 10 + b));
}

//@ pointer_out_param
inline void bump(F *v, int *n) {
  *v = *v + 1.0f;
  if (n)
    *n += 2;
}
KERNEL void pointer_out_param(FB x, FB o) {
  F t = load(x);
  int n = pid();
  bump(&t, &n);
  bump(&t, nullptr);
  store(o, t * float(n));
}

//@ pointer_to_local
KERNEL void pointer_to_local(FB x, FB o) {
  F t = load(x);
  F *p = &t;
  *p = *p * 2.0f;
  store(o, t + *p);
}

//@ pointer_select_runtime
KERNEL void pointer_select_runtime(FB x, FB o) {
  int a = 1, b = 10;
  int *p = pid() > 1 ? &a : &b;
  *p += 3;
  store(o, load(x) + float(a + b * *p));
}

//@ pointer_struct_arrow
struct Cur {
  int r, c;
};
inline void inc(Cur *p) { p->c += 1, p->r -= 1; }
KERNEL void pointer_struct_arrow(FB x, FB o) {
  Cur c{pid(), 0};
  Cur *p = &c;
  inc(p);
  p->r *= 2;
  store(o, load(x) + float(c.r * 10 + c.c));
}

//@ swap_std
KERNEL void swap_std(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  std::swap(a, b);
  int m = pid(), n = 4;
  std::swap(m, n);
  store(o, a * float(m) - b * float(n));
}

//@ swap_by_hand_in_loop
template <class T> void swap_(T &a, T &b) {
  T t = a;
  a = b;
  b = t;
}
KERNEL void swap_by_hand_in_loop(FB x, FB y, FB o) {
  F a = load(x), b = load(y);
  for (int k = 0; k < 3; ++k) {
    a = a + b;
    swap_(a, b);
  }
  store(o, a - b);
}

//@ exchange_std
KERNEL void exchange_std(FB x, FB o) {
  int n = pid();
  int old = std::exchange(n, 7);
  store(o, load(x) + float(old * 10 + n));
}

//@ vmem_ref_reassign
KERNEL void vmem_ref_reassign(FB x, FB y, FB o) {
  FB r = x;
  F t = load(r);
  r = FB{y.ptr};
  store(o, t - load(r) * 2.0f);
}

//@ vmem_ref_copy_variable
KERNEL void vmem_ref_copy_variable(FB x, FB o) {
  VmemRef<float, 8, 128> a{x.ptr};
  VmemRef<float, 8, 128> b = a;
  a = b;
  store(o, load(a) + load(b));
}

//@ vmem_ref_pingpong
KERNEL void vmem_ref_pingpong(FB x, FB o) {
  using B = VmemRef<float, 8, 128>;
  F r = run_scoped<B, B>([&](B p, B q) {
    store(p, load(x));
    B src = p, dst = q;
    for (int k = 0; k < 3; ++k) {
      store(dst, load(src) * 2.0f + 1.0f);
      B t = src;
      src = dst;
      dst = t;
    }
    return load(src);
  });
  store(o, r);
}

//@ vmem_ref_select_runtime
KERNEL void vmem_ref_select_runtime(FB x, FB y, FB o) {
  VmemRef<float, 8, 128> a{x.ptr}, b{y.ptr};
  VmemRef<float, 8, 128> r = pid() > 1 ? a : b;
  store(o, load(r) * 2.0f);
}

//@ vmem_ref_const_ref_param
inline F load_twice(const VmemRef<float, 8, 128> &r) { return load(r) * 2.0f; }
KERNEL void vmem_ref_const_ref_param(FB x, FB o) {
  store(o, load_twice(VmemRef<float, 8, 128>{x.ptr}));
}

//@ rvalue_forward
template <class T> F consume(T &&v) { return std::forward<T>(v) * 2.0f; }
KERNEL void rvalue_forward(FB x, FB o) {
  F t = load(x);
  store(o, consume(t) + consume(std::move(t)) + consume(load(x)));
}

//@ minmax_std
KERNEL void minmax_std(FB x, FB o) {
  int a = std::min(pid(), 2), b = std::max(pid(), 1);
  int c = std::clamp(pid() * 3, 2, 7);
  float f = std::min(0.5f, float(pid()));
  store(o, load(x) * f + float(a * 100 + b * 10 + c));
}

//@ minmax_std_init_list
KERNEL void minmax_std_init_list(FB x, FB o) {
  store(o, load(x) + float(std::max({pid(), 2, 1})));
}
