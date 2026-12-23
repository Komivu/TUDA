// What TPU kernels cannot do. Each kernel must be rejected with the message
// after "rejects" (a regular expression) and a source location.
#include "probe.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

//@ no_tile_increment rejects cannot increment value of type
KERNEL void no_tile_increment(IB a, IB o) {
  I t = load(a);
  ++t; // t += 1
  store(o, t);
}

//@ no_recursion rejects recursive call of 'fact.*write a loop
inline int fact(int n) { return n < 2 ? 1 : n * fact(n - 1); }
KERNEL void no_recursion(FB x, FB o) { store(o, load(x) + float(fact(pid()))); }

//@ no_double_arithmetic rejects double arithmetic in a TPU kernel.*use float
KERNEL void no_double_arithmetic(FB x, FB o) {
  store(o, load(x) * float(pid() * 0.1));
}

//@ no_double_chain rejects double arithmetic in a TPU kernel.*use float
KERNEL void no_double_chain(FB x, FB o) {
  // Rounded once, after the addition: not what two float operations give.
  float f = load(x)[0], g = f * 0.75 + 1.0;
  store(o, load(x) * g);
}

//@ no_mutable_global rejects 'counter' is a global \(or static\) variable that is not constant.*constexpr
int counter = 3;
KERNEL void no_mutable_global(FB x, FB o) { store(o, load(x) + float(counter)); }

//@ no_static_local rejects variable that is not constant
KERNEL void no_static_local(FB x, FB o) {
  static int calls = 0;
  ++calls;
  store(o, load(x) + float(calls));
}

//@ no_printf rejects call to 'printf'.*TUDA_DEBUG_PRINT
KERNEL void no_printf(FB x, FB o) {
  std::printf("%d\n", pid());
  store(o, load(x));
}

//@ no_heap rejects call to 'operator .*a kernel has no heap
KERNEL void no_heap(FB x, FB o) {
  std::vector<int> v(3, pid());
  store(o, load(x) + float(v[1]));
}

//@ no_malloc rejects call to 'malloc'.*a kernel has no heap
KERNEL void no_malloc(FB x, FB o) {
  int *p = static_cast<int *>(std::malloc(4));
  store(o, load(x) + float(p != nullptr));
}

//@ no_variable_length_array rejects could not promote local 'a'.*variable-length array
KERNEL void no_variable_length_array(FB x, FB o) {
  int a[pid() + 1];
  a[0] = 3;
  store(o, load(x) + float(a[0]));
}

//@ no_virtual_call rejects indirect calls are not supported.*known at compile time
struct Shape {
  virtual int area() const = 0;
};
struct Square : Shape {
  int area() const override { return 4; }
};
struct Circle : Shape {
  int area() const override { return 3; }
};
KERNEL void no_virtual_call(FB x, FB o) {
  Square s;
  Circle c;
  const Shape *p = pid() ? static_cast<const Shape *>(&s) : &c;
  store(o, load(x) + float(p->area()));
}

//@ no_runtime_function_pointer rejects indirect calls are not supported.*known at compile time
inline F twice(F v) { return v * 2.0f; }
inline F minus(F v) { return -v; }
KERNEL void no_runtime_function_pointer(FB x, FB o) {
  F (*f)(F) = pid() ? &twice : &minus;
  store(o, f(load(x)));
}

//@ no_throw rejects a TPU kernel cannot throw an exception; store an error code
KERNEL void no_throw(FB x, FB o) {
  if (pid() > 7)
    throw 1;
  store(o, load(x));
}

//@ no_operand_pointer rejects this pointer is not into a local variable.*tuda::load
KERNEL void no_operand_pointer(FB x, FB o) {
  store(o, load(x) + x.ptr[5]);
}

//@ no_big_runtime_array rejects a run-time index into an array of 3000 elements.*kernel operand
KERNEL void no_big_runtime_array(FB x, FB o) {
  int a[3000] = {};
  a[pid() * 700] = 3;
  store(o, load(x) + float(a[pid() * 600]));
}

//@ no_huge_array rejects could not promote local 'a'.*too large
KERNEL void no_huge_array(FB x, FB o) {
  int a[100000];
  a[pid()] = 3;
  store(o, load(x) + float(a[0]));
}

//@ no_bit_field rejects could not promote local 'f'.*bit-field
struct Flags {
  unsigned a : 3, b : 5;
};
KERNEL void no_bit_field(FB x, FB o) {
  Flags f{};
  f.b = pid();
  store(o, load(x) + float(f.a + f.b));
}

//@ no_out_of_bounds rejects this index is outside of the array
KERNEL void no_out_of_bounds(FB x, FB o) {
  int a[4] = {1, 2, 3, 4};
  int *p = a + 6;
  store(o, load(x) + float(*p));
}

//@ no_tile_element_out_of_bounds rejects this index is outside of the Tile
KERNEL void no_tile_element_out_of_bounds(FB x, FB o) {
  F t = load(x);
  store(o, t + t[1024]);
}

//@ no_fmod rejects the TPU has no instruction for 'fmod'; use x - y
KERNEL void no_fmod(FB x, FB o) {
  store(o, load(x) + std::fmod(float(pid()), 1.5f));
}

//@ no_acos rejects the TPU has no instruction for 'acos'; use std::atan2
KERNEL void no_acos(FB x, FB o) {
  store(o, load(x) + std::acos(float(pid()) * 0.25f));
}

//@ no_undefined_function rejects call to 'elsewhere\(int\)', which is neither defined
int elsewhere(int);
KERNEL void no_undefined_function(FB x, FB o) {
  store(o, load(x) + float(elsewhere(pid())));
}

//@ no_ref_pointer_reinterpret rejects ref of another shape, element type.*tuda::ref_reshape
KERNEL void no_ref_pointer_reinterpret(FB x, FB o) {
  VmemRef<float, 1, 128> r{x.ptr};
  store(o, load(x) + load(r)[0]);
}

//@ no_inline_asm rejects .
KERNEL void no_inline_asm(FB x, FB o) {
  int n = pid();
  asm("nop" : "+r"(n));
  store(o, load(x) + float(n));
}

//@ no_function_table_in_loop rejects indirect calls are not supported.*known at compile time
inline F twice2(F v) { return v * 2.0f; }
inline F minus2(F v) { return -v; }
constexpr F (*kSteps[])(F) = {&twice2, &minus2};
KERNEL void no_function_table_in_loop(FB x, FB o) {
  F t = load(x);
  for (auto step : kSteps)
    t = step(t);
  store(o, t);
}
