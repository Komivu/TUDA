// Kernels exercising tpu-opt beyond the examples (see control_flow.mlir).
#include <tuda/tuda.h>
using namespace tuda;
using F = Tile<float, 8, 128>;

// Helpers are force-inlined by --tuda-extract-tpu-kernels.
static F relu(F x) { return __builtin_elementwise_max(x, full<float, 8, 128>(0.0f)); }
static void axpy(F &acc, const F &x, float a) { acc = acc + x * a; }

TUDA_KERNEL("grid=4x2", "semantics=parallel,arbitrary", "index_map=i,j;i,j;i,0")
void loops(VmemRef<float, 8, 128> x, VmemRef<float, 8, 128> y,
           VmemRef<float, 8, 128> o) {
  F a = load(x);
  F b = load(y);
  F acc = full<float, 8, 128>(0.0f);
  int n = num_programs<1>();
  for (int r = 0; r <= n; ++r) {
    float s = r * 0.5f;
    axpy(acc, a, s);
    for (int q = 1; q < 3; q += 1)
      acc = acc - b;
  }
  if (program_id<1>() != 0) {
    acc = -acc;
  } else {
    acc = acc / 2.0f;
  }
  store(o, acc);
}

TUDA_KERNEL("grid=1", "index_map=0,0;0,0;0,0")
void select_relu(VmemRef<float, 8, 128> x, VmemRef<float, 8, 128> y,
                 VmemRef<float, 8, 128> o) {
  F a = load(x);
  F b = load(y);
  F m = a > b ? a : b;
  store(o, relu(m) + __builtin_elementwise_exp(b));
}

TUDA_KERNEL("grid=1", "index_map=0,0;0,0")
void int_ops(VmemRef<int, 8, 128> x, VmemRef<float, 8, 128> o) {
  Tile<int, 8, 128> v = load(x);
  v = (v / 3) % 5 + (v << 1);
  store(o, __builtin_convertvector(v, F));
}

TUDA_KERNEL("grid=1", "index_map=0,0;0,0")
void bf16_cast(VmemRef<bf16, 16, 128> x, VmemRef<float, 16, 128> o) {
  store(o, __builtin_convertvector(load(x), Tile<float, 16, 128>));
}

// acc += a @ b over a K loop (the same blocks each step; a real kernel would
// use an "arbitrary" grid dim for K instead).
TUDA_KERNEL("grid=1", "index_map=0,0;0,0;0,0")
void matmul_loop(VmemRef<float, 8, 128> a, VmemRef<float, 128, 128> b,
                 VmemRef<float, 8, 128> c) {
  auto acc = full<float, 8, 128>(0.0f);
  for (int k = 0; k < 4; k += 1)
    acc = matmul<8, 128, 128>(load(a), load(b), acc);
  store(c, acc);
}

// Scalar ternaries: arithmetic-only arms become arith.select (both sides
// computed, as Pallas jnp.where); an arm that divides stays an scf.if.
// Also a run-time grid extent, tuda::transpose and a trace region.
TUDA_KERNEL("grid=4x?", "semantics=parallel,arbitrary", "prefetch=1")
void ternaries(tuda::SmemRef<int32_t, 8> s,
               tuda::Window<tuda::VmemRef<float, 128, 256>, tuda::i, 0> x,
               tuda::Window<tuda::VmemRef<float, 256, 128>, 0, tuda::i> y) {
  int g = tuda::program_id<1>();
  int n = tuda::num_programs<1>();
  int prev = g > 0 ? g - 1 : 0;
  int q = g > 0 ? n / g : 0;
  tuda::sstore(s, prev + q, 0);
  TUDA_TRACE_START("transpose", 10)
  tuda::store(y, tuda::transpose<128, 256>(tuda::load(x)));
  tuda::trace_stop();
}

// Elementwise math (tuda::log / sqrt / tanh) and an int8 SMEM operand, read
// with tuda::sload and widened to int (Pallas splash attention's mask
// metadata).
TUDA_KERNEL("grid=4", "prefetch=1")
void math_i8(tuda::SmemRef<int8_t, 4> meta, tuda::VmemRef<float, 8, 128> x,
             tuda::VmemRef<float, 8, 128> y) {
  int n = tuda::sload(meta, tuda::program_id<0>());
  auto a = tuda::load(x) * static_cast<float>(n);
  tuda::store(y, tuda::log(a) + tuda::sqrt(a) + tuda::tanh(a));
}
