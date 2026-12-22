// One small TUDA kernel per jax primitive (forward only), for the
// per-primitive difftest: p_<name> here matches prim_<name> in
// test/difftest/pallas_prims.py. Each kernel has no grid, loads its operands
// in order, applies the primitive and stores the results in order.
#include <tuda/tuda.h>

using F = tuda::VmemRef<float, 8, 128>;
using F2 = tuda::VmemRef<float, 16, 128>;
using I = tuda::VmemRef<std::int32_t, 8, 128>;
template <class T, int M, int N> using R = tuda::VmemRef<T, M, N>;

#define UNARY_F(NAME, EXPR)                                                    \
  TUDA_GLOBAL(tuda::no_grid)                                                     \
  void p_##NAME(F x_ref, F o_ref) {                                            \
    auto x = x_ref.load();                                                \
    o_ref.store(EXPR);                                                  \
  }

// --- batch 1: commonly used -------------------------------------------------
UNARY_F(reciprocal, tuda::reciprocal(x))
UNARY_F(reciprocal_approx, tuda::reciprocal_approx(x))
UNARY_F(rsqrt, tuda::rsqrt(x))
UNARY_F(logistic, tuda::sigmoid(x))
UNARY_F(erf, tuda::erf(x))
UNARY_F(exp2, tuda::exp2(x))
UNARY_F(log1p, tuda::log1p(x))
UNARY_F(roll, tuda::roll<1>(x, 3))
UNARY_F(roll_sublane, tuda::roll<0>(x, 2))

TUDA_GLOBAL(tuda::no_grid)
void p_slice(R<float, 8, 256> x_ref, F o_ref) {
  o_ref.store(tuda::extract<0, 64, 8, 128>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_slice_rows(F2 x_ref, F o_ref) {
  o_ref.store(tuda::extract<8, 0, 8, 128>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_concatenate(F a_ref, F b_ref, R<float, 8, 256> o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::concatenate<1, 8, 256>(a, b));
}

TUDA_GLOBAL(tuda::no_grid)
void p_concatenate_rows(F a_ref, F b_ref, F2 o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::concatenate<0, 16, 128>(a, b));
}

TUDA_GLOBAL(tuda::no_grid)
void p_argmax(F x_ref, I o_ref) {
  o_ref.store(tuda::broadcast_cols<128>(
                         tuda::argmax<1, 8, 128>(x_ref.load())));
}

TUDA_GLOBAL(tuda::no_grid)
void p_argmin(F x_ref, R<std::int32_t, 1, 128> o_ref) {
  o_ref.store(tuda::argmin<0, 8, 128>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_reduce_sum_rows(F x_ref, R<float, 1, 128> o_ref) {
  o_ref.store(tuda::reduce_sum<0, 8, 128>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_reduce_max_rows(F x_ref, R<float, 1, 128> o_ref) {
  o_ref.store(tuda::reduce_max<0, 8, 128>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_reduce_min(F x_ref, F o_ref) {
  o_ref.store(tuda::broadcast_cols<128>(
                         tuda::reduce_min<1, 8, 128>(x_ref.load())));
}

TUDA_GLOBAL(tuda::no_grid)
void p_reduce_min_int(I x_ref, I o_ref) {
  o_ref.store(tuda::broadcast_cols<128>(
                         tuda::reduce_min<1, 8, 128>(x_ref.load())));
}

TUDA_GLOBAL(tuda::no_grid)
void p_reduce_sum_all(F x_ref, R<float, 1, 128> o_ref) {
  o_ref.store(tuda::full<float, 1, 128>(tuda::reduce_sum_all<8, 128>(
                  x_ref.load())));
}

// --- batch 2: the rest of elementwise math, bit ops and comparisons ---------
UNARY_F(abs, tuda::abs(x))
UNARY_F(ceil, tuda::ceil(x))
UNARY_F(floor, tuda::floor(x))
UNARY_F(sin, tuda::sin(x))
UNARY_F(cos, tuda::cos(x))
UNARY_F(tan, tuda::tan(x))
UNARY_F(sqrt, tuda::sqrt(x))
UNARY_F(tanh, tuda::tanh(x))
UNARY_F(neg, tuda::neg(x))
UNARY_F(square, tuda::square(x))
UNARY_F(log2, tuda::log2(x))
UNARY_F(sign, tuda::sign(x))
UNARY_F(erf_inv, tuda::erf_inv(x))
UNARY_F(one_minus_square, tuda::one_minus_square(x))
UNARY_F(round, tuda::round(x))
UNARY_F(round_even, tuda::round_even(x))
UNARY_F(integer_pow, tuda::integer_pow<3>(x))
UNARY_F(integer_pow_neg, tuda::integer_pow<-2>(x))
UNARY_F(polynomial, tuda::polynomial(x, 1.5f, -2.0f, 0.5f))
UNARY_F(clamp, tuda::clamp(-1.0f, x, 2.0f))

TUDA_GLOBAL(tuda::no_grid)
void p_is_finite(F x_ref, I o_ref) {
  o_ref.store(tuda::is_finite(x_ref.load()));
}

#define BINARY_F(NAME, EXPR)                                                   \
  TUDA_GLOBAL(tuda::no_grid)                                                     \
  void p_##NAME(F a_ref, F b_ref, F o_ref) {                                   \
    auto a = a_ref.load();                                                \
    auto b = b_ref.load();                                                \
    o_ref.store(EXPR);                                                  \
  }
BINARY_F(atan2, tuda::atan2(a, b))
BINARY_F(pow, tuda::pow(a, b))
BINARY_F(nextafter, tuda::nextafter(a, b))

TUDA_GLOBAL(tuda::no_grid)
void p_fmuladd(F a_ref, F b_ref, F c_ref, F o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  auto c = c_ref.load();
  o_ref.store(tuda::fmuladd(a, b, c));
}

#define UNARY_I(NAME, EXPR)                                                    \
  TUDA_GLOBAL(tuda::no_grid)                                                     \
  void p_##NAME(I x_ref, I o_ref) {                                            \
    auto x = x_ref.load();                                                \
    o_ref.store(EXPR);                                                  \
  }
UNARY_I(abs_int, tuda::abs(x))
UNARY_I(neg_int, tuda::neg(x))
UNARY_I(square_int, tuda::square(x))
UNARY_I(sign_int, tuda::sign(x))
UNARY_I(not, ~x)
UNARY_I(shift_right_arithmetic, x >> 3)
UNARY_I(clz, tuda::clz(x))
UNARY_I(population_count, tuda::popcount(x))
UNARY_I(clamp_int, tuda::clamp(-5, x, 7))

TUDA_GLOBAL(tuda::no_grid)
void p_mulhi(I a_ref, I b_ref, I o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::mulhi(a, b));
}

TUDA_GLOBAL(tuda::no_grid)
void p_mulhi_u(R<std::uint32_t, 8, 128> a_ref, R<std::uint32_t, 8, 128> b_ref,
               R<std::uint32_t, 8, 128> o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::mulhi(a, b));
}

// --- batch 3: shape operations ------------------------------------------
using B16 = tuda::VmemRef<tuda::bf16, 16, 128>;

TUDA_GLOBAL(tuda::no_grid)
void p_pad(F x_ref, R<float, 8, 256> o_ref) {
  o_ref.store(tuda::pad<0, 0, 0, 128, 8, 128>(x_ref.load(), 0.0f));
}

TUDA_GLOBAL(tuda::no_grid)
void p_pad_rows(F x_ref, F2 o_ref) {
  o_ref.store(tuda::pad<8, 0, 0, 0, 8, 128>(x_ref.load(), 1.0f));
}

TUDA_GLOBAL(tuda::no_grid)
void p_pad_both(F x_ref, R<float, 32, 512> o_ref) {
  o_ref.store(tuda::pad<8, 16, 128, 256, 8, 128>(x_ref.load(), -1.0f));
}

TUDA_GLOBAL(tuda::no_grid)
void p_stack(F a_ref, F b_ref, F2 o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::stack<8, 128>(a, b));
}

TUDA_GLOBAL(tuda::no_grid)
void p_split(R<float, 8, 256> x_ref, F a_ref, F b_ref) {
  auto x = x_ref.load();
  auto a = tuda::extract<0, 0, 8, 128>(x);
  auto b = tuda::extract<0, 128, 8, 128>(x);
  a_ref.store(a);
  b_ref.store(b);
}

TUDA_GLOBAL(tuda::no_grid)
void p_tile(F x_ref, R<float, 8, 256> o_ref) {
  o_ref.store(tuda::tile<1, 2, 8, 128>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_tile_rows(R<float, 1, 128> x_ref, F o_ref) {
  o_ref.store(tuda::tile<0, 8, 1, 128>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_take_along(F x_ref, I i_ref, F o_ref) {
  auto x = x_ref.load();
  auto i = i_ref.load();
  o_ref.store(tuda::take_along<1, 8, 128>(x, i));
}

TUDA_GLOBAL(tuda::no_grid)
void p_dynamic_slice(R<float, 8, 256> x_ref, R<std::int32_t, 1, 128> i_ref,
                     F o_ref) {
  auto x = x_ref.load();
  auto i = i_ref.load();
  int s = tuda::element<0, 0, 1, 128>(i);
  o_ref.store(tuda::dynamic_slice<1, 8, 128, 8, 256>(x, s));
}

TUDA_GLOBAL(tuda::no_grid)
void p_transpose(R<float, 128, 256> x_ref, R<float, 256, 128> o_ref) {
  o_ref.store(tuda::transpose<128, 256>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_broadcast_row(R<float, 1, 128> x_ref, F o_ref) {
  o_ref.store(tuda::broadcast_rows<8>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_reshape(F2 x_ref, R<float, 8, 256> o_ref) {
  o_ref.store(tuda::reshape<8, 256, 16, 128>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_squeeze_expand(F x_ref, F o_ref) {
  auto x = x_ref.load();
  auto s = tuda::broadcast_cols<128>(tuda::reduce_sum<1, 8, 128>(x));
  o_ref.store(s * x);
}

TUDA_GLOBAL(tuda::no_grid)
void p_reduce_max_rows_keep(F x_ref, F o_ref) {
  o_ref.store(tuda::broadcast_rows<8>(
                         tuda::reduce_max<0, 8, 128>(x_ref.load())));
}

TUDA_GLOBAL(tuda::no_grid)
void p_reduce_and(I x_ref, I o_ref) {
  auto x = x_ref.load();
  o_ref.store(tuda::broadcast_cols<128>(tuda::reduce_and<1, 8, 128>(x > 0)));
}

TUDA_GLOBAL(tuda::no_grid)
void p_reduce_or(I x_ref, I o_ref) {
  auto x = x_ref.load();
  o_ref.store(tuda::broadcast_cols<128>(tuda::reduce_or<1, 8, 128>(x > 0)));
}

TUDA_GLOBAL(tuda::no_grid)
void p_select_n(I p_ref, F a_ref, F b_ref, F o_ref) {
  auto p = p_ref.load();
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(p > 0 ? b : a);
}

TUDA_GLOBAL(tuda::no_grid)
void p_where_scalar(F x_ref, F o_ref) {
  auto x = x_ref.load();
  o_ref.store(x > 0.0f ? x : tuda::full<float, 8, 128>(0.0f));
}

UNARY_F(add_scalar, x + 2.0f)

TUDA_GLOBAL(tuda::no_grid)
void p_convert_f32_s32(F x_ref, I o_ref) {
  o_ref.store(tuda::astype<std::int32_t>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_convert_s32_f32(I x_ref, F o_ref) {
  o_ref.store(tuda::astype<float>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_convert_f32_bf16(F2 x_ref, B16 o_ref) {
  o_ref.store(tuda::astype<tuda::bf16>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_convert_bf16_f32(B16 x_ref, F2 o_ref) {
  o_ref.store(tuda::astype<float>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_bitcast_convert(F x_ref, I o_ref) {
  o_ref.store(tuda::bitcast<std::int32_t>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_iota_lanes(I o_ref) { o_ref.store(tuda::iota<8, 128, 1>()); }

TUDA_GLOBAL(tuda::no_grid)
void p_dot_bf16(B16 a_ref, R<tuda::bf16, 128, 128> b_ref, F2 o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::matmul<16, 128, 128>(
                         a, b, tuda::full<float, 16, 128>(0.0f)));
}

TUDA_GLOBAL(tuda::no_grid)
void p_dot_int8(R<std::int8_t, 32, 128> a_ref, R<std::int8_t, 128, 128> b_ref,
                R<std::int32_t, 32, 128> o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::matmul<32, 128, 128>(
                         a, b, tuda::full<std::int32_t, 32, 128>(0)));
}

TUDA_GLOBAL(tuda::no_grid)
void p_dot_tn(R<float, 128, 128> a_ref, R<float, 128, 128> b_ref,
              R<float, 128, 128> o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::matmul_tn<128, 128, 128>(
                         a, b, tuda::full<float, 128, 128>(0.0f)));
}

TUDA_GLOBAL(tuda::no_grid)
void p_dot_highest(F a_ref, R<float, 128, 128> b_ref, F o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::matmul_highest<8, 128, 128>(
                         a, b, tuda::full<float, 8, 128>(0.0f)));
}

TUDA_GLOBAL(tuda::no_grid)
void p_transpose_bf16(R<tuda::bf16, 128, 256> x_ref,
                      R<tuda::bf16, 256, 128> o_ref) {
  o_ref.store(tuda::transpose<128, 256>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_convert_bf16_s32(B16 x_ref, R<std::int32_t, 16, 128> o_ref) {
  o_ref.store(tuda::astype<std::int32_t>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_convert_s8_s32(R<std::int8_t, 32, 128> x_ref,
                      R<std::int32_t, 32, 128> o_ref) {
  o_ref.store(tuda::astype<std::int32_t>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_convert_s32_s8(R<std::int32_t, 32, 128> x_ref,
                      R<std::int8_t, 32, 128> o_ref) {
  o_ref.store(tuda::astype<std::int8_t>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_convert_u32_f32(R<std::uint32_t, 8, 128> x_ref, F o_ref) {
  o_ref.store(tuda::astype<float>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_convert_f32_u32(F x_ref, R<std::uint32_t, 8, 128> o_ref) {
  o_ref.store(tuda::astype<std::uint32_t>(x_ref.load()));
}

UNARY_F(convert_bool_f32, (tuda::astype<float>((x > 0.0f) & 1)))

// --- batch 4: rounding, packing, PRNG, MXU fifo, conv, top_k, hints ---------
using U = tuda::VmemRef<std::uint32_t, 8, 128>;

UNARY_F(reduce_precision, (tuda::reduce_precision<8, 7>(x)))

TUDA_GLOBAL(tuda::no_grid)
void p_stochastic_round(F x_ref, U b_ref, B16 o_ref) {
  auto x = x_ref.load();
  auto b = b_ref.load();
  auto r = tuda::stochastic_round<tuda::bf16>(x, b);
  o_ref.store(tuda::concatenate<0, 16, 128>(r, r));
}

TUDA_GLOBAL(tuda::no_grid)
void p_pack_elementwise(F a_ref, F b_ref, U o_ref) {
  auto a = a_ref.load();
  auto b = b_ref.load();
  o_ref.store(tuda::pack_elementwise<tuda::bf16>(a, b));
}

TUDA_GLOBAL(tuda::no_grid)
void p_unpack_elementwise(U x_ref, F o_ref) {
  o_ref.store(tuda::unpack_elementwise<tuda::bf16, 1>(x_ref.load()));
}

TUDA_GLOBAL(tuda::no_grid)
void p_delay(F x_ref, F o_ref) {
  auto x = x_ref.load();
  tuda::delay(100);
  o_ref.store(x);
}

TUDA_GLOBAL(tuda::no_grid)
void p_multiple_of(F x_ref, R<std::int32_t, 1, 128> i_ref, F o_ref) {
  auto x = x_ref.load();
  auto i = i_ref.load();
  int m = tuda::multiple_of<8>(tuda::element<0, 0, 1, 128>(i));
  o_ref.store(x + static_cast<float>(m));
}

TUDA_GLOBAL(tuda::no_grid)
void p_trace_value(F x_ref, F o_ref) {
  auto x = x_ref.load();
  TUDA_TRACE_VALUE("v", (tuda::element<0, 0, 8, 128>(x)));
  o_ref.store(x);
}

TUDA_GLOBAL(tuda::no_grid)
void p_debug_print(F x_ref, F o_ref) {
  auto x = x_ref.load();
  TUDA_DEBUG_PRINT("v={}", (tuda::element<0, 0, 8, 128>(x)));
  o_ref.store(x);
}

TUDA_GLOBAL(tuda::no_grid)
void p_debug_print2(F x_ref, I i_ref, F o_ref) {
  auto x = x_ref.load();
  auto i = i_ref.load();
  TUDA_DEBUG_PRINT("x={} i={}", (tuda::element<0, 0, 8, 128>(x)),
                   (tuda::element<0, 0, 8, 128>(i)));
  o_ref.store(x);
}

TUDA_GLOBAL(tuda::no_grid)
void p_debug_check(F x_ref, F o_ref) {
  auto x = x_ref.load();
  TUDA_DEBUG_CHECK((tuda::element<0, 0, 8, 128>(x)) > 0.0f, "neg");
  o_ref.store(x);
}

TUDA_GLOBAL(tuda::no_grid)
void p_unstack(F2 x_ref, F o_ref) {
  auto x = x_ref.load();
  auto a = tuda::unstack<0, 2, 8, 128>(x);
  auto b = tuda::unstack<1, 2, 8, 128>(x);
  o_ref.store(tuda::full<float, 8, 128>(0.0f) + a + b);
}

TUDA_GLOBAL(tuda::no_grid)
void p_conv(F x_ref, R<float, 128, 128> w_ref, F o_ref) {
  auto x = x_ref.load();
  auto w = w_ref.load();
  o_ref.store(tuda::conv<8, 128, 128>(
                         x, w, tuda::full<float, 8, 128>(0.0f)));
}

TUDA_GLOBAL(tuda::no_grid)
void p_conv1d(F x_ref, tuda::VmemRef<float, 4, 128, 128> w_ref, F o_ref) {
  auto x2 = x_ref.load();
  auto w = w_ref.load<4, 128, 128>(0, 0, 0);
  auto x = tuda::reshape<1, 8, 128>(x2);
  auto y = tuda::conv1d<1, 8, 128, 4, 128, 1, 2>(
      x, w, tuda::full<float, 1, 8, 128>(0.0f));
  o_ref.store(tuda::reshape<8, 128>(y));
}

// The K columns go out tiled across the 128 lanes (jnp.tile(v, (1, 128 / K))).
#define TOP_K(NAME, K)                                                         \
  TUDA_GLOBAL(tuda::no_grid)                                                     \
  void p_##NAME(F x_ref, F v_ref, I i_ref) {                                   \
    auto x = x_ref.load();                                                \
    auto v = tuda::top_k_values<K, 8, 128>(x);                                 \
    auto i = tuda::top_k_indices<K, 8, 128>(x);                                \
    auto vt = tuda::tile<1, 128 / K, 8, K>(v);                                 \
    auto it = tuda::tile<1, 128 / K, 8, K>(i);                                 \
    v_ref.store(vt);                                                    \
    i_ref.store(it);                                                    \
  }
TOP_K(top_k4, 4)
TOP_K(approx_top_k4, 4)

TUDA_GLOBAL(tuda::no_grid)
void p_top_k1(F x_ref, F v_ref, I i_ref) {
  auto x = x_ref.load();
  auto v = tuda::top_k_values<1, 8, 128>(x);
  auto i = tuda::top_k_indices<1, 8, 128>(x);
  auto vb = tuda::broadcast_cols<128>(v);
  auto ib = tuda::broadcast_cols<128>(i);
  v_ref.store(vb);
  i_ref.store(ib);
}

TUDA_GLOBAL(tuda::no_grid)
void p_prng(I o_ref) {
  tuda::prng_seed(7);
  o_ref.store(tuda::prng_random_bits<8, 128>());
}

TUDA_GLOBAL(tuda::no_grid, tuda::scratch<1>)
void p_semaphore_read(F x_ref, F o_ref, tuda::Sem sem) {
  int v = tuda::semaphore_read(sem);
  o_ref.store(x_ref.load() + static_cast<float>(v));
}

TUDA_GLOBAL(tuda::no_grid)
void p_touch(F x_ref, F o_ref) {
  TUDA_TOUCH(x_ref);
  o_ref.store(x_ref.load());
}

TUDA_GLOBAL(tuda::no_grid)
void p_mxu_fifo(F a_ref, R<float, 128, 128> b_ref, F o_ref) {
  tuda::matmul_push_rhs<0>(b_ref.load());
  tuda::matmul_lhs_fifo<0, 0>(a_ref.load());
  o_ref.store(tuda::matmul_pop_fifo<8, 128>());
}

TUDA_GLOBAL(tuda::no_grid)
void p_mxu_fifo_reuse(F a_ref, F c_ref, R<float, 128, 128> b_ref, F o_ref,
                      F p_ref) {
  tuda::matmul_push_rhs<1, 1>(b_ref.load());
  tuda::matmul_lhs_fifo<1, 1>(a_ref.load());
  o_ref.store(tuda::matmul_pop_fifo<8, 128, 1>());
  tuda::matmul_lhs_fifo_reuse<1>(c_ref.load());
  p_ref.store(tuda::matmul_pop_fifo<8, 128, 1>());
}

// Narrow element types: f16, fp8 (e4m3fn, e5m2) and int4, loaded, stored and
// converted to and from f32 (one full native tile each).
#define NARROW(NAME, T, M)                                                     \
  TUDA_GLOBAL(tuda::no_grid)                                                     \
  void p_copy_##NAME(R<T, M, 128> x_ref, R<T, M, 128> o_ref) {                 \
    o_ref.store(x_ref.load());                                     \
  }                                                                            \
  TUDA_GLOBAL(tuda::no_grid)                                                     \
  void p_cvt_##NAME##_f32(R<T, M, 128> x_ref, R<float, M, 128> o_ref) {        \
    o_ref.store(tuda::astype<float, M, 128>(x_ref.load()));        \
  }                                                                            \
  TUDA_GLOBAL(tuda::no_grid)                                                     \
  void p_cvt_f32_##NAME(R<float, M, 128> x_ref, R<T, M, 128> o_ref) {          \
    o_ref.store(tuda::astype<T, M, 128>(x_ref.load()));            \
  }
NARROW(f16, tuda::f16, 16)
NARROW(e4m3, tuda::float8_e4m3fn, 32)
NARROW(e5m2, tuda::float8_e5m2, 32)
NARROW(i4, tuda::int4, 64)
NARROW(e2m1, tuda::float4_e2m1fn, 64)
#undef NARROW

// Semaphore arrays: a regular SemArray<4> and a 2-D DmaSemArray<2, 3>,
// indexed with at(sems, i[, j]).
TUDA_GLOBAL(tuda::no_grid, tuda::scratch<1>)
void p_sem_array(F x_ref, F o_ref, tuda::SemArray<4> sems) {
  tuda::sem_signal(sems[1], 2);
  tuda::sem_wait(sems[1], 2);
  o_ref.store(x_ref.load());
}

TUDA_GLOBAL(tuda::no_grid, tuda::scratch<2>)
void p_dma_sem_2d(tuda::AnyRef<float, 8, 128> x, F o_ref, F buf,
                  tuda::DmaSemArray<2, 3> sems) {
  tuda::dma_start(x, buf, sems.at(1, 0));
  tuda::dma_wait(x, buf, sems.at(1, 0));
  o_ref.store(buf.load());
}

// VMEM shared between the cores of a chip (pltpu.VMEM_SHARED scratch).
TUDA_GLOBAL(tuda::no_grid, tuda::scratch<1>)
void p_vmem_shared(tuda::AnyRef<float, 8, 128> x,
                   tuda::AnyRef<float, 8, 128> o,
                   tuda::VmemSharedRef<float, 8, 128> sh) {
  tuda::sync_copy(x, sh);
  tuda::sync_copy(sh, o);
}

// Strided store: rows 0, 2, ..., 14 get x and rows 1, 3, ..., 15 get x * 2
// (Pallas o[pl.ds(r, 8, stride=2), :] = v).
TUDA_GLOBAL(tuda::no_grid)
void p_strided_store(F x_ref, tuda::VmemRef<float, 16, 128> o_ref) {
  auto v = x_ref.load();
  tuda::strided_store<8, 128, 2, 1>(o_ref, v, 0, 0);
  tuda::strided_store<8, 128, 2, 1>(o_ref, v * 2.0f, 1, 0);
}

// A buffer allocated where it is called (Pallas jax.empty_ref).
TUDA_GLOBAL(tuda::no_grid)
void p_empty_ref(F x_ref, F o_ref) {
  auto buf = tuda::empty_ref<tuda::VmemRef<float, 8, 128>>();
  buf.store(x_ref.load() * 2.0f);
  o_ref.store(buf.load() + 1.0f);
}

// has_memory_space: copy x (an ANY ref) to o, then add 1 when x is in HBM.
TUDA_GLOBAL(tuda::no_grid)
void p_has_memory_space(tuda::AnyRef<float, 8, 128> x, F o_ref) {
  tuda::sync_copy(x, o_ref);
  if (tuda::has_memory_space<tuda::space::hbm>(x))
    o_ref.store(o_ref.load() + 1.0f);
}

// 3-D values: batched matmul, 3-D transposes and a 3-D broadcast.
TUDA_GLOBAL(tuda::no_grid)
void p_matmul_batched(tuda::VmemRef<float, 2, 8, 128> a,
                      tuda::VmemRef<float, 2, 128, 128> b,
                      tuda::VmemRef<float, 2, 8, 128> o) {
  auto acc = tuda::full<float, 2, 8, 128>(0.0f);
  auto r = tuda::matmul_batched<2, 8, 128, 128>(
      a.load<2, 8, 128>(0, 0, 0), b.load<2, 128, 128>(0, 0, 0),
      acc);
  o.store<2, 8, 128>(r, 0, 0, 0);
}

TUDA_GLOBAL(tuda::no_grid)
void p_transpose3(tuda::VmemRef<float, 8, 16, 128> x,
                  tuda::VmemRef<float, 16, 8, 128> o) {
  auto v = x.load<8, 16, 128>(0, 0, 0);
  o.store<16, 8, 128>(tuda::transpose<1, 0, 2, 8, 16, 128>(v), 0, 0, 0);
}

TUDA_GLOBAL(tuda::no_grid)
void p_transpose3_minor(tuda::VmemRef<float, 2, 128, 256> x,
                        tuda::VmemRef<float, 2, 256, 128> o) {
  auto v = x.load<2, 128, 256>(0, 0, 0);
  o.store<2, 256, 128>(tuda::transpose<0, 2, 1, 2, 128, 256>(v), 0, 0, 0);
}

TUDA_GLOBAL(tuda::no_grid)
void p_broadcast3(F x_ref, tuda::VmemRef<float, 2, 8, 128> o) {
  auto v = tuda::reshape<1, 8, 128>(x_ref.load());
  o.store<2, 8, 128>(tuda::broadcast<2, 8, 128, 1, 8, 128>(v), 0, 0, 0);
}

// core_map over a TensorCoreMesh: one grid step per core with parallel
// semantics; lax.axis_index("core") is program_id<0>().
TUDA_GLOBAL(tuda::grid<2>, tuda::semantics<tuda::parallel>)
void p_core_map(tuda::AnyRef<float, 16, 128> x, tuda::AnyRef<float, 16, 128> o) {
  auto c = tuda::program_id<0>();
  auto r_in = c * 8;
  auto r_out = c * 8;
  tuda::sync_copy(x.slice<8, 128>(r_in, 0),
                  o.slice<8, 128>(r_out, 0));
}

TUDA_GLOBAL(tuda::grid<1>, tuda::semantics<tuda::parallel>)
void p_core_map1(tuda::AnyRef<float, 8, 128> x, tuda::AnyRef<float, 8, 128> o) {
  auto c = tuda::program_id<0>();
  auto r_in = c * 8;
  auto r_out = c * 8;
  tuda::sync_copy(x.slice<8, 128>(r_in, 0),
                  o.slice<8, 128>(r_out, 0));
}

// emit_pipeline inside one kernel invocation: x and o stay in HBM and are
// pipelined in 8-row blocks over a grid of 4, with 2 or 3 input buffers
// (pl.Buffered(2) / pl.Buffered(3)).
TUDA_GLOBAL(tuda::no_grid)
void p_emit_pipeline_b2(tuda::AnyRef<float, 32, 128> x,
                        tuda::AnyRef<float, 32, 128> o) {
  tuda::emit_pipeline<4, 8, 2>(
      x, o, [&](tuda::Tile<float, 8, 128> v) { return v + 1.0f; });
}

TUDA_GLOBAL(tuda::no_grid)
void p_emit_pipeline_b3(tuda::AnyRef<float, 32, 128> x,
                        tuda::AnyRef<float, 32, 128> o) {
  tuda::emit_pipeline<4, 8, 3>(
      x, o, [&](tuda::Tile<float, 8, 128> v) { return v + 1.0f; });
}
