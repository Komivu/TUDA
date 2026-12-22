// TUDA standard operator library: FlashAttention online softmax building block.
//
// Uses the TPU v5e/v6e-verified FastOnes (FA_ONES=1) MXU reduction trick and
// base-2 exponential (exp2) fast path: appending a (BK, 128) tile of 1.0f onto
// V lets the MXU compute P @ V and the softmax denominator rowsum(P) in one
// matmul when BK % 128 == 0.
#ifndef TUDA_OPS_FLASH_ATTENTION_H
#define TUDA_OPS_FLASH_ATTENTION_H

#include "tuda/intrin.h"
#include "tuda/types.h"

namespace tuda {
namespace ops {

inline constexpr float kLog2e = 1.4426950408889634f;

namespace detail {

// Template specializations keep every helper straight-line (no `if constexpr`
// scopes or ternary branches) for ClangIR + tpu-opt inlining.
template <bool Exp2>
struct fa_exp;

template <>
struct fa_exp<true> {
  template <class V>
  static inline V eval(V x) {
    return ::tuda::exp2(x);
  }
};

template <>
struct fa_exp<false> {
  template <class V>
  static inline V eval(V x) {
    return ::tuda::exp(x);
  }
};

template <int BM, int D, bool SameAsLanes = (D == hw::kLanes)>
struct fa_alpha;

template <int BM, int D>
struct fa_alpha<BM, D, true> {
  static inline Tile<float, BM, D> expand(Tile<float, BM, hw::kLanes> alpha) {
    return alpha;
  }
};

template <int BM, int D>
struct fa_alpha<BM, D, false> {
  static inline Tile<float, BM, D> expand(Tile<float, BM, hw::kLanes> alpha) {
    return ::tuda::broadcast_cols<D>(::tuda::row_max_col<BM, hw::kLanes>(alpha));
  }
};

template <int BM, int BK, int D, bool FastOnes>
struct fa_accum;

template <int BM, int BK, int D>
struct fa_accum<BM, BK, D, true> {
  static inline void update_scratch(VmemRef<float, BM, hw::kLanes> l_s,
                                    VmemRef<float, BM, D> acc_s,
                                    Tile<float, BM, hw::kLanes> alpha,
                                    Tile<float, BM, BK> /*p*/,
                                    Tile<bf16, BM, BK> pb,
                                    Tile<bf16, BK, D> v) {
    constexpr int kDO = D + hw::kLanes;
    auto vo = ::tuda::concatenate<1, BK, kDO>(v, ::tuda::full<bf16, BK, hw::kLanes>(1.0f));
    auto pvo = ::tuda::matmul<BM, BK, kDO>(pb, vo);
    auto pv = ::tuda::extract<0, 0, BM, D, BM, kDO>(pvo);
    auto l_cur = ::tuda::extract<0, D, BM, hw::kLanes, BM, kDO>(pvo);
    l_s.store(l_s.load() * alpha + l_cur);
    acc_s.store(acc_s.load() * fa_alpha<BM, D>::expand(alpha) + pv);
  }

  static inline void update_tiles(Tile<float, BM, hw::kLanes>& l,
                                  Tile<float, BM, D>& acc,
                                  Tile<float, BM, hw::kLanes> alpha,
                                  Tile<float, BM, BK> /*p*/,
                                  Tile<bf16, BM, BK> pb,
                                  Tile<bf16, BK, D> v) {
    constexpr int kDO = D + hw::kLanes;
    auto vo = ::tuda::concatenate<1, BK, kDO>(v, ::tuda::full<bf16, BK, hw::kLanes>(1.0f));
    auto pvo = ::tuda::matmul<BM, BK, kDO>(pb, vo);
    auto pv = ::tuda::extract<0, 0, BM, D, BM, kDO>(pvo);
    auto l_cur = ::tuda::extract<0, D, BM, hw::kLanes, BM, kDO>(pvo);
    l = l * alpha + l_cur;
    acc = acc * fa_alpha<BM, D>::expand(alpha) + pv;
  }
};

template <int BM, int BK, int D>
struct fa_accum<BM, BK, D, false> {
  static inline void update_scratch(VmemRef<float, BM, hw::kLanes> l_s,
                                    VmemRef<float, BM, D> acc_s,
                                    Tile<float, BM, hw::kLanes> alpha,
                                    Tile<float, BM, BK> p,
                                    Tile<bf16, BM, BK> pb,
                                    Tile<bf16, BK, D> v) {
    auto l_cur = ::tuda::broadcast_cols<hw::kLanes>(::tuda::row_sum_col<BM, BK>(p));
    l_s.store(l_s.load() * alpha + l_cur);
    acc_s.store(acc_s.load() * fa_alpha<BM, D>::expand(alpha) +
                ::tuda::matmul<BM, BK, D>(pb, v));
  }

  static inline void update_tiles(Tile<float, BM, hw::kLanes>& l,
                                  Tile<float, BM, D>& acc,
                                  Tile<float, BM, hw::kLanes> alpha,
                                  Tile<float, BM, BK> p,
                                  Tile<bf16, BM, BK> pb,
                                  Tile<bf16, BK, D> v) {
    auto l_cur = ::tuda::broadcast_cols<hw::kLanes>(::tuda::row_sum_col<BM, BK>(p));
    l = l * alpha + l_cur;
    acc = acc * fa_alpha<BM, D>::expand(alpha) + ::tuda::matmul<BM, BK, D>(pb, v);
  }
};

template <int BM, int D, bool SameAsLanes = (D == hw::kLanes)>
struct fa_finalize;

template <int BM, int D>
struct fa_finalize<BM, D, true> {
  static inline Tile<bf16, BM, D> eval(Tile<float, BM, D> acc,
                                       Tile<float, BM, hw::kLanes> l) {
    return ::tuda::astype<bf16>(acc / l);
  }
};

template <int BM, int D>
struct fa_finalize<BM, D, false> {
  static inline Tile<bf16, BM, D> eval(Tile<float, BM, D> acc,
                                       Tile<float, BM, hw::kLanes> l) {
    auto inv = ::tuda::broadcast_cols<D>(::tuda::row_max_col<BM, hw::kLanes>(1.0f / l));
    return ::tuda::astype<bf16>(acc * inv);
  }
};

}  // namespace detail

// Plain holder for online softmax state across KV blocks.
// Inside TUDA device kernels prefer VmemRef scratch buffers or explicit Tile
// locals (tpu-opt's mem2reg promotes scalars/tiles and single-store closures,
// not multi-store struct fields).
template <int BM, int D>
struct OnlineSoftmax {
  Tile<float, BM, hw::kLanes> m;
  Tile<float, BM, hw::kLanes> l;
  Tile<float, BM, D> acc;

  static OnlineSoftmax init() {
    OnlineSoftmax st;
    st.m = ::tuda::full<float, BM, hw::kLanes>(-1e30f);
    st.l = ::tuda::full<float, BM, hw::kLanes>(0.0f);
    st.acc = ::tuda::full<float, BM, D>(0.0f);
    return st;
  }
};

// Online FlashAttention update from precomputed score tile `scores`
// (shape [BM, BK]) using VmemRef scratch buffers.
template <int BM, int BK, int D, bool Exp2 = true, bool FastOnes = true>
inline void flash_attn_scores_step_scratch(VmemRef<float, BM, hw::kLanes> m_s,
                                           VmemRef<float, BM, hw::kLanes> l_s,
                                           VmemRef<float, BM, D> acc_s,
                                           Tile<float, BM, BK> scores,
                                           Tile<bf16, BK, D> v) {
  static_assert(D % hw::kLanes == 0, "head dim D must be a multiple of 128");
  static_assert(BK % hw::kLanes == 0, "BK must be a multiple of 128");
  auto m_prev = m_s.load();
  auto m_cur = ::tuda::broadcast_cols<hw::kLanes>(::tuda::row_max_col<BM, BK>(scores));
  auto m_next = ::tuda::maximum(m_prev, m_cur);
  auto alpha = detail::fa_exp<Exp2>::eval(m_prev - m_next);
  auto m_col = ::tuda::row_max_col<BM, hw::kLanes>(m_next);
  auto p = detail::fa_exp<Exp2>::eval(scores - ::tuda::broadcast_cols<BK>(m_col));
  m_s.store(m_next);
  auto pb = ::tuda::astype<bf16>(p);
  detail::fa_accum<BM, BK, D, FastOnes>::update_scratch(l_s, acc_s, alpha, p, pb, v);
}

// One online FlashAttention update using VmemRef scratch buffers (optimal for
// tpu-opt lowering across loops and grid steps).
// q_scaled must already be multiplied by 1/sqrt(D) (or log2(e)/sqrt(D) when
// Exp2 == true).
template <int BM, int BK, int D, bool Exp2 = true, bool FastOnes = true>
inline void flash_attn_step_scratch(VmemRef<float, BM, hw::kLanes> m_s,
                                    VmemRef<float, BM, hw::kLanes> l_s,
                                    VmemRef<float, BM, D> acc_s,
                                    Tile<bf16, BM, D> q_scaled,
                                    Tile<bf16, BK, D> k,
                                    Tile<bf16, BK, D> v) {
  static_assert(D % hw::kLanes == 0, "head dim D must be a multiple of 128");
  static_assert(BK % hw::kLanes == 0, "BK must be a multiple of 128");
  auto s = ::tuda::matmul_nt<BM, D, BK>(q_scaled, k);
  flash_attn_scores_step_scratch<BM, BK, D, Exp2, FastOnes>(m_s, l_s, acc_s, s, v);
}

// Symmetric INT8 Q @ K^T scores dequantized per row/column.
// qs_row must already include 1/sqrt(D) (or log2(e)/sqrt(D) for Exp2 == true).
template <int BM, int BK, int D>
inline Tile<float, BM, BK> int8_qk_scores(Tile<std::int8_t, BM, D> qi,
                                          Tile<std::int8_t, BK, D> ki,
                                          Tile<float, BM, 1> qs_row,
                                          Tile<float, 1, BK> ks_row) {
  auto dot = ::tuda::matmul_nt<BM, D, BK>(qi, ki);
  return ::tuda::astype<float, BM, BK>(dot) * ::tuda::broadcast_cols<BK>(qs_row) *
         ::tuda::broadcast_rows<BM>(ks_row);
}

// INT8 P @ V online-softmax update using peak-relative u8 P shifted by -128
// onto the signed INT8 MXU with exact int32 zero-point compensation:
//   restored = (int8(p - 128) @ v_s8 + 128 * vsum_row) * vs_row.
template <int BM, int BK, int D, bool Exp2 = true>
inline void int8_pv_step_scratch(VmemRef<float, BM, hw::kLanes> m_s,
                                 VmemRef<float, BM, hw::kLanes> l_s,
                                 VmemRef<float, BM, D> acc_s,
                                 Tile<float, BM, BK> scores,
                                 Tile<std::int8_t, BK, D> v_s8,
                                 Tile<float, 1, D> vs_row,
                                 Tile<std::int32_t, 1, D> vsum_row) {
  static_assert(D % hw::kLanes == 0, "head dim D must be a multiple of 128");
  static_assert(BK % hw::kLanes == 0, "BK must be a multiple of 128");
  auto peak_raw = ::tuda::row_max_col<BM, BK>(scores);
  auto peak_safe = ::tuda::maximum(peak_raw, ::tuda::full<float, BM, 1>(-1e30f));
  auto peak = ::tuda::broadcast_cols<hw::kLanes>(peak_safe);
  auto m_prev = m_s.load();
  auto m_next = ::tuda::maximum(m_prev, peak);
  auto alpha = detail::fa_exp<Exp2>::eval(m_prev - m_next);
  auto weight = detail::fa_exp<Exp2>::eval(peak - m_next);
  auto p_raw = detail::fa_exp<Exp2>::eval(scores - ::tuda::broadcast_cols<BK>(peak_safe));
  auto p_clamped = ::tuda::clamp(0.0f, ::tuda::round_even(p_raw * 255.0f), 255.0f);
  auto p_s32 = ::tuda::astype<std::int32_t, BM, BK>(p_clamped) -
               ::tuda::full<std::int32_t, BM, BK>(128);
  auto p_s8 = ::tuda::astype<std::int8_t, BM, BK>(p_s32);
  auto pv_s32 = ::tuda::matmul<BM, BK, D>(p_s8, v_s8);
  auto zp = ::tuda::broadcast_rows<BM>(vsum_row) *
            ::tuda::full<std::int32_t, BM, D>(128);
  auto restored = ::tuda::astype<float, BM, D>(pv_s32 + zp) *
                  ::tuda::broadcast_rows<BM>(vs_row);
  auto l_cur = ::tuda::broadcast_cols<hw::kLanes>(::tuda::row_sum_col<BM, BK>(p_clamped));
  m_s.store(m_next);
  l_s.store(l_s.load() * alpha + weight * l_cur);
  acc_s.store(acc_s.load() * detail::fa_alpha<BM, D>::expand(alpha) +
              detail::fa_alpha<BM, D>::expand(weight) * restored);
}

// Tile-based online FlashAttention update (updates m, l, acc in place).
template <int BM, int BK, int D, bool Exp2 = true, bool FastOnes = true>
inline void flash_attn_step(Tile<float, BM, hw::kLanes>& m,
                            Tile<float, BM, hw::kLanes>& l,
                            Tile<float, BM, D>& acc,
                            Tile<bf16, BM, D> q_scaled,
                            Tile<bf16, BK, D> k,
                            Tile<bf16, BK, D> v) {
  static_assert(D % hw::kLanes == 0, "head dim D must be a multiple of 128");
  static_assert(BK % hw::kLanes == 0, "BK must be a multiple of 128");
  auto s = ::tuda::matmul_nt<BM, D, BK>(q_scaled, k);
  auto m_cur = ::tuda::broadcast_cols<hw::kLanes>(::tuda::row_max_col<BM, BK>(s));
  auto m_next = ::tuda::maximum(m, m_cur);
  auto alpha = detail::fa_exp<Exp2>::eval(m - m_next);
  auto m_col = ::tuda::row_max_col<BM, hw::kLanes>(m_next);
  auto p = detail::fa_exp<Exp2>::eval(s - ::tuda::broadcast_cols<BK>(m_col));
  m = m_next;
  auto pb = ::tuda::astype<bf16>(p);
  detail::fa_accum<BM, BK, D, FastOnes>::update_tiles(l, acc, alpha, p, pb, v);
}

template <int BM, int BK, int D, bool Exp2 = true, bool FastOnes = true>
inline void flash_attn_step(OnlineSoftmax<BM, D>& st,
                            Tile<bf16, BM, D> q_scaled,
                            Tile<bf16, BK, D> k,
                            Tile<bf16, BK, D> v) {
  flash_attn_step<BM, BK, D, Exp2, FastOnes>(st.m, st.l, st.acc, q_scaled, k, v);
}

// Finalize normalized attention output: acc / broadcast(l).
template <int BM, int D>
inline Tile<bf16, BM, D> flash_attn_finalize(Tile<float, BM, D> acc,
                                             Tile<float, BM, hw::kLanes> l) {
  return detail::fa_finalize<BM, D>::eval(acc, l);
}

// Finalize normalized attention output with safe zero-denominator handling
// (rows with l == 0 return 0.0 instead of NaN).
template <int BM, int D>
inline Tile<bf16, BM, D> flash_attn_finalize_safe(Tile<float, BM, D> acc,
                                                  Tile<float, BM, hw::kLanes> l) {
  auto l_safe = l > 0.0f ? l : ::tuda::full<float, BM, hw::kLanes>(1.0f);
  return detail::fa_finalize<BM, D>::eval(acc, l_safe);
}

}  // namespace ops
}  // namespace tuda

#endif  // TUDA_OPS_FLASH_ATTENTION_H
