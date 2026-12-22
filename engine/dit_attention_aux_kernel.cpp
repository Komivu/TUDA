// Auxiliary DiT attention kernels (matching those of an unpublished sglang-jax branch):
//
//   rope_half             Half-split RoPE on [H, S, D] tensors using shared
//                         [S, D] float32 tables [cos|cos], [-sin|sin]. Head is
//                         the inner grid axis so tables stay resident across
//                         all heads without re-fetching.
//   dual_cross_attention  softmax(q k1^T) v1 + softmax(q k2^T) v2 with two
//                         independent softmax denominators (e.g. Wan I2V text
//                         + CLIP image cross-attention) in one fused kernel.
#include <cstdint>
#include <tuda/tuda.h>
#include <tuda/ops/flash_attention.h>
#include <tuda/ops/rope.h>

// ---------------------------------------------------------------------------
// rope_half
// ---------------------------------------------------------------------------
#ifndef RA_H
#define RA_H 24
#endif
#ifndef RA_S
#define RA_S 4096
#endif
#ifndef RA_D
#define RA_D 128
#endif
#ifndef RA_BS
#define RA_BS 1024
#endif
#ifndef RA_NS
#define RA_NS 4
#endif
#ifndef RA_NUM
#define RA_NUM 2
#endif
#ifndef RA_DYN
#define RA_DYN 0
#endif
#ifndef RA_LIVE
#define RA_LIVE 0
#endif

static_assert(RA_NS * RA_BS == RA_S, "RA_NS = RA_S / RA_BS");
static_assert(RA_D % 128 == 0, "RA_D must be a multiple of 128");
static_assert(RA_NUM == 1 || RA_NUM == 2, "RA_NUM must be 1 or 2");

TUDA_TUNABLE(RA_BS, 256, 512, 1024, 2048);
TUDA_TUNE_REQUIRE(RA_S % RA_BS == 0);
TUDA_TUNE_SET(RA_NS, RA_S / RA_BS);

#if RA_DYN
#define RA_GRID_S dyn
#else
#define RA_GRID_S RA_NS
#endif

#if RA_LIVE
#define RA_PF_SPEC , prefetch<1>
#define RA_PF_TYPE , SmemRef<std::int32_t, 1>
#define RA_PF_PARAM SmemRef<std::int32_t, 1> live,
#else
#define RA_PF_SPEC
#define RA_PF_TYPE
#define RA_PF_PARAM
#endif

using namespace tuda;

TUDA_INDEX_MAP BlockIndex<2> ra_tbl_map(int si, int RA_PF_TYPE) {
  return BlockIndex<2>{si, 0};
}
TUDA_INDEX_MAP BlockIndex<3> ra_x_map(int si, int hi RA_PF_TYPE) {
  return BlockIndex<3>{hi, si, 0};
}

using RaTable = Window<VmemRef<float, RA_BS, RA_D>, &ra_tbl_map>;
using RaX = Window<VmemRef<bf16, 1, RA_BS, RA_D>, &ra_x_map>;

static inline Tile<bf16, RA_BS, RA_D> ra_apply_one(RaX x,
                                                   Tile<float, RA_BS, RA_D> c,
                                                   Tile<float, RA_BS, RA_D> s,
                                                   int valid) {
  auto xt = x.load();
#if RA_LIVE
  if (valid < RA_BS) {
    auto keep = iota<RA_BS, RA_D, 0>() < valid;
    xt = astype<bf16, RA_BS, RA_D>(
        keep ? astype<float, RA_BS, RA_D>(xt)
             : full<float, RA_BS, RA_D>(0.0f));
  }
#else
  (void)valid;
#endif
  return ops::rope_half_apply<RA_BS, RA_D>(xt, c, s);
}

TUDA_GLOBAL(grid<RA_GRID_S, RA_H>, semantics<parallel, arbitrary> RA_PF_SPEC)
void rope_half(RA_PF_PARAM RaTable cos_full, RaTable sin_full, RaX x0,
#if RA_NUM == 2
               RaX x1,
#endif
               RaX o0
#if RA_NUM == 2
               , RaX o1
#endif
) {
  int valid = RA_BS;
#if RA_LIVE
  valid = live[0] - program_id<0>() * RA_BS;
#endif
  auto c = cos_full.load();
  auto s = sin_full.load();
  o0.store(ra_apply_one(x0, c, s, valid));
#if RA_NUM == 2
  o1.store(ra_apply_one(x1, c, s, valid));
#endif
}

// ---------------------------------------------------------------------------
// dual_cross_attention
// ---------------------------------------------------------------------------
#ifndef DCA_NAME
#define DCA_NAME dual_cross_attention
#endif
#ifndef DCA_S
#define DCA_S 4096
#endif
#ifndef DCA_H
#define DCA_H 24
#endif
#ifndef DCA_D
#define DCA_D 128
#endif
#ifndef DCA_BQ
#define DCA_BQ 1024
#endif
#ifndef DCA_NQ
#define DCA_NQ 4
#endif
#ifndef DCA_L1
#define DCA_L1 512
#endif
#ifndef DCA_L2
#define DCA_L2 256
#endif
#ifndef DCA_VALID1
#define DCA_VALID1 DCA_L1
#endif
#ifndef DCA_VALID2
#define DCA_VALID2 DCA_L2
#endif
#ifndef DCA_EXP2
#define DCA_EXP2 1
#endif
#ifndef DCA_ONES
#define DCA_ONES 1
#endif
#ifndef DCA_DYN
#define DCA_DYN 0
#endif

static_assert(DCA_NQ * DCA_BQ == DCA_S, "DCA_NQ = DCA_S / DCA_BQ");
static_assert(DCA_D % 128 == 0 && DCA_L1 % 128 == 0 && DCA_L2 % 128 == 0,
              "DCA_D, DCA_L1, and DCA_L2 must be multiples of 128");
static_assert(DCA_VALID1 >= 0 && DCA_VALID1 <= DCA_L1, "invalid DCA_VALID1");
static_assert(DCA_VALID2 >= 0 && DCA_VALID2 <= DCA_L2, "invalid DCA_VALID2");

TUDA_TUNABLE(DCA_BQ, 256, 512, 1024, 2048);
TUDA_TUNABLE(DCA_EXP2, 0, 1);
TUDA_TUNABLE(DCA_ONES, 0, 1);
TUDA_TUNE_REQUIRE(DCA_S % DCA_BQ == 0);
TUDA_TUNE_SET(DCA_NQ, DCA_S / DCA_BQ);

#if DCA_DYN
#define DCA_GRID_Q dyn
#else
#define DCA_GRID_Q DCA_NQ
#endif

namespace {
constexpr float kDcaInvSqrtD =
    (DCA_D == 128) ? 0.08838834764831845f : (DCA_D == 256 ? 0.0625f : 0.08838834764831845f);
constexpr float kDcaQScale =
    DCA_EXP2 ? (tuda::ops::kLog2e * kDcaInvSqrtD) : kDcaInvSqrtD;

template <int L, int Valid, bool Masked = (Valid < L)>
struct dca_mask_scores;

template <int L, int Valid>
struct dca_mask_scores<L, Valid, false> {
  static inline Tile<float, DCA_BQ, L> apply(Tile<float, DCA_BQ, L> s) {
    return s;
  }
};

template <int L, int Valid>
struct dca_mask_scores<L, Valid, true> {
  static inline Tile<float, DCA_BQ, L> apply(Tile<float, DCA_BQ, L> s) {
    auto keep = iota<DCA_BQ, L, 1>() < Valid;
    return keep ? s : full<float, DCA_BQ, L>(-__builtin_inff());
  }
};

template <int L, int Valid, bool Masked = (Valid < L)>
struct dca_mask_v;

template <int L, int Valid>
struct dca_mask_v<L, Valid, false> {
  static inline Tile<bf16, L, DCA_D> apply(Tile<bf16, L, DCA_D> v) {
    return v;
  }
};

template <int L, int Valid>
struct dca_mask_v<L, Valid, true> {
  static inline Tile<bf16, L, DCA_D> apply(Tile<bf16, L, DCA_D> v) {
    auto keep = iota<L, DCA_D, 0>() < Valid;
    return astype<bf16, L, DCA_D>(
        keep ? astype<float, L, DCA_D>(v) : full<float, L, DCA_D>(0.0f));
  }
};

template <int L, bool UseOnes = (DCA_D == 128 && DCA_ONES != 0)>
struct dca_softmax_pv;

template <int L>
struct dca_softmax_pv<L, true> {
  static inline Tile<float, DCA_BQ, DCA_D> eval(Tile<float, DCA_BQ, L> scores,
                                                Tile<bf16, L, DCA_D> vt) {
    auto m_col = maximum(row_max_col<DCA_BQ, L>(scores),
                         full<float, DCA_BQ, 1>(-1e30f));
    auto p = ops::detail::fa_exp<(DCA_EXP2 != 0)>::eval(
        scores - broadcast_cols<L>(m_col));
    auto pb = astype<bf16, DCA_BQ, L>(p);
    auto vo = concatenate<1, L, 256>(vt, full<bf16, L, 128>(1.0f));
    auto pvo = matmul<DCA_BQ, L, 256>(pb, vo);
    auto pv = extract<0, 0, DCA_BQ, 128, DCA_BQ, 256>(pvo);
    auto denom = extract<0, 128, DCA_BQ, 128, DCA_BQ, 256>(pvo);
    auto denom_safe =
        denom > 0.0f ? denom : full<float, DCA_BQ, 128>(1.0f);
    return pv / denom_safe;
  }
};

template <int L>
struct dca_softmax_pv<L, false> {
  static inline Tile<float, DCA_BQ, DCA_D> eval(Tile<float, DCA_BQ, L> scores,
                                                Tile<bf16, L, DCA_D> vt) {
    auto m_col = maximum(row_max_col<DCA_BQ, L>(scores),
                         full<float, DCA_BQ, 1>(-1e30f));
    auto p = ops::detail::fa_exp<(DCA_EXP2 != 0)>::eval(
        scores - broadcast_cols<L>(m_col));
    auto denom_col = row_sum_col<DCA_BQ, L>(p);
    auto denom_safe =
        denom_col > 0.0f ? denom_col : full<float, DCA_BQ, 1>(1.0f);
    auto pb = astype<bf16, DCA_BQ, L>(p);
    return matmul<DCA_BQ, L, DCA_D>(pb, vt) / broadcast_cols<DCA_D>(denom_safe);
  }
};

template <int L, int Valid>
inline Tile<float, DCA_BQ, DCA_D> dca_attend(Tile<bf16, DCA_BQ, DCA_D> q_scaled,
                                             Tile<bf16, L, DCA_D> kt,
                                             Tile<bf16, L, DCA_D> vt) {
  auto scores = dca_mask_scores<L, Valid>::apply(
      matmul_nt<DCA_BQ, DCA_D, L>(q_scaled, kt));
  auto v_clean = dca_mask_v<L, Valid>::apply(vt);
  return dca_softmax_pv<L>::eval(scores, v_clean);
}
} // namespace

TUDA_INDEX_MAP BlockIndex<2> dca_q_map(int hi, int qi) {
  return BlockIndex<2>{qi, hi};
}
TUDA_INDEX_MAP BlockIndex<3> dca_kv_map(int hi, int) {
  return BlockIndex<3>{hi, 0, 0};
}

using DcaQ = Window<VmemRef<bf16, DCA_BQ, DCA_D>, &dca_q_map>;
using DcaKV1 = Window<VmemRef<bf16, 1, DCA_L1, DCA_D>, &dca_kv_map>;
using DcaKV2 = Window<VmemRef<bf16, 1, DCA_L2, DCA_D>, &dca_kv_map>;

TUDA_GLOBAL(grid<DCA_H, DCA_GRID_Q>, semantics<parallel, arbitrary>)
void DCA_NAME(DcaQ q, DcaKV1 k1, DcaKV1 v1, DcaKV2 k2, DcaKV2 v2, DcaQ out) {
  auto q_scaled = astype<bf16, DCA_BQ, DCA_D>(
      astype<float, DCA_BQ, DCA_D>(q.load()) * kDcaQScale);
  auto o1 = dca_attend<DCA_L1, DCA_VALID1>(q_scaled, k1.load(), v1.load());
  auto o2 = dca_attend<DCA_L2, DCA_VALID2>(q_scaled, k2.load(), v2.load());
  out.store(astype<bf16, DCA_BQ, DCA_D>(o1 + o2));
}
