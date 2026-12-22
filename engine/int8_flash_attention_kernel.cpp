// INT8 FlashAttention forward for TPU (single-head-major [H, S, 128] layout).
//
// Supports two precision modes:
//   * -DIFA_QPV=0 (default): symmetric INT8 Q @ K^T -> f32 scores, BF16 P @ V.
//   * -DIFA_QPV=1: symmetric INT8 Q @ K^T and peak-relative u8 P (shifted by
//     -128 onto the signed INT8 MXU with exact int32 zero-point compensation)
//     against per-tile per-channel INT8 V.
//
// Live-length masking (-DIFA_LIVE=1) adds a scalar-prefetch operand
// `live` (s32[1]) so tail KV tiles ignore padded rows >= live[0] (even NaN),
// and -DIFA_DYN=1 makes the Q and KV grid extents dynamic.
//
// Companion kernel `int8_quantize_rows` performs symmetric per-row INT8
// quantization (optionally subtracting per-channel tile mean with -DIFA_CENTER=1).
//
// Note: `qs` holds raw per-row Q quantization scales; the attention scale
// 1/sqrt(128) (and log2(e) when IFA_EXP2=1) is folded inside the kernel so
// callers do not depend on IFA_EXP2.
#include <cstdint>
#include <tuda/tuda.h>
#include <tuda/ops/flash_attention.h>

#ifndef IFA_H
#define IFA_H 24
#endif
#ifndef IFA_S
#define IFA_S 4096
#endif
#ifndef IFA_BQ
#define IFA_BQ 1024
#endif
#ifndef IFA_BK
#define IFA_BK 1024
#endif
#ifndef IFA_NQ
#define IFA_NQ 4
#endif
#ifndef IFA_NK
#define IFA_NK 4
#endif
#ifndef IFA_QPV
#define IFA_QPV 0
#endif
#ifndef IFA_LIVE
#define IFA_LIVE 0
#endif
#ifndef IFA_DYN
#define IFA_DYN 0
#endif
#ifndef IFA_EXP2
#define IFA_EXP2 1
#endif
#ifndef IFA_ONES
#define IFA_ONES 1
#endif
#ifndef IFA_QROWS
#define IFA_QROWS 128
#endif
#ifndef IFA_NQROWS
#define IFA_NQROWS 32
#endif
#ifndef IFA_CENTER
#define IFA_CENTER 0
#endif

static_assert(IFA_NQ * IFA_BQ == IFA_S && IFA_NK * IFA_BK == IFA_S,
              "IFA_NQ = IFA_S / IFA_BQ, IFA_NK = IFA_S / IFA_BK");
static_assert(IFA_BQ % 128 == 0 && IFA_BK % 128 == 0,
              "IFA_BQ and IFA_BK must be multiples of 128");
static_assert(!IFA_DYN || IFA_LIVE, "IFA_DYN requires IFA_LIVE=1");
static_assert(IFA_NQROWS * IFA_QROWS == IFA_S,
              "IFA_NQROWS = IFA_S / IFA_QROWS");

TUDA_TUNABLE(IFA_BQ, 256, 512, 768, 1024, 1536, 2048);
TUDA_TUNABLE(IFA_BK, 256, 512, 768, 1024, 1536, 2048);
TUDA_TUNABLE(IFA_EXP2, 0, 1);
TUDA_TUNABLE(IFA_ONES, 0, 1);
TUDA_TUNE_REQUIRE(IFA_S % IFA_BQ == 0 && IFA_S % IFA_BK == 0);
TUDA_TUNE_SET(IFA_NQ, IFA_S / IFA_BQ);
TUDA_TUNE_SET(IFA_NK, IFA_S / IFA_BK);

namespace {
constexpr int kIfaD = 128;
constexpr int kIfaLanes = 128;
constexpr float kIfaInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)
constexpr float kIfaQScale =
    IFA_EXP2 ? (tuda::ops::kLog2e * kIfaInvSqrtD) : kIfaInvSqrtD;
} // namespace

#if IFA_LIVE
#define IFA_PF_SPEC , prefetch<1>
#define IFA_PF_TYPE , SmemRef<std::int32_t, 1>
#define IFA_PF_PARAM SmemRef<std::int32_t, 1> live,
#else
#define IFA_PF_SPEC
#define IFA_PF_TYPE
#define IFA_PF_PARAM
#endif

#if IFA_DYN
#define IFA_GRID IFA_H, dyn, dyn
#else
#define IFA_GRID IFA_H, IFA_NQ, IFA_NK
#endif

using namespace tuda;

TUDA_INDEX_MAP BlockIndex<3> ifa_q_map(int h, int q, int IFA_PF_TYPE) {
  return BlockIndex<3>{h, q, 0};
}
TUDA_INDEX_MAP BlockIndex<3> ifa_k_map(int h, int, int kv IFA_PF_TYPE) {
  return BlockIndex<3>{h, kv, 0};
}
TUDA_INDEX_MAP BlockIndex<3> ifa_qs_map(int h, int q, int IFA_PF_TYPE) {
  return BlockIndex<3>{h, 0, q};
}
TUDA_INDEX_MAP BlockIndex<3> ifa_ks_map(int h, int, int kv IFA_PF_TYPE) {
  return BlockIndex<3>{h, 0, kv};
}
TUDA_INDEX_MAP BlockIndex<4> ifa_vs_map(int h, int, int kv IFA_PF_TYPE) {
  return BlockIndex<4>{h, kv, 0, 0};
}

using IfaQ = Window<VmemRef<std::int8_t, 1, IFA_BQ, kIfaD>, &ifa_q_map>;
using IfaK = Window<VmemRef<std::int8_t, 1, IFA_BK, kIfaD>, &ifa_k_map>;
using IfaQs = Window<VmemRef<float, 1, 1, IFA_BQ>, &ifa_qs_map>;
using IfaKs = Window<VmemRef<float, 1, 1, IFA_BK>, &ifa_ks_map>;
using IfaO = Window<VmemRef<bf16, 1, IFA_BQ, kIfaD>, &ifa_q_map>;
using IfaStat = VmemRef<float, IFA_BQ, kIfaLanes>;
using IfaAcc = VmemRef<float, IFA_BQ, kIfaD>;

#if IFA_QPV
using IfaV = Window<VmemRef<std::int8_t, 1, IFA_BK, kIfaD>, &ifa_k_map>;
using IfaVs = Window<VmemRef<float, 1, 1, 1, kIfaD>, &ifa_vs_map>;
using IfaVSum = Window<VmemRef<std::int32_t, 1, 1, 1, kIfaD>, &ifa_vs_map>;
#else
using IfaV = Window<VmemRef<bf16, 1, IFA_BK, kIfaD>, &ifa_k_map>;
#endif

static inline void ifa_run_step(IfaQ qi, IfaK ki, IfaV v, IfaQs qs, IfaKs ks,
#if IFA_QPV
                                IfaVs vs, IfaVSum vsum,
#endif
                                IfaStat m_s, IfaStat l_s, IfaAcc acc_s,
                                int mask_tail, int valid_k) {
  auto qs_scaled = transpose<1, IFA_BQ>(qs.load() * kIfaQScale);
  auto scores = ops::int8_qk_scores<IFA_BQ, IFA_BK, kIfaD>(
      qi.load(), ki.load(), qs_scaled, ks.load());
  if (mask_tail) {
    auto keep = iota<IFA_BQ, IFA_BK, 1>() < valid_k;
    scores = keep ? scores : full<float, IFA_BQ, IFA_BK>(-__builtin_inff());
  }
#if IFA_QPV
  ops::int8_pv_step_scratch<IFA_BQ, IFA_BK, kIfaD, (IFA_EXP2 != 0)>(
      m_s, l_s, acc_s, scores, v.load(), vs.load(), vsum.load());
#else
  auto vt = v.load();
  if (mask_tail) {
    auto keep_v = iota<IFA_BK, kIfaD, 0>() < valid_k;
    vt = astype<bf16, IFA_BK, kIfaD>(
        keep_v ? astype<float, IFA_BK, kIfaD>(vt)
               : full<float, IFA_BK, kIfaD>(0.0f));
  }
  ops::flash_attn_scores_step_scratch<IFA_BQ, IFA_BK, kIfaD, (IFA_EXP2 != 0),
                                      (IFA_ONES != 0)>(m_s, l_s, acc_s, scores,
                                                       vt);
#endif
}

TUDA_GLOBAL(grid<IFA_GRID>, semantics<parallel, parallel, arbitrary> IFA_PF_SPEC,
            scratch<3>)
void int8_flash_attention(IFA_PF_PARAM IfaQ qi, IfaK ki, IfaV v, IfaQs qs,
                          IfaKs ks,
#if IFA_QPV
                          IfaVs vs, IfaVSum vsum,
#endif
                          IfaO out, IfaStat m_s, IfaStat l_s, IfaAcc acc_s) {
  int kv = program_id<2>();
  int nkv = num_programs<2>();
  if (kv == 0) {
    m_s.store(full<float, IFA_BQ, kIfaLanes>(-1e30f));
    l_s.store(full<float, IFA_BQ, kIfaLanes>(0.0f));
    acc_s.store(full<float, IFA_BQ, kIfaD>(0.0f));
  }

#if IFA_LIVE
  int live_n = live[0];
  int kv_start = kv * IFA_BK;
  if (kv_start + IFA_BK <= live_n) {
    ifa_run_step(qi, ki, v, qs, ks,
#if IFA_QPV
                 vs, vsum,
#endif
                 m_s, l_s, acc_s, 0, IFA_BK);
  } else if (kv_start < live_n) {
    ifa_run_step(qi, ki, v, qs, ks,
#if IFA_QPV
                 vs, vsum,
#endif
                 m_s, l_s, acc_s, 1, live_n - kv_start);
  }
#else
  ifa_run_step(qi, ki, v, qs, ks,
#if IFA_QPV
               vs, vsum,
#endif
               m_s, l_s, acc_s, 0, IFA_BK);
#endif

  if (kv == nkv - 1) {
    out.store(ops::flash_attn_finalize_safe<IFA_BQ, kIfaD>(acc_s.load(),
                                                           l_s.load()));
  }
}

// Companion symmetric per-row INT8 quantizer for Q / K rows.
// With -DIFA_CENTER=1, subtracts the per-channel mean within each IFA_QROWS
// tile before quantizing (set IFA_QROWS = IFA_S for full-sequence K centering).
using IfaQuantIn = Window<VmemRef<bf16, IFA_QROWS, kIfaD>, i, 0>;
using IfaQuantOut = Window<VmemRef<std::int8_t, IFA_QROWS, kIfaD>, i, 0>;
using IfaScaleOut = Window<VmemRef<float, 1, IFA_QROWS>, 0, i>;

TUDA_GLOBAL(grid<IFA_NQROWS>, semantics<parallel>)
void int8_quantize_rows(IfaQuantIn x, IfaQuantOut qx, IfaScaleOut sx) {
  auto xf = astype<float, IFA_QROWS, kIfaD>(x.load());
#if IFA_CENTER
  auto mean_row = reduce_sum<0, IFA_QROWS, kIfaD>(xf) * (1.0f / IFA_QROWS);
  xf = xf - broadcast_rows<IFA_QROWS>(mean_row);
#endif
  auto peak_col = row_max_col<IFA_QROWS, kIfaD>(tuda::abs(xf));
  auto peak = broadcast_cols<kIfaD>(peak_col);
  auto step =
      peak > 0.0f ? peak / 127.0f : full<float, IFA_QROWS, kIfaD>(1.0f);
  auto qi = astype<std::int8_t, IFA_QROWS, kIfaD>(
      clamp(-127.0f, round_even(xf / step), 127.0f));
  qx.store(qi);
  auto step_col = peak_col > 0.0f ? peak_col / 127.0f
                                  : full<float, IFA_QROWS, 1>(1.0f);
  sx.store(transpose<IFA_QROWS, 1>(step_col));
}
