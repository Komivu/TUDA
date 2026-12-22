// Routed sparse FlashAttention with unified proxy summaries for TPU.
//
// Adapts the routed attention of an unpublished sglang-jax H3 port: each (head, query_block) visits
// only its selected exact KV tiles (`route[h, qi, slot]`) via double-buffered
// asynchronous HBM->VMEM DMAs, splitting into an unmasked hot loop and a
// tail drain loop, and (when -DRFA_PROXY=1) folds the skipped key groups into
// the exact same online softmax through summary tokens (kp, vp, bias).
//
// Unlike Pallas's (H, NQ, 8, NK) SMEM route table workaround, TUDA keeps a
// compact (H, NQ, NK) SMEM route table (8x smaller SMEM footprint).
#ifndef TUDA_MAX_SMEM_BYTES
#define TUDA_MAX_SMEM_BYTES 786432
#endif

#include <cstdint>
#include <tuda/tuda.h>
#include <tuda/ops/flash_attention.h>

#ifndef RFA_H
#define RFA_H 24
#endif
#ifndef RFA_S
#define RFA_S 4096
#endif
#ifndef RFA_BQ
#define RFA_BQ 1024
#endif
#ifndef RFA_BK
#define RFA_BK 1024
#endif
#ifndef RFA_NQ
#define RFA_NQ 4
#endif
#ifndef RFA_NK
#define RFA_NK 4
#endif
#ifndef RFA_GROUP
#define RFA_GROUP 64
#endif
#ifndef RFA_PROXY
#define RFA_PROXY 1
#endif
#ifndef RFA_LIVE
#define RFA_LIVE 1
#endif
#ifndef RFA_EXP2
#define RFA_EXP2 1
#endif
#ifndef RFA_ONES
#define RFA_ONES 1
#endif
#ifndef RFA_NAME
#define RFA_NAME routed_flash_attention
#endif

static_assert(RFA_NQ * RFA_BQ == RFA_S && RFA_NK * RFA_BK == RFA_S,
              "RFA_NQ = RFA_S / RFA_BQ, RFA_NK = RFA_S / RFA_BK");
static_assert(RFA_BQ % 128 == 0 && RFA_BK % 128 == 0,
              "RFA_BQ and RFA_BK must be multiples of 128");
static_assert(RFA_S % RFA_GROUP == 0, "RFA_S must be divisible by RFA_GROUP");

TUDA_TUNABLE(RFA_BQ, 256, 512, 1024, 1536, 2048);
TUDA_TUNABLE(RFA_BK, 256, 512, 1024, 1536, 2048);
TUDA_TUNABLE(RFA_EXP2, 0, 1);
TUDA_TUNABLE(RFA_ONES, 0, 1);
TUDA_TUNE_REQUIRE(RFA_S % RFA_BQ == 0 && RFA_S % RFA_BK == 0);
TUDA_TUNE_SET(RFA_NQ, RFA_S / RFA_BQ);
TUDA_TUNE_SET(RFA_NK, RFA_S / RFA_BK);

namespace {
constexpr int kRfaD = 128;
constexpr int kRfaLanes = 128;
constexpr int kRfaGroups = RFA_S / RFA_GROUP;
constexpr int kRfaSub = ((kRfaGroups + 127) / 128) * 128;
constexpr float kRfaInvSqrtD = 0.08838834764831845f;
constexpr float kRfaQScale =
    RFA_EXP2 ? (tuda::ops::kLog2e * kRfaInvSqrtD) : kRfaInvSqrtD;
} // namespace

using namespace tuda;

TUDA_INDEX_MAP BlockIndex<4> rfa_q_map(int h, int qi,
                                       SmemRef<std::int32_t, RFA_H, RFA_NQ>,
                                       SmemRef<std::int32_t, 1>,
                                       SmemRef<std::int32_t, RFA_H, RFA_NQ, RFA_NK>) {
  return BlockIndex<4>{h, qi, 0, 0};
}
TUDA_INDEX_MAP BlockIndex<3> rfa_sum_map(int h, int,
                                         SmemRef<std::int32_t, RFA_H, RFA_NQ>,
                                         SmemRef<std::int32_t, 1>,
                                         SmemRef<std::int32_t, RFA_H, RFA_NQ, RFA_NK>) {
  return BlockIndex<3>{h, 0, 0};
}
TUDA_INDEX_MAP BlockIndex<4> rfa_bias_map(int h, int qi,
                                          SmemRef<std::int32_t, RFA_H, RFA_NQ>,
                                          SmemRef<std::int32_t, 1>,
                                          SmemRef<std::int32_t, RFA_H, RFA_NQ, RFA_NK>) {
  return BlockIndex<4>{h, qi, 0, 0};
}

using RfaQ = Window<VmemRef<bf16, 1, 1, RFA_BQ, kRfaD>, &rfa_q_map>;
using RfaO = Window<VmemRef<bf16, 1, 1, RFA_BQ, kRfaD>, &rfa_q_map>;
using RfaKVHbm = AnyRef<bf16, RFA_H, RFA_NK, RFA_BK, kRfaD>;
using RfaSum = Window<VmemRef<bf16, 1, kRfaSub, kRfaD>, &rfa_sum_map>;
using RfaBias = Window<VmemRef<float, 1, 1, 1, kRfaSub>, &rfa_bias_map>;
using RfaKVBuf = VmemRef<bf16, 2, RFA_BK, kRfaD>;
using RfaStat = VmemRef<float, RFA_BQ, kRfaLanes>;
using RfaAcc = VmemRef<float, RFA_BQ, kRfaD>;

TUDA_GLOBAL(grid<RFA_H, RFA_NQ>, semantics<parallel, parallel>, prefetch<3>,
            scratch<7>)
void RFA_NAME(
    SmemRef<std::int32_t, RFA_H, RFA_NQ> counts,
    SmemRef<std::int32_t, 1> live,
    SmemRef<std::int32_t, RFA_H, RFA_NQ, RFA_NK> route,
    RfaQ q, RfaKVHbm k, RfaKVHbm v,
#if RFA_PROXY
    RfaSum kp, RfaSum vp, RfaBias bias,
#endif
    RfaO out, RfaKVBuf kb, RfaKVBuf vb,
    RfaStat m_s, RfaStat l_s, RfaAcc acc_s,
    DmaSemArray<2> ks, DmaSemArray<2> vs) {
  int h = program_id<0>();
  int qi = program_id<1>();
  int live_n = live[0];
#if RFA_LIVE
  int q_tiles = (live_n + RFA_BQ - 1) / RFA_BQ;
  int kv_tiles = (live_n + RFA_BK - 1) / RFA_BK;
  if (qi >= q_tiles) {
    out.store(full<bf16, RFA_BQ, kRfaD>(0.0f));
  } else {
#else
  int kv_tiles = RFA_NK;
  {
#endif

  int count = counts.load(h, qi);
  auto qf = astype<float, RFA_BQ, kRfaD>(q.load());
#if RFA_LIVE
  int q_valid = live_n - qi * RFA_BQ;
  if (q_valid < RFA_BQ) {
    auto qkeep = iota<RFA_BQ, kRfaD, 0>() < q_valid;
    qf = qkeep ? qf : full<float, RFA_BQ, kRfaD>(0.0f);
  }
#endif
  auto q_scaled = astype<bf16, RFA_BQ, kRfaD>(qf * kRfaQScale);
  m_s.store(full<float, RFA_BQ, kRfaLanes>(-1e30f));
  l_s.store(full<float, RFA_BQ, kRfaLanes>(0.0f));
  acc_s.store(full<float, RFA_BQ, kRfaD>(0.0f));

  if (count > 0) {
    int idx0 = route.load(h, qi, 0);
    dma_start(k[h][idx0], kb[0], ks[0]);
    dma_start(v[h][idx0], vb[0], vs[0]);

    int full_kv_tiles = live_n / RFA_BK;
    int tail = kv_tiles - full_kv_tiles;
    if (tail < 1)
      tail = 1;
    int split = count - tail;
    if (split < 0)
      split = 0;

    // Hot loop: guaranteed fully live tiles; unconditionally prefetch slot + 1.
    for (int slot = 0; slot < split; ++slot) {
      int buf = slot & 1;
      int next_buf = 1 - buf;
      int cur_idx = route.load(h, qi, slot);
      int next_idx = route.load(h, qi, slot + 1);
      dma_start(k[h][next_idx], kb[next_buf], ks[next_buf]);
      dma_start(v[h][next_idx], vb[next_buf], vs[next_buf]);
      dma_wait(k[h][cur_idx], kb[buf], ks[buf]);
      dma_wait(v[h][cur_idx], vb[buf], vs[buf]);

      auto kt = kb.load<RFA_BK, kRfaD>(buf, 0, 0);
      auto vt = vb.load<RFA_BK, kRfaD>(buf, 0, 0);
      auto scores = matmul_nt<RFA_BQ, kRfaD, RFA_BK>(q_scaled, kt);
      ops::flash_attn_scores_step_scratch<RFA_BQ, RFA_BK, kRfaD,
                                          (RFA_EXP2 != 0), (RFA_ONES != 0)>(
          m_s, l_s, acc_s, scores, vt);
    }

    // Drain loop: tail tiles may touch padding >= live_n.
    for (int slot = split; slot < count; ++slot) {
      int buf = slot & 1;
      int cur_idx = route.load(h, qi, slot);
      if (slot + 1 < count) {
        int next_buf = 1 - buf;
        int next_idx = route.load(h, qi, slot + 1);
        dma_start(k[h][next_idx], kb[next_buf], ks[next_buf]);
        dma_start(v[h][next_idx], vb[next_buf], vs[next_buf]);
      }
      dma_wait(k[h][cur_idx], kb[buf], ks[buf]);
      dma_wait(v[h][cur_idx], vb[buf], vs[buf]);

      auto kt = kb.load<RFA_BK, kRfaD>(buf, 0, 0);
      auto vt = vb.load<RFA_BK, kRfaD>(buf, 0, 0);
      auto scores = matmul_nt<RFA_BQ, kRfaD, RFA_BK>(q_scaled, kt);
#if RFA_LIVE
      int valid_k = live_n - cur_idx * RFA_BK;
      if (valid_k < RFA_BK) {
        auto keep = iota<RFA_BQ, RFA_BK, 1>() < valid_k;
        scores = keep ? scores : full<float, RFA_BQ, RFA_BK>(-__builtin_inff());
        auto keep_v = iota<RFA_BK, kRfaD, 0>() < valid_k;
        vt = astype<bf16, RFA_BK, kRfaD>(
            keep_v ? astype<float, RFA_BK, kRfaD>(vt)
                   : full<float, RFA_BK, kRfaD>(0.0f));
      }
#endif
      ops::flash_attn_scores_step_scratch<RFA_BQ, RFA_BK, kRfaD,
                                          (RFA_EXP2 != 0), (RFA_ONES != 0)>(
          m_s, l_s, acc_s, scores, vt);
    }
  }

#if RFA_PROXY
  if (count < kv_tiles) {
    auto b_raw = reshape<1, kRfaSub>(bias.load());
#if RFA_EXP2
    auto b_scaled = b_raw * ops::kLog2e;
#else
    auto b_scaled = b_raw;
#endif
    auto b_safe = maximum(b_scaled, full<float, 1, kRfaSub>(-1e30f));
    auto b_tile = broadcast_rows<RFA_BQ>(b_safe);
    auto vpt = vp.load();
    auto v_alive = broadcast_cols<kRfaD>(reshape<kRfaSub, 1>(b_raw)) > -1e29f;
    vpt = astype<bf16, kRfaSub, kRfaD>(
        v_alive ? astype<float, kRfaSub, kRfaD>(vpt)
                : full<float, kRfaSub, kRfaD>(0.0f));
    auto p_scores = matmul_nt<RFA_BQ, kRfaD, kRfaSub>(q_scaled, kp.load()) +
                    b_tile;
    ops::flash_attn_scores_step_scratch<RFA_BQ, kRfaSub, kRfaD,
                                        (RFA_EXP2 != 0), (RFA_ONES != 0)>(
        m_s, l_s, acc_s, p_scores, vpt);
  }
#endif

  out.store(ops::flash_attn_finalize_safe<RFA_BQ, kRfaD>(acc_s.load(),
                                                         l_s.load()));
  }
}
