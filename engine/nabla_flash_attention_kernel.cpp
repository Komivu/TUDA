// NABLA dynamic block-sparse FlashAttention for TPU (matching a Pallas kernel
// from an unpublished sglang-jax branch).
//
// Each (batch, head, query_block) visits only its active KV blocks selected by
// a compact [B, H, NB, NB] SMEM route table (8x smaller SMEM footprint than
// Pallas's (B, H, NB, 8, NB) workaround) via double-buffered async HBM->VMEM
// DMAs.
//
// Supports head_dim 64, 128, and 256. For head_dim=64 (e.g. Kandinsky 6.0),
// inputs are padded along the lane dim to 128 and padded columns [64:128) are
// zeroed before entering the MXU so even NaN padding cannot leak.
#ifndef TUDA_MAX_SMEM_BYTES
#define TUDA_MAX_SMEM_BYTES 262144
#endif

#include <cstdint>
#include <tuda/tuda.h>
#include <tuda/ops/flash_attention.h>

#ifndef NFA_B
#define NFA_B 1
#endif
#ifndef NFA_H
#define NFA_H 24
#endif
#ifndef NFA_S
#define NFA_S 4096
#endif
#ifndef NFA_BLK
#define NFA_BLK 1024
#endif
#ifndef NFA_NB
#define NFA_NB 4
#endif
#ifndef NFA_D
#define NFA_D 128
#endif
#ifndef NFA_EXP2
#define NFA_EXP2 1
#endif
#ifndef NFA_ONES
#define NFA_ONES 1
#endif

static_assert(NFA_NB * NFA_BLK == NFA_S, "NFA_NB = NFA_S / NFA_BLK");
static_assert(NFA_BLK % 128 == 0, "NFA_BLK must be a multiple of 128");
static_assert(NFA_D == 64 || NFA_D == 128 || NFA_D == 256,
              "NFA_D must be 64, 128, or 256");

TUDA_TUNABLE(NFA_BLK, 256, 512, 1024, 1536);
TUDA_TUNABLE(NFA_EXP2, 0, 1);
TUDA_TUNABLE(NFA_ONES, 0, 1);
TUDA_TUNE_REQUIRE(NFA_S % NFA_BLK == 0);
TUDA_TUNE_SET(NFA_NB, NFA_S / NFA_BLK);

namespace {
constexpr int kNfaLanes = 128;
constexpr int kNfaPadD = ((NFA_D + 127) / 128) * 128;
constexpr float kNfaInvSqrtD =
    (NFA_D == 64) ? 0.125f : (NFA_D == 128 ? 0.08838834764831845f : 0.0625f);
constexpr float kNfaQScale =
    NFA_EXP2 ? (tuda::ops::kLog2e * kNfaInvSqrtD) : kNfaInvSqrtD;
} // namespace

using namespace tuda;

template <bool Pad = (NFA_D < kNfaPadD)>
struct nfa_mask_cols;

template <>
struct nfa_mask_cols<false> {
  static inline Tile<bf16, NFA_BLK, kNfaPadD> apply(
      Tile<bf16, NFA_BLK, kNfaPadD> x) {
    return x;
  }
};

template <>
struct nfa_mask_cols<true> {
  static inline Tile<bf16, NFA_BLK, kNfaPadD> apply(
      Tile<bf16, NFA_BLK, kNfaPadD> x) {
    auto keep = iota<NFA_BLK, kNfaPadD, 1>() < NFA_D;
    return astype<bf16, NFA_BLK, kNfaPadD>(
        keep ? astype<float, NFA_BLK, kNfaPadD>(x)
             : full<float, NFA_BLK, kNfaPadD>(0.0f));
  }
};

TUDA_INDEX_MAP BlockIndex<5> nfa_q_map(
    int bi, int hi, int qi,
    SmemRef<std::int32_t, NFA_B, NFA_H, NFA_NB>,
    SmemRef<std::int32_t, NFA_B, NFA_H, NFA_NB, NFA_NB>) {
  return BlockIndex<5>{bi, hi, qi, 0, 0};
}

using NfaQ = Window<VmemRef<bf16, 1, 1, 1, NFA_BLK, kNfaPadD>, &nfa_q_map>;
using NfaO = Window<VmemRef<bf16, 1, 1, 1, NFA_BLK, kNfaPadD>, &nfa_q_map>;
using NfaKVHbm = AnyRef<bf16, NFA_B, NFA_H, NFA_NB, NFA_BLK, kNfaPadD>;
using NfaKVBuf = VmemRef<bf16, 2, NFA_BLK, kNfaPadD>;
using NfaStat = VmemRef<float, NFA_BLK, kNfaLanes>;
using NfaAcc = VmemRef<float, NFA_BLK, kNfaPadD>;

TUDA_GLOBAL(grid<NFA_B, NFA_H, NFA_NB>, semantics<parallel, parallel, parallel>,
            prefetch<2>, scratch<7>)
void nabla_flash_attention(
    SmemRef<std::int32_t, NFA_B, NFA_H, NFA_NB> counts,
    SmemRef<std::int32_t, NFA_B, NFA_H, NFA_NB, NFA_NB> route,
    NfaQ q, NfaKVHbm k, NfaKVHbm v, NfaO out,
    NfaKVBuf kb, NfaKVBuf vb,
    NfaStat m_s, NfaStat l_s, NfaAcc acc_s,
    DmaSemArray<2> ks, DmaSemArray<2> vs) {
  int bi = program_id<0>();
  int hi = program_id<1>();
  int qi = program_id<2>();
  int count = counts.load(bi, hi, qi);

  auto q_clean = nfa_mask_cols<>::apply(q.load());
  auto q_scaled = astype<bf16, NFA_BLK, kNfaPadD>(
      astype<float, NFA_BLK, kNfaPadD>(q_clean) * kNfaQScale);
  m_s.store(full<float, NFA_BLK, kNfaLanes>(-1e30f));
  l_s.store(full<float, NFA_BLK, kNfaLanes>(0.0f));
  acc_s.store(full<float, NFA_BLK, kNfaPadD>(0.0f));

  if (count > 0) {
    int idx0 = route.load(bi, hi, qi, 0);
    dma_start(k[bi][hi][idx0], kb[0], ks[0]);
    dma_start(v[bi][hi][idx0], vb[0], vs[0]);

    for (int slot = 0; slot < count; ++slot) {
      int buf = slot & 1;
      int cur_idx = route.load(bi, hi, qi, slot);
      if (slot + 1 < count) {
        int next_buf = 1 - buf;
        int next_idx = route.load(bi, hi, qi, slot + 1);
        dma_start(k[bi][hi][next_idx], kb[next_buf], ks[next_buf]);
        dma_start(v[bi][hi][next_idx], vb[next_buf], vs[next_buf]);
      }
      dma_wait(k[bi][hi][cur_idx], kb[buf], ks[buf]);
      dma_wait(v[bi][hi][cur_idx], vb[buf], vs[buf]);

      auto kt = nfa_mask_cols<>::apply(kb.load<NFA_BLK, kNfaPadD>(buf, 0, 0));
      auto vt = nfa_mask_cols<>::apply(vb.load<NFA_BLK, kNfaPadD>(buf, 0, 0));
      auto scores = matmul_nt<NFA_BLK, kNfaPadD, NFA_BLK>(q_scaled, kt);
      ops::flash_attn_scores_step_scratch<NFA_BLK, NFA_BLK, kNfaPadD,
                                          (NFA_EXP2 != 0), (NFA_ONES != 0)>(
          m_s, l_s, acc_s, scores, vt);
    }
  }

  out.store(ops::flash_attn_finalize_safe<NFA_BLK, kNfaPadD>(acc_s.load(),
                                                             l_s.load()));
}
