// Variable-length ("varlen") packed FlashAttention forward for TPU.
//
// Sequences are packed contiguously in token-major [VFA_CAP, VFA_H * 128]
// layout (matching TUDA DiT blocks and sglang-jax varlen_attention's MHA fast
// path) and delimited by `cu_seqlens` (s32[VFA_MAX_SEQS + 1]) and `num_seqs`
// (s32[1]). Only output rows < cu_seqlens[num_seqs] are defined.
//
// Unaligned sequence boundaries are handled without clobbering adjacent
// sequences: HBM DMA row offsets are aligned down to 16 and clamped to
// VFA_CAP - block_rows, each logical range [s_start, s_end) is partitioned
// strictly once across DMA tiles, K/V rows outside the logical tile are zeroed
// (so even NaN padding cannot leak), and partial output tiles read-modify-write
// only their own rows.
//
// Options:
//   -DVFA_CAUSAL=1   enable causal masking (k_tok <= q_tok)
//   -DVFA_DYN=1      use dynamic head grid extent (grid<dyn>)
//   -DVFA_EXP2=1     use exp2 fast path (default 1)
//   -DVFA_ONES=1     append ones onto V for single-MXU rowsum (default 1)
#include <cstdint>
#include <tuda/tuda.h>
#include <tuda/ops/flash_attention.h>

#ifndef VFA_CAP
#define VFA_CAP 4096
#endif
#ifndef VFA_H
#define VFA_H 24
#endif
#ifndef VFA_BQ
#define VFA_BQ 256
#endif
#ifndef VFA_BK
#define VFA_BK 256
#endif
#ifndef VFA_MAX_SEQS
#define VFA_MAX_SEQS 64
#endif
#ifndef VFA_CAUSAL
#define VFA_CAUSAL 0
#endif
#ifndef VFA_DYN
#define VFA_DYN 0
#endif
#ifndef VFA_EXP2
#define VFA_EXP2 1
#endif
#ifndef VFA_ONES
#define VFA_ONES 1
#endif
#ifndef VFA_NAME
#define VFA_NAME varlen_flash_attention
#endif
#ifndef VFA_VOFF
#define VFA_VOFF 0
#endif
#ifndef VFA_V_HEADS
#define VFA_V_HEADS VFA_H
#endif

static_assert(VFA_CAP % 16 == 0, "VFA_CAP must be a multiple of 16");
static_assert(VFA_BQ % 128 == 0 && VFA_BK % 128 == 0,
              "VFA_BQ and VFA_BK must be multiples of 128");
static_assert(VFA_CAP >= VFA_BQ && VFA_CAP >= VFA_BK,
              "VFA_CAP must be at least max(VFA_BQ, VFA_BK)");
static_assert(VFA_MAX_SEQS >= 1, "VFA_MAX_SEQS must be positive");
static_assert(VFA_VOFF >= 0 && VFA_VOFF + VFA_H <= VFA_V_HEADS,
              "invalid VFA_VOFF / VFA_V_HEADS");

TUDA_TUNABLE(VFA_BQ, 128, 256, 512, 1024, 1536, 2048);
TUDA_TUNABLE(VFA_BK, 128, 256, 512, 1024, 1536, 2048);
TUDA_TUNABLE(VFA_EXP2, 0, 1);
TUDA_TUNABLE(VFA_ONES, 0, 1);
TUDA_TUNE_REQUIRE(VFA_CAP >= VFA_BQ && VFA_CAP >= VFA_BK);

namespace {
constexpr int kVfaD = 128;
constexpr int kVfaLanes = 128;
constexpr int kVfaC = VFA_H * kVfaD;
constexpr int kVfaVC = VFA_V_HEADS * kVfaD;
constexpr int kVfaMaxSeqsP1 = VFA_MAX_SEQS + 1;
constexpr float kVfaInvSqrtD = 0.08838834764831845f;
constexpr float kVfaQScale =
    VFA_EXP2 ? (tuda::ops::kLog2e * kVfaInvSqrtD) : kVfaInvSqrtD;

inline int vfa_align_clamp(int row, int block_rows) {
  int aligned = (row / 16) * 16;
  int limit = VFA_CAP - block_rows;
  return aligned < limit ? aligned : limit;
}
} // namespace

#if VFA_DYN
#define VFA_GRID dyn
#else
#define VFA_GRID VFA_H
#endif

using namespace tuda;

using VfaHbm = AnyRef<bf16, VFA_CAP, kVfaC>;
using VfaVHbm = AnyRef<bf16, VFA_CAP, kVfaVC>;
using VfaQBuf = VmemRef<bf16, VFA_BQ, kVfaD>;
using VfaKVBuf = VmemRef<bf16, 2, VFA_BK, kVfaD>;
using VfaStat = VmemRef<float, VFA_BQ, kVfaLanes>;
using VfaAcc = VmemRef<float, VFA_BQ, kVfaD>;

TUDA_GLOBAL(grid<VFA_GRID>, semantics<parallel>, prefetch<2>, scratch<9>)
void VFA_NAME(SmemRef<std::int32_t, kVfaMaxSeqsP1> cu_seqlens,
              SmemRef<std::int32_t, 1> num_seqs_ref,
              VfaHbm q, VfaHbm k, VfaVHbm v, VfaHbm o,
              VfaQBuf qb, VfaKVBuf kb, VfaKVBuf vb,
              VfaStat m_s, VfaStat l_s, VfaAcc acc_s,
              DmaSemArray<2> ks, DmaSemArray<2> vs,
              DmaSem io_sem) {
  int h = program_id<0>();
  int h_col = h * kVfaD;
  int v_col = (VFA_VOFF + h) * kVfaD;
  int nseqs = num_seqs_ref[0];
  if (nseqs > VFA_MAX_SEQS)
    nseqs = VFA_MAX_SEQS;

  for (int si = 0; si < nseqs; ++si) {
    int s_start = cu_seqlens[si];
    int s_end = cu_seqlens[si + 1];
    if (s_start < 0)
      s_start = 0;
    if (s_end > VFA_CAP)
      s_end = VFA_CAP;
    int q_dma_0 = vfa_align_clamp(s_start, VFA_BQ);
    int n_q = (s_end > s_start) ? ((s_end - q_dma_0 + VFA_BQ - 1) / VFA_BQ) : 0;
    for (int qi = 0; qi < n_q; ++qi) {
      int q_pos = (qi == 0) ? s_start : (q_dma_0 + qi * VFA_BQ);
      int q_dma = vfa_align_clamp(q_pos, VFA_BQ);
      int q_lo_rel = q_pos - q_dma;
      int q_hi_raw = s_end - q_dma;
      int q_hi_rel = q_hi_raw < VFA_BQ ? q_hi_raw : VFA_BQ;

      auto q_win = q.slice<VFA_BQ, kVfaD>(q_dma, h_col);
      dma_start(q_win, qb, io_sem);
      dma_wait(q_win, qb, io_sem);
      auto qf = astype<float, VFA_BQ, kVfaD>(qb.load());
      if (!(q_lo_rel == 0 && q_hi_rel == VFA_BQ)) {
        auto qrows = iota<VFA_BQ, kVfaD, 0>();
        auto qvalid = (qrows >= q_lo_rel) & (qrows < q_hi_rel);
        qf = qvalid ? qf : full<float, VFA_BQ, kVfaD>(0.0f);
      }
      auto q_scaled = astype<bf16, VFA_BQ, kVfaD>(qf * kVfaQScale);

      m_s.store(full<float, VFA_BQ, kVfaLanes>(-1e30f));
      l_s.store(full<float, VFA_BQ, kVfaLanes>(0.0f));
      acc_s.store(full<float, VFA_BQ, kVfaD>(0.0f));

#if VFA_CAUSAL
      int q_end_tok = q_dma + q_hi_rel;
      int kv_end = q_end_tok < s_end ? q_end_tok : s_end;
#else
      int kv_end = s_end;
#endif

      if (s_start < kv_end) {
        int k_dma_0 = vfa_align_clamp(s_start, VFA_BK);
        int n_k = (kv_end - k_dma_0 + VFA_BK - 1) / VFA_BK;
        dma_start(k.slice<VFA_BK, kVfaD>(k_dma_0, h_col), kb[0], ks[0]);
        dma_start(v.slice<VFA_BK, kVfaD>(k_dma_0, v_col), vb[0], vs[0]);

        for (int ki = 0; ki < n_k; ++ki) {
          int buf = ki & 1;
          int k_pos = (ki == 0) ? s_start : (k_dma_0 + ki * VFA_BK);
          int cur_dma = vfa_align_clamp(k_pos, VFA_BK);
          int k_lo = k_pos;
          int k_hi_raw = cur_dma + VFA_BK;
          int k_hi = k_hi_raw < kv_end ? k_hi_raw : kv_end;
          if (ki + 1 < n_k) {
            int next_pos = k_dma_0 + (ki + 1) * VFA_BK;
            int next_dma = vfa_align_clamp(next_pos, VFA_BK);
            int next_buf = 1 - buf;
            dma_start(k.slice<VFA_BK, kVfaD>(next_dma, h_col), kb[next_buf],
                      ks[next_buf]);
            dma_start(v.slice<VFA_BK, kVfaD>(next_dma, v_col), vb[next_buf],
                      vs[next_buf]);
          }

          dma_wait(k.slice<VFA_BK, kVfaD>(cur_dma, h_col), kb[buf], ks[buf]);
          dma_wait(v.slice<VFA_BK, kVfaD>(cur_dma, v_col), vb[buf], vs[buf]);

          auto kt = kb.load<VFA_BK, kVfaD>(buf, 0, 0);
          auto vt = vb.load<VFA_BK, kVfaD>(buf, 0, 0);
          auto scores = matmul_nt<VFA_BQ, kVfaD, VFA_BK>(q_scaled, kt);

          int k_lo_rel = k_lo - cur_dma;
          int k_hi_rel = k_hi - cur_dma;
          int full_kv = (k_lo_rel == 0 && k_hi_rel == VFA_BK);
#if VFA_CAUSAL
          int all_visible = full_kv && (k_hi <= q_pos);
#else
          int all_visible = full_kv;
#endif
          if (!all_visible) {
            auto cols = iota<VFA_BQ, VFA_BK, 1>();
            auto valid = (cols >= k_lo_rel) & (cols < k_hi_rel);
#if VFA_CAUSAL
            auto q_tok = q_dma + iota<VFA_BQ, VFA_BK, 0>();
            auto k_tok = cur_dma + cols;
            valid = valid & (k_tok <= q_tok);
#endif
            scores = valid ? scores
                           : full<float, VFA_BQ, VFA_BK>(-__builtin_inff());
            if (!full_kv) {
              auto vrows = iota<VFA_BK, kVfaD, 0>();
              auto vvalid = (vrows >= k_lo_rel) & (vrows < k_hi_rel);
              vt = astype<bf16, VFA_BK, kVfaD>(
                  vvalid ? astype<float, VFA_BK, kVfaD>(vt)
                         : full<float, VFA_BK, kVfaD>(0.0f));
            }
          }

          ops::flash_attn_scores_step_scratch<VFA_BQ, VFA_BK, kVfaD,
                                              (VFA_EXP2 != 0), (VFA_ONES != 0)>(
              m_s, l_s, acc_s, scores, vt);
        }
      }

      auto out_tile =
          ops::flash_attn_finalize_safe<VFA_BQ, kVfaD>(acc_s.load(), l_s.load());
      auto o_win = o.slice<VFA_BQ, kVfaD>(q_dma, h_col);
      if (q_lo_rel == 0 && q_hi_rel == VFA_BQ) {
        qb.store(out_tile);
      } else {
        dma_start(o_win, qb, io_sem);
        dma_wait(o_win, qb, io_sem);
        auto rows = iota<VFA_BQ, kVfaD, 0>();
        auto keep = (rows >= q_lo_rel) & (rows < q_hi_rel);
        auto merged = astype<bf16, VFA_BQ, kVfaD>(
            keep ? astype<float, VFA_BQ, kVfaD>(out_tile)
                 : astype<float, VFA_BQ, kVfaD>(qb.load()));
        qb.store(merged);
      }
      dma_start(qb, o_win, io_sem);
      dma_wait(qb, o_win, io_sem);
    }
  }
}
