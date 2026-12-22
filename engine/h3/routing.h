#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "tuda/runtime/graph.h"

namespace tuda::engine {
using runtime::Graph;
using runtime::Value;

struct H3RoutedInputs {
  Value counts;  // s32[H, NQ]
  Value live1;   // s32[1]
  Value route;   // s32[H, NQ, NK]
  Value kp;      // bf16[H, SUB, 128]
  Value vp;      // bf16[H, SUB, 128]
  Value bias;    // f32[H, NQ, 1, SUB]
};

// Device-side H3 routed attention routing + 64-key proxy summary builder in
// pure StableHLO (runs directly on Q, K, V in HBM right after h3_qk_norm_rope;
// zero host round-trip).
inline H3RoutedInputs EmitH3DeviceRouting(Graph& g, Value q_h, Value k_h, Value v_h,
                                   Value live_scalar, Value protected_kv,
                                   Value kv_ratio, int64_t H, int64_t S,
                                   int64_t bq, int64_t bk, int64_t group = 64) {
  constexpr int64_t D = 128;
  if (S <= 0 || bq <= 0 || bk <= 0 || group <= 0 || S % bq || S % bk || bk % group)
    throw std::invalid_argument("h3: incompatible routing bucket, tiles or proxy group");
  const int64_t nq = S / bq;
  const int64_t nk = S / bk;
  const int64_t m = S / group;
  const int64_t sub = ((m + 127) / 128) * 128;
  const float inv_sqrt_d = 1.0f / std::sqrt(float(D));

  // Upstream dynamic grids need not write the unused rows. Mask *before*
  // pooling and proxy dot products: a zero weight cannot cancel a NaN.
  Value tok_idx = g.Iota({S}, 0, "s32");
  Value tok_alive = g.Compare(tok_idx, g.BroadcastInDim(live_scalar, {S}, {}), "LT");
  Value alive = g.BroadcastInDim(tok_alive, {H, S, D}, {1});
  Value zeros = g.BroadcastInDim(g.FloatConstant(0.0f), {H, S, D}, {});
  auto masked = [&](Value x) { return g.Select(alive, g.Convert(x, "f32"), zeros); };
  Value q_f = masked(q_h), k_f = masked(k_h), v_f = masked(v_h);

  // 1. Sub-block pooled affinity scores: [H, nq, nk]
  auto pick_sub = [](int64_t blk) {
    int64_t s = std::min<int64_t>(8, std::max<int64_t>(1, blk / 32));
    while (s > 1 && blk % s != 0) --s;
    return s;
  };
  const int64_t sub_q = pick_sub(bq), sz_q = bq / sub_q;
  const int64_t sub_k = pick_sub(bk), sz_k = bk / sub_k;
  Value q_pool = g.Multiply(
      g.ReduceSum(g.Reshape(q_f, {H, nq * sub_q, sz_q, D}), {2}),
      g.BroadcastInDim(g.FloatConstant(1.0f / float(sz_q)), {H, nq * sub_q, D}, {}));
  Value k_pool = g.Multiply(
      g.ReduceSum(g.Reshape(k_f, {H, nk * sub_k, sz_k, D}), {2}),
      g.BroadcastInDim(g.FloatConstant(1.0f / float(sz_k)), {H, nk * sub_k, D}, {}));
  Value logits = g.DotGeneral(q_pool, k_pool, {0}, {0}, {2}, {2}, "f32");
  Value scores = g.Multiply(
      g.ReduceMax(g.Reshape(logits, {H, nq, sub_q, nk, sub_k}), {2, 4}),
      g.BroadcastInDim(g.FloatConstant(inv_sqrt_d), {H, nq, nk}, {}));

  // 2. Live KV tile mask, required neighbors (spatial overlap +-1), and protected tiles.
  Value n_kv_live = g.CeilDiv(live_scalar, bk);
  Value n_q_live = g.CeilDiv(live_scalar, bq);
  Value kv_idx = g.Iota({nk}, 0, "s32");
  Value q_idx = g.Iota({nq}, 0, "s32");
  Value kv_alive = g.Compare(kv_idx, g.BroadcastInDim(n_kv_live, {nk}, {}), "LT");
  Value q_alive = g.Compare(q_idx, g.BroadcastInDim(n_q_live, {nq}, {}), "LT");
  Value prot_kv = g.Compare(protected_kv, g.BroadcastInDim(g.Constant(0), {nk}, {}), "NE");

  // Map each Q tile [qi*bq, (qi+1)*bq) to its covered/adjacent KV tiles:
  // |ki*bk - qi*bq| <= max(bq, bk) ensures local band works even when bq != bk.
  const int64_t band = std::max(bq, bk);
  Value q_pos = g.Multiply(g.BroadcastInDim(q_idx, {nq, nk}, {0}),
                           g.BroadcastInDim(g.Constant(int32_t(bq)), {nq, nk}, {}));
  Value k_pos = g.Multiply(g.BroadcastInDim(kv_idx, {nq, nk}, {1}),
                           g.BroadcastInDim(g.Constant(int32_t(bk)), {nq, nk}, {}));
  Value local_req = g.Compare(g.Abs(g.Subtract(q_pos, k_pos)),
                              g.BroadcastInDim(g.Constant(int32_t(band)), {nq, nk}, {}), "LE");
  Value prot_k_2d = g.BroadcastInDim(prot_kv, {nq, nk}, {1});
  Value prot_q_1d;
  if (bq == bk) {
    prot_q_1d = prot_kv;
  } else {
    Value q_lo = g.Multiply(g.BroadcastInDim(q_idx, {nq, nk}, {0}),
                            g.BroadcastInDim(g.Constant(int32_t(bq)), {nq, nk}, {}));
    Value q_hi = g.Add(q_lo, g.BroadcastInDim(g.Constant(int32_t(bq)), {nq, nk}, {}));
    Value k_lo = k_pos;
    Value k_hi = g.Add(k_lo, g.BroadcastInDim(g.Constant(int32_t(bk)), {nq, nk}, {}));
    Value overlap = g.And(g.Compare(k_lo, q_hi, "LT"), g.Compare(k_hi, q_lo, "GT"));
    prot_q_1d = g.ReduceOr(g.And(overlap, prot_k_2d), {1});
  }
  Value req_2d = g.And(
      g.Or(g.Or(local_req, prot_k_2d), g.BroadcastInDim(prot_q_1d, {nq, nk}, {0})),
      g.BroadcastInDim(kv_alive, {nq, nk}, {1}));
  Value req_3d = g.BroadcastInDim(req_2d, {H, nq, nk}, {1, 2});
  Value kv_alive_3d = g.BroadcastInDim(kv_alive, {H, nq, nk}, {2});
  Value q_alive_3d = g.BroadcastInDim(q_alive, {H, nq, nk}, {1});

  // 3. Top-k selection per (head, q_tile) with k_keep = max(1, ceil(n_kv_live * kv_ratio)).
  Value neg_inf = g.BroadcastInDim(g.FloatConstant(-std::numeric_limits<float>::infinity()),
                                   {H, nq, nk}, {});
  Value pos_inf = g.BroadcastInDim(g.FloatConstant(std::numeric_limits<float>::infinity()),
                                   {H, nq, nk}, {});
  Value scores_alive = g.Select(kv_alive_3d, scores, neg_inf);
  Value ranked = g.Select(req_3d, pos_inf, scores_alive);
  Value ki_3d = g.Iota({H, nq, nk}, 2, "s32");
  auto [sorted_scores, sorted_ki] = g.SortKeyValue(ranked, ki_3d, 2, /*descending=*/true,
                                                   /*is_stable=*/true);
  (void)sorted_scores;
  Value k_keep_f = g.Ceil(g.Multiply(g.Convert(n_kv_live, "f32"), kv_ratio));
  Value k_keep = g.Maximum(g.Constant(1), g.Convert(k_keep_f, "s32"));
  Value rank_pos = g.Iota({H, nq, nk}, 2, "s32");
  Value is_topk = g.Compare(rank_pos, g.BroadcastInDim(k_keep, {H, nq, nk}, {}), "LT");
  Value zero_i32 = g.BroadcastInDim(g.Constant(0), {H, nq, nk}, {});
  Value topk_mark_i32 = g.ScatterLastDim(zero_i32, sorted_ki, g.Convert(is_topk, "s32"));
  Value topk_mask = g.Compare(topk_mark_i32, zero_i32, "NE");
  Value mask = g.And(g.And(g.Or(topk_mask, req_3d), kv_alive_3d), q_alive_3d);

  // 4. Compact selected KV tile indices to left of route[H, nq, nk] and count per row.
  // Sorting key = (mask ? 0 : 1) ascending stably preserves ascending KV tile order!
  Value sel_key = g.Select(mask, zero_i32, g.BroadcastInDim(g.Constant(1), {H, nq, nk}, {}));
  auto [sel_sorted, route_raw] = g.SortKeyValue(sel_key, ki_3d, 2, /*descending=*/false,
                                                /*is_stable=*/true);
  Value route = g.Select(g.Compare(sel_sorted, zero_i32, "EQ"), route_raw, zero_i32);
  Value counts = g.ReduceSum(g.Convert(mask, "s32"), {2});  // s32[H, nq]

  // 5. 64-key weighted proxy summaries anchored at mean live query per head.
  Value inv_live = g.Divide(g.FloatConstant(1.0f),
                            g.Convert(g.Maximum(g.Constant(1), live_scalar), "f32"));
  Value anchor = g.Multiply(g.ReduceSum(q_f, {1}),
                            g.BroadcastInDim(inv_live, {H, D}, {}));  // f32[H, D]

  Value kg = g.Reshape(k_f, {H, m, group, D});
  Value vg = g.Reshape(v_f, {H, m, group, D});
  Value g_alive = g.Reshape(tok_alive, {m, group});
  Value g_alive_3d = g.BroadcastInDim(g_alive, {H, m, group}, {1, 2});

  Value asc_raw = g.Multiply(
      g.DotGeneral(kg, anchor, {0}, {0}, {3}, {1}, "f32"),
      g.BroadcastInDim(g.FloatConstant(inv_sqrt_d), {H, m, group}, {}));
  Value neg_big_3d = g.BroadcastInDim(g.FloatConstant(-1e30f), {H, m, group}, {});
  Value asc = g.Select(g_alive_3d, asc_raw, neg_big_3d);
  Value amax = g.ReduceMax(asc, {2});  // f32[H, m]
  Value amax_3d = g.BroadcastInDim(amax, {H, m, group}, {0, 1});
  Value p = g.Select(g_alive_3d, g.Exp(g.Subtract(asc, amax_3d)),
                     g.BroadcastInDim(g.FloatConstant(0.0f), {H, m, group}, {}));
  Value den = g.Maximum(g.ReduceSum(p, {2}),
                        g.BroadcastInDim(g.FloatConstant(1e-30f), {H, m}, {}));
  Value w = g.Divide(p, g.BroadcastInDim(den, {H, m, group}, {0, 1}));  // f32[H, m, group]

  Value kp_m = g.DotGeneral(w, kg, {0, 1}, {0, 1}, {2}, {2}, "f32");  // f32[H, m, D]
  Value vp_m = g.DotGeneral(w, vg, {0, 1}, {0, 1}, {2}, {2}, "f32");  // f32[H, m, D]
  Value mass = g.Add(amax, g.Log(den));                                // f32[H, m]
  Value pivot = g.DotGeneral(kp_m, anchor, {0}, {0}, {2}, {1}, "f32");  // f32[H, m]
  Value raw_bias = g.Subtract(
      mass, g.Multiply(pivot, g.BroadcastInDim(g.FloatConstant(inv_sqrt_d), {H, m}, {})));

  const int64_t per = bk / group;
  Value mask_rep = g.Reshape(g.BroadcastInDim(mask, {H, nq, nk, per}, {0, 1, 2}), {H, nq, m});
  Value valid_group = g.BroadcastInDim(g.ReduceOr(g_alive, {1}), {H, nq, m}, {2});
  Value keep_proxy = g.And(g.Not(mask_rep), valid_group);
  Value bias_m = g.Select(keep_proxy, g.BroadcastInDim(raw_bias, {H, nq, m}, {0, 2}),
                          g.BroadcastInDim(g.FloatConstant(-1e30f), {H, nq, m}, {}));

  Value kp_f = (sub > m) ? g.Pad(kp_m, g.FloatConstant(0.0f), {0, 0, 0}, {0, sub - m, 0}) : kp_m;
  Value vp_f = (sub > m) ? g.Pad(vp_m, g.FloatConstant(0.0f), {0, 0, 0}, {0, sub - m, 0}) : vp_m;
  Value bias_sub = (sub > m) ? g.Pad(bias_m, g.FloatConstant(-1e30f), {0, 0, 0}, {0, 0, sub - m})
                             : bias_m;

  H3RoutedInputs out;
  out.counts = counts;
  out.live1 = g.Reshape(live_scalar, {1});
  out.route = route;
  out.kp = g.Convert(kp_f, "bf16");
  out.vp = g.Convert(vp_f, "bf16");
  out.bias = g.Reshape(bias_sub, {H, nq, 1, sub});
  return out;
}

}  // namespace tuda::engine
