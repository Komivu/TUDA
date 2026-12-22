// Based on jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2025 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.ragged_paged_attention, the bf16 path
// (ragged_paged_attention(q, kv_pages, kv_lens, page_indices, cu_q_lens,
// num_seqs, sm_scale=1.0, num_kv_pages_per_block=4,
// num_queries_per_block=16)) on
//   q          bf16 (64 tokens, 8 q heads, 128)
//   kv_pages   bf16 (128 pages, 16 tokens a page, 4 combined kv heads, 128)
//   kv_lens    i32 (4,), page_indices i32 (4, 16), cu_q_lens i32 (5,),
//   num_seqs   i32 (1,).
// K and V are interleaved along the combined-head axis (k0 v0 k1 v1), so a
// bf16 page block is read back as u32 words, two rows (one k, one v) per
// word: strided_load of every other row, `<< 16` for k and `& 0xFFFF0000`
// for v, bitcast to f32 and truncated to bf16 (strided_load_kv).
//
// Grid (kv head blocks = 1, q blocks = 4). For each q block the kernel walks
// the sequences that overlap it (outer while), and for each sequence its kv
// blocks of 4 pages (inner while), double buffering the next kv block's
// pages while it computes on the current one. The control flow follows the
// Pallas source step for step (the outer loop's condition reads SMEM, so
// Pallas carries it as a flag; the C++ does the same).
#include <tuda/tuda.h>

#include <cfloat>
#include <cmath>

using namespace tuda;

namespace ragged {
constexpr int kSeqs = 4;
constexpr int kPagesPerSeq = 16;
constexpr int kPage = 16;
constexpr int kPagesPerBlk = 4;
constexpr int kCombined = 4;  // combined kv heads (k, v interleaved)
constexpr int kQPerBlk = 16;  // queries per q block
constexpr int kQHeads = 8;
constexpr int kGroup = 4;     // q heads per kv head
constexpr int kD = 128;
constexpr int kKV = kPagesPerBlk * kPage;  // 64 kv tokens per block
constexpr int kRows = kQPerBlk * kGroup;   // 64 (query, head) rows
constexpr float kMaskValue = -0.7f * FLT_MAX;

using KvLens = SmemRef<int32_t, kSeqs>;
using PageIdx = SmemRef<int32_t, kSeqs, kPagesPerSeq>;
using CuQLens = SmemRef<int32_t, kSeqs + 1>;
using SeqBuf = SmemRef<int32_t, 2>;
using NumSeqs = SmemRef<int32_t, 1>;
using QBlock = Window<VmemRef<bf16, kQPerBlk, kQHeads, kD>, j, i, 0>;
using KvPages = AnyRef<bf16, 128, kPage, kCombined, kD>;
using KvBufs = VmemRef<bf16, 2, kPagesPerBlk, kPage, kCombined, kD>;
using Sems = DmaSemArray<2>;
using LM = VmemRef<float, 2, kRows, 128>;
using Acc = VmemRef<float, kQPerBlk, kQHeads, kD>;
using I = Tile<int32_t, kRows, kKV>;

// jnp floor division by a positive constant, as jnp expands it:
// q = x / y; q - 1 where sign(x) != sign(y) and x % y != 0.
template <int M, int N>
inline Tile<int32_t, M, N> floor_div(Tile<int32_t, M, N> x, int32_t y) {
  auto one = full<int32_t, M, N>(1);
  auto zero = full<int32_t, M, N>(0);
  auto q = x / y;
  auto sign = (x > zero ? one : zero) - (x < zero ? one : zero);
  auto fix = (sign != one) & (x % y != zero);
  return fix ? q - one : q;
}

// One page of a kv block: kv_pages[page, :, heads] -> bufs[buf, i]
// (pltpu.make_async_copy(...).start() / .wait()).
template <bool kWait>
inline void copy_page(KvPages pages, KvBufs bufs, Sems sems, int heads_start,
                      int buf, int i, int page) {
  auto sem = sems[buf];
  auto dst = bufs[buf][i];
  auto src = pages.slice<128, kPage, kCombined, kD>(0, 0, heads_start, 0)[page];
  if constexpr (kWait)
    dma_wait(src, dst, sem);
  else
    dma_start(src, dst, sem);
}

// create_kv_async_copy_descriptors(heads_blk, seq, kv_blk, buf) followed by
// .start() (kWait = false) or .wait() (kWait = true). Pages past the
// sequence's end fetch page_indices[seq, 0] instead.
template <bool kWait>
inline void kv_copy(KvLens kv_lens, PageIdx page_indices, KvPages pages,
                    KvBufs bufs, Sems sems, int heads_blk, int seq,
                    int kv_blk, int buf) {
  int start = kv_blk * kPagesPerBlk;
  int end = min(kPagesPerSeq, (kv_lens[seq] + (kPage - 1)) / kPage);
  int heads_start = heads_blk * kCombined;
  int g0 = page_indices.load(seq, start < end ? start : 0);
  int p1 = start + 1;
  int g1 = page_indices.load(seq, p1 < end ? p1 : 0);
  int p2 = start + 2;
  int g2 = page_indices.load(seq, p2 < end ? p2 : 0);
  int p3 = start + 3;
  int g3 = page_indices.load(seq, p3 < end ? p3 : 0);
  copy_page<kWait>(pages, bufs, sems, heads_start, buf, 0, g0);
  copy_page<kWait>(pages, bufs, sems, heads_start, buf, 1, g1);
  copy_page<kWait>(pages, bufs, sems, heads_start, buf, 2, g2);
  copy_page<kWait>(pages, bufs, sems, heads_start, buf, 3, g3);
}

// One kv head H of the current kv block against its 4 q heads
// (strided_load_kv + flash_attention in the Pallas source).
template <int H>
inline void attend(QBlock q, VmemRef<uint32_t, 128, kD> kv, LM l_ref,
                   LM m_ref, Acc acc, int kv_blk, int kv_len, int q_start,
                   int q_end, int q_len, int q_len_start) {
  using F = Tile<float, kRows, kD>;
  auto b = strided_load<kKV, kD, 2, 1>(kv, H, 0);
  auto bk = b << 16u;
  auto bv = b & 0xFFFF0000u;
  auto k = astype<bf16>(bitcast<float, kKV, kD>(bk));
  auto v = astype<bf16>(bitcast<float, kKV, kD>(bv));
  auto qh = reshape<kRows, kD>(q.load<kQPerBlk, kGroup, kD>(0, H * kGroup, 0));

  int kv_len_start = kv_blk * kKV;
  auto kv_mask = iota<kKV, kD, 0>() < kv_len - kv_len_start;
  auto zero = full<float, kKV, kD>(0.0f);
  k = astype<bf16>(kv_mask ? astype<float>(k) : zero);
  v = astype<bf16>(kv_mask ? astype<float>(v) : zero);

  TUDA_TRACE_START("nd,md->nm", 10);
  auto qk = matmul_nt<kRows, kD, kKV>(qh, k);
  trace_stop();

  int store_start = max(q_start - q_len_start, 0);
  int store_end = min(q_end - q_len_start, kQPerBlk);
  int row_base = kv_len - q_len + q_len_start - q_start;
  I q_rows = floor_div<kRows, kKV>(iota<kRows, kKV, 0>(), kGroup);
  I row_ids = row_base + q_rows;
  I kv_cols = iota<kRows, kKV, 1>();
  I col_ids = kv_len_start + kv_cols;
  qk = qk + (row_ids < col_ids ? full<float, kRows, kKV>(kMaskValue)
                               : full<float, kRows, kKV>(0.0f));
  auto m_col = row_max_col<kRows, kKV>(qk);
  auto s = exp(qk - broadcast_cols<kKV>(m_col));
  auto qkv = matmul<kRows, kKV, kD>(s, v);
  F m_curr = broadcast_cols<kD>(m_col);
  F l_curr = broadcast_cols<kD>(row_sum_col<kRows, kKV>(s));

  bool first = kv_blk == 0;
  F mp = m_ref.load<kRows, kD>(H, 0, 0);
  F m_prev = first ? full<float, kRows, kD>(-INFINITY) : mp;
  F lp = l_ref.load<kRows, kD>(H, 0, 0);
  F l_prev = first ? full<float, kRows, kD>(0.0f) : lp;
  F m_next = maximum(m_prev, m_curr);
  auto rows = floor_div<kRows, kD>(iota<kRows, kD, 0>(), kGroup);
  auto lm_mask = (rows >= store_start) & (rows < store_end);
  m_ref.store_masked<kRows, kD>(m_next, lm_mask, H, 0, 0);
  F alpha = exp(m_prev - m_next);
  F beta = exp(m_curr - m_next);
  F l_alpha = alpha * l_prev;
  F l_next = l_alpha + beta * l_curr;
  F l_safe = l_next == 0.0f ? full<float, kRows, kD>(1.0f) : l_next;
  l_ref.store_masked<kRows, kD>(l_safe, lm_mask, H, 0, 0);

  auto a3 = acc.load<kQPerBlk, kGroup, kD>(0, H * kGroup, 0);
  F o_curr = reshape<kRows, kD>(
      first ? full<float, kQPerBlk, kGroup, kD>(0.0f) : a3);
  F out = (l_alpha * o_curr + beta * qkv) / l_safe;
  auto out3 = reshape<kQPerBlk, kGroup, kD>(out);
  auto qrow = iota<kQPerBlk, kGroup, kD, 0>();
  auto acc_mask = (qrow >= store_start) & (qrow < store_end);
  acc.store_masked<kQPerBlk, kGroup, kD>(out3, acc_mask, 0, H * kGroup, 0);
}
} // namespace ragged

using namespace ragged;

TUDA_GLOBAL(grid<1, 4>, semantics<arbitrary, arbitrary>, prefetch<5>,
            scratch<5>)
void ragged_paged_attention_kernel(KvLens kv_lens, PageIdx page_indices,
                                   CuQLens cu_q_lens, SeqBuf seq_buf_idx,
                                   NumSeqs num_seqs_ref, QBlock q,
                                   KvPages kv_pages, QBlock o, KvBufs kv_bufs,
                                   Sems sems, LM l_ref, LM m_ref, Acc acc) {
  int h = program_id<0>();
  int qb = program_id<1>();
  int num_seqs = num_seqs_ref[0];
  int init_seq = seq_buf_idx[0];
  int init_buf = seq_buf_idx[1];
  int q_len_start = qb * kQPerBlk;
  int q_len_end = q_len_start + kQPerBlk;

  // prefetch_first_kv_blk
  if (((h + qb == 0) & (num_seqs > 0)) & (cu_q_lens[num_seqs] > 0))
    kv_copy<false>(kv_lens, page_indices, kv_pages, kv_bufs, sems, h,
                   init_seq, 0, init_buf);

  // while is_cur_q_blk_needed(done, seq, buf): compute_with_cur_q_blk
  bool go = (q_len_start < cu_q_lens[num_seqs]) & (init_seq < num_seqs);
  int done = 0;
  int seq = init_seq;
  int buf = init_buf;
  while (go) {
    int q_start = cu_q_lens[seq];
    int seq1 = seq + 1;
    int q_end = cu_q_lens[seq1];
    int q_len = q_end - q_start;
    int kv_len = kv_lens[seq];

    // while is_valid_kv_blk_in_cur_seq: compute_with_kv_blk_in_cur_seq
    int kv_blk = 0;
    int kbuf = buf;
    while (kv_blk * kKV < kv_len) {
      // get_next_prefetch_ids
      int next_kv = kv_blk + 1;
      bool is_last_kv = next_kv * kKV >= kv_len;
      int nkv = is_last_kv ? 0 : next_kv;
      bool seq_ends = q_end <= q_len_end;
      int ns0 = seq_ends ? seq1 : seq;
      int ns1 = is_last_kv ? ns0 : seq;
      bool is_last_seq = ns1 == num_seqs;
      int ns = is_last_seq ? 0 : ns1;
      int h1 = h + 1;
      int nh = is_last_seq ? h1 : h;
      int nbuf = kbuf == 0 ? 1 : 0;
      if (nh < num_programs<0>())
        kv_copy<false>(kv_lens, page_indices, kv_pages, kv_bufs, sems, nh, ns,
                       nkv, nbuf);

      kv_copy<true>(kv_lens, page_indices, kv_pages, kv_bufs, sems, h, seq,
                    kv_blk, kbuf);
      auto kv = ref_bitcast<uint32_t>(
          ref_reshape<kPagesPerBlk * kPage * kCombined, kD>(kv_bufs[kbuf]));
      attend<0>(q, kv, l_ref, m_ref, acc, kv_blk, kv_len, q_start, q_end,
                q_len, q_len_start);
      attend<1>(q, kv, l_ref, m_ref, acc, kv_blk, kv_len, q_start, q_end,
                q_len, q_len_start);
      kv_blk = next_kv;
      kbuf = nbuf;
    }
    seq = q_end <= q_len_end ? seq1 : seq;
    done = q_end < q_len_end ? done : 1;
    buf = kbuf;
    bool run = (q_len_start < cu_q_lens[num_seqs]) & (seq < num_seqs);
    go = (done == 0) & run;
  }
  seq_buf_idx.store(seq < num_seqs ? seq : 0, 0);
  seq_buf_idx.store(buf, 1);
  o.store<kQPerBlk, kQHeads, kD>(
      astype<bf16>(acc.load<kQPerBlk, kQHeads, kD>(0, 0, 0)), 0, 0, 0);
}
