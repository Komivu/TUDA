// Based on jax/experimental/pallas/ops/tpu/paged_attention/paged_attention_kernel.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2024 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.paged_attention, f32, its default
// inline_seq_dim kernel: q (4, 8, 128), k and v pages (2, 64, 16, 128)
// (2 kv heads, 64 pages of 16 tokens), lengths (4,), page_indices (4, 16),
// pages_per_compute_block 4, no quantization, no soft cap, no megacore.
//
// Grid (core, batch, kv head). One grid step walks the whole sequence of
// its batch row in a loop over compute blocks of 4 pages (64 tokens): it
// waits for the 4 k and 4 v pages of the block, which an earlier step
// started copying from HBM into one half of a double buffer, starts the
// copies of the next block (the next block of this sequence, else the first
// block of the next kv head or the next batch row with a nonzero length)
// into the other half, and updates the online-softmax state m, l, o.
// buffer_index and init_flag are scalar-prefetch operands that the kernel
// writes, so they carry the double-buffer slot from one grid step to the
// next.
#include <tuda/tuda.h>

using namespace tuda;

namespace paged {

constexpr int kBatch = 4;
constexpr int kKVHeads = 2;
constexpr int kGroup = 4;        // q heads per kv head
constexpr int kD = 128;          // head_dim
constexpr int kPage = 16;        // tokens per page
constexpr int kPagesPerBlock = 4;
constexpr int kPagesPerSeq = 16;
constexpr int kBK = kPage * kPagesPerBlock; // 64 tokens per compute block
constexpr float kMaskValue = static_cast<float>(-0.7 * 3.4028234663852886e38);

using Lengths = SmemRef<std::int32_t, kBatch>;
using PageIndices = SmemRef<std::int32_t, kBatch * kPagesPerSeq>;
using Flag = SmemRef<std::int32_t, 1>;
// q, o, m and l: block (batch, kv head) of (batch, kv head * group, 1, d);
// the unit dims are squeezed in the kernel (a 4x128 array).
using HeadBlock = Window<VmemRef<float, 1, kGroup, 1, kD>, j, k, 0, 0>;
using Pages = AnyRef<float, kKVHeads, 64, kPage, kD>;
using PageBuf = VmemRef<float, 2, kPagesPerBlock, kPage, kD>;
using Sems = DmaSemArray<2>;

// One page copy of MultiPageAsyncCopyDescriptor.start(): page `p` of the
// block whose page_indices start at `offset`, from kv head `h` into slot
// `slot` of the buffer.
inline void start_page(PageIndices page_indices, Pages pages, PageBuf buf,
                       Sems sems, int h, int offset, int slot, int p) {
  int page = page_indices[offset + p];
  auto sem = sems[slot];
  auto dst = buf[slot][p];
  auto src = pages[h][page];
  dma_start(src, dst, sem);
}

inline void start_block(PageIndices page_indices, Pages pages, PageBuf buf,
                        Sems sems, int h, int offset, int slot) {
  start_page(page_indices, pages, buf, sems, h, offset, slot, 0);
  start_page(page_indices, pages, buf, sems, h, offset, slot, 1);
  start_page(page_indices, pages, buf, sems, h, offset, slot, 2);
  start_page(page_indices, pages, buf, sems, h, offset, slot, 3);
}

// Both copies of a block (k, then v) into slot `slot`.
inline void start_kv(PageIndices page_indices, Pages k_pages, Pages v_pages,
                     PageBuf k_buf, PageBuf v_buf, Sems k_sems, Sems v_sems,
                     int b, int h, int blk, int slot) {
  int offset = b * kPagesPerSeq + blk * kPagesPerBlock;
  start_block(page_indices, k_pages, k_buf, k_sems, h, offset, slot);
  start_block(page_indices, v_pages, v_buf, v_sems, h, offset, slot);
}

// wait_and_get_loaded(): wait for the 4 pages of slot `slot`, then read them
// as one (64, 128) bf16 array.
inline Tile<bf16, kBK, kD> wait_pages(PageBuf buf, Sems sems, int slot) {
  auto sem = sems[slot];
  auto pages = buf[slot];
  dma_wait(pages, pages, sem);
  auto x = buf.load<kPagesPerBlock, kPage, kD>(slot, 0, 0, 0);
  return reshape<kBK, kD>(astype<bf16>(x));
}

} // namespace paged

using namespace paged;

TUDA_GLOBAL(grid<1, 4, 2>, semantics<parallel, arbitrary, arbitrary>,
            prefetch<4>, scratch<4>)
void paged_flash_attention_kernel_inline_seq_dim(
    Lengths lengths, PageIndices page_indices, Flag buffer_index_ref,
    Flag init_flag_ref, HeadBlock q, Pages k_pages, Pages v_pages,
    HeadBlock o, HeadBlock m, HeadBlock l, PageBuf k_buf, PageBuf v_buf,
    Sems k_sems, Sems v_sems) {
  m.store<kGroup, kD>(full<float, kGroup, kD>(-__builtin_inff()), 0, 0, 0, 0);
  l.store<kGroup, kD>(full<float, kGroup, kD>(0.0f), 0, 0, 0, 0);
  o.store<kGroup, kD>(full<float, kGroup, kD>(0.0f), 0, 0, 0, 0);

  int b = program_id<1>();
  int h = program_id<2>();
  int length = lengths[b];
  int blocks = (length + kBK - 1) / kBK;
  for (int i = 0; i < blocks; ++i) {
    int init_flag = init_flag_ref[0];
    init_flag_ref.store(0, 0);
    int slot = buffer_index_ref[0];

    // compute_block_indices(b, h, i + 1): the next block of this sequence,
    // else block 0 of the next kv head, else of the next batch row whose
    // length is nonzero.
    int ni = i + 1;
    int next_b = b, next_h = h, next_i = ni;
    if (ni * kBK < length) {
    } else {
      next_h = h + 1;
      next_i = 0;
      if (next_h < kKVHeads) {
      } else {
        next_h = 0;
        int nb = b + 1;
        bool in_range = nb < kBatch;
        bool empty = lengths[min(max(nb, 0), kBatch - 1)] == 0;
        next_b = nb;
        if (in_range & empty) {
          int lo = nb + 1;
          int hi = lo + (kBatch - lo);
          int r = lo;
          for (int t = lo; t < hi; ++t) {
            bool skip = lengths[r] == 0;
            int r1 = r + 1;
            r = skip ? r1 : r;
          }
          next_b = r;
        }
      }
    }

    if (init_flag)
      start_kv(page_indices, k_pages, v_pages, k_buf, v_buf, k_sems, v_sems,
               b, h, i, slot);
    if (next_b < kBatch) {
      int next_slot = slot == 0 ? 1 : 0;
      start_kv(page_indices, k_pages, v_pages, k_buf, v_buf, k_sems, v_sems,
               next_b, next_h, next_i, next_slot);
      buffer_index_ref.store(next_slot, 0);
    }

    auto qt = q.load<kGroup, kD>(0, 0, 0, 0);
    auto kt = wait_pages(k_buf, k_sems, slot);
    TUDA_TRACE_START("gd,td->gt", 10);
    auto qk = matmul_nt<kGroup, kD, kBK>(qt, kt);
    trace_stop();
    int start = i * kBK;
    auto lanes = iota<kGroup, kBK, 1>();
    qk = qk + (start + lanes < length ? full<float, kGroup, kBK>(0.0f)
                                      : full<float, kGroup, kBK>(kMaskValue));
    auto m_col = row_max_col<kGroup, kBK>(qk);
    auto s = tuda::exp(qk - broadcast_cols<kBK>(m_col));
    auto m_prev = m.load<kGroup, kD>(0, 0, 0, 0);
    auto l_prev = l.load<kGroup, kD>(0, 0, 0, 0);
    auto l_curr = broadcast_cols<kD>(row_sum_col<kGroup, kBK>(s));
    auto m_curr = broadcast_cols<kD>(m_col);
    auto m_next = maximum(m_prev, m_curr);
    auto alpha = tuda::exp(m_prev - m_next);
    auto beta = tuda::exp(m_curr - m_next);
    auto l_corr = alpha * l_prev;
    auto l_next = l_corr + beta * l_curr;
    m.store<kGroup, kD>(m_next, 0, 0, 0, 0);
    l.store<kGroup, kD>(l_next, 0, 0, 0, 0);

    auto vt = wait_pages(v_buf, v_sems, slot);
    TUDA_TRACE_START("gt,td->gd", 10);
    auto o_curr = matmul<kGroup, kBK, kD>(s, vt);
    trace_stop();
    auto o_prev = o.load<kGroup, kD>(0, 0, 0, 0);
    o.store<kGroup, kD>((l_corr * o_prev + beta * o_curr) / l_next, 0, 0, 0,
                        0);
  }
}
