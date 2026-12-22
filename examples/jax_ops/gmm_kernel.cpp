// Based on jax/experimental/pallas/ops/tpu/megablox/gmm.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2024 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.megablox.gmm (grouped matmul) on
// lhs bf16 (512, 256), rhs bf16 (4, 256, 256), group_sizes s32[4], f32 out,
// tiling (128, 128, 128). The grid is (n tiles, ?, k tiles): the middle extent
// is the number of group/row-tile visits, known only at run time, so it is
// "?" and arrives as a leading s32[] operand. The four scalar-prefetch
// operands are megablox's group metadata, computed in XLA before the kernel:
// group_offsets (5), group_ids (7), m_tile_ids (7) and group_offset (1).
#include <tuda/tuda.h>

using namespace tuda;

namespace gmm {
constexpr int TM = 128, TK = 128, TN = 128;
using Offsets = SmemRef<int32_t, 5>;
using GroupIds = SmemRef<int32_t, 7>;
using MTileIds = SmemRef<int32_t, 7>;
using GroupOffset = SmemRef<int32_t, 1>;

// rhs_transform_indices: (group_ids[g] - group_offset[0], k, n).
TUDA_INDEX_MAP BlockIndex<3> rhs_map(int n, int g, int k, Offsets, GroupIds gids,
                                     MTileIds, GroupOffset goff) {
  return BlockIndex<3>{gids[g] - goff[0], k, n};
}

using Lhs = Window<VmemRef<bf16, TM, TK>, p<2>[j], k>;
using Rhs = Window<VmemRef<bf16, 1, TK, TN>, &rhs_map>;
using Out = Window<VmemRef<float, TM, TN>, p<2>[j], i>;
using Acc = VmemRef<float, TM, TN>;

inline void accum(Lhs lhs, Rhs rhs, Acc acc) {
  auto l = lhs.load();
  auto r = rhs.load<TK, TN>(0, 0, 0);
  auto a = acc.load();
  acc.store(a + matmul<TM, TK, TN>(l, r));
}
} // namespace gmm

TUDA_GLOBAL(grid<2, dyn, 2>, semantics<parallel, arbitrary, arbitrary>,
            prefetch<4>, scratch<1>)
void kernel(gmm::Offsets offsets, gmm::GroupIds gids, gmm::MTileIds mtiles,
            gmm::GroupOffset /*goff*/, gmm::Lhs lhs, gmm::Rhs rhs, gmm::Out out,
            gmm::Acc acc) {
  using namespace gmm;
  int g = program_id<1>();
  int k = program_id<2>();
  if (k == 0)
    acc.store(full<float, TM, TN>(0.0f));
  if (k == 1) {
    accum(lhs, rhs, acc);
    // Store only the rows of this tile that belong to the current group.
    int gid = gids[g];
    int start = offsets[gid];
    int end = offsets[gid + 1];
    int m_id = mtiles[g] * TM;
    auto rows = iota<TM, TN, 0>() + m_id;
    auto mask = (rows >= start) & (rows < end);
    out.store(mask ? acc.load() : out.load());
  } else {
    accum(lhs, rhs, acc);
  }
}
