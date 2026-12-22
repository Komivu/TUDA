// Based on jax/experimental/pallas/ops/tpu/megablox/gmm.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2024 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.megablox.tgmm (transposed grouped matmul,
// the weight gradient of gmm): lhs bf16 (256, 512) (XLA transposes it to
// (512, 256) before the kernel), rhs bf16 (512, 256), group_sizes s32[4],
// f32 out (4, 256, 256), tiling (128, 128, 128). The grid is (n tiles,
// k tiles, ?): the last extent is the number of group/row-tile visits, known
// only at run time (a leading s32[] operand). The scalar-prefetch operands
// are megablox's group metadata, as in gmm_kernel.cpp.
#include <tuda/tuda.h>

using namespace tuda;

namespace tgmm {
constexpr int TM = 128, TK = 128, TN = 128;
using Offsets = SmemRef<int32_t, 5>;
using GroupIds = SmemRef<int32_t, 7>;
using MTileIds = SmemRef<int32_t, 7>;
using GroupOffset = SmemRef<int32_t, 1>;

// out_transform_indices: (group_ids[g] - group_offset[0], k, n).
TUDA_INDEX_MAP BlockIndex<3> out_map(int n, int k, int g, Offsets,
                                     GroupIds gids, MTileIds,
                                     GroupOffset goff) {
  return BlockIndex<3>{gids[g] - goff[0], k, n};
}

using Lhs = Window<VmemRef<bf16, TM, TK>, p<2>[k], j>;
using Rhs = Window<VmemRef<bf16, TM, TN>, p<2>[k], i>;
using Out = Window<VmemRef<float, 1, TK, TN>, &out_map>;
using Acc = VmemRef<float, TK, TN>;

// Rows of this m tile that belong to the current group (_get_store_mask).
template <int N>
inline Tile<int32_t, TM, N> store_mask(int g, Offsets offsets, GroupIds gids,
                                       MTileIds mtiles) {
  int gid = gids[g];
  int start = offsets[gid];
  int end = offsets[gid + 1];
  int m_id = mtiles[g] * TM;
  auto rows = iota<TM, N, 0>() + m_id;
  return (rows >= start) & (rows < end);
}
} // namespace tgmm

TUDA_GLOBAL(grid<2, 2, dyn>, semantics<parallel, arbitrary, arbitrary>,
            prefetch<4>, scratch<1>)
void kernel(tgmm::Offsets offsets, tgmm::GroupIds gids,
            tgmm::MTileIds mtiles, tgmm::GroupOffset /*goff*/,
            tgmm::Lhs lhs, tgmm::Rhs rhs, tgmm::Out out, tgmm::Acc acc) {
  using namespace tgmm;
  int g = program_id<2>();
  int group = gids[g];
  int prev_group = gids[g > 0 ? g - 1 : 0];
  if ((g == 0) | (prev_group != group))
    acc.store(full<float, TK, TN>(0.0f));

  int gid = gids[g];
  int group_start = offsets[gid];
  int group_end = offsets[gid + 1];
  if (group_end - group_start > 0) { // the group has rows: compute
    auto rhs_mask = store_mask<TN>(g, offsets, gids, mtiles);
    auto lhs_mask = store_mask<TK>(g, offsets, gids, mtiles);
    auto l = lhs.load();
    auto r = rhs.load();
    auto zeros = full<float, TM, TK>(0.0f);
    auto lt = transpose<TM, TK>(lhs_mask ? astype<float>(l) : zeros);
    auto rm = rhs_mask ? astype<float>(r) : full<float, TM, TN>(0.0f);
    auto a = acc.load();
    acc.store(a + matmul<TK, TM, TN>(astype<bf16>(lt), astype<bf16>(rm)));
  }

  bool is_end = g == num_programs<2>() - 1;
  int next_group = gids[is_end ? g : g + 1];
  if (is_end | (group != next_group))
    out.store(acc.load());
}
