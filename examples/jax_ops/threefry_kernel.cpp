// Based on jax/experimental/pallas/ops/tpu/random/threefry.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2024 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.random.threefry: plthreefry_random_bits(key,
// 32, (16, 256)) on a uint32 key of shape (2,). As philox_kernel.cpp: one
// padded (256, 256) block, the key in SMEM. The hash is jax's own
// threefry2x32 (20 rounds, unrolled), which Pallas wraps in a
// "threefry2x32" trace region.
#include <tuda/tuda.h>

using namespace tuda;

namespace threefry {
constexpr int BM = 256, BN = 256;
using U = Tile<uint32_t, BM, BN>;
using K = Tile<uint32_t, 1, 1>;

inline U bcast(K k) { return broadcast<BM, BN, 1, 1>(k); }

// apply_round(v, rot) with rotate_left(x, d) = (x << d) | (x >> (32 - d)).
template <uint32_t Rot> inline void apply_round(U &x0, U &x1) {
  x0 = x0 + x1;
  x1 = (x1 << Rot) | (x1 >> (32u - Rot));
  x1 = x0 ^ x1;
}

// Four rounds with rotations R..., then the key injection
// x0 += ka, x1 += kb + Inject.
template <uint32_t Inject, uint32_t... R>
inline void block(U &x0, U &x1, K ka, K kb) {
  (apply_round<R>(x0, x1), ...);
  x0 = x0 + bcast(ka);
  x1 = x1 + bcast(kb) + Inject;
}
} // namespace threefry

TUDA_GLOBAL(grid<1, 1>, semantics<arbitrary, arbitrary>)
void kernel(Window<SmemRef<uint32_t, 1, 2>, 0, 0> key_ref,
            Window<VmemRef<uint32_t, threefry::BM, threefry::BN>, i, j> out_ref) {
  using namespace threefry;
  // prng_utils.compute_scalar_offset and blocked_iota, as in philox.
  int total_idx = 0;
  int dim_idx = program_id<1>() * BN;
  total_idx = total_idx + dim_idx * 1;
  dim_idx = program_id<0>() * BM;
  total_idx = total_idx + dim_idx * BN;
  U counts_lo = full<uint32_t, BM, BN>(0u);
  counts_lo = counts_lo + astype<uint32_t>(iota<BM, BN, 1>()) * 1u * 1u;
  counts_lo = counts_lo + astype<uint32_t>(iota<BM, BN, 0>()) * 256u * 1u;
  counts_lo = counts_lo + static_cast<uint32_t>(total_idx);
  U counts_hi = full<uint32_t, BM, BN>(0u);
  K k1 = full<uint32_t, 1, 1>(key_ref.load(0, 0));
  K k2 = full<uint32_t, 1, 1>(key_ref.load(0, 1));

  // jax._src.random.threefry2x32._threefry2x32_lowering, unrolled.
  TUDA_TRACE_START("threefry2x32", 10)
  K ks0 = k1, ks1 = k2, ks2 = k1 ^ k2 ^ 0x1BD11BDAu;
  U x0 = counts_hi + bcast(ks0);
  U x1 = counts_lo + bcast(ks1);
  block<1, 13, 15, 26, 6>(x0, x1, ks1, ks2);
  block<2, 17, 29, 16, 24>(x0, x1, ks2, ks0);
  block<3, 13, 15, 26, 6>(x0, x1, ks0, ks1);
  block<4, 17, 29, 16, 24>(x0, x1, ks1, ks2);
  block<5, 13, 15, 26, 6>(x0, x1, ks2, ks0);
  trace_stop();
  out_ref.store(x0 ^ x1);
}
