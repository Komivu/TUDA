// Based on jax/experimental/pallas/ops/tpu/random/philox.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2024 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.random.philox: philox_random_bits(key, 32,
// (16, 256)) on a uint32 key of shape (2,). The op pads the output to one
// (256, 256) block (grid 1x1, both "arbitrary"), reads the count offset and
// the key from SMEM, and runs 10 rounds of the Philox 4x32 hash with 32-bit
// multiplies split into 16-bit halves (TPUs have no 64-bit multiply).
#include <tuda/tuda.h>

#include <utility>

using namespace tuda;

namespace philox {
constexpr int BM = 256, BN = 256;
using U = Tile<uint32_t, BM, BN>;
using K = Tile<uint32_t, 1, 1>;
constexpr uint32_t K_HI_32 = 0x9E3779B9u, K_LO_32 = 0xBB67AE85u;
constexpr uint32_t MUL_A = 0xCD9E8D57u, MUL_B = 0xD2511F53u;

// mul32_hi_lo(x, y) with x a constant: the high and low 32 bits of x * y.
inline void mul32_hi_lo(uint32_t x, U y, U &hi, U &lo) {
  uint32_t xhi = x >> 16;
  U yhi = y >> 16u;
  uint32_t xlo = x & 0xffffu;
  U ylo = y & 0xffffu;
  U xy_hi = xhi * yhi;
  U xy_lo = xlo * ylo;
  U cross_xy = xhi * ylo;
  U cross_yx = xlo * yhi;
  U carry = (cross_xy & 0xffffu) + (cross_yx & 0xffffu) + (xy_lo >> 16u);
  hi = xy_hi + (cross_xy >> 16u) + (cross_yx >> 16u) + (carry >> 16u);
  lo = (carry << 16u) + (xy_lo & 0xffffu);
}

// One Philox round; the key is raised after every round but the last.
// (Pallas unrolls the Python loop, so the rounds are unrolled here too.)
template <int Round>
inline void philox_round(U &hi0, U &lo0, U &hi1, U &lo1, K &k_hi, K &k_lo) {
  U new_hi0, new_lo0, new_hi1, new_lo1;
  mul32_hi_lo(MUL_A, hi1, new_hi0, new_lo0);
  new_hi0 = new_hi0 ^ lo0 ^ broadcast<BM, BN, 1, 1>(k_hi);
  mul32_hi_lo(MUL_B, hi0, new_hi1, new_lo1);
  new_hi1 = new_hi1 ^ lo1 ^ broadcast<BM, BN, 1, 1>(k_lo);
  hi0 = new_hi0;
  lo0 = new_lo0;
  hi1 = new_hi1;
  lo1 = new_lo1;
  if constexpr (Round != 9) {
    k_hi = k_hi + K_HI_32;
    k_lo = k_lo + K_LO_32;
  }
}

// philox_4x32 with 10 rounds; returns (hi0, lo0) of the last round.
template <int... Rounds>
inline void philox_4x32(std::integer_sequence<int, Rounds...>, U hi0, U lo0,
                        U hi1, U lo1, K k_hi, K k_lo, U &o1, U &o2) {
  (philox_round<Rounds>(hi0, lo0, hi1, lo1, k_hi, k_lo), ...);
  o1 = hi0;
  o2 = lo0;
}
} // namespace philox

TUDA_GLOBAL(grid<1, 1>, semantics<arbitrary, arbitrary>)
void kernel(Window<SmemRef<uint32_t, 1>, 0> offset_ref,
            Window<SmemRef<uint32_t, 1, 2>, 0, 0> key_ref,
            Window<VmemRef<uint32_t, philox::BM, philox::BN>, i, j> out_ref) {
  using namespace philox;
  // prng_utils.compute_scalar_offset over the (256, 256) total shape.
  int total_idx = 0;
  int dim_idx = program_id<1>() * BN;
  total_idx = total_idx + dim_idx * 1;
  dim_idx = program_id<0>() * BM;
  total_idx = total_idx + dim_idx * BN;
  // prng_utils.blocked_iota.
  U counts_lo = full<uint32_t, BM, BN>(0u);
  counts_lo = counts_lo + astype<uint32_t>(iota<BM, BN, 1>()) * 1u * 1u;
  counts_lo = counts_lo + astype<uint32_t>(iota<BM, BN, 0>()) * 256u * 1u;
  counts_lo = counts_lo + static_cast<uint32_t>(total_idx) + offset_ref[0];
  U zeros = full<uint32_t, BM, BN>(0u);
  K k1 = full<uint32_t, 1, 1>(key_ref.load(0, 0));
  K k2 = full<uint32_t, 1, 1>(key_ref.load(0, 1));
  U o1, o2;
  philox_4x32(std::make_integer_sequence<int, 10>(), zeros, counts_lo, zeros, zeros, k1, k2, o1, o2);
  out_ref.store(o1 ^ o2);
}
