// Based on jax/experimental/pallas/ops/tpu/all_gather.py (jax-ml/jax e3ce09b), rewritten for TUDA.
// Copyright 2023 The JAX Authors. Licensed under the Apache License, Version 2.0.
//
// jax.experimental.pallas.ops.tpu.all_gather on a ring of 4 devices
// (all_gather(x, mesh=<4 devices on axis "x">, axis_name="x"), x f32
// (128, 128) sharded by rows, so each device holds a (32, 128) shard).
//
// Each device copies its shard into its own slot of the (4, 32, 128) output,
// meets its two neighbours at the barrier semaphore, then for 3 rounds sends
// the bottom half of one slot to the right neighbour and the top half of
// another to the left one, each with a remote DMA into the neighbour's output
// buffer. The Python loop in the Pallas kernel is unrolled at trace time, so
// round<I> is a template here; round 0 has no earlier DMA to wait for.
//
// The custom call carries collective_id = 0 (tuda-pack --collective-id 0),
// which the barrier semaphore needs. The shard_map around the call (the
// StableHLO wrapper) is jax's, not the kernel's.
#include <tuda/tuda.h>

using namespace tuda;

namespace all_gather {
constexpr int kDevices = 4;
constexpr int kShard = 32;
constexpr int kHalf = kShard / 2;
constexpr int kD = 128;

using Shard = VmemRef<float, kShard, kD>;
using Out = VmemRef<float, kDevices, kShard, kD>;

// One round of the ring: wait for the previous DMA in each direction, then
// send the next half chunk on.
template <int I>
inline void round(Out o, DmaSem send0, DmaSem send1, DmaSem recv0,
                  DmaSem recv1, int my_id, int left,
                  int right) {
  int right_slot = my_id - I;
  int rslot = right_slot < 0 ? kDevices + right_slot : right_slot;
  if constexpr (I > 0) {
    int prev_rs = my_id - (I - 1);
    int prev_r = prev_rs < 0 ? kDevices + prev_rs : prev_rs;
    TUDA_TRACE_START("wait_right_dma", 10);
    remote_dma_wait(o.at<kHalf, kD>(prev_r, kHalf, 0),
                    o.at<kHalf, kD>(prev_r, kHalf, 0), send1, recv1,
                    right);
    trace_stop();
  }
  remote_dma_start(o.at<kHalf, kD>(rslot, kHalf, 0),
                   o.at<kHalf, kD>(rslot, kHalf, 0), send1, recv1, right);

  int lslot = (my_id + I) % kDevices;
  if constexpr (I > 0) {
    int prev_l = (my_id + (I - 1)) % kDevices;
    TUDA_TRACE_START("wait_left_dma", 10);
    remote_dma_wait(o.at<kHalf, kD>(prev_l, 0, 0),
                    o.at<kHalf, kD>(prev_l, 0, 0), send0, recv0, left);
    trace_stop();
  }
  remote_dma_start(o.at<kHalf, kD>(lslot, 0, 0),
                   o.at<kHalf, kD>(lslot, 0, 0), send0, recv0, left);
}
} // namespace all_gather

using namespace all_gather;

TUDA_GLOBAL(no_grid, scratch<4>)
void ag_kernel(Shard x, Out o, DmaSem send0, DmaSem send1, DmaSem recv0,
               DmaSem recv1) {
  // lax.axis_index("x") on a 1-D mesh: device_id // 1 % 4, unsigned.
  unsigned did = static_cast<unsigned>(device_id());
  int my_id = static_cast<int>(did / 1u % unsigned(kDevices));

  TUDA_TRACE_START("initial_copy", 10);
  dma_start(x, o[my_id], recv0);
  dma_wait(x, o[my_id], recv0);
  trace_stop();

  TUDA_TRACE_START("neighbour_lookup", 10);
  int l = my_id - 1;
  int left = l < 0 ? l + kDevices : l;
  int right = (my_id + 1) % kDevices;
  trace_stop();

  TUDA_TRACE_START("main_barrier", 10);
  Sem sem = barrier_semaphore();
  sem_signal(sem, 1, left);
  sem_signal(sem, 1, right);
  sem_wait(sem, 2);
  trace_stop();

  round<0>(o, send0, send1, recv0, recv1, my_id, left, right);
  round<1>(o, send0, send1, recv0, recv1, my_id, left, right);
  round<2>(o, send0, send1, recv0, recv1, my_id, left, right);

  TUDA_TRACE_START("wait_all_dma", 10);
  int last_rs = my_id - (kDevices - 2);
  int last_r = last_rs < 0 ? kDevices + last_rs : last_rs;
  remote_dma_wait(o.at<kHalf, kD>(last_r, kHalf, 0),
                  o.at<kHalf, kD>(last_r, kHalf, 0), send1, recv1, right);
  int last_l = (my_id + (kDevices - 2)) % kDevices;
  remote_dma_wait(o.at<kHalf, kD>(last_l, 0, 0),
                  o.at<kHalf, kD>(last_l, 0, 0), send0, recv0, left);
  trace_stop();
}
