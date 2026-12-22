// DMA between HBM and VMEM (Pallas pltpu.make_async_copy / sync_copy).
//
//   dma_copy           x stays in HBM (AnyRef, Pallas memory_space=pl.ANY);
//                      each grid step copies its 8 rows into a VMEM scratch
//                      buffer, waits, and writes 2 * x to the pipelined output.
//   dma_sync           sync_copy into VMEM (a run_scoped semaphore around
//                      start + wait), then an explicit copy back to HBM on the
//                      second semaphore of a DmaSemArray<2>.
//   dma_double_buffer  the classic double buffer: step i waits for chunk i,
//                      which step i - 1 started, and starts chunk i + 1 into
//                      the other slot before computing (o = x + 1).
//
// The statements are written in the order Pallas emits the ops (offset, then
// semaphore, then destination, then source; see test/difftest), so that the
// Mosaic bodies compare op for op.
#include <tuda/tuda.h>

using namespace tuda;

using Block = VmemRef<float, 8, 128>;
using Rows = Window<Block, i, 0>;

TUDA_GLOBAL(grid<4>, semantics<arbitrary>, scratch<2>)
void dma_copy(AnyRef<float, 32, 128> x, Rows o, Block buf, DmaSem sem) {
  auto src = x.slice<8, 128>(program_id<0>() * 8, 0);
  dma_start(src, buf, sem);
  dma_wait(src, buf, sem);
  o.store(buf.load() * 2.0f);
}

TUDA_GLOBAL(grid<1>, semantics<arbitrary>, scratch<2>)
void dma_sync(AnyRef<float, 8, 128> x, AnyRef<float, 8, 128> o, Block buf,
              DmaSemArray<2> sem) {
  sync_copy(x, buf);
  dma_start(buf, o, sem[1]);
  dma_wait(buf, o, sem[1]);
}

TUDA_GLOBAL(grid<4>, semantics<arbitrary>, scratch<2>)
void dma_double_buffer(AnyRef<float, 32, 128> x, Rows o,
                       VmemRef<float, 2, 8, 128> buf, DmaSemArray<2> sem) {
  int i = program_id<0>();
  int n = num_programs<0>();
  int slot = i % 2;
  // Copy chunk `chunk` (8 rows of x) into buf[s], signalling sem[s].
  auto start = [&](int chunk, int s) {
    int row = chunk * 8;
    auto ds = sem[s];
    auto dst = buf[s];
    dma_start(x.slice<8, 128>(row, 0), dst, ds);
  };
  if (i == 0)
    start(i, slot);
  if (i + 1 < n)
    start(i + 1, 1 - slot);
  int row = i * 8;
  auto ds = sem[slot];
  auto dst = buf[slot];
  dma_wait(x.slice<8, 128>(row, 0), dst, ds);
  o.store(buf.load<8, 128>(slot, 0, 0) + 1.0f);
}
