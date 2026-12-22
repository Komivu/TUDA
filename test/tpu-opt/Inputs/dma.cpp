// Kernels for dma.mlir.
#include <tuda/tuda.h>

using namespace tuda;

TUDA_KERNEL("grid=2", "index_map=i,0", "scratch=1")
void hbm_copy(HbmRef<float, 16, 128> x, VmemRef<float, 8, 128> o, DmaSem sem) {
  auto src = slice<8, 128>(x, program_id<0>() * 8, 0);
  dma_start(src, o, sem);
  dma_wait(src, o, sem);
}

TUDA_KERNEL("grid=1")
void scoped_sem(AnyRef<float, 8, 128> x, AnyRef<float, 8, 128> o) {
  run_scoped<DmaSem>([&](DmaSem sem) {
    dma_start(x, o, sem);
    dma_wait(x, o, sem);
  });
}

TUDA_KERNEL("grid=1", "synchronous=0")
void sync_window(AnyRef<float, 8, 128> x, VmemRef<float, 8, 128> o) {
  sync_copy(x, o);
}

// On a pair of chips, send to the other chip and wait for the incoming copy
// independently. Another store between waits makes the ordering observable.
using Rows = VmemRef<float, 8, 128>;
TUDA_GLOBAL(no_grid, scratch<2>)
void remote_split(Rows x, Rows peer_out, Rows local_out,
                  DmaSem send, DmaSem recv) {
  RemoteDma copy{x, peer_out, send, recv, 1 - device_id()};
  copy.start();
  copy.wait_send();
  local_out.store(x.load());
  copy.wait_recv();
}

TUDA_GLOBAL(no_grid, scratch<2>)
void remote_both(Rows x, Rows peer_out, DmaSem send, DmaSem recv) {
  RemoteDma copy{x, peer_out, send, recv, 1 - device_id()};
  copy.start();
  copy.wait();
}

TUDA_GLOBAL(no_grid)
void remote_scoped(Rows x, Rows peer_out) {
  run_scoped<DmaSem, DmaSem>([&](DmaSem send, DmaSem recv) {
    RemoteDma copy{x, peer_out, send, recv, 1 - device_id()};
    copy.start();
    copy.wait();
  });
}

using Matrix = AnyRef<float, 40, 128>;
TUDA_GLOBAL(no_grid)
void zip_add(Matrix x, Matrix y, Matrix out) {
  emit_pipeline<5, 8, 3, 2>(x, y, out, [](auto a, auto b) { return a + b; });
}

TUDA_KERNEL("grid=2", "index_map=i,0;i,0")
void any_in_index_map(AnyRef<float, 16, 128> x, VmemRef<float, 8, 128> o) {
  sync_copy(slice<8, 128>(x, 0, 0), o);
}

TUDA_KERNEL("grid=1", "synchronous=1")
void bad_synchronous(AnyRef<float, 8, 128> x, VmemRef<float, 8, 128> o) {
  sync_copy(x, o);
}

TUDA_KERNEL("grid=4", "prefetch=1", "index_map=p0[i],0")
void prefetch_f32(SmemRef<float, 4> idx, VmemRef<float, 8, 128> x) {
  store(x, load(x) * full<float, 8, 128>(sload(idx, 0)));
}

TUDA_KERNEL("grid=4", "prefetch=1", "index_map=0,0")
void prefetch_vmem(VmemRef<float, 8, 128> p, VmemRef<float, 8, 128> x) {
  store(x, load(p));
}

TUDA_KERNEL("grid=4", "prefetch=1", "index_map=p0[2],i;i,0", "scratch=1")
void prefetch_const(SmemRef<int, 4> idx, VmemRef<float, 8, 128> x,
                    VmemRef<float, 8, 128> o, SmemRef<int, 2> s) {
  sstore(s, sload(idx, 3), 1);
  store(o, load(x));
}
