// Each TUDA_NEG_* case must fail to compile with the diagnostic registered for
// it in CMakeLists.txt.
#include <tuda/tuda.h>

using namespace tuda;

#if defined(TUDA_NEG_BLOCK_8x200_F32)
void f(VmemRef<float, 8, 200>) {}  // a definition completes the type
#elif defined(TUDA_NEG_BLOCK_12x128_F32)
void f(VmemRef<float, 12, 128>) {}  // a definition completes the type
#elif defined(TUDA_NEG_BLOCK_24x128_BF16)
void f(VmemRef<bf16, 24, 128>) {}  // a definition completes the type
#elif defined(TUDA_NEG_BLOCK_48x128_I8)
void f(VmemRef<std::int8_t, 48, 128>) {}  // a definition completes the type
#elif defined(TUDA_NEG_WINDOW_BLOCK)
void f(Window<VmemRef<float, 8, 200>, i, 0>) {}  // as in a kernel's parameters
#elif defined(TUDA_NEG_ELEMENT_TYPE)
void f(VmemRef<double, 8, 128>) {}  // a definition completes the type
#elif defined(TUDA_NEG_BLOCK_TOO_LARGE)
void f(VmemRef<float, 4096, 2048>) {}  // a definition completes the type
#elif defined(TUDA_NEG_TILE_SHAPE)
Tile<float, 4096, 2048> t;  // any shape, but within the VMEM budget
#elif defined(TUDA_NEG_SMEM_TYPE)
void f(SmemRef<std::int16_t, 16>) {}  // a definition completes the type
#elif defined(TUDA_NEG_MATMUL_SHAPE)
TUDA_KERNEL("grid=1")
void k(VmemRef<float, 8, 256> a, VmemRef<float, 128, 128> b,
       VmemRef<float, 8, 128> c) {
  Tile<float, 8, 128> acc{};
  store(c, matmul<8, 128, 128>(load(a), load(b), acc));
}
#elif defined(TUDA_NEG_MATMUL_ACC)
TUDA_KERNEL("grid=1")
void k(VmemRef<bf16, 16, 128> a, VmemRef<bf16, 128, 128> b,
       VmemRef<bf16, 16, 128> c) {
  store(c, matmul<16, 128, 128>(load(a), load(b), load(c)));
}
#elif defined(TUDA_NEG_PROGRAM_ID_DIM)
TUDA_KERNEL("grid=4")
void k(VmemRef<float, 8, 128> x) { (void)program_id<4>(); }
#elif defined(TUDA_NEG_HOST_INTRINSIC)
// Compiled with -DTUDA_HOST_COMPILE.
void host_fn(VmemRef<float, 8, 128> x) { (void)load(x); }
#elif defined(TUDA_NEG_KERNEL_NO_GRID)
TUDA_KERNEL("semantics=parallel") void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_KERNEL_UNKNOWN_KEY)
TUDA_KERNEL("grid=4", "blocks=8") void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_KERNEL_SEMANTICS)
TUDA_KERNEL("grid=4x2", "semantics=parallel") void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_KERNEL_INDEX_MAP)
TUDA_KERNEL("grid=4", "index_map=i,j") void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_KERNEL_SCRATCH)
TUDA_KERNEL("grid=4", "scratch=-1") void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_KERNEL_ALIAS)
TUDA_KERNEL("grid=4", "alias=0:0,1:0") void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_KERNEL_ALIAS_FORM)
TUDA_KERNEL("grid=4", "alias=0") void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_GLOBAL_ITEM)
TUDA_GLOBAL(tuda::grid<4>, int) void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_GLOBAL_LITERAL)
constexpr int kSteps = 4;
TUDA_GLOBAL(tuda::grid<kSteps>) void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_GLOBAL_ARITY)
TUDA_GLOBAL(tuda::grid<1, 2, 3, 4, 5>) void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_GLOBAL_NO_GRID)
TUDA_GLOBAL(tuda::semantics<tuda::parallel>) void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_GLOBAL_SEMANTICS)
TUDA_GLOBAL(tuda::grid<4, 2>, tuda::semantics<tuda::parallel>)
void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_GLOBAL_ALIAS)
TUDA_GLOBAL(tuda::grid<4>, tuda::alias<0, 0>, tuda::alias<1, 0>)
void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_GLOBAL_ZERO)
TUDA_GLOBAL(tuda::grid<0>) void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_KERNEL_OPERANDS)
TUDA_KERNEL("grid=4", "operands=bad") void k(VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_SCOPED_TYPE)
TUDA_KERNEL("grid=1")
void k(VmemRef<float, 8, 128> o) {
  run_scoped<Tile<float, 8, 128>>([&](Tile<float, 8, 128>) {});
  (void)o;
}
#elif defined(TUDA_NEG_SCOPED_RETURN)
TUDA_KERNEL("grid=1")
void k(VmemRef<float, 8, 128> o) {
  auto r = run_scoped<VmemRef<float, 8, 128>>(
      [&](VmemRef<float, 8, 128> t) { return t; });
  store(o, load(r));
}
#elif defined(TUDA_NEG_DMA_SHAPE)
TUDA_KERNEL("grid=1", "scratch=2")
void k(AnyRef<float, 32, 128> x, VmemRef<float, 8, 128> buf, DmaSem sem) {
  dma_start(x, buf, sem);
}
#elif defined(TUDA_NEG_REMOTE_DMA_SHAPE)
TUDA_GLOBAL(no_grid, scratch<2>)
void k(VmemRef<float, 16, 128> x, VmemRef<float, 8, 128> o,
       DmaSem send, DmaSem recv) {
  RemoteDma copy{x, o, send, recv, 0};
  copy.wait_send();
}
#elif defined(TUDA_NEG_REMOTE_DMA_HOST)
void host_fn(VmemRef<float, 8, 128> x, VmemRef<float, 8, 128> o,
             DmaSem send, DmaSem recv) {
  remote_dma_wait_recv(x, o, send, recv, 1);
}
#elif defined(TUDA_NEG_DMA_SEM)
TUDA_KERNEL("grid=1", "scratch=2")
void k(AnyRef<float, 8, 128> x, VmemRef<float, 8, 128> buf,
       DmaSemArray<2> sem) {
  dma_start(x, buf, sem);
}
#elif defined(TUDA_NEG_ZIP_DEPTH) || defined(TUDA_NEG_ZIP_GRID)
using Matrix = AnyRef<float, 16, 128>;
TUDA_GLOBAL(no_grid)
void k(Matrix x, Matrix y, Matrix o) {
#ifdef TUDA_NEG_ZIP_DEPTH
  emit_pipeline<2, 8, 2, 1>(x, y, o, [](auto a, auto b) { return a + b; });
#else
  emit_pipeline<2, 8, 4, 2>(x, y, o, [](auto a, auto b) { return a + b; });
#endif
}
#elif defined(TUDA_NEG_SLICE_RANK)
TUDA_KERNEL("grid=1")
void k(AnyRef<float, 32, 128> x) { (void)slice<8>(x, 0); }
#elif defined(TUDA_NEG_AT_RANK)
TUDA_KERNEL("grid=1")
void k(VmemRef<float, 8, 128> x) { (void)at(at(x, 0), 0); }
#elif defined(TUDA_NEG_PREFETCH_ATOM)
TUDA_KERNEL("grid=4", "prefetch=1", "index_map=p1[i],0")
void k(SmemRef<int, 4>, VmemRef<float, 8, 128>) {}
#elif defined(TUDA_NEG_SLOAD_VMEM)
TUDA_KERNEL("grid=1")
void k(VmemRef<float, 8, 128> x) { (void)sload(x, 0, 0); }
#elif defined(TUDA_NEG_LOAD_INDEX_COUNT)
TUDA_KERNEL("grid=1")
void k(VmemRef<float, 32, 128> x) { (void)load<8, 128>(x, 0); }
#elif defined(TUDA_NEG_WHOLE_BLOCK_ND)
TUDA_KERNEL("grid=1")
void k(VmemRef<float, 1, 2, 8, 128> x) { (void)load(x); }
#elif defined(TUDA_NEG_WINDOW_COUNT)
TUDA_KERNEL("grid=4")
void k(Window<VmemRef<float, 8, 128>, i> x) {}
#elif defined(TUDA_NEG_WINDOW_ATOM)
TUDA_KERNEL("grid=4")
void k(Window<VmemRef<float, 8, 128>, i, -1> x) {}
#elif defined(TUDA_NEG_WINDOW_ANY)
TUDA_KERNEL("grid=4")
void k(Window<AnyRef<float, 8, 128>, i, 0> x) {}
#elif defined(TUDA_NEG_WINDOW_SCOPED)
TUDA_KERNEL("grid=1")
void k(VmemRef<float, 8, 128> o) {
  run_scoped<Window<VmemRef<float, 8, 128>, i, 0>>([&](auto) {});
}
#elif defined(TUDA_NEG_TUNE_SET)
#define BQ 512
#define NQ 4
TUDA_TUNE_SET(NQ, 4096 / BQ);
#elif defined(TUDA_NEG_TUNE_REQUIRE)
#define BQ 768
TUDA_TUNE_REQUIRE(4096 % BQ == 0);
#elif defined(TUDA_NEG_TUNE_VALUES)
#define BQ 512
TUDA_TUNABLE(BQ, 256, 0.5);
#else
#error "no TUDA_NEG_* case selected"
#endif
