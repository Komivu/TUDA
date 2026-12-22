// C = A @ B for A: 256x512 bf16, B: 512x256 bf16, C: 256x256 f32, tiled as
// 128x128 output blocks over a 2x2 grid. The full K extent (512) is one block,
// so each grid point does a single MXU matmul.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int TM = 128, TK = 512, TN = 128;

TUDA_GLOBAL(grid<2, 2>, semantics<parallel, parallel>)
void matmul_bf16(Window<VmemRef<bf16, TM, TK>, i, 0> a,
                 Window<VmemRef<bf16, TK, TN>, 0, j> b,
                 Window<VmemRef<float, TM, TN>, i, j> c) {
  c.store(matmul<TM, TK, TN>(a.load(), b.load()));
}
