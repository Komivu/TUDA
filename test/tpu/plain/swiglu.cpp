// SwiGLU, (silu(x @ w1) * (x @ w2)) @ w3 in bf16: x (4096, 1024), hidden width
// 4096. Grid (row block, hidden block); acc sums over the hidden blocks in f32.
#include <tuda/ops/ops.h>
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 512, BH = 512, D = 1024;

using Rows = Window<VmemRef<bf16, BM, D>, i, 0>;

TUDA_GLOBAL(grid<8, 8>, semantics<parallel, arbitrary>, scratch<1>)
void swiglu(Rows x, Window<VmemRef<bf16, D, BH>, 0, j> w1,
            Window<VmemRef<bf16, D, BH>, 0, j> w2,
            Window<VmemRef<bf16, BH, D>, j, 0> w3, Rows o,
            VmemRef<float, BM, D> acc) {
  if (program_id<1>() == 0)
    acc.store(full<float, BM, D>(0.0f));

  auto xv = x.load();
  auto gate = matmul<BM, D, BH>(xv, w1.load());
  auto up = matmul<BM, D, BH>(xv, w2.load());
  auto h = astype<bf16>(ops::swiglu(gate, up));
  acc.store(acc.load() + matmul<BM, BH, D>(h, w3.load()));

  if (program_id<1>() == num_programs<1>() - 1)
    o.store(astype<bf16>(acc.load()));
}
