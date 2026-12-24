// Attention, softmax(q k^T / sqrt(d)) v per head: q, k, v bf16 (8, 2048, 128).
// Grid (head, block of 256 queries); a step sees all 2048 keys of its head.
#include <cmath>
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BQ = 256, K = 2048, D = 128;

using QBlock = Window<VmemRef<bf16, 1, BQ, D>, i, j, 0>;
using KVBlock = Window<VmemRef<bf16, 1, K, D>, i, 0, 0>;

TUDA_GLOBAL(grid<8, 8>, semantics<parallel, parallel>)
void attention(QBlock q, KVBlock k, KVBlock v, QBlock o) {
  auto s = matmul_nt<BQ, D, K>(q.load(), k.load()) / std::sqrt(float(D));
  auto e = tuda::exp(s - row_max<BQ, K>(s));
  auto p = e / row_sum<BQ, K>(e);
  o.store(astype<bf16>(matmul<BQ, K, D>(astype<bf16>(p), v.load())));
}
