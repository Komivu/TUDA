// Causal flash attention, f32: q (2, 2, 256, 128), k and v (2, 2, 512, 128),
// grid 2x2x2x4, as flash_attention_kernel.cpp with causal=True. The k and v
// operands take their block index from fa::causal_kv_map, a C++ function
// (tuda::Window<Ref, &fn>). The body is in flash_attention.h.
#include "flash_attention.h"

using namespace fa;

TUDA_GLOBAL(grid<2, 2, 2, 4>,
            semantics<parallel, parallel, parallel, arbitrary>, scratch<3>)
void _flash_attention_kernel(QBlock<float> q, CausalKVBlock<float> k,
                             CausalKVBlock<float> v, QBlock<float> o, Stat m,
                             Stat l, Acc acc) {
  fa::flash_attention<float, 4, true>(q, k, v, o, m, l, acc);
}
