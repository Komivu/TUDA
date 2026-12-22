// Flash attention with an attention bias (the op's ab argument), f32: q
// (2, 2, 256, 128), k and v (2, 2, 512, 128), ab (2, 2, 256, 512), grid
// 2x2x2x4. The body is in flash_attention.h.
#include "flash_attention.h"

using namespace fa;

TUDA_GLOBAL(grid<2, 2, 2, 4>,
            semantics<parallel, parallel, parallel, arbitrary>, scratch<3>)
void _flash_attention_kernel(QBlock<float> q, KVBlock<float> k,
                             KVBlock<float> v, BiasBlock ab, QBlock<float> o,
                             Stat m, Stat l, Acc acc) {
  fa::flash_attention<float, 4>(q, k, v, o, m, l, acc, ab);
}
