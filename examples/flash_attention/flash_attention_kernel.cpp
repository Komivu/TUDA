// Flash attention, f32: q (2, 2, 256, 128), k and v (2, 2, 512, 128), so the
// grid is 2x2x2x4. The body is in flash_attention.h.
//
// The kernel keeps the name Pallas gives its kernel function, so that the two
// Mosaic modules compare as they are (test/difftest).
#include "flash_attention.h"

using namespace fa;

TUDA_GLOBAL(grid<2, 2, 2, 4>,
            semantics<parallel, parallel, parallel, arbitrary>, scratch<3>)
void _flash_attention_kernel(QBlock<float> q, KVBlock<float> k,
                             KVBlock<float> v, QBlock<float> o, Stat m,
                             Stat l, Acc acc) {
  fa::flash_attention<float, 4>(q, k, v, o, m, l, acc);
}
