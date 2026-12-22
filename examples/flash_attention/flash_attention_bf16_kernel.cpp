// Flash attention, bf16 inputs and output (f32 softmax state and MXU
// accumulation): q (2, 2, 256, 128), k and v (2, 2, 512, 128), so the
// grid is 2x2x2x4. The body is in flash_attention.h.
//
// The kernel keeps the name Pallas gives its kernel function, so that the two
// Mosaic modules compare as they are (test/difftest).
#include "flash_attention.h"

using namespace fa;

TUDA_GLOBAL(grid<2, 2, 2, 4>,
            semantics<parallel, parallel, parallel, arbitrary>, scratch<3>)
void _flash_attention_kernel(QBlock<bf16> q, KVBlock<bf16> k,
                             KVBlock<bf16> v, QBlock<bf16> o, Stat m,
                             Stat l, Acc acc) {
  fa::flash_attention<bf16, 4>(q, k, v, o, m, l, acc);
}
