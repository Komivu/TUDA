// Flash attention with segment ids (the op's segment_ids argument), f32: q
// (2, 2, 256, 128), k and v (2, 2, 512, 128), q ids (2, 256) and kv ids
// (2, 512), which the op broadcasts to (2, 256, 128) and (2, 8, 512) before
// the kernel. Grid 2x2x2x4. The body is in flash_attention.h.
#include "flash_attention.h"

using namespace fa;

TUDA_GLOBAL(grid<2, 2, 2, 4>,
            semantics<parallel, parallel, parallel, arbitrary>, scratch<3>)
void _flash_attention_kernel(QBlock<float> q, KVBlock<float> k,
                             KVBlock<float> v, QSegBlock q_seg,
                             KVSegBlock kv_seg, QBlock<float> o, Stat m,
                             Stat l, Acc acc) {
  fa::flash_attention<float, 4>(q, k, v, o, m, l, acc, q_seg, kv_seg);
}
