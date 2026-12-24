// Both row counts divide the sublane tile. Only the f32 row fills a
// whole 32-bit word: libtpu rejects a partial array of two-row i8 blocks.
#include <tuda/tuda.h>

using namespace tuda;
using Row = Window<VmemRef<float, 1, 256>, i, 0>;
using Pair = Window<VmemRef<int8_t, 1, 2, 256>, i, j, 0>;

TUDA_GLOBAL(grid<32>, semantics<parallel>)
void copy_row(Row x, Row o) { o.store(x.load()); }

TUDA_GLOBAL(grid<2, 16>, semantics<parallel, parallel>)
void copy_pair(Pair x, Pair o) { o.store(x.load()); }
