// rope.cpp with one step per head instead of eight. The cos and sin blocks are
// then the same in every step and copied once; with eight steps per head they
// change, and are copied, in every step. Same math, same bits.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 4096, D = 128, H = D / 2;

using XBlock = Window<VmemRef<float, 1, BM, D>, i, 0, 0>;
// A VMEM block is a multiple of 128 wide: the tables fill the first H columns.
using Table = Window<VmemRef<float, BM, 128>, 0, 0>;

TUDA_GLOBAL(grid<16>, semantics<parallel>)
void rope(XBlock x, Table cos, Table sin, XBlock o) {
  auto v = x.load();
  auto x1 = extract<0, 0, BM, H>(v);
  auto x2 = extract<0, H, BM, H>(v);
  auto c = cos.load<BM, H>(0, 0);
  auto s = sin.load<BM, H>(0, 0);
  o.store(concatenate<1, BM, D>(x1 * c - x2 * s, x2 * c + x1 * s));
}
