// A small tunable kernel for the tuda-tune tests: z = x + y over ADD_M x 128
// f32, in blocks of ADD_BM rows (grid = ADD_M / ADD_BM; with -DADD_DYN=1 the
// block count is a run-time extent, a leading s32[] operand).
#include <tuda/tuda.h>

#ifndef ADD_M
#define ADD_M 64
#endif
#ifndef ADD_BM
#define ADD_BM 8
#endif
#ifndef ADD_NB
#define ADD_NB 8
#endif

TUDA_TUNABLE(ADD_BM, 8, 16, 24, 32, 64);
TUDA_TUNE_REQUIRE(ADD_M % ADD_BM == 0);
TUDA_TUNE_SET(ADD_NB, ADD_M / ADD_BM);

#define ADD_STR2(x) #x
#define ADD_STR(x) ADD_STR2(x)

using Rows = tuda::Window<tuda::VmemRef<float, ADD_BM, 128>, tuda::i, 0>;

#if ADD_DYN
TUDA_KERNEL("grid=?", "semantics=parallel")
#else
TUDA_KERNEL("grid=" ADD_STR(ADD_NB), "semantics=parallel")
#endif
void tune_add(Rows x, Rows y, Rows z) {
  tuda::store(z, tuda::load(x) + tuda::load(y));
}
