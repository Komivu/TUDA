// Loops other than counted for (see loops.mlir).
#include <tuda/tuda.h>
using namespace tuda;
using F = Tile<float, 8, 128>;
using B = VmemRef<float, 8, 128>;

// do { a = a + a; k += 1; } while (k < n): the body runs before the test.
TUDA_KERNEL("grid=2", "index_map=0,0;0,0")
void do_while(B x, B o) {
  F a = load(x);
  int n = program_id<0>();
  int k = 0;
  do {
    a = a + a;
    k += 1;
  } while (k < n);
  store(o, a);
}

// The induction variable is also written in the body: not a counted loop,
// so it becomes an scf.while carrying i.
TUDA_KERNEL("grid=1", "index_map=0,0;0,0")
void iv_written(B x, B o) {
  F a = load(x);
  for (int i = 0; i < 8; i += 1) {
    a = a + a;
    i += 1;
  }
  store(o, a);
}

// break in a for loop (-> scf.while with the flag in its condition) and
// while (true).
TUDA_KERNEL("grid=1", "index_map=0,0;0,0")
void for_break(B x, B o) {
  F a = load(x);
  for (int i = 0; i < 3; i += 1) {
    if (program_id<0>() == i)
      break;
    a = a + a;
  }
  int k = 0;
  while (true) {
    a = a * a;
    if (++k == 4)
      break;
  }
  store(o, a);
}

// continue in the outer loop, break in the inner one: each jump belongs to
// its nearest loop.
TUDA_KERNEL("grid=1", "index_map=0,0;0,0")
void nested(B x, B o) {
  F a = load(x);
  for (int i = 0; i < 4; ++i) {
    if (i == 1)
      continue;
    int k = 0;
    while (k < 4) {
      if (k == i)
        break;
      a = a + a;
      k += 1;
    }
    a = a * a;
  }
  store(o, a);
}
