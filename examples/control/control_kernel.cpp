// Loops beyond counted for: while, break, continue.
//
//   while_acc     acc = sum of x over n = program_id + 2 iterations of a
//                 while loop, then doubled n times by a for loop whose bound
//                 is only known at run time (Pallas lax.while_loop and
//                 lax.fori_loop with a traced bound).
//   while_break   the same sum, written as `while (k < 8)` with a break once
//                 k reaches n (Pallas: a while_loop whose state carries the
//                 "broke" flag).
//   for_continue  x doubled in every iteration of a 4-step loop except the
//                 third, skipped with continue (Pallas: lax.cond in the body).
#include <tuda/tuda.h>

using namespace tuda;
using Rows = Window<VmemRef<float, 8, 128>, i, 0>;

TUDA_GLOBAL(grid<2>)
void while_acc(Rows x, Rows o) {
  int n = program_id<0>() + 2;
  int k = 0;
  auto acc = full<float, 8, 128>(0.0f);
  while (k < n) {
    k += 1;
    acc = acc + x.load();
  }
  for (int j = 0; j < n; ++j)
    acc = acc * 2.0f;
  o.store(acc);
}

TUDA_GLOBAL(grid<2>)
void while_break(Rows x, Rows o) {
  int n = program_id<0>() + 2;
  int k = 0;
  auto acc = full<float, 8, 128>(0.0f);
  while (k < 8) {
    acc = acc + x.load();
    k += 1;
    if (k == n)
      break;
  }
  o.store(acc);
}

TUDA_GLOBAL(grid<2>)
void for_continue(Rows x, Rows o) {
  auto a = x.load();
  for (int j = 0; j < 4; ++j) {
    if (j == 2)
      continue;
    a = a + a;
  }
  o.store(a);
}
