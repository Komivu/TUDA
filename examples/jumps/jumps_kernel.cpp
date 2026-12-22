// switch, goto and early return (Pallas has none of them; the reference
// kernels in test/difftest/pallas_kernels.py write the same control flow with
// lax.cond and flags carried through lax.while_loop).
//
//   switch_chain   one case per grid step, two labels sharing a body and a
//                  default: an if / else-if chain (nested lax.cond).
//   switch_fall    a case that falls through into the next one: `fall` and
//                  `done` flags.
//   goto_out       a forward goto out of a loop, past the code after it.
//   early_return   a return in a branch of the kernel, and a helper that
//                  returns its value from inside a loop.
#include <tuda/tuda.h>

using namespace tuda;
using Rows = Window<VmemRef<float, 8, 128>, i, 0>;
using T = Tile<float, 8, 128>;

TUDA_GLOBAL(grid<4>)
void switch_chain(Rows x, Rows o) {
  auto a = x.load();
  T r = a;
  switch (program_id<0>()) {
  case 0:
    r = a * 2.0f;
    break;
  case 1:
  case 2:
    r = a + 1.0f;
    break;
  default:
    r = a - 1.0f;
  }
  o.store(r);
}

TUDA_GLOBAL(grid<4>)
void switch_fall(Rows x, Rows o) {
  T r = x.load();
  switch (program_id<0>()) {
  case 0:
    r = r * 2.0f;
    [[fallthrough]];
  case 1:
    r = r + 1.0f;
    break;
  default:
    r = r - 1.0f;
  }
  o.store(r);
}

TUDA_GLOBAL(grid<4>)
void goto_out(Rows x, Rows o) {
  int n = program_id<0>() + 1;
  T a = x.load();
  for (int j = 0; j < 3; ++j) {
    if (j == n)
      goto done;
    a = a + a;
  }
  a = a * 3.0f;
done:
  o.store(a);
}

// Doubles `a` until it has been doubled n times (at most 4), returning early
// from inside the loop; never reaching n multiplies by 3 instead.
inline T double_n(T a, int n) {
  for (int j = 0; j < 4; ++j) {
    if (j == n)
      return a;
    a = a + a;
  }
  return a * 3.0f;
}

TUDA_GLOBAL(grid<4>)
void early_return(Rows x, Rows o) {
  T a = x.load();
  int g = program_id<0>();
  if (g == 0) {
    o.store(a);
    return;
  }
  o.store(double_n(a, g + 2));
}
