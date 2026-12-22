// goto loops, gotos into nested blocks, jumps out of run_scoped bodies and
// several early returns (see gotos.mlir).
#include <tuda/tuda.h>
using namespace tuda;
using F = Tile<float, 8, 128>;
using Ref = VmemRef<float, 8, 128>;

TUDA_KERNEL("grid=4", "index_map=0,0;0,0")
void goto_back(Ref x, Ref o) {
  F a = load(x);
  int i = 0;
again:
  a = a + a;
  i += 1;
  if (i < 3)
    goto again;
  store(o, a);
}

TUDA_KERNEL("grid=4", "index_map=0,0;0,0")
void goto_into(Ref x, Ref o) {
  F a = load(x);
  if (program_id<0>() == 0)
    goto inside;
  a = a + a;
  if (program_id<0>() == 1) {
  inside:
    a = a * a;
  }
  store(o, a);
}

// Entering a loop body skips the loop's first test; the continue at the
// label still belongs to the user's loop, not to the one the sideways goto
// makes.
TUDA_KERNEL("grid=4", "index_map=0,0;0,0")
void goto_into_loop(Ref x, Ref o) {
  F a = load(x);
  int i = 0, n = 0;
  if (program_id<0>() == 0)
    goto mid;
  while (i < 2) {
    ++i;
    if (program_id<0>() == 3) {
    mid:
      if (n < 1) continue;
    } else {
      if (n < 2) { ++n; goto mid; }
    }
    a = a * a;
  }
  store(o, a);
}

TUDA_KERNEL("grid=4", "index_map=0,0;0,0")
void two_returns(Ref x, Ref o) {
  F a = load(x);
  store(o, a);
  if (program_id<0>() == 0)
    return;
  if (program_id<0>() == 1)
    return;
  store(o, a + a);
}

TUDA_KERNEL("grid=4", "index_map=0,0;0,0")
void scoped_break(Ref x, Ref o) {
  F a = load(x);
  for (int i = 0; i < 3; ++i) {
    Ref t = intrin::scoped_alloc<Ref>();
    store(t, a + a);
    if (i >= program_id<0>())
      break;
    a = load(t);
  }
  store(o, a);
}

TUDA_KERNEL("grid=4", "index_map=0,0;0,0")
void scoped_return(Ref x, Ref o) {
  F a = load(x);
  {
    Ref t = intrin::scoped_alloc<Ref>();
    store(t, a + a);
    if (program_id<0>() == 2) {
      store(o, a);
      return;
    }
    a = load(t);
  }
  store(o, a);
}

// Back into the middle of an if from a loop inside run_scoped: the tanh
// before the label must not run on the way back in.
TUDA_KERNEL("grid=1", "index_map=0,0;0,0")
void goto_back_into_if(Ref x, Ref o) {
  F a = load(x);
  F b = load(x);
  int n = program_id<0>(), c = 0;
  if (n == 5) {
    a = tanh(tanh(a));
  again:
    store(o, b);
  }
  {
    Ref t = intrin::scoped_alloc<Ref>();
    store(t, a);
    int w = 0;
    while (w < 2) {
      ++w;
      if (c < 2) {
        ++c;
        goto again;
      }
    }
    a = a + load(t);
  }
  store(o, a + b);
}

// Gotos that cross each other: into a while, back into an if, and back into
// the tail of an outer if.
TUDA_KERNEL("grid=4", "index_map=0,0;0,0")
void goto_cross(Ref x, Ref o) {
  F a = load(x);
  int n = program_id<0>();
  int c = 0, d = 0, w = 0;
  if (n == 1)
    goto in_loop;
  if (n < 0) {
    if (n < 3) {
    in_if:;
      a = a + a;
    }
    while (w < 2) {
    in_loop:;
      ++w;
    }
    if (c < 1) {
      ++c;
      goto in_if;
    }
  tail:;
    a = a * a;
  }
  if (d < 3) {
    ++d;
    goto tail;
  }
  store(o, a);
}
