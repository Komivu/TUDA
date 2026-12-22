// Same signature as examples/vector_add, but stage both inputs explicitly.
// Run with test/tpu/smoke.sh on a single TPU.
#include <tuda/tuda.h>

using Matrix = tuda::AnyRef<float, 32, 128>;

TUDA_GLOBAL(tuda::no_grid)
void zip_add(Matrix x, Matrix y, Matrix out) {
  tuda::emit_pipeline<4, 8, 3, 2>(x, y, out, [](auto a, auto b) { return a + b; });
}
