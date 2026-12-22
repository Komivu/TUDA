// tuda-cc's header call functions: an unnamed operand, a name that clashes
// with the graph parameter, two results.
#include <tuda/tuda.h>

using T = tuda::VmemRef<float, 8, 128>;

TUDA_KERNEL("grid=none")
void two_out(T /*unused*/, T graph, T sum, T diff) {
  tuda::store(sum, tuda::load(graph) + tuda::load(graph));
  tuda::store(diff, tuda::load(graph) - tuda::load(graph));
}
