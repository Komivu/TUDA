// Softened gravitational acceleration of 8192 bodies, all pairs:
// a_i = sum_j m_j (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2). Rows of p: x, y, z, mass.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int N = 8192, BI = 256, BJ = 256; // bodies, targets and sources per block
constexpr float EPS2 = 1e-3f;

// The arrays have 4 rows; a block has at least 8, of which the last 4 are padding.
TUDA_GLOBAL(grid<32>, semantics<parallel>)
void nbody(Window<VmemRef<float, 8, N>, 0, 0> p, Window<VmemRef<float, 8, BI>, 0, i> a) {
  // Targets go down the rows of a BI x BJ tile, sources along its columns.
  int i0 = program_id<0>() * BI;
  auto target = [&](int row) {
    return broadcast_cols<BJ>(reshape<BI, 1>(p.load<1, BI>(row, i0)));
  };
  auto xi = target(0);
  auto yi = target(1);
  auto zi = target(2);

  auto ax = full<float, BI, 1>(0.0f);
  auto ay = full<float, BI, 1>(0.0f);
  auto az = full<float, BI, 1>(0.0f);
  for (int j0 = 0; j0 < N; j0 += BJ) {
    auto source = [&](int row) { return broadcast_rows<BI>(p.load<1, BJ>(row, j0)); };
    auto dx = source(0) - xi;
    auto dy = source(1) - yi;
    auto dz = source(2) - zi;
    auto r2 = dx * dx + dy * dy + dz * dz + EPS2;
    auto w = source(3) / (r2 * sqrt(r2));
    ax += row_sum_col<BI, BJ>(w * dx);
    ay += row_sum_col<BI, BJ>(w * dy);
    az += row_sum_col<BI, BJ>(w * dz);
  }
  a.store<1, BI>(reshape<1, BI>(ax), 0, 0);
  a.store<1, BI>(reshape<1, BI>(ay), 1, 0);
  a.store<1, BI>(reshape<1, BI>(az), 2, 0);
  a.store<1, BI>(full<float, 1, BI>(0.0f), 3, 0);
}
