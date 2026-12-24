// One Adam step with bias correction (step 10): p, g, m, v f32 (16384, 1024)
// -> new p, m, v, in blocks of 128 rows.
#include <tuda/tuda.h>

using namespace tuda;

constexpr int BM = 128, N = 1024;

constexpr float kLr = 1e-3f, kEps = 1e-8f;
// double, so that 1 - beta is rounded once: 1.0f - 0.999f is off by 1.3e-5.
constexpr double kB1 = 0.9, kB2 = 0.999;
constexpr int kStep = 10;

// 1 - beta^step
constexpr float bias_correction(double beta, int step) {
  double p = 1.0;
  for (int n = 0; n < step; ++n)
    p *= beta;
  return static_cast<float>(1.0 - p);
}
constexpr float kCorr1 = bias_correction(kB1, kStep);
constexpr float kCorr2 = bias_correction(kB2, kStep);

using Rows = Window<VmemRef<float, BM, N>, i, 0>;

TUDA_GLOBAL(grid<128>, semantics<parallel>)
void adam(Rows p, Rows g, Rows m, Rows v, Rows new_p, Rows new_m, Rows new_v) {
  auto grad = g.load();
  auto m1 = float(kB1) * m.load() + float(1 - kB1) * grad;
  auto v1 = float(kB2) * v.load() + float(1 - kB2) * grad * grad;
  auto m_hat = m1 / kCorr1;
  auto v_hat = v1 / kCorr2;
  new_p.store(p.load() - kLr * m_hat / (tuda::sqrt(v_hat) + kEps));
  new_m.store(m1);
  new_v.store(v1);
}
