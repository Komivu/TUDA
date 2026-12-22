// Bounded FIFO window over independent asynchronous submissions.
#pragma once

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <vector>

namespace tuda::runtime {

struct SteadyMicros {
  double operator()() const {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
};

// Never queue more than depth executions. Wait and release the oldest
// output before reusing its slot, including the partial final window.
// A thrown submit, Wait or check leaves the other executions to drain by RAII.
// `submit()` returns a move-only handle with Wait(); `check` sees each result
// in submission order. With Observe, samples measure host time from before
// submission to the return of Wait, not device time. That includes queueing
// and the submission of later runs while this one was already done.
template <bool Observe, typename Submit, typename Check, typename Now = SteadyMicros>
void RunWindow(int count, int depth, Submit submit, Check check, std::vector<double>* observed_us,
               Now now_us = {}) {
  if (count < 0 || depth <= 0) throw std::invalid_argument("invalid dispatch count or depth");
  if (!count) return;
  const int width = std::min(depth, count);
  std::vector<decltype(submit())> ring(width);
  std::vector<double> starts;
  if constexpr (Observe) {
    starts.resize(width);
    observed_us->reserve(observed_us->size() + count);
  }
  auto finish = [&](int slot) {
    auto out = ring[slot].Wait();
    if constexpr (Observe)
      observed_us->push_back(now_us() - starts[slot]);
    check(out);
  };
  int slot = 0;
  for (int i = 0; i < count; ++i) {
    if (i >= width) finish(slot);
    if constexpr (Observe) starts[slot] = now_us();
    ring[slot] = submit();
    if (++slot == width) slot = 0;
  }
  for (int i = 0; i < width; ++i) {
    finish(slot);
    if (++slot == width) slot = 0;
  }
}

}  // namespace tuda::runtime
