#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tuda/runtime/pjrt.h"
#include "tuda/runtime/window.h"

namespace tuda::bench {

inline double Median(std::vector<double> samples) {
  if (samples.empty()) return 0;
  std::sort(samples.begin(), samples.end());
  return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) / 2;
}

// One sample is the elapsed time of a complete submit + drain group divided
// by its size, not individual request latency when depth > 1. Round means
// are weighted by the number of invocations, including a short final group.
struct DispatchStats {
  double total_us = 0;
  std::vector<double> samples_us;
  std::vector<double> round_us_per_call;

  template <typename Run>
  void Measure(int warmup, int iters, int rounds, int depth, int calls, Run run) {
    auto groups = [&](int count, bool record) {
      double elapsed = 0;
      while (count > 0) {
        int n = std::min(depth, count);
        auto start = std::chrono::steady_clock::now();
        run(n);
        auto stop = std::chrono::steady_clock::now();
        if (record) {
          double us = std::chrono::duration<double, std::micro>(stop - start).count();
          elapsed += us;
          samples_us.push_back(us / n);
        }
        count -= n;
      }
      return elapsed;
    };
    groups(warmup, false);
    for (int r = 0; r < rounds && iters; ++r) {
      double us = groups(iters, true);
      total_us += us;
      round_us_per_call.push_back(us / iters / calls);
    }
  }

  void Print(std::ostream& out, int iters, int rounds) {
    std::sort(samples_us.begin(), samples_us.end());
    double n = double(iters) * rounds;
    out << ", \"sample_count\": " << samples_us.size()
        << ", \"min_ms\": " << (samples_us.empty() ? 0 : samples_us.front() / 1000)
        << ", \"median_ms\": " << Median(samples_us) / 1000
        << ", \"p95_ms\": " << (samples_us.empty() ? 0 :
                          samples_us[size_t(std::ceil(0.95 * samples_us.size())) - 1] / 1000)
        << ", \"mean_ms\": " << (n ? total_us / n / 1000 : 0)
        << ", \"invocations_per_second\": " << (total_us ? n * 1e6 / total_us : 0)
        << ", \"median_round_us_per_call\": " << Median(round_us_per_call)
        << ", \"round_us_per_call\": [";
    for (size_t i = 0; i < round_us_per_call.size(); ++i)
      out << (i ? ", " : "") << round_us_per_call[i];
    out << "]";
  }
};

namespace detail {
using Clock = std::chrono::steady_clock;
using runtime::RunWindow;

struct Discard {
  void operator()(const std::vector<pjrt::Buffer>&) const {}
};
}  // namespace detail

// Independent requests with read-only inputs only. Optional samples measure
// host time from before submission to the return of Wait (including queueing),
// not device time. Leave sampling and checks off for raw throughput; run
// validation separately with a callback that sees every result in FIFO order.
template <typename OnResult = detail::Discard>
void ExecuteWindow(const pjrt::Executable& exe, const std::vector<const pjrt::Buffer*>& args,
                   int count, int depth, std::vector<double>* observed_us = nullptr,
                   OnResult check = {}) {
  auto submit = [&] { return exe.ExecuteAsync(args); };
  if (observed_us) detail::RunWindow<true>(count, depth, submit, check, observed_us);
  else detail::RunWindow<false>(count, depth, submit, check, nullptr);
}

// Retain all outputs until the group has drained, like bench_dispatch.py.
// Called with read-only inputs; donated input buffers require serialization.
inline std::vector<std::vector<pjrt::Buffer>> ExecuteGroup(
    const pjrt::Executable& exe, const std::vector<const pjrt::Buffer*>& args, int count,
    std::vector<double>* observed_us = nullptr) {
  if (count < 0) throw std::invalid_argument("negative dispatch count");
  using detail::Clock;
  std::vector<pjrt::Execution> pending;
  std::vector<std::vector<pjrt::Buffer>> results;
  pending.reserve(count);
  results.reserve(count);
  std::vector<Clock::time_point> starts;
  if (observed_us) {
    starts.resize(count);
    observed_us->reserve(observed_us->size() + count);
  }
  for (int i = 0; i < count; ++i) {
    if (observed_us) starts[i] = Clock::now();
    pending.push_back(exe.ExecuteAsync(args));
  }
  for (int i = 0; i < count; ++i) {
    results.push_back(pending[i].Wait());
    if (observed_us)
      observed_us->push_back(std::chrono::duration<double, std::micro>(
          Clock::now() - starts[i]).count());
  }
  return results;
}

// Deterministic BF16 words for Q, K, V (tensor 0, 1, 2) of shape [B, H, S, 128],
// identical to host_inputs in bench_dispatch.py.
//   walk      K rows are nearly orthogonal sign vectors and V[i] = K[i + 1], so
//             each call of Q <- attention(Q, K, V) moves one row further. A
//             missing call or a swapped operand gives a different result.
//   mixed     Small mixed values. One call exercises a soft softmax, but a
//             chain settles near mean(V) and cannot count its calls.
//   periodic  The period-31 cancellation stress case.
inline std::vector<uint16_t> DenseInput(int tensor, const std::vector<int64_t>& dims,
                                        const std::string& pattern) {
  if (dims.size() != 4 || dims[3] != 128) throw std::invalid_argument("expected [B,H,S,128]");
  const size_t rows = size_t(dims[2]), count = size_t(dims[0] * dims[1]) * rows * 128;
  std::vector<uint16_t> words(count);
  for (size_t j = 0; j < count; ++j) {
    float value;
    if (pattern == "walk") {
      const size_t row = j / 128 % rows;
      const size_t from = (row + (tensor == 0 ? 17 : tensor == 2 ? 1 : 0)) % rows;
      uint32_t x = uint32_t(j + (from - row) * 128) * 0x9e3779b9u;
      x ^= x >> 16;
      x *= 0x85ebca6bu;
      x ^= x >> 13;
      x *= 0xc2b2ae35u;
      x ^= x >> 16;
      value = x & 1 ? 1.0625f : -1.0625f;
    } else if (pattern == "mixed") {
      uint32_t x = uint32_t(3 * j + size_t(tensor) + 1) * 0x9e3779b9u;
      x ^= x >> 16;
      value = float(int(x % 31) - 15) / 16;
    } else if (pattern == "periodic") {
      value = float(int(((3 + 2 * size_t(tensor)) * (j % 31) + 7 * size_t(tensor)) % 31) - 15) / 16;
    } else {
      throw std::invalid_argument("--input-pattern must be walk, mixed or periodic");
    }
    uint32_t bits;  // every value is exact in BF16
    std::memcpy(&bits, &value, sizeof bits);
    words[j] = uint16_t(bits >> 16);
  }
  return words;
}

// Not a correctness oracle: also compare against NumPy via bench_dispatch.py.
// Use little-endian BF16 word order for an identical cross-language digest.
inline std::string Fingerprint(const std::vector<uint16_t>& words) {
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (uint16_t word : words) {
    if ((word & 0x7f80) == 0x7f80) throw std::runtime_error("non-finite attention output");
    for (unsigned shift : {0, 8})
      hash = (hash ^ ((word >> shift) & 255)) * 0x100000001b3ULL;
  }
  std::ostringstream out;
  out << std::hex << std::setfill('0') << std::setw(16) << hash;
  return out.str();
}

}  // namespace tuda::bench
