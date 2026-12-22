// Record the exact submission and completion sequence, not a timing threshold.
#include "dispatch.h"

#include <utility>

#include "../../runtime/test/test_harness.h"

namespace {

struct Trace {
  std::vector<int> actions;  // +id submits, -id waits
  int submitted = 0;
};

struct Ticket {
  Trace* trace = nullptr;
  int id = 0;

  Ticket() = default;
  explicit Ticket(Trace& t) : trace(&t), id(++t.submitted) { trace->actions.push_back(id); }
  Ticket(const Ticket&) = delete;
  Ticket& operator=(Ticket&& other) noexcept {
    EXPECT_TRUE(!trace);
    trace = std::exchange(other.trace, nullptr);
    id = other.id;
    return *this;
  }
  ~Ticket() {
    if (trace) Wait();
  }
  int Wait() {
    if (!trace) throw std::logic_error("empty ticket");
    trace->actions.push_back(-id);
    trace = nullptr;
    return id;
  }
};

template <bool Sample>
void CheckWindow(int count, int depth, const std::vector<int>& actions) {
  Trace trace;
  int checked = 0;
  std::vector<double> samples{42};
  tuda::bench::detail::RunWindow<Sample>(
      count, depth, [&] { return Ticket(trace); },
      [&](int id) { EXPECT_EQ(id, ++checked); }, Sample ? &samples : nullptr);
  EXPECT_EQ(checked, count);
  EXPECT_EQ(trace.actions, actions);
  EXPECT_EQ(samples.size(), size_t(Sample ? count + 1 : 1));
  EXPECT_EQ(samples.front(), 42);
  for (double x : samples) EXPECT_TRUE(std::isfinite(x) && x >= 0);
}

TEST(WindowRefillsOldestAndDrainsInOrder) {
  // A group implementation would wait for #2 and #3 before submitting #4.
  const std::vector<int> expected{1, 2, 3, -1, 4, -2, 5, -3, 6, -4, 7, -5, -6, -7};
  CheckWindow<false>(7, 3, expected);
  CheckWindow<true>(7, 3, expected);
  CheckWindow<false>(0, 2, {});
  CheckWindow<true>(2, 4, {1, 2, -1, -2});
  CheckWindow<false>(3, 1, {1, -1, 2, -2, 3, -3});
  CheckWindow<false>(4, 2, {1, 2, -1, 3, -2, 4, -3, -4});
}

TEST(WindowStopsAndDrainsOnValidationError) {
  Trace trace;
  bool threw = false;
  try {
    tuda::bench::detail::RunWindow<false>(
        10, 2, [&] { return Ticket(trace); },
        [](int id) {
          if (id == 2) throw std::runtime_error("incorrect output");
        }, nullptr);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
  EXPECT_EQ(trace.actions, (std::vector<int>{1, 2, -1, 3, -2, -3}));
}

TEST(WindowRejectsInvalidBounds) {
  for (auto [count, depth] : {std::pair{-1, 3}, std::pair{4, 0}, std::pair{1, -2}}) {
    bool threw = false;
    try {
      CheckWindow<false>(count, depth, {});
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    EXPECT_TRUE(threw);
  }
}

TEST(DenseInputsMatchPython) {
  // The same digests are pinned for host_inputs in test_tune_dispatch.py.
  const std::vector<std::pair<std::string, std::vector<std::string>>> expected = {
      {"walk", {"ba4b8813a6c92825", "9f1ea94254752825", "fe050612d7327c25"}},
      {"mixed", {"29b8a304ada8b01f", "ce112b513237e21d", "8ca4a68effff2d88"}},
      {"periodic", {"5ed07ec576fb830d", "7e73713ae1b394da", "df2601c14883ad34"}}};
  for (const auto& [pattern, digests] : expected)
    for (int tensor = 0; tensor < 3; ++tensor)
      EXPECT_STREQ(tuda::bench::Fingerprint(tuda::bench::DenseInput(tensor, {1, 2, 256, 128}, pattern)),
                   digests[size_t(tensor)]);
  bool threw = false;
  try {
    tuda::bench::DenseInput(0, {1, 2, 256, 128}, "other");
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT_TRUE(threw);
}

}  // namespace

TUDA_TEST_MAIN()
