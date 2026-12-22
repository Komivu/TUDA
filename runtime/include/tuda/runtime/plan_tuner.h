// Measures several plans for one program on the attached device and picks one.
//
// All candidates live in one process, use the same input buffers and pinned
// weights, and take turns in every round. Each round is compared to the
// baseline in the same round, so drift of the host or device between rounds
// does not decide the result. The choice is frozen before fresh rounds
// measure it again. Nothing is stored: the caller decides what to do with it.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "tuda/runtime/plan_executor.h"

namespace tuda::plan {

struct Candidate {
  std::string name;
  Plan plan;
  int window = 1;  // independent runs of the whole program in flight
};

// Group sizes that divide the longest run of groupable stages, each with 1, 2,
// 4, ... dispatches in flight up to max_inflight. Plans whose queue holds a
// whole run also come with 1, 2, 4, ... independent runs up to max_window;
// with a shorter queue the host would run them one after the other anyway.
//
// Simpler plans come first (see TuneOptions::tolerance): fewer stages in flight
// (segment size x inflight x window), which is roughly what a plan costs in
// device memory and latency, then smaller groups, which compile less. The very
// first one dispatches single stages and blocks after each.
// If the plan streams weights, all of them also come with 2, 4, ... units
// prefetched up to max_prefetch, each extra one ranked as a stage in flight.
std::vector<Candidate> EnumeratePlans(const Program& program, int resident_units = -1,
                                      int max_inflight = 1, int max_window = 1, int max_prefetch = 1);

struct TuneOptions {
  int warmup = 2;          // runs per candidate before each phase
  int iters = 8;           // runs per candidate and round
  int rounds = 8;          // search rounds
  int holdout_rounds = 8;  // fresh rounds after the choice is frozen
  // Take the first candidate within this fraction of the fastest one, but only
  // leave the baseline for one that beats it by as much. Timing noise otherwise
  // favors deep queues that only add latency and memory.
  double tolerance = 0.05;
  double max_p95_us = 0;  // reject candidates with a higher Trial::p95_us; 0 = off
  // Per output, how many leading bytes must match the baseline; empty = all.
  // Kernels may leave rows past the live length of a padded bucket unwritten.
  // Those hold whatever was in device memory, which depends on the plan.
  std::vector<size_t> valid_bytes;
  ExecutorOptions executor;
  std::function<double()> now_us;  // clock in microseconds; default: steady_clock
};

struct Trial {
  std::string name;
  int dispatches = 0;           // per run
  int inflight = 1, prefetch = 1, window = 1;
  double compile_ms = 0;        // modules this candidate was the first to need
  std::vector<double> round_us;  // elapsed time / runs, per round
  double median_us = 0;
  double p95_us = 0;    // latency of one run as RunWindow observes it
  double relative = 0;  // median over rounds of time / baseline time
  std::string error;    // why it was not eligible, or empty
};

// Positions of n candidates in one round: the start rotates every two rounds and
// odd rounds are the reverse of the round before, so that linear drift cancels.
std::vector<int> RoundOrder(int round, int n);

// Indices of the fastest eligible trial and of the choice described at
// TuneOptions::tolerance. Both are 0, the baseline, if no trial is eligible.
struct Choice {
  int fastest = 0, selected = 0;
};
Choice Choose(const std::vector<Trial>& search, double tolerance);

struct TuneResult {
  std::vector<Trial> search;   // one per candidate, in order
  std::vector<Trial> holdout;  // baseline, then selected and fastest if different
  Choice choice;               // indices into search
  // In the fresh rounds the selected plan was also faster than the baseline and
  // within max_p95_us.
  bool confirmed = false;
  std::vector<std::vector<uint8_t>> reference;  // outputs of the baseline
  std::string ToJson() const;
};

// candidates[0] is the baseline. Candidates must reproduce its outputs byte
// for byte (within TuneOptions::valid_bytes). One that does not, or that fails to compile or run (for example
// out of memory), is reported in Trial::error and not selected.
TuneResult Tune(const pjrt::Client& client, const Program& program,
                const std::vector<Candidate>& candidates,
                const std::vector<const pjrt::Buffer*>& inputs, WeightStore* weights = nullptr,
                const TuneOptions& options = {});

}  // namespace tuda::plan
