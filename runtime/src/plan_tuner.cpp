#include "tuda/runtime/plan_tuner.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "tuda/runtime/window.h"

namespace tuda::plan {
namespace {

double Median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
}

double P95(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[size_t(std::ceil(0.95 * double(v.size()))) - 1];
}

std::string JsonString(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    // Plugin messages may hold anything; keep the report valid ASCII JSON.
    const auto u = (unsigned char)c;
    out += u < 0x20 ? ' ' : u >= 0x7f ? '?' : c;
  }
  return out + "\"";
}

std::string JsonNumber(double v) {
  if (!std::isfinite(v)) return "null";
  std::ostringstream out;
  out << v;
  return out.str();
}

// Empty if the outputs agree, else where they do not.
std::string Difference(const std::vector<std::vector<uint8_t>>& want,
                       const std::vector<std::vector<uint8_t>>& got, const std::vector<size_t>& valid_bytes) {
  for (size_t i = 0; i < want.size(); ++i) {
    if (got.at(i).size() != want[i].size()) return "output " + std::to_string(i) + " has another size";
    const size_t n = valid_bytes.empty() ? want[i].size() : std::min(want[i].size(), valid_bytes[i]);
    size_t count = 0, first = 0;
    for (size_t b = 0; b < n; ++b)
      if (want[i][b] != got[i][b] && count++ == 0) first = b;
    if (count)
      return "output " + std::to_string(i) + " differs from the baseline in " + std::to_string(count) +
             " of " + std::to_string(n) + " bytes, first at " + std::to_string(first);
  }
  return "";
}

struct Runner {
  const Candidate* candidate = nullptr;
  std::unique_ptr<Executor> executor;
  Trial trial;
  std::vector<double> latency_us;
};

// Fills the timing fields of every runner; the first one is the baseline.
void Measure(std::vector<Runner*> runners, const std::vector<const pjrt::Buffer*>& inputs, int rounds,
             const TuneOptions& options) {
  const std::function<double()> now = options.now_us ? options.now_us : runtime::SteadyMicros();
  auto run = [&](Runner& r, int count) {
    runtime::RunWindow<true>(count, r.candidate->window, [&] { return r.executor->Submit(inputs); },
                             [](const std::vector<pjrt::Buffer>&) {}, &r.latency_us, now);
  };
  auto guarded = [](Runner& r, auto&& body) {
    try {
      body();
    } catch (const std::exception& e) {
      r.trial.error = e.what();
    }
  };
  for (Runner* r : runners)
    guarded(*r, [&] {
      run(*r, options.warmup);
      r->latency_us.clear();
    });
  for (int round = 0; round < rounds; ++round) {
    for (int i : RoundOrder(round, int(runners.size()))) {
      Runner& r = *runners[size_t(i)];
      if (!r.trial.error.empty()) continue;
      guarded(r, [&] {
        const double start = now();
        run(r, options.iters);
        r.trial.round_us.push_back((now() - start) / options.iters);
      });
    }
  }
  const std::vector<double>& base = runners.front()->trial.round_us;
  if (!runners.front()->trial.error.empty())
    throw std::runtime_error("tuda plan: baseline failed: " + runners.front()->trial.error);
  for (Runner* r : runners) {
    r->trial.median_us = Median(r->trial.round_us);
    r->trial.p95_us = P95(r->latency_us);
    if (!r->trial.error.empty()) continue;
    std::vector<double> relative;
    for (size_t i = 0; i < base.size(); ++i) relative.push_back(r->trial.round_us[i] / base[i]);
    r->trial.relative = Median(relative);
    if (options.max_p95_us > 0 && r->trial.p95_us > options.max_p95_us)
      r->trial.error = "p95 latency above the limit";
  }
}

std::string TrialJson(const Trial& t) {
  std::ostringstream out;
  out << "{\"name\": " << JsonString(t.name) << ", \"dispatches\": " << t.dispatches
      << ", \"inflight\": " << t.inflight << ", \"prefetch\": " << t.prefetch << ", \"window\": " << t.window
      << ", \"compile_ms\": " << JsonNumber(t.compile_ms) << ", \"median_us\": " << JsonNumber(t.median_us)
      << ", \"p95_us\": " << JsonNumber(t.p95_us) << ", \"relative\": " << JsonNumber(t.relative)
      << ", \"round_us\": [";
  for (size_t i = 0; i < t.round_us.size(); ++i) out << (i ? ", " : "") << JsonNumber(t.round_us[i]);
  out << "]";
  if (!t.error.empty()) out << ", \"error\": " << JsonString(t.error);
  out << "}";
  return out.str();
}

}  // namespace

std::vector<Candidate> EnumeratePlans(const Program& program, int resident_units, int max_inflight,
                                      int max_window, int max_prefetch) {
  if (max_inflight < 1 || max_window < 1 || max_prefetch < 1)
    throw std::invalid_argument("tuda plan: inflight, window and prefetch must be positive");
  // Without streamed weights there is nothing to prefetch.
  if (resident_units < 0 || resident_units >= int(program.units().size())) max_prefetch = 1;
  // The largest segment of a plan with unlimited groups is the longest run.
  const int stages = int(program.stages().size());
  int longest = 1;
  for (int group = stages; group > 1 && longest == 1; --group)
    for (const Segment& s : MakePlan(program, group, resident_units).segments)
      longest = std::max(longest, s.end - s.begin);
  struct Ranked {
    int64_t stages_in_flight;
    Candidate candidate;
  };
  std::vector<Ranked> ranked;
  for (int group = 1; group <= longest; ++group) {
    if (longest % group) continue;
    for (int64_t inflight = 1; inflight <= max_inflight; inflight *= 2) {
      Plan plan = MakePlan(program, group, resident_units, int(inflight));
      const int64_t segments = int64_t(plan.segments.size());
      // A deeper queue than there are dispatches changes nothing.
      if (inflight > 1 && inflight / 2 >= segments) break;
      const int64_t queued = std::min<int64_t>(stages, group * inflight);
      for (int64_t prefetch = 1; prefetch <= max_prefetch; prefetch *= 2) {
        plan.prefetch = int(prefetch);
        for (int64_t window = 1; window <= (inflight >= segments ? max_window : 1); window *= 2)
          ranked.push_back({queued * window + prefetch - 1,
                            {"g" + std::to_string(group) + "_i" + std::to_string(inflight) +
                                 (prefetch > 1 ? "_p" + std::to_string(prefetch) : "") +
                                 (window > 1 ? "_w" + std::to_string(window) : ""),
                             plan, int(window)}});
      }
    }
  }
  std::stable_sort(ranked.begin(), ranked.end(), [](const Ranked& a, const Ranked& b) {
    return a.stages_in_flight < b.stages_in_flight;
  });
  std::vector<Candidate> out;
  for (Ranked& r : ranked) out.push_back(std::move(r.candidate));
  return out;
}

std::vector<int> RoundOrder(int round, int n) {
  std::vector<int> order;
  for (int i = 0; i < n; ++i) order.push_back((round / 2 + (round % 2 ? n - 1 - i : i)) % n);
  return order;
}

Choice Choose(const std::vector<Trial>& search, double tolerance) {
  Choice out;
  double best = 0;
  for (size_t i = 0; i < search.size(); ++i)
    if (search[i].error.empty() && (best == 0 || search[i].relative < best)) {
      best = search[i].relative;
      out.fastest = int(i);
    }
  for (size_t i = 0; i < search.size(); ++i)
    if (search[i].error.empty() && search[i].relative <= best * (1 + tolerance) &&
        (i == 0 || search[i].relative * (1 + tolerance) <= 1 || !search[0].error.empty())) {
      out.selected = int(i);
      break;
    }
  return out;
}

TuneResult Tune(const pjrt::Client& client, const Program& program,
                const std::vector<Candidate>& candidates,
                const std::vector<const pjrt::Buffer*>& inputs, WeightStore* weights,
                const TuneOptions& options) {
  if (candidates.empty()) throw std::invalid_argument("tuda plan: no candidates");
  if (options.warmup < 0 || options.iters < 1 || options.rounds < 1 || options.holdout_rounds < 1 ||
      !(options.tolerance >= 0) || !(options.max_p95_us >= 0))
    throw std::invalid_argument("tuda plan: invalid tuning options");
  if (!options.valid_bytes.empty() && options.valid_bytes.size() != program.outputs().size())
    throw std::invalid_argument("tuda plan: valid_bytes needs one entry per output");
  if (program.HasDonatedInput())
    throw std::invalid_argument("tuda plan: cannot repeat runs of a program that consumes an input");
  TuneResult result;
  ModuleCache modules;
  ExecutorOptions executor = options.executor;
  if (!executor.modules) executor.modules = &modules;
  std::vector<Runner> runners(candidates.size());
  for (size_t i = 0; i < candidates.size(); ++i) {
    Runner& r = runners[i];
    r.candidate = &candidates[i];
    r.trial.name = candidates[i].name;
    r.trial.inflight = candidates[i].plan.inflight;
    r.trial.prefetch = candidates[i].plan.prefetch;
    r.trial.window = candidates[i].window;
    if (r.trial.window < 1 || r.trial.window > options.iters)
      throw std::invalid_argument("tuda plan: a window needs at least as many runs per round (iters)");
    try {
      r.executor = std::make_unique<Executor>(client, program, candidates[i].plan, weights, executor);
      r.trial.dispatches = int(r.executor->schedule().steps.size());
      for (const CompiledModule& m : r.executor->compiled()) r.trial.compile_ms += m.ms;
      std::vector<std::vector<uint8_t>> outputs;
      for (const pjrt::Buffer& b : r.executor->Run(inputs)) outputs.push_back(b.ToHost());
      if (i == 0) result.reference = std::move(outputs);
      else r.trial.error = Difference(result.reference, outputs, options.valid_bytes);
    } catch (const std::exception& e) {
      if (i == 0) throw;
      r.trial.error = e.what();
    }
  }

  std::vector<Runner*> live;
  for (Runner& r : runners)
    if (r.trial.error.empty()) live.push_back(&r);
  Measure(live, inputs, options.rounds, options);
  for (const Runner& r : runners) result.search.push_back(r.trial);

  result.choice = Choose(result.search, options.tolerance);

  std::vector<int> indices{0};
  for (int i : {result.choice.selected, result.choice.fastest})
    if (std::find(indices.begin(), indices.end(), i) == indices.end()) indices.push_back(i);
  std::vector<Runner> fresh(indices.size());
  std::vector<Runner*> rerun;
  for (size_t i = 0; i < indices.size(); ++i) {
    Runner& from = runners[size_t(indices[i])];
    fresh[i].candidate = from.candidate;
    fresh[i].executor = std::move(from.executor);
    // Only what describes the plan. Nothing measured in the search carries over.
    Trial& t = fresh[i].trial;
    t.name = from.trial.name;
    t.dispatches = from.trial.dispatches;
    t.inflight = from.trial.inflight;
    t.prefetch = from.trial.prefetch;
    t.window = from.trial.window;
    t.compile_ms = from.trial.compile_ms;
    rerun.push_back(&fresh[i]);
  }
  // Release the executables that were not chosen.
  runners.clear();
  modules.clear();
  Measure(rerun, inputs, options.holdout_rounds, options);
  for (const Runner& r : fresh) result.holdout.push_back(r.trial);
  if (result.choice.selected != 0) {
    const Trial& chosen = result.holdout[1];
    result.confirmed = chosen.error.empty() && chosen.relative < 1;
  }
  return result;
}

std::string TuneResult::ToJson() const {
  auto list = [](const std::vector<Trial>& trials) {
    std::string out = "[";
    for (size_t i = 0; i < trials.size(); ++i) out += (i ? ", " : "") + TrialJson(trials[i]);
    return out + "]";
  };
  return "{\"baseline\": " + JsonString(search.at(0).name) +
         ", \"fastest\": " + JsonString(search.at(size_t(choice.fastest)).name) +
         ", \"selected\": " + JsonString(search.at(size_t(choice.selected)).name) +
         ", \"confirmed\": " + (confirmed ? "true" : "false") + ", \"search\": " + list(search) +
         ", \"holdout\": " + list(holdout) + "}";
}

}  // namespace tuda::plan
