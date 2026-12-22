// Runs a tuda::plan::Plan on one PJRT device.
//
//   plan::WeightStore weights(load_unit);       // int unit -> its buffers
//   plan::Executor exe(client, program, plan::MakePlan(program, 4), &weights);
//   auto outs = exe.Run({&x});
#pragma once

#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tuda/runtime/pjrt.h"
#include "tuda/runtime/plan.h"

namespace tuda::plan {

// Device copies of a program's weight units. Executors for different plans of
// one program can share a store, so that comparing plans does not multiply the
// resident weights.
class WeightStore {
 public:
  // Uploads one unit and returns its tensors in the order of Program::Weights.
  // Runs on background threads, at most Plan::prefetch calls at a time if all
  // executors of the store are used from one thread, and not from within a
  // ReleaseFn.
  using LoadFn = std::function<std::vector<pjrt::Buffer>(int unit)>;

  explicit WeightStore(LoadFn load) : load_(std::move(load)) {}
  std::vector<pjrt::Buffer> Load(int unit) const { return load_(unit); }
  // Loads `unit` and keeps it on the device; does nothing if it already is.
  const std::vector<pjrt::Buffer>& Pin(int unit);

 private:
  LoadFn load_;
  std::map<int, std::vector<pjrt::Buffer>> pinned_;
};

struct CompiledModule {
  std::string name;
  double ms = 0;           // compile or cache load time
  bool cache_hit = false;  // from ExecutorOptions::cache_dir
};

// Executables by module text, to share them between plans.
using ModuleCache = std::map<std::string, std::shared_ptr<pjrt::Executable>>;

struct ExecutorOptions {
  std::string cache_dir;            // see Client::CompileCached; empty = none
  ModuleCache* modules = nullptr;  // optional; must outlive the constructor only
  std::function<void(const CompiledModule&)> on_compile;
};

// A submitted run. Like pjrt::Execution, Wait consumes it and reports the
// first device error, and dropping it waits and discards the results.
class [[nodiscard]] PendingRun {
 public:
  PendingRun() = default;
  PendingRun(PendingRun&&) = default;
  PendingRun& operator=(PendingRun&&) = default;
  PendingRun(const PendingRun&) = delete;
  PendingRun& operator=(const PendingRun&) = delete;
  std::vector<pjrt::Buffer> Wait();

 private:
  friend class Executor;
  std::vector<pjrt::Buffer> outputs_;
  std::deque<pjrt::Execution> executions_;  // declared last: drained first
};

class Executor {
 public:
  // Lowers and compiles the plan, then pins its resident weight units.
  // `weights` may be null for a program without weights, and must outlive this.
  Executor(const pjrt::Client& client, const Program& program, const Plan& plan,
           WeightStore* weights = nullptr, const ExecutorOptions& options = {});

  // Called during Submit with the position of an input once no later dispatch of
  // the run reads it. The caller may then destroy that buffer. PJRT frees its
  // memory when the queued readers are done. Must not use the executor.
  using ReleaseFn = std::function<void(int input)>;

  // Submits every segment, blocking only as far as Plan::inflight and weight
  // streaming require. A donated input is consumed. If a dispatch or a load
  // fails after an earlier dispatch did, the earlier error is thrown.
  PendingRun Submit(const std::vector<const pjrt::Buffer*>& inputs, const ReleaseFn& release = {}) const;
  std::vector<pjrt::Buffer> Run(const std::vector<const pjrt::Buffer*>& inputs,
                                const ReleaseFn& release = {}) const {
    return Submit(inputs, release).Wait();
  }

  const Schedule& schedule() const { return schedule_; }
  // The modules this executor compiled or loaded, without those it found in
  // ExecutorOptions::modules.
  const std::vector<CompiledModule>& compiled() const { return compiled_; }

 private:
  std::vector<pjrt::Buffer> LoadUnit(int unit) const;

  Schedule schedule_;
  int inflight_ = 1, prefetch_ = 1;
  std::vector<ValueInfo> values_;
  std::vector<OutputInfo> outputs_;
  std::vector<std::vector<int>> units_;
  int num_inputs_ = 0;
  std::vector<int> load_order_;  // streamed units by first use
  WeightStore* weights_ = nullptr;
  std::vector<const std::vector<pjrt::Buffer>*> resident_;
  std::vector<std::shared_ptr<pjrt::Executable>> executables_;
  std::vector<CompiledModule> compiled_;
};

}  // namespace tuda::plan
