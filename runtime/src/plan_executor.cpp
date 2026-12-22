#include "tuda/runtime/plan_executor.h"

#include <chrono>
#include <future>
#include <stdexcept>
#include <utility>

namespace tuda::plan {

const std::vector<pjrt::Buffer>& WeightStore::Pin(int unit) {
  auto it = pinned_.find(unit);
  if (it == pinned_.end()) it = pinned_.emplace(unit, load_(unit)).first;
  return it->second;
}

std::vector<pjrt::Buffer> PendingRun::Wait() {
  // Local, so that an error drains the later executions before returning.
  std::vector<pjrt::Buffer> outputs = std::exchange(outputs_, {});
  std::deque<pjrt::Execution> executions = std::exchange(executions_, {});
  if (executions.empty()) throw std::logic_error("Wait on empty or already consumed run");
  for (; !executions.empty(); executions.pop_front()) executions.front().Wait();
  return outputs;
}

Executor::Executor(const pjrt::Client& client, const Program& program, const Plan& plan,
                   WeightStore* weights, const ExecutorOptions& options)
    : schedule_(Lower(program, plan)),
      inflight_(plan.inflight),
      prefetch_(plan.prefetch),
      values_(program.values()),
      outputs_(program.outputs()),
      units_(program.units()),
      num_inputs_(program.num_inputs()),
      weights_(weights) {
  if (!units_.empty() && !weights_)
    throw std::invalid_argument("tuda plan: program " + program.name() + " needs a weight store");
  for (const SegmentModule& m : schedule_.modules) {
    std::shared_ptr<pjrt::Executable> exe;
    if (options.modules)
      if (auto it = options.modules->find(m.stablehlo); it != options.modules->end()) exe = it->second;
    if (!exe) {
      CompiledModule report;
      report.name = m.name;
      const auto start = std::chrono::steady_clock::now();
      exe = std::make_shared<pjrt::Executable>(
          options.cache_dir.empty()
              ? client.Compile(m.stablehlo)
              : client.CompileCached(m.stablehlo, options.cache_dir, pjrt::CompileOptions{}.Serialize(),
                                     "mlir", &report.cache_hit));
      report.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      if (options.on_compile) options.on_compile(report);
      compiled_.push_back(std::move(report));
      if (options.modules) options.modules->emplace(m.stablehlo, exe);
    }
    executables_.push_back(std::move(exe));
  }
  for (const Step& s : schedule_.steps) load_order_.insert(load_order_.end(), s.loads.begin(), s.loads.end());
  for (int unit = 0; unit < plan.resident_units; ++unit) {
    const auto& buffers = weights_->Pin(unit);
    if (buffers.size() != units_[size_t(unit)].size())
      throw std::runtime_error("tuda plan: weight unit " + std::to_string(unit) + " has " +
                               std::to_string(buffers.size()) + " tensors, expected " +
                               std::to_string(units_[size_t(unit)].size()));
    resident_.push_back(&buffers);
  }
}

std::vector<pjrt::Buffer> Executor::LoadUnit(int unit) const {
  auto buffers = weights_->Load(unit);
  if (buffers.size() != units_[size_t(unit)].size())
    throw std::runtime_error("tuda plan: weight unit " + std::to_string(unit) + " has " +
                             std::to_string(buffers.size()) + " tensors, expected " +
                             std::to_string(units_[size_t(unit)].size()));
  return buffers;
}

PendingRun Executor::Submit(const std::vector<const pjrt::Buffer*>& inputs,
                            const ReleaseFn& release) const {
  if (inputs.size() != size_t(num_inputs_))
    throw std::invalid_argument("tuda plan: got " + std::to_string(inputs.size()) + " inputs, expected " +
                                std::to_string(num_inputs_));
  std::vector<pjrt::Buffer> results(values_.size());     // live stage results of this run
  std::map<int, std::vector<pjrt::Buffer>> streamed;     // live streamed units
  std::deque<pjrt::Execution> pending;
  // The next units are read and uploaded while the device works on earlier ones.
  size_t next_load = 0;
  std::deque<std::future<std::vector<pjrt::Buffer>>> loading;
  auto prefetch = [&] {
    for (; loading.size() < size_t(prefetch_) && next_load < load_order_.size(); ++next_load)
      loading.push_back(std::async(std::launch::async, &Executor::LoadUnit, this, load_order_[next_load]));
  };
  auto take = [&](int unit) {
    if (loading.empty()) {
      ++next_load;
      streamed[unit] = LoadUnit(unit);
    } else {
      auto oldest = std::move(loading.front());
      loading.pop_front();
      streamed[unit] = oldest.get();
    }
  };
  prefetch();

  // Off the queue before it can throw, so that a failure is reported once.
  auto wait_oldest = [&] {
    pjrt::Execution oldest = std::move(pending.front());
    pending.pop_front();
    oldest.Wait();
  };
  std::vector<const pjrt::Buffer*> args;
  auto dispatch = [&](const Step& step) {
    // Take a prefetched unit, then make room before loading anything else:
    // a load must not add to the memory of a full queue.
    if (!step.loads.empty()) take(step.loads[0]);
    while (pending.size() >= size_t(inflight_)) wait_oldest();
    for (size_t i = 1; i < step.loads.size(); ++i) take(step.loads[i]);
    if (!step.loads.empty()) prefetch();

    args.clear();
    for (int v : step.args) {
      const ValueInfo& info = values_[size_t(v)];
      args.push_back(info.input >= 0  ? inputs[size_t(info.input)]
                     : info.stage >= 0 ? &results[size_t(v)]
                     : size_t(info.unit) < resident_.size()
                         ? &(*resident_[size_t(info.unit)])[size_t(info.index)]
                         : &streamed.at(info.unit)[size_t(info.index)]);
    }
    pending.push_back(executables_[size_t(step.module)]->ExecuteAsync(args));
    auto outs = pending.back().TakeOutputs();
    if (outs.size() != step.results.size())
      throw std::runtime_error("tuda plan: module " + schedule_.modules[size_t(step.module)].name +
                               " returned " + std::to_string(outs.size()) + " values");
    for (size_t i = 0; i < outs.size(); ++i) results[size_t(step.results[i])] = std::move(outs[i]);
    // Handles only. PJRT keeps the memory until the queued readers are done.
    for (int v : step.drop_values) results[size_t(v)] = pjrt::Buffer();
    for (int unit : step.drop_units) streamed.erase(unit);
    if (release)
      for (int input : step.drop_inputs) release(input);
  };
  try {
    for (const Step& step : schedule_.steps) dispatch(step);
  } catch (...) {
    // The failure may only be a consequence. Report the oldest device error.
    while (!pending.empty()) wait_oldest();
    throw;
  }
  PendingRun run;
  for (const OutputInfo& o : outputs_) run.outputs_.push_back(std::move(results[size_t(o.value)]));
  run.executions_ = std::move(pending);
  return run;
}

}  // namespace tuda::plan
