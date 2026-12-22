// Execution plans: what a model computes, kept apart from how it is dispatched.
//
//   plan::Program p("decoder");
//   int block = p.AddKind("block", EmitBlock, "block_group");
//   int x = p.Input("tensor<4096x5376xbf16>");
//   for (int l = 0; l < layers; ++l) {
//     std::vector<int> operands{x};
//     for (int w : p.Weights(kBlockWeightTypes)) operands.push_back(w);
//     x = p.Stage(block, operands)[0];
//   }
//   p.Output(x);
//   plan::Schedule s = plan::Lower(p, plan::MakePlan(p, /*group=*/4));
//
// A Program is a list of stages in dependency order. A stage is the smallest
// unit that may be dispatched on its own, usually one transformer block. A Plan
// cuts that list into contiguous segments. Lower turns each segment into one
// StableHLO module and shares a module between segments of the same structure,
// so 48 equal layers in groups of 4 need one executable, not 12.
//
// This header is text only (no PJRT). plan_executor.h runs a plan and
// plan_tuner.h measures several. Stages are never reordered.
#pragma once

#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "tuda/runtime/graph.h"

namespace tuda::plan {

// Adds one stage to a segment's graph and returns its results. It must be
// deterministic and may depend only on the types of its operands, not on which
// stage is being emitted: equal segments are emitted once.
using EmitFn = std::function<std::vector<runtime::Value>(
    runtime::Graph&, const std::vector<runtime::Value>&)>;

// Values are small integers, numbered in order of creation.
struct ValueInfo {
  std::string type;     // MLIR tensor type
  int stage = -1;       // producing stage, or -1
  int input = -1;       // position in the inputs of a run, or -1
  int unit = -1;        // weight unit, or -1
  int index = 0;        // which result of the stage / tensor of the unit
  int last_use = -1;    // last stage that reads it, or -1
  int output = -1;      // position in the outputs of a run, or -1
};
struct StageInfo {
  int kind = 0;
  std::vector<int> operands, results;
};
struct KindInfo {
  std::string name, group_name;
  EmitFn emit;
};
struct OutputInfo {
  int value = 0;
  int donated = -1;  // input value whose buffer the output takes over, or -1
};

class Program {
 public:
  explicit Program(std::string name) : name_(std::move(name)) {}

  // `name` is the module name of a segment with one stage of this kind,
  // `group_name` (default: name + "_group") of one with several.
  int AddKind(std::string name, EmitFn emit, std::string group_name = "");
  // An argument the caller passes to every run.
  int Input(std::string_view mlir_type);
  // One weight unit: tensors that are loaded, and evicted, together. The plan
  // decides whether a unit stays on the device or is streamed in for each run.
  std::vector<int> Weights(const std::vector<std::string>& mlir_types);
  // Appends a stage; returns its results. Operand types are checked here, by
  // emitting the stage into a scratch graph once per kind and operand types.
  std::vector<int> Stage(int kind, const std::vector<int>& operands);
  // Marks a stage result as an output of the run, in order.
  void Output(int value);
  // Same, reusing the buffer of `donated_input` (see Graph::Output).
  void Output(int value, int donated_input);

  const std::string& name() const { return name_; }
  const std::vector<ValueInfo>& values() const { return values_; }
  const std::vector<StageInfo>& stages() const { return stages_; }
  const std::vector<KindInfo>& kinds() const { return kinds_; }
  const std::vector<OutputInfo>& outputs() const { return outputs_; }
  // Value ids of each weight unit.
  const std::vector<std::vector<int>>& units() const { return units_; }
  int num_inputs() const { return num_inputs_; }
  bool HasDonatedInput() const;

 private:
  int AddValue(ValueInfo v);
  void CheckValue(int value, const char* what) const;

  std::string name_;
  std::vector<ValueInfo> values_;
  std::vector<StageInfo> stages_;
  std::vector<KindInfo> kinds_;
  std::vector<OutputInfo> outputs_;
  std::vector<std::vector<int>> units_;
  std::map<std::string, std::vector<std::string>> result_types_;  // kind + operand types
  int num_inputs_ = 0;
};

// Stages [begin, end), compiled into one module and dispatched together.
struct Segment {
  int begin = 0, end = 0;
};

struct Plan {
  std::vector<Segment> segments;  // in order; together they cover every stage
  // The first N weight units stay on the device. The rest are streamed: loaded
  // before their first use in each run and released after the last.
  int resident_units = 0;
  // Dispatches that may be queued without waiting for the oldest. 1 blocks the
  // host between dependent segments. Larger values hand the next segment
  // buffers that are not ready yet and let the device order the work. Each
  // queued segment keeps its streamed weights and temporaries on the device.
  int inflight = 1;
  // Streamed units loaded ahead of the dispatch, all at the same time. More
  // than 1 helps when loading a unit takes longer than running it. Each one
  // needs its device memory, and WeightStore::LoadFn must allow the overlap.
  int prefetch = 1;
};

// Groups every `group` consecutive stages of the same kind whose weights are
// resident. What is left of a run that does not divide evenly, and every stage
// with streamed weights, is dispatched alone, so a kind needs at most two
// executables. resident_units < 0 keeps every unit on the device.
Plan MakePlan(const Program& program, int group = 1, int resident_units = -1, int inflight = 1,
              int prefetch = 1);

struct SegmentModule {
  std::string name, stablehlo;
  std::vector<std::string> input_types;
  std::vector<int> args, results;  // value ids of the segment it was emitted for
};
// The module of one segment. Arguments are in order of first use. Results are
// the values that a later stage or the caller reads. `name` overrides the name.
SegmentModule EmitSegment(const Program& program, Segment segment, const std::string& name = "");

struct Step {  // one dispatch
  Segment stages;
  int module = 0;                 // index into Schedule::modules
  std::vector<int> args, results;  // value ids, in the module's order
  std::vector<int> loads;         // streamed units first needed here
  std::vector<int> drop_values;   // stage results no later step reads
  std::vector<int> drop_inputs;   // run inputs (positions) no later step reads
  std::vector<int> drop_units;    // streamed units no later step reads
};
struct Schedule {
  std::vector<SegmentModule> modules;  // in order of first dispatch
  std::vector<Step> steps;
};
// Checks the plan against the program and lowers it. Throws
// std::invalid_argument for a plan that does not fit.
Schedule Lower(const Program& program, const Plan& plan);

// One JSON object that describes the lowered plan, for logs and reports.
std::string ToJson(const Program& program, const Plan& plan, const Schedule& schedule);

}  // namespace tuda::plan
