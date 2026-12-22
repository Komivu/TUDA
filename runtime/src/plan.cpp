#include "tuda/runtime/plan.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tuda::plan {
namespace {

using runtime::Graph;
using runtime::Value;

[[noreturn]] void Fail(const std::string& msg) { throw std::invalid_argument("tuda plan: " + msg); }

std::string CanonicalType(std::string_view type) { return Graph().InputMlirType(type).type; }

std::string Quote(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out + "\"";
}

void CheckSegment(const Program& p, const Segment& s) {
  if (s.begin < 0 || s.end <= s.begin || s.end > int(p.stages().size()))
    Fail("segment [" + std::to_string(s.begin) + ", " + std::to_string(s.end) + ") of " +
         std::to_string(p.stages().size()) + " stages");
}

// Everything that determines the text of a segment's module, and its ids.
struct Shape {
  std::string name, key;
  std::vector<int> args, results;
  std::vector<int> donated;  // per result: index into args, or -1
};

Shape Analyze(const Program& p, const Segment& s, const std::string& name) {
  CheckSegment(p, s);
  Shape out;
  std::map<int, int> arg_of;
  std::string body;
  bool one_kind = true;
  for (int i = s.begin; i < s.end; ++i) {
    const StageInfo& stage = p.stages()[size_t(i)];
    one_kind = one_kind && stage.kind == p.stages()[size_t(s.begin)].kind;
    body += "k" + std::to_string(stage.kind) + "(";
    for (int v : stage.operands) {
      const ValueInfo& info = p.values()[size_t(v)];
      if (info.stage >= s.begin) {  // operands always precede their stage
        body += "s" + std::to_string(info.stage - s.begin) + "." + std::to_string(info.index) + ",";
        continue;
      }
      auto [it, added] = arg_of.emplace(v, int(out.args.size()));
      if (added) out.args.push_back(v);
      body += "a" + std::to_string(it->second) + ",";
    }
    body += ")";
    for (int v : stage.results) {
      const ValueInfo& info = p.values()[size_t(v)];
      if (info.last_use < s.end && info.output < 0) continue;
      out.results.push_back(v);
      body += "r" + std::to_string(info.index) + ";";
    }
  }
  // Only now are all arguments known: a later stage may be the first reader.
  for (int v : out.results) {
    const int output = p.values()[size_t(v)].output;
    int donated = output < 0 ? -1 : p.outputs()[size_t(output)].donated;
    if (donated >= 0) {
      auto it = arg_of.find(donated);
      if (it == arg_of.end() || p.values()[size_t(donated)].last_use >= s.end)
        Fail("output " + std::to_string(output) +
             " must be written in the segment that reads its donated input last");
      donated = it->second;
    }
    out.donated.push_back(donated);
    body += "@" + std::to_string(donated);
  }
  if (out.results.empty())
    Fail("nothing reads the results of stages [" + std::to_string(s.begin) + ", " +
         std::to_string(s.end) + ")");
  const KindInfo& kind = p.kinds()[size_t(p.stages()[size_t(s.begin)].kind)];
  out.name = !name.empty() ? name
             : !one_kind   ? p.name() + "_segment"
             : s.end - s.begin == 1 ? kind.name
                                    : kind.group_name;
  out.key = out.name + "|" + body + "|";
  for (int v : out.args) out.key += p.values()[size_t(v)].type + ",";
  return out;
}

SegmentModule Emit(const Program& p, const Segment& s, Shape shape) {
  Graph g(shape.name);
  std::map<int, Value> at;
  std::vector<Value> args;
  SegmentModule out;
  for (int v : shape.args) {
    args.push_back(g.InputMlirType(p.values()[size_t(v)].type));
    at.emplace(v, args.back());
    out.input_types.push_back(args.back().type);
  }
  for (int i = s.begin; i < s.end; ++i) {
    const StageInfo& stage = p.stages()[size_t(i)];
    std::vector<Value> in;
    for (int v : stage.operands) in.push_back(at.at(v));
    std::vector<Value> results = p.kinds()[size_t(stage.kind)].emit(g, in);
    for (size_t r = 0; r < stage.results.size(); ++r) at.emplace(stage.results[r], results.at(r));
  }
  for (size_t r = 0; r < shape.results.size(); ++r) {
    const Value& v = at.at(shape.results[r]);
    if (shape.donated[r] >= 0) g.Output(v, args[size_t(shape.donated[r])]);
    else g.Output(v);
  }
  out.name = std::move(shape.name);
  out.stablehlo = g.ToStableHlo();
  out.args = std::move(shape.args);
  out.results = std::move(shape.results);
  return out;
}

}  // namespace

int Program::AddValue(ValueInfo v) {
  values_.push_back(std::move(v));
  return int(values_.size()) - 1;
}

void Program::CheckValue(int value, const char* what) const {
  if (value < 0 || value >= int(values_.size()))
    Fail(std::string(what) + ": no value " + std::to_string(value));
}

int Program::AddKind(std::string name, EmitFn emit, std::string group_name) {
  if (name.empty() || !emit) Fail("a stage kind needs a name and an emitter");
  if (group_name.empty()) group_name = name + "_group";
  kinds_.push_back({std::move(name), std::move(group_name), std::move(emit)});
  return int(kinds_.size()) - 1;
}

int Program::Input(std::string_view mlir_type) {
  ValueInfo v;
  v.type = CanonicalType(mlir_type);
  v.input = num_inputs_++;
  return AddValue(std::move(v));
}

std::vector<int> Program::Weights(const std::vector<std::string>& mlir_types) {
  if (mlir_types.empty()) Fail("empty weight unit");
  std::vector<int> ids;
  for (const std::string& type : mlir_types) {
    ValueInfo v;
    v.type = CanonicalType(type);
    v.unit = int(units_.size());
    v.index = int(ids.size());
    ids.push_back(AddValue(std::move(v)));
  }
  units_.push_back(ids);
  return ids;
}

std::vector<int> Program::Stage(int kind, const std::vector<int>& operands) {
  if (kind < 0 || kind >= int(kinds_.size())) Fail("no stage kind " + std::to_string(kind));
  const int index = int(stages_.size());
  std::string key = std::to_string(kind);
  for (int v : operands) {
    CheckValue(v, "Stage");
    key += "," + values_[size_t(v)].type;
  }
  auto types = result_types_.find(key);
  if (types == result_types_.end()) {
    Graph g;
    std::vector<Value> in;
    for (int v : operands) in.push_back(g.InputMlirType(values_[size_t(v)].type));
    std::vector<std::string> results;
    try {
      for (const Value& r : kinds_[size_t(kind)].emit(g, in)) results.push_back(r.type);
    } catch (const std::exception& e) {
      Fail("stage " + std::to_string(index) + " (" + kinds_[size_t(kind)].name + "): " + e.what());
    }
    if (results.empty()) Fail("stage kind " + kinds_[size_t(kind)].name + " has no results");
    types = result_types_.emplace(std::move(key), std::move(results)).first;
  }
  StageInfo stage;
  stage.kind = kind;
  stage.operands = operands;
  for (int v : operands) values_[size_t(v)].last_use = index;
  for (const std::string& type : types->second) {
    ValueInfo v;
    v.type = type;
    v.stage = index;
    v.index = int(stage.results.size());
    stage.results.push_back(AddValue(std::move(v)));
  }
  stages_.push_back(stage);
  return stage.results;
}

void Program::Output(int value) {
  CheckValue(value, "Output");
  ValueInfo& v = values_[size_t(value)];
  if (v.stage < 0) Fail("an output must be the result of a stage");
  if (v.output >= 0) Fail("value " + std::to_string(value) + " is already an output");
  v.output = int(outputs_.size());
  outputs_.push_back({value, -1});
}

void Program::Output(int value, int donated_input) {
  CheckValue(donated_input, "Output");
  const ValueInfo& in = values_[size_t(donated_input)];
  if (in.input < 0) Fail("only an input can be donated");
  for (const OutputInfo& o : outputs_)
    if (o.donated == donated_input) Fail("input is already donated");
  CheckValue(value, "Output");
  if (values_[size_t(value)].type != in.type) Fail("an output must have the type of its donated input");
  Output(value);
  outputs_.back().donated = donated_input;
}

bool Program::HasDonatedInput() const {
  return std::any_of(outputs_.begin(), outputs_.end(),
                     [](const OutputInfo& o) { return o.donated >= 0; });
}

Plan MakePlan(const Program& program, int group, int resident_units, int inflight, int prefetch) {
  const int units = int(program.units().size());
  Plan plan;
  plan.resident_units = resident_units < 0 ? units : resident_units;
  plan.inflight = inflight;
  plan.prefetch = prefetch;
  if (group < 1) Fail("group size must be positive");
  const auto& stages = program.stages();
  auto streamed = [&](int stage) {
    for (int v : stages[size_t(stage)].operands)
      if (program.values()[size_t(v)].unit >= plan.resident_units) return true;
    return false;
  };
  const int n = int(stages.size());
  for (int begin = 0; begin < n;) {
    int run = 1;
    if (!streamed(begin))
      while (run < group && begin + run < n && stages[size_t(begin + run)].kind == stages[size_t(begin)].kind &&
             !streamed(begin + run))
        ++run;
    if (run < group) {
      // Too short to fill a group: single dispatches reuse the one-stage module.
      for (int i = 0; i < run; ++i) plan.segments.push_back({begin + i, begin + i + 1});
    } else {
      plan.segments.push_back({begin, begin + run});
    }
    begin += run;
  }
  return plan;
}

SegmentModule EmitSegment(const Program& program, Segment segment, const std::string& name) {
  return Emit(program, segment, Analyze(program, segment, name));
}

Schedule Lower(const Program& program, const Plan& plan) {
  if (program.outputs().empty()) Fail("program " + program.name() + " has no outputs");
  if (plan.inflight < 1 || plan.prefetch < 1) Fail("inflight and prefetch must be positive");
  if (plan.resident_units < 0 || plan.resident_units > int(program.units().size()))
    Fail("plan keeps " + std::to_string(plan.resident_units) + " of " +
         std::to_string(program.units().size()) + " weight units");
  Schedule out;
  std::map<std::string, int> module_of;
  std::vector<int> unit_last(program.units().size(), -1);  // last stage that reads it
  for (const ValueInfo& v : program.values())
    if (v.unit >= 0) unit_last[size_t(v.unit)] = std::max(unit_last[size_t(v.unit)], v.last_use);
  std::vector<bool> loaded(program.units().size(), false);
  int next = 0;
  for (const Segment& s : plan.segments) {
    if (s.begin != next) Fail("segments must cover the stages in order");
    Shape shape = Analyze(program, s, "");
    Step step;
    step.stages = s;
    step.args = shape.args;
    step.results = shape.results;
    for (int v : shape.args) {
      const ValueInfo& info = program.values()[size_t(v)];
      if (info.stage >= 0 && info.last_use < s.end && info.output < 0) step.drop_values.push_back(v);
      if (info.input >= 0 && info.last_use < s.end) step.drop_inputs.push_back(info.input);
      if (info.unit < plan.resident_units) continue;
      if (!loaded[size_t(info.unit)]) {
        loaded[size_t(info.unit)] = true;
        step.loads.push_back(info.unit);
      }
      if (unit_last[size_t(info.unit)] < s.end &&
          std::find(step.drop_units.begin(), step.drop_units.end(), info.unit) == step.drop_units.end())
        step.drop_units.push_back(info.unit);
    }
    auto [it, added] = module_of.emplace(shape.key, int(out.modules.size()));
    if (added) out.modules.push_back(Emit(program, s, std::move(shape)));
    step.module = it->second;
    out.steps.push_back(std::move(step));
    next = s.end;
  }
  if (next != int(program.stages().size())) Fail("segments must cover every stage");
  return out;
}

std::string ToJson(const Program& program, const Plan& plan, const Schedule& schedule) {
  std::vector<int> uses(schedule.modules.size(), 0);
  std::string steps;
  for (const Step& s : schedule.steps) {
    ++uses[size_t(s.module)];
    steps += (steps.empty() ? "" : ", ") + ("[" + std::to_string(s.stages.begin)) + ", " +
             std::to_string(s.stages.end) + ", " + std::to_string(s.module) + "]";
  }
  std::string modules;
  for (size_t i = 0; i < schedule.modules.size(); ++i)
    modules += (i ? ", " : "") + ("{\"name\": " + Quote(schedule.modules[i].name)) +
               ", \"dispatches\": " + std::to_string(uses[i]) + "}";
  return "{\"program\": " + Quote(program.name()) +
         ", \"stages\": " + std::to_string(program.stages().size()) +
         ", \"weight_units\": " + std::to_string(program.units().size()) +
         ", \"resident_units\": " + std::to_string(plan.resident_units) +
         ", \"inflight\": " + std::to_string(plan.inflight) +
         ", \"prefetch\": " + std::to_string(plan.prefetch) + ", \"modules\": [" + modules +
         "], \"steps\": [" + steps + "]}";
}

}  // namespace tuda::plan
