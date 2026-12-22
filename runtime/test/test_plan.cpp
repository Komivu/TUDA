// tuda::plan against the mock PJRT plugin: every way to cut a program into
// dispatches must compute the same values, in a bounded amount of memory.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include "test_harness.h"
#include "tuda/pack/stablehlo_builder.h"
#include "tuda/runtime/pjrt.h"
#include "tuda/runtime/plan.h"
#include "tuda/runtime/plan_executor.h"
#include "tuda/runtime/plan_tuner.h"

using namespace tuda;

namespace {

const char kType[] = "tensor<8x128xf32>";

std::string AddModule() {
  pack::BackendConfig cfg;
  cfg.body = "B";
  auto t = *pack::TensorType::Parse("f32[8,128]");
  return pack::StableHloCustomCallBuilder("add")
      .AddOperand(t).AddOperand(t).AddResult(t).SetBackendConfig(cfg).Build();
}

std::vector<runtime::Value> EmitAdd(runtime::Graph& g, const std::vector<runtime::Value>& in) {
  static const std::string module = AddModule();
  return g.Call(module, in);
}

template <typename F> bool Throws(F f, const char* needle) {
  try { f(); } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return true;
    std::fprintf(stderr, "  wrong message: %s\n", e.what());
  }
  return false;
}

// x = x + w[l] for each layer.
plan::Program Chain(int layers, bool weights = true) {
  plan::Program p("chain");
  int add = p.AddKind("add_block", EmitAdd, "add_blocks");
  int x = p.Input(kType);
  int y = weights ? -1 : p.Input(kType);
  for (int l = 0; l < layers; ++l) x = p.Stage(add, {x, weights ? p.Weights({kType})[0] : y})[0];
  p.Output(x);
  return p;
}

std::vector<int> Cuts(const plan::Plan& plan) {
  std::vector<int> out;
  for (const auto& s : plan.segments) out.push_back(s.end);
  return out;
}

struct Device {
  pjrt::PluginPtr plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  pjrt::Client client = pjrt::Client::Create(plugin);

  pjrt::Buffer Fill(float v) const {
    std::vector<float> data(8 * 128, v);
    return client.FromHost(data.data(), PJRT_Buffer_Type_F32, {8, 128});
  }
  std::vector<pjrt::Buffer> Unit(int unit) const {  // weight l is 10^l
    float v = 1;
    for (int i = 0; i < unit; ++i) v *= 10;
    std::vector<pjrt::Buffer> out;
    out.push_back(Fill(v));
    return out;
  }
  int Live() const { return reinterpret_cast<int (*)()>(plugin->Symbol("TudaMockPjrt_LiveObjects"))(); }
  struct Counts { int dispatched, waits; };
  Counts Stats() const {
    int d, w, last, queries;
    reinterpret_cast<void (*)(int*, int*, int*, int*)>(plugin->Symbol("TudaMockPjrt_ExecutionStats"))(
        &d, &w, &last, &queries);
    return {d, w};
  }
  void FailNextCompletion() const {
    reinterpret_cast<void (*)(bool, bool)>(plugin->Symbol("TudaMockPjrt_FailNextCompletion"))(true, false);
  }
};

float First(const pjrt::Buffer& b) {
  auto v = b.ToHostAs<float>();
  for (float x : v) EXPECT_EQ(x, v[0]);
  return v.at(0);
}

}  // namespace

TEST(GroupsOnlyWholeRunsOfResidentStages) {
  auto p = Chain(7);
  EXPECT_EQ(Cuts(plan::MakePlan(p, 1)), (std::vector<int>{1, 2, 3, 4, 5, 6, 7}));
  EXPECT_EQ(Cuts(plan::MakePlan(p, 3)), (std::vector<int>{3, 6, 7}));
  EXPECT_EQ(Cuts(plan::MakePlan(p, 7)), (std::vector<int>{7}));
  // Resident prefix of 5: one group of 3, then single and streamed stages.
  EXPECT_EQ(Cuts(plan::MakePlan(p, 3, 5)), (std::vector<int>{3, 4, 5, 6, 7}));
  EXPECT_EQ(Cuts(plan::MakePlan(p, 2, 0)), (std::vector<int>{1, 2, 3, 4, 5, 6, 7}));
  EXPECT_TRUE(Throws([&] { plan::MakePlan(p, 0); }, "group size"));
}

TEST(EqualSegmentsShareOneModule) {
  auto p = Chain(7);
  auto plan = plan::MakePlan(p, 3, 6);
  auto s = plan::Lower(p, plan);
  EXPECT_EQ(s.steps.size(), size_t(3));
  EXPECT_EQ(s.modules.size(), size_t(2));
  EXPECT_STREQ(s.modules[0].name, "add_blocks");
  EXPECT_STREQ(s.modules[1].name, "add_block");
  EXPECT_EQ(s.steps[0].module, 0);
  EXPECT_EQ(s.steps[1].module, 0);
  EXPECT_EQ(s.modules[0].input_types.size(), size_t(4));  // x and three weights
  // x0 is dropped by the first step, the intermediate result by the second.
  EXPECT_EQ(s.steps[0].drop_inputs, std::vector<int>{0});
  EXPECT_EQ(s.steps[1].drop_values, s.steps[0].results);
  EXPECT_TRUE(s.steps[1].loads.empty());
  EXPECT_EQ(s.steps[2].loads, std::vector<int>{6});
  EXPECT_EQ(s.steps[2].drop_units, std::vector<int>{6});
  EXPECT_STREQ(plan::ToJson(p, plan, s),
               "{\"program\": \"chain\", \"stages\": 7, \"weight_units\": 7, \"resident_units\": 6, "
               "\"inflight\": 1, \"prefetch\": 1, \"modules\": [{\"name\": \"add_blocks\", \"dispatches\": 2}, "
               "{\"name\": \"add_block\", \"dispatches\": 1}], \"steps\": [[0, 3, 0], [3, 6, 0], [6, 7, 1]]}");
}

TEST(SegmentTextMatchesAHandWrittenGraph) {
  auto p = Chain(2);
  runtime::Graph g("pair");
  auto x = g.InputMlirType(kType), a = g.InputMlirType(kType), b = g.InputMlirType(kType);
  g.Output(EmitAdd(g, {EmitAdd(g, {x, a})[0], b})[0]);
  EXPECT_STREQ(plan::EmitSegment(p, {0, 2}, "pair").stablehlo, g.ToStableHlo());
}

TEST(RejectsPlansThatDoNotFit) {
  auto p = Chain(4);
  auto lower = [&](std::vector<plan::Segment> segments, int resident = 4, int inflight = 1) {
    plan::Lower(p, {segments, resident, inflight});
  };
  EXPECT_TRUE(Throws([&] { lower({{0, 2}}); }, "cover every stage"));
  EXPECT_TRUE(Throws([&] { lower({{0, 2}, {3, 4}}); }, "in order"));
  EXPECT_TRUE(Throws([&] { lower({{0, 2}, {1, 4}}); }, "in order"));
  EXPECT_TRUE(Throws([&] { lower({{0, 0}, {0, 4}}); }, "segment"));
  EXPECT_TRUE(Throws([&] { lower({{0, 5}}); }, "segment"));
  EXPECT_TRUE(Throws([&] { lower({{0, 4}}, 5); }, "weight units"));
  EXPECT_TRUE(Throws([&] { lower({{0, 4}}, 4, 0); }, "inflight"));

  plan::Program q("bad");
  int add = q.AddKind("add", EmitAdd);
  int x = q.Input(kType), n = q.Input("tensor<i32>");
  EXPECT_TRUE(Throws([&] { q.Stage(add, {x, n}); }, "stage 0 (add)"));
  EXPECT_TRUE(Throws([&] { q.Stage(add, {x, 9}); }, "no value 9"));
  EXPECT_TRUE(Throws([&] { q.Output(x); }, "result of a stage"));
  int y = q.Stage(add, {x, x})[0];
  EXPECT_TRUE(Throws([&] { plan::Lower(q, plan::MakePlan(q)); }, "no outputs"));
  q.Output(y);
  EXPECT_TRUE(Throws([&] { q.Output(y); }, "already an output"));
  q.Stage(add, {x, y});  // nothing reads this one
  EXPECT_TRUE(Throws([&] { plan::Lower(q, plan::MakePlan(q)); }, "nothing reads"));
}

// Skip connections, a weight used twice, and an output that is read again:
// each of the 2^5 ways to cut six stages, with any residency and queue depth.
TEST(EveryCutComputesTheSameValues) {
  Device d;
  const int baseline = d.Live();
  {
    plan::Program p("dag");
    int add = p.AddKind("add", EmitAdd);
    int x = p.Input(kType), y = p.Input(kType);
    int w0 = p.Weights({kType})[0], w1 = p.Weights({kType})[0], w2 = p.Weights({kType})[0];
    int a = p.Stage(add, {x, w0})[0];
    int b = p.Stage(add, {a, w1})[0];
    int c = p.Stage(add, {a, b})[0];
    int e = p.Stage(add, {c, w0})[0];
    int f = p.Stage(add, {e, y})[0];
    int h = p.Stage(add, {f, w2})[0];
    p.Output(h);
    p.Output(c);
    auto xb = d.Fill(1000), yb = d.Fill(5000);
    plan::WeightStore weights([&](int unit) { return d.Unit(unit); });
    int plans = 0;
    for (int cut = 0; cut < 32; ++cut)
      for (int resident = 0; resident <= 3; ++resident)
        for (auto [inflight, prefetch] : {std::pair{1, 1}, std::pair{2, 3}, std::pair{9, 2}}) {
          plan::Plan plan;
          plan.resident_units = resident;
          plan.inflight = inflight;
          plan.prefetch = prefetch;
          for (int i = 0, begin = 0; i < 6; ++i)
            if (i == 5 || cut >> i & 1) {
              plan.segments.push_back({begin, i + 1});
              begin = i + 1;
            }
          plan::Executor exe(d.client, p, plan, &weights);
          std::multiset<int> released;
          auto outs = exe.Run({&xb, &yb}, [&](int i) { released.insert(i); });
          EXPECT_EQ(outs.size(), size_t(2));
          EXPECT_EQ(First(outs[0]), 2 * 1001 + 10 + 1 + 5000 + 100.f);
          EXPECT_EQ(First(outs[1]), 2 * 1001 + 10.f);
          EXPECT_EQ(released, (std::multiset<int>{0, 1}));
          ++plans;
        }
    EXPECT_EQ(plans, 32 * 4 * 3);
  }
  EXPECT_EQ(d.Live(), baseline);
}

// The handles of a finished step are gone when the next one starts. Every stage
// reads an input of its own, whose release marks the end of its dispatch.
TEST(DropsBuffersAfterTheirLastUse) {
  Device d;
  plan::Program p("wide");
  int add = p.AddKind("add", [](runtime::Graph& g, const std::vector<runtime::Value>& in) {
    return EmitAdd(g, {EmitAdd(g, {in[0], in[1]})[0], in[2]});
  });
  const int stages = 12;
  int x = p.Input(kType);
  std::vector<int> own;
  for (int s = 0; s < stages; ++s) own.push_back(p.Input(kType));
  for (int s = 0; s < stages; ++s) x = p.Stage(add, {x, own[size_t(s)], p.Weights({kType})[0]})[0];
  p.Output(x);
  std::vector<pjrt::Buffer> bufs;
  std::vector<const pjrt::Buffer*> inputs;
  for (int i = 0; i <= stages; ++i) bufs.push_back(d.Fill(1));
  for (const auto& b : bufs) inputs.push_back(&b);
  plan::WeightStore weights([&](int) { return d.Unit(0); });
  for (int inflight : {1, 3}) {
    plan::Executor exe(d.client, p, plan::MakePlan(p, 1, 0, inflight), &weights);
    const int base = d.Live();
    std::vector<int> released;
    auto outs = exe.Run(inputs, [&](int i) {
      released.push_back(i);
      // Queued events, one result, and one prefetched unit (with its transfer event).
      EXPECT_TRUE(d.Live() - base <= inflight + 1 + 2);
    });
    EXPECT_EQ(First(outs.at(0)), 1.f + 2 * stages);
    EXPECT_EQ(released.size(), size_t(stages + 1));
  }
}

TEST(ReleasesAnInputAfterItsLastReader) {
  Device d;
  plan::Program p("shared");
  int add = p.AddKind("add", EmitAdd);
  int x = p.Input(kType), y = p.Input(kType);
  int a = p.Stage(add, {x, y})[0];
  a = p.Stage(add, {a, y})[0];
  a = p.Stage(add, {a, a})[0];
  p.Output(p.Stage(add, {a, y})[0]);
  auto s = plan::Lower(p, plan::MakePlan(p));
  EXPECT_EQ(s.steps[0].drop_inputs, std::vector<int>{0});
  EXPECT_TRUE(s.steps[1].drop_inputs.empty() && s.steps[2].drop_inputs.empty());
  EXPECT_EQ(s.steps[3].drop_inputs, std::vector<int>{1});
  // a + a takes one argument, x + y two.
  EXPECT_EQ(s.modules.size(), size_t(2));
  EXPECT_TRUE(s.steps[2].module != s.steps[0].module && s.steps[1].module == s.steps[0].module);
  std::vector<pjrt::Buffer> in;
  in.push_back(d.Fill(1));
  in.push_back(d.Fill(2));
  auto outs = plan::Executor(d.client, p, plan::MakePlan(p)).Run({&in[0], &in[1]}, [&](int i) {
    in[size_t(i)] = pjrt::Buffer();
  });
  EXPECT_EQ(First(outs.at(0)), 12.f);
}

TEST(TypesAndWiringSeparateModules) {
  // One kind that works on any type, used on two.
  plan::Program p("types");
  int add = p.AddKind("add", [](runtime::Graph& g, const std::vector<runtime::Value>& in) {
    return std::vector<runtime::Value>{g.Add(in[0], in[1])};
  });
  int x = p.Input(kType), y = p.Input("tensor<4x128xf32>");
  p.Output(p.Stage(add, {x, x})[0]);
  p.Output(p.Stage(add, {y, y})[0]);
  EXPECT_EQ(plan::Lower(p, plan::MakePlan(p)).modules.size(), size_t(2));

  // Two segments with equal kinds, argument types and results: (x + y) + x and (x + y) + y.
  Device d;
  plan::Program q("wiring");
  add = q.AddKind("add", EmitAdd);
  x = q.Input(kType), y = q.Input(kType);
  q.Output(q.Stage(add, {q.Stage(add, {x, y})[0], x})[0]);
  q.Output(q.Stage(add, {q.Stage(add, {x, y})[0], y})[0]);
  EXPECT_EQ(plan::Lower(q, plan::MakePlan(q, 2)).modules.size(), size_t(2));
  auto xb = d.Fill(1), yb = d.Fill(10);
  auto outs = plan::Executor(d.client, q, plan::MakePlan(q, 2)).Run({&xb, &yb});
  EXPECT_EQ(First(outs.at(0)), 12.f);
  EXPECT_EQ(First(outs.at(1)), 21.f);

  // Equal but for a donated argument.
  plan::Program r("donation");
  add = r.AddKind("add", EmitAdd);
  x = r.Input(kType), y = r.Input(kType);
  int z = r.Input(kType);
  r.Output(r.Stage(add, {x, y})[0]);
  r.Output(r.Stage(add, {z, y})[0], z);
  auto zb = d.Fill(5);
  outs = plan::Executor(d.client, r, plan::MakePlan(r)).Run({&xb, &yb, &zb});
  EXPECT_TRUE(!xb.IsDeleted() && zb.IsDeleted());
  EXPECT_EQ(First(outs.at(1)), 15.f);
}

TEST(InflightBoundsHostWaits) {
  Device d;
  auto p = Chain(6, /*weights=*/false);
  auto x = d.Fill(1), y = d.Fill(2);
  for (auto [inflight, waits] : {std::pair{1, 5}, std::pair{2, 4}, std::pair{4, 2}, std::pair{6, 0}, std::pair{50, 0}}) {
    plan::Executor exe(d.client, p, plan::MakePlan(p, 1, -1, inflight));
    auto before = d.Stats();
    auto run = exe.Submit({&x, &y});
    EXPECT_EQ(d.Stats().dispatched, before.dispatched + 6);
    EXPECT_EQ(d.Stats().waits, before.waits + waits);
    auto outs = run.Wait();
    EXPECT_EQ(d.Stats().waits, before.waits + 6);
    EXPECT_EQ(First(outs.at(0)), 13.f);
    EXPECT_TRUE(Throws([&] { run.Wait(); }, "already consumed"));
  }
}

TEST(StreamsOneUnitAheadOfABoundedQueue) {
  Device d;
  const int layers = 6, resident = 1;
  auto p = Chain(layers);
  auto x = d.Fill(0);
  for (int inflight : {1, 2, 3}) {
    std::vector<int> loads;
    int waits0 = 0, dispatched0 = 0;
    plan::WeightStore weights([&](int unit) {
      loads.push_back(unit);
      // Step u reads unit u. By the time unit u + 1 is requested, all but
      // `inflight` - 1 of the steps before u must have finished.
      if (unit > resident) {
        EXPECT_TRUE(d.Stats().waits - waits0 >= unit - inflight);
        EXPECT_TRUE(d.Stats().dispatched - dispatched0 >= unit - 1);
      }
      return d.Unit(unit);
    });
    plan::Executor exe(d.client, p, plan::MakePlan(p, 1, resident, inflight), &weights);
    EXPECT_EQ(loads, std::vector<int>{0});
    for (int run = 0; run < 2; ++run) {
      loads.clear();
      waits0 = d.Stats().waits;
      dispatched0 = d.Stats().dispatched;
      EXPECT_EQ(First(exe.Run({&x}).at(0)), 111111.f);
      EXPECT_EQ(loads, (std::vector<int>{1, 2, 3, 4, 5}));
    }
  }
}

TEST(PrefetchLoadsUnitsAtTheSameTime) {
  Device d;
  auto p = Chain(8);
  auto x = d.Fill(0);
  for (int prefetch : {1, 2, 3}) {
    std::mutex m;
    std::condition_variable cv;
    int active = 0, most = 0, started = 0;
    const int waits0 = d.Stats().waits;
    plan::WeightStore weights([&](int unit) {
      {
        std::unique_lock<std::mutex> lock(m);
        ++started;
        most = std::max(most, ++active);
        cv.notify_all();
        // Unit u may start once step u - prefetch has made room (inflight 1).
        EXPECT_TRUE(d.Stats().waits - waits0 >= unit - prefetch);
        // The first loads wait for each other, which hangs unless they overlap.
        EXPECT_TRUE(cv.wait_for(lock, std::chrono::seconds(20), [&] { return started >= prefetch; }));
      }
      auto out = d.Unit(unit % 4);
      std::lock_guard<std::mutex> lock(m);
      --active;
      return out;
    });
    plan::Executor exe(d.client, p, plan::MakePlan(p, 1, 0, 1, prefetch), &weights);
    EXPECT_EQ(First(exe.Run({&x}).at(0)), 2222.f);
    EXPECT_EQ(most, prefetch);
    EXPECT_EQ(started, 8);
  }
  EXPECT_TRUE(Throws([&] { plan::Lower(p, plan::MakePlan(p, 1, 0, 1, 0)); }, "prefetch must be positive"));
}

// Two units per stage: the second one is only loaded once the queue has room.
TEST(LoadsWaitForRoomInTheQueue) {
  Device d;
  plan::Program p("wide");
  int add = p.AddKind("add", [](runtime::Graph& g, const std::vector<runtime::Value>& in) {
    return EmitAdd(g, {EmitAdd(g, {in[0], in[1]})[0], in[2]});
  });
  int x = p.Input(kType);
  for (int l = 0; l < 4; ++l) x = p.Stage(add, {x, p.Weights({kType})[0], p.Weights({kType})[0]})[0];
  p.Output(x);
  auto x0 = d.Fill(0);
  for (int inflight : {1, 2}) {
    const int waits0 = d.Stats().waits;
    plan::WeightStore weights([&](int unit) {
      // Unit 2s + 1 belongs to step s and is loaded on demand.
      if (unit % 2) EXPECT_TRUE(d.Stats().waits - waits0 >= unit / 2 - inflight + 1);
      return d.Unit(unit % 5);
    });
    plan::Executor exe(d.client, p, plan::MakePlan(p, 1, 0, inflight), &weights);
    EXPECT_EQ(First(exe.Run({&x0}).at(0)), 11111 + 111.f);
  }
}

TEST(ErrorsSurfaceAndDrain) {
  Device d;
  auto p = Chain(4);
  auto x = d.Fill(0);
  plan::WeightStore good([&](int unit) { return d.Unit(unit); });
  plan::Executor blocking(d.client, p, plan::MakePlan(p, 1, 4, 1), &good);
  plan::Executor queued(d.client, p, plan::MakePlan(p, 1, 4, 4), &good);
  const int baseline = d.Live();
  d.FailNextCompletion();
  EXPECT_TRUE(Throws([&] { (void)blocking.Submit({&x}); }, "late execution error"));
  EXPECT_EQ(d.Live(), baseline);
  d.FailNextCompletion();
  {
    auto run = queued.Submit({&x});
    EXPECT_TRUE(Throws([&] { run.Wait(); }, "late execution error"));
  }
  { auto dropped = queued.Submit({&x}); }
  EXPECT_EQ(d.Live(), baseline);
  EXPECT_EQ(First(queued.Run({&x}).at(0)), 1111.f);
  EXPECT_TRUE(Throws([&] { (void)queued.Submit({}); }, "got 0 inputs, expected 1"));

  // A loader that fails, or returns the wrong tensors, on a streamed unit.
  plan::WeightStore broken([&](int unit) {
    if (unit == 2) throw std::runtime_error("short read");
    return d.Unit(unit);
  });
  plan::Executor streaming(d.client, p, plan::MakePlan(p, 1, 0, 2), &broken);
  EXPECT_TRUE(Throws([&] { (void)streaming.Submit({&x}); }, "short read"));
  d.FailNextCompletion();  // the first dispatch fails before the loader does
  EXPECT_TRUE(Throws([&] { (void)streaming.Submit({&x}); }, "late execution error"));
  EXPECT_TRUE(!std::is_copy_constructible_v<plan::PendingRun> && std::is_move_constructible_v<plan::PendingRun>);
  plan::WeightStore empty([](int) { return std::vector<pjrt::Buffer>(); });
  plan::Executor missing(d.client, p, plan::MakePlan(p, 1, 0), &empty);
  EXPECT_TRUE(Throws([&] { (void)missing.Submit({&x}); }, "has 0 tensors, expected 1"));
  EXPECT_TRUE(Throws([&] { plan::Executor(d.client, p, plan::MakePlan(p)); }, "weight store"));
  EXPECT_TRUE(Throws([&] { plan::Executor(d.client, p, plan::MakePlan(p), &empty); }, "has 0 tensors"));
  {
    auto exe = d.client.Compile(plan::EmitSegment(p, {0, 1}).stablehlo);
    auto w = d.Fill(1);
    auto run = exe.ExecuteAsync({&x, &w});
    EXPECT_EQ(run.TakeOutputs().size(), size_t(1));
    EXPECT_TRUE(run.TakeOutputs().empty());
    EXPECT_TRUE(run.Wait().empty());
    EXPECT_TRUE(Throws([&] { run.TakeOutputs(); }, "already consumed"));
  }
  EXPECT_EQ(d.Live(), baseline + 2 * 1);  // only the two streaming executables are new
}

TEST(DonatedInputMovesIntoTheOutput) {
  Device d;
  plan::Program p("update");
  int add = p.AddKind("add", EmitAdd);
  int x = p.Input(kType), y = p.Input(kType);
  int a = p.Stage(add, {x, y})[0];
  int b = p.Stage(add, {a, y})[0];
  EXPECT_TRUE(Throws([&] { p.Output(b, a); }, "only an input"));
  p.Output(b, x);
  EXPECT_TRUE(p.HasDonatedInput());
  // The first stage reads x last, the second writes the output.
  EXPECT_TRUE(Throws([&] { plan::Lower(p, plan::MakePlan(p, 1)); }, "donated input"));
  auto xb = d.Fill(1), yb = d.Fill(2);
  plan::Executor exe(d.client, p, plan::MakePlan(p, 2));
  auto outs = exe.Run({&xb, &yb});
  EXPECT_EQ(First(outs.at(0)), 5.f);
  EXPECT_TRUE(xb.IsDeleted());
  EXPECT_TRUE(!yb.IsDeleted());
  EXPECT_TRUE(Throws([&] { plan::Tune(d.client, p, {{"g2", plan::MakePlan(p, 2)}}, {&outs[0], &yb}); },
                     "consumes an input"));

  // The donated input is first read by a stage after the one that writes the output.
  plan::Program q("late_reader");
  add = q.AddKind("add", EmitAdd);
  x = q.Input(kType);
  y = q.Input(kType);
  a = q.Stage(add, {y, y})[0];
  b = q.Stage(add, {x, a})[0];
  q.Output(a, x);
  EXPECT_TRUE(Throws([&] { q.Output(b, x); }, "already donated"));
  int n = q.Input("tensor<4x128xf32>");
  EXPECT_TRUE(Throws([&] { q.Output(b, n); }, "type of its donated input"));
  q.Output(b);
  auto xq = d.Fill(1), unused = d.client.FromHost(std::vector<float>(512).data(), PJRT_Buffer_Type_F32, {4, 128});
  outs = plan::Executor(d.client, q, plan::MakePlan(q, 2)).Run({&xq, &yb, &unused});
  EXPECT_EQ(First(outs.at(0)), 4.f);
  EXPECT_EQ(First(outs.at(1)), 5.f);
  EXPECT_TRUE(xq.IsDeleted());

  // The second argument is donated. A later reader makes that impossible.
  plan::Program r("second");
  add = r.AddKind("add", EmitAdd);
  x = r.Input(kType);
  y = r.Input(kType);
  a = r.Stage(add, {x, y})[0];
  r.Output(a, y);
  auto x2 = d.Fill(1), y2 = d.Fill(2);
  outs = plan::Executor(d.client, r, plan::MakePlan(r)).Run({&x2, &y2});
  EXPECT_TRUE(!x2.IsDeleted() && y2.IsDeleted());
  r.Output(r.Stage(add, {a, y})[0]);
  EXPECT_TRUE(Throws([&] { plan::Lower(r, plan::MakePlan(r)); }, "donated input"));
}

TEST(EnumeratesSimplePlansFirst) {
  auto names = [](const std::vector<plan::Candidate>& c) {
    std::string out;
    for (const auto& x : c) out += x.name + " ";
    return out;
  };
  auto p = Chain(6);
  // By stages in flight: 1, 2 2, 3, 4 4, 6 6 6. Four dispatches cover g2's three.
  EXPECT_STREQ(names(plan::EnumeratePlans(p, 6, 4)),
               "g1_i1 g1_i2 g2_i1 g3_i1 g1_i4 g2_i2 g2_i4 g3_i2 g6_i1 ");
  EXPECT_STREQ(names(plan::EnumeratePlans(p, 0, 1)), "g1_i1 ");
  // Independent runs overlap only if the queue holds a whole run.
  EXPECT_STREQ(names(plan::EnumeratePlans(p, 2, 1, 2)), "g1_i1 g2_i1 ");
  EXPECT_STREQ(names(plan::EnumeratePlans(p, 6, 2, 2)), "g1_i1 g1_i2 g2_i1 g3_i1 g2_i2 g3_i2 g6_i1 g3_i2_w2 g6_i1_w2 ");
  EXPECT_STREQ(names(plan::EnumeratePlans(Chain(1), -1, 8, 5)), "g1_i1 g1_i1_w2 g1_i1_w4 ");
  EXPECT_EQ(plan::EnumeratePlans(Chain(1), -1, 1, 1 << 30).size(), size_t(31));
  EXPECT_STREQ(names(plan::EnumeratePlans(p, 0, 2, 1, 4)),
               "g1_i1 g1_i1_p2 g1_i2 g1_i2_p2 g1_i1_p4 g1_i2_p4 ");
  EXPECT_STREQ(names(plan::EnumeratePlans(p, 6, 1, 1, 4)), "g1_i1 g2_i1 g3_i1 g6_i1 ");  // nothing streams
}

TEST(ChoosesTheSimplestPlanWithinTolerance) {
  auto trials = [](std::vector<double> relative) {
    std::vector<plan::Trial> out;
    for (double r : relative) {
      out.emplace_back();
      out.back().relative = r;
    }
    return out;
  };
  auto t = trials({1, .42, .405, .40, .5});
  EXPECT_EQ(plan::Choose(t, .05).fastest, 3);
  EXPECT_EQ(plan::Choose(t, .05).selected, 1);
  EXPECT_EQ(plan::Choose(t, .02).selected, 2);
  EXPECT_EQ(plan::Choose(t, 0).selected, 3);
  t[1].error = t[3].error = "p95 latency above the limit";
  EXPECT_EQ(plan::Choose(t, .05).selected, 2);
  t = trials({1, .97});
  EXPECT_EQ(plan::Choose(t, .05).selected, 0);  // not worth another executable
  // .98 is within 5% of the best, but hardly better than the baseline.
  EXPECT_EQ(plan::Choose(trials({1, .98, .94}), .05).selected, 2);
  for (auto& x : t) x.error = "x";
  EXPECT_EQ(plan::Choose(t, .05).selected, 0);
}

TEST(RoundOrderCancelsDrift) {
  EXPECT_EQ(plan::RoundOrder(0, 3), (std::vector<int>{0, 1, 2}));
  EXPECT_EQ(plan::RoundOrder(1, 3), (std::vector<int>{2, 1, 0}));
  EXPECT_EQ(plan::RoundOrder(2, 3), (std::vector<int>{1, 2, 0}));
  for (int n : {1, 2, 5, 9})
    for (int round = 0; round < 2 * n; round += 2) {
      auto a = plan::RoundOrder(round, n), b = plan::RoundOrder(round + 1, n);
      std::reverse(b.begin(), b.end());
      EXPECT_EQ(a, b);  // every candidate has the same mean position
      std::sort(b.begin(), b.end());
      for (int i = 0; i < n; ++i) EXPECT_EQ(b[size_t(i)], i);
    }
}

// A clock that only device activity moves: 10 us per dispatch and 7 per wait,
// so a run with k dispatches takes exactly 17 k us whatever the host does.
struct FakeClock {
  const Device* d;
  double per_dispatch = 10, per_wait = 7, per_read = 0, now = 0;
  Device::Counts last = d->Stats();
  double operator()() {
    auto s = d->Stats();
    now += per_dispatch * (s.dispatched - last.dispatched) + per_wait * (s.waits - last.waits) + per_read;
    last = s;
    return now;
  }
};

TEST(TuningStatisticsAreExact) {
  Device d;
  auto p = Chain(4);
  auto x = d.Fill(0);
  plan::WeightStore weights([&](int unit) { return d.Unit(unit); });
  auto candidates = plan::EnumeratePlans(p, 4);  // g1_i1 g2_i1 g4_i1
  plan::TuneOptions opt;
  opt.warmup = 3;
  opt.iters = 5;
  opt.rounds = 4;
  opt.holdout_rounds = 2;
  FakeClock clock{&d};
  int reads = 0;
  opt.now_us = [&] {
    // Slow warmup runs: 3 candidates x 3 runs x 2 clock reads.
    clock.per_dispatch = reads++ < 18 ? 1000 : 10;
    return clock();
  };
  auto r = plan::Tune(d.client, p, candidates, {&x}, &weights, opt);
  EXPECT_EQ(r.search.size(), size_t(3));
  for (size_t i = 0; i < 3; ++i) {
    const auto& t = r.search[i];
    EXPECT_EQ(t.round_us, std::vector<double>(4, 17. * t.dispatches));  // not the warmup, per run
    EXPECT_EQ(t.median_us, 17. * t.dispatches);
    EXPECT_EQ(t.p95_us, 17. * t.dispatches);
    EXPECT_EQ(t.relative, t.dispatches / 4.);
  }
  EXPECT_EQ(r.choice.fastest, 2);
  EXPECT_EQ(r.choice.selected, 2);
  EXPECT_EQ(r.holdout.size(), size_t(2));
  EXPECT_EQ(r.holdout[1].round_us, std::vector<double>(2, 17.));
  EXPECT_EQ(r.holdout[1].relative, .25);
  EXPECT_TRUE(r.confirmed);

  // With drift between rounds, only the comparison within a round is exact.
  reads = 0;
  opt.now_us = [&] {
    clock.per_dispatch = 10 + 5 * (reads++ / 36);  // a round reads the clock 36 times
    clock.per_wait = 0;
    return clock();
  };
  opt.warmup = 0;
  r = plan::Tune(d.client, p, candidates, {&x}, &weights, opt);
  EXPECT_EQ(r.search[2].round_us, (std::vector<double>{10, 15, 20, 25}));
  EXPECT_EQ(r.search[2].median_us, 17.5);
  EXPECT_EQ(r.search[2].p95_us, 25.);  // 20 runs, five in each round
  EXPECT_EQ(r.search[2].relative, .25);

  // Two independent runs in flight: each one also sees its neighbor's
  // dispatch and wait, at the same cost per run.
  auto single = Chain(1);
  clock = FakeClock{&d};
  opt.now_us = [&] { return clock(); };
  r = plan::Tune(d.client, single, plan::EnumeratePlans(single, 1, 1, 2), {&x}, &weights, opt);
  EXPECT_EQ(r.search.at(1).window, 2);
  EXPECT_EQ(r.search[1].median_us, 17.);
  EXPECT_EQ(r.search[1].p95_us, 34.);
  EXPECT_EQ(r.choice.selected, 0);

  // The advantage disappears after the search: same choice, not confirmed.
  // Search: 3 candidates x 4 rounds x (2 + 2 x 5) clock reads.
  reads = 0;
  clock = FakeClock{&d};
  opt.now_us = [&] {
    if (reads++ >= 144) clock.per_dispatch = clock.per_wait = 0, clock.per_read = 1;
    return clock();
  };
  r = plan::Tune(d.client, p, candidates, {&x}, &weights, opt);
  EXPECT_EQ(r.choice.selected, 2);
  EXPECT_EQ(r.holdout[1].relative, 1.);
  EXPECT_TRUE(!r.confirmed);

  // Still faster, but too slow for the latency limit.
  reads = 0;
  clock = FakeClock{&d};
  opt.max_p95_us = 100;
  opt.now_us = [&] {
    if (reads++ >= 144) clock.per_dispatch = 1000;
    return clock();
  };
  r = plan::Tune(d.client, p, candidates, {&x}, &weights, opt);
  EXPECT_EQ(r.choice.selected, 2);
  EXPECT_STREQ(r.holdout[1].error, "p95 latency above the limit");
  EXPECT_TRUE(!r.confirmed);

  // A failure in one round only removes that candidate.
  opt.max_p95_us = 0;
  clock = FakeClock{&d};
  reads = 0;
  opt.now_us = [&] {
    if (reads++ == 14) d.FailNextCompletion();  // second candidate, first round
    return clock();
  };
  r = plan::Tune(d.client, p, candidates, {&x}, &weights, opt);
  EXPECT_TRUE(r.search[1].error.find("late execution error") != std::string::npos);
  EXPECT_EQ(r.search[2].relative, .25);
  EXPECT_EQ(r.choice.selected, 2);
  EXPECT_TRUE(r.ToJson().find("\"error\": ") != std::string::npos);

  plan::TuneResult odd;
  odd.search.resize(1);
  odd.search[0].error = "bad \xff \"quoted\"\n";
  odd.search[0].relative = std::numeric_limits<double>::infinity();
  EXPECT_TRUE(odd.ToJson().find("\"relative\": null") != std::string::npos);
  EXPECT_TRUE(odd.ToJson().find("\"error\": \"bad ? \\\"quoted\\\" \"") != std::string::npos);

  opt = plan::TuneOptions();
  opt.iters = 2;
  EXPECT_TRUE(Throws([&] { plan::Tune(d.client, p, {{"w4", plan::MakePlan(p), 4}}, {&x}, &weights, opt); },
                     "at least as many runs"));
}

TEST(TuningChecksOutputsAndSharesModules) {
  Device d;
  auto p = Chain(4);
  auto x = d.Fill(0);
  plan::TuneOptions opt;
  opt.warmup = 1;
  opt.iters = 2;
  opt.rounds = opt.holdout_rounds = 3;
  int compiled = 0;
  opt.executor.on_compile = [&](const plan::CompiledModule&) { ++compiled; };
  plan::WeightStore weights([&](int unit) { return d.Unit(unit); });
  auto candidates = plan::EnumeratePlans(p, 4, 4, 2);
  // g1 i1 i2 i4(w2) g2 i1 i2(w2) g4 i1(w2)
  EXPECT_EQ(candidates.size(), size_t(6 + 3));
  auto r = plan::Tune(d.client, p, candidates, {&x}, &weights, opt);
  EXPECT_EQ(compiled, 3);  // groups of 1, 2 and 4
  EXPECT_EQ(r.search.size(), candidates.size());
  for (const auto& t : r.search) {
    EXPECT_STREQ(t.error, "");
    EXPECT_EQ(t.round_us.size(), size_t(3));
    EXPECT_TRUE(t.median_us > 0 && t.p95_us > 0);
  }
  EXPECT_EQ(r.search[0].relative, 1.0);
  EXPECT_EQ(r.search[0].dispatches, 4);
  EXPECT_STREQ(r.search.back().name, "g4_i1_w2");
  EXPECT_EQ(r.search.back().dispatches, 1);
  EXPECT_STREQ(r.holdout.at(0).name, "g1_i1");
  EXPECT_EQ(r.holdout.at(0).round_us.size(), size_t(3));
  EXPECT_EQ(r.reference.at(0).size(), size_t(8 * 128 * 4));

  // A limit nothing can meet leaves the baseline.
  opt.max_p95_us = 1e-9;
  r = plan::Tune(d.client, p, candidates, {&x}, &weights, opt);
  EXPECT_EQ(r.choice.selected, 0);
  EXPECT_TRUE(!r.confirmed && r.holdout.size() == 1);
  opt.max_p95_us = 0;

  // Weights that change between loads: streamed plans must not win.
  int loads = 0;
  plan::WeightStore unstable([&](int) {
    std::vector<pjrt::Buffer> out;
    out.push_back(d.Fill(float(++loads)));
    return out;
  });
  r = plan::Tune(d.client, p, {{"resident", plan::MakePlan(p, 1, 4)}, {"streamed", plan::MakePlan(p, 1, 0)},
                               {"broken", plan::Plan{}}},
                 {&x}, &unstable, opt);
  EXPECT_TRUE(r.search[1].error.find("output 0 differs from the baseline in ") == 0);
  EXPECT_TRUE(r.search[2].error.find("cover every stage") != std::string::npos);
  EXPECT_EQ(r.choice.selected, 0);
  EXPECT_TRUE(Throws([&] { plan::Tune(d.client, p, {}, {&x}, &weights, opt); }, "no candidates"));

  // The same with a change only in the last row, which the caller says is padding.
  plan::WeightStore padded([&](int) {
    std::vector<float> data(8 * 128, 1.f);
    data.back() = float(++loads);
    std::vector<pjrt::Buffer> out;
    out.push_back(d.client.FromHost(data.data(), PJRT_Buffer_Type_F32, {8, 128}));
    return out;
  });
  std::vector<plan::Candidate> two = {{"resident", plan::MakePlan(p, 1, 4)}, {"streamed", plan::MakePlan(p, 1, 0)}};
  r = plan::Tune(d.client, p, two, {&x}, &padded, opt);
  EXPECT_TRUE(r.search[1].error.find("first at " + std::to_string(4 * (8 * 128 - 1))) != std::string::npos ||
              r.search[1].error.find("first at " + std::to_string(4 * (8 * 128 - 1) + 2)) != std::string::npos);
  opt.valid_bytes = {7 * 128 * 4};
  r = plan::Tune(d.client, p, two, {&x}, &padded, opt);
  EXPECT_STREQ(r.search[1].error, "");
  opt.valid_bytes = {1, 2};
  EXPECT_TRUE(Throws([&] { plan::Tune(d.client, p, two, {&x}, &padded, opt); }, "one entry per output"));
}

TUDA_TEST_MAIN()
