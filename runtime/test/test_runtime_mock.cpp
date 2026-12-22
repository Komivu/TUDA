// End-to-end test of tuda_pjrt + tuda_pack against the mock PJRT plugin
// (test double, see mock_pjrt_plugin.cpp). TUDA_MOCK_PJRT_PLUGIN is the path
// of the built mock plugin, injected by CMake.
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "test_harness.h"
#include "tuda/pack/stablehlo_builder.h"
#include "tuda/runtime/buckets.h"
#include "tuda/runtime/graph.h"
#include "tuda/runtime/pjrt.h"

#include <filesystem>
#include <fstream>
#include <unistd.h>

using namespace tuda;

static std::string VectorAddProgram() {
  pack::BackendConfig cfg;
  cfg.body = "TUDA-PLACEHOLDER";
  return pack::StableHloCustomCallBuilder("vector_add")
      .AddOperand(*pack::TensorType::Parse("f32[32,128]"))
      .AddOperand(*pack::TensorType::Parse("f32[32,128]"))
      .AddResult(*pack::TensorType::Parse("f32[32,128]"))
      .SetBackendConfig(cfg)
      .Build();
}

static int LiveObjects(const pjrt::Plugin& p) {
  auto fn = reinterpret_cast<int (*)()>(p.Symbol("TudaMockPjrt_LiveObjects"));
  return fn ? fn() : -1;
}

struct ExecutionStats {
  int dispatched, waits, last_waited, output_queries;
};

static ExecutionStats Stats(const pjrt::Plugin& p) {
  auto fn = reinterpret_cast<void (*)(int*, int*, int*, int*)>(p.Symbol("TudaMockPjrt_ExecutionStats"));
  if (!fn) throw std::runtime_error("missing mock execution counters");
  ExecutionStats s{};
  fn(&s.dispatched, &s.waits, &s.last_waited, &s.output_queries);
  return s;
}

static void FailNextCompletion(const pjrt::Plugin& p, bool await_error, bool destroy_error) {
  auto fn = reinterpret_cast<void (*)(bool, bool)>(p.Symbol("TudaMockPjrt_FailNextCompletion"));
  if (!fn) throw std::runtime_error("missing mock error injection");
  fn(await_error, destroy_error);
}

static pjrt::Buffer FilledBuffer(const pjrt::Client& client, float value) {
  std::vector<float> data(32 * 128, value);
  return client.FromHost(data.data(), PJRT_Buffer_Type_F32, {32, 128});
}

static void ExpectEmptyExecution(pjrt::Execution& run) {
  bool rejected = false;
  try { run.Wait(); } catch (const std::logic_error&) { rejected = true; }
  EXPECT_TRUE(rejected);
}

TEST(LoadMissingPluginThrows) {
  bool threw = false;
  try { pjrt::Plugin::Load("/nonexistent/libnothing.so"); } catch (const pjrt::Error& e) {
    threw = true;
    EXPECT_EQ(e.code(), PJRT_Error_Code_NOT_FOUND);
  }
  EXPECT_TRUE(threw);
}

TEST(VectorAddEndToEnd) {
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  EXPECT_EQ(plugin->major_version(), PJRT_API_MAJOR);
  {
    auto client = pjrt::Client::Create(plugin);
    EXPECT_STREQ(client.PlatformName(), "tuda-mock");
    EXPECT_EQ(client.AddressableDevices().size(), size_t(1));

    std::string program = VectorAddProgram();
    auto exe = client.Compile(program);
    auto last_program = reinterpret_cast<const char* (*)()>(plugin->Symbol("TudaMockPjrt_LastProgram"));
    auto last_opts = reinterpret_cast<const char* (*)(size_t*)>(plugin->Symbol("TudaMockPjrt_LastCompileOptions"));
    EXPECT_STREQ(last_program(), program);
    size_t n = 0;
    const char* o = last_opts(&n);
    EXPECT_STREQ(std::string(o, n), pjrt::CompileOptions{}.Serialize());
    EXPECT_EQ(exe.NumOutputs(), size_t(1));

    std::vector<float> x(32 * 128), y(32 * 128);
    for (size_t i = 0; i < x.size(); ++i) { x[i] = float(i); y[i] = 0.5f * float(i) + 1.0f; }
    auto bx = client.FromHost(x.data(), PJRT_Buffer_Type_F32, {32, 128});
    auto by = client.FromHost(y.data(), PJRT_Buffer_Type_F32, {32, 128});
    auto outs = exe.Execute({&bx, &by});
    EXPECT_EQ(outs.size(), size_t(1));
    EXPECT_EQ(outs[0].Dimensions(), (std::vector<int64_t>{32, 128}));
    EXPECT_EQ(outs[0].ElementType(), PJRT_Buffer_Type_F32);
    auto r = outs[0].ToHostAs<float>();
    EXPECT_EQ(r.size(), x.size());
    size_t bad = 0;
    for (size_t i = 0; i < r.size(); ++i) bad += r[i] != x[i] + y[i];
    EXPECT_EQ(bad, size_t(0));

    // Moves keep ownership single.
    pjrt::Buffer moved = std::move(outs[0]);
    EXPECT_TRUE(outs[0].get() == nullptr && moved.get() != nullptr);

    // Batched host-to-device upload matches single FromHost.
    auto batch = client.FromHostBatch({
        {x.data(), PJRT_Buffer_Type_F32, {32, 128}},
        {y.data(), PJRT_Buffer_Type_F32, {32, 128}},
    });
    EXPECT_EQ(batch.size(), size_t(2));
    auto r_batch = exe.Execute({&batch[0], &batch[1]})[0].ToHostAs<float>();
    EXPECT_EQ(r_batch.size(), x.size());
    size_t bad_batch = 0;
    for (size_t i = 0; i < r_batch.size(); ++i) bad_batch += r_batch[i] != x[i] + y[i];
    EXPECT_EQ(bad_batch, size_t(0));
  }
  EXPECT_EQ(LiveObjects(*plugin), 0);  // RAII released every buffer/event/executable/client/error
}

TEST(AsyncDispatchAndReverseWait) {
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  const auto before = Stats(*plugin);
  {
    auto client = pjrt::Client::Create(plugin);
    auto exe = client.Compile(VectorAddProgram());
    auto a = FilledBuffer(client, 2.f), b = FilledBuffer(client, 3.f);
    EXPECT_EQ(exe.NumOutputs(), size_t(1));
    EXPECT_EQ(exe.NumOutputs(), size_t(1));
    auto first = exe.ExecuteAsync({&a, &b});
    auto second = exe.ExecuteAsync({&b, &b});
    EXPECT_EQ(Stats(*plugin).dispatched, before.dispatched + 2);
    EXPECT_EQ(Stats(*plugin).waits, before.waits);
    auto out2 = second.Wait();
    EXPECT_EQ(Stats(*plugin).last_waited, before.dispatched + 2);
    EXPECT_EQ(Stats(*plugin).waits, before.waits + 1);
    EXPECT_EQ(out2.at(0).ToHostAs<float>(), std::vector<float>(32 * 128, 6.f));
    ExpectEmptyExecution(second);
    auto out1 = first.Wait();
    EXPECT_EQ(Stats(*plugin).last_waited, before.dispatched + 1);
    EXPECT_EQ(out1.at(0).ToHostAs<float>(), std::vector<float>(32 * 128, 5.f));
    ExpectEmptyExecution(first);
    EXPECT_EQ(Stats(*plugin).waits, before.waits + 2);

    // The cached output count follows the executable through a move. A
    // separately loaded program must maintain its own count.
    auto moved = std::move(exe);
    auto sync = moved.Execute({&a, &a});
    EXPECT_EQ(sync.at(0).ToHostAs<float>(), std::vector<float>(32 * 128, 4.f));
    EXPECT_EQ(Stats(*plugin).output_queries, before.output_queries + 1);
    auto other = client.Deserialize(moved.Serialize());
    EXPECT_EQ(other.NumOutputs(), size_t(1));
    EXPECT_EQ(other.NumOutputs(), size_t(1));
    EXPECT_EQ(Stats(*plugin).output_queries, before.output_queries + 2);
  }
  EXPECT_EQ(Stats(*plugin).waits, before.waits + 3);
  EXPECT_EQ(LiveObjects(*plugin), 0);
}

TEST(AsyncExecutionOutlivesSubmitter) {
  static_assert(!std::is_copy_constructible_v<pjrt::Execution>);
  static_assert(!std::is_copy_assignable_v<pjrt::Execution>);
  static_assert(std::is_nothrow_destructible_v<pjrt::Execution>);
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  int waits = Stats(*plugin).waits;
  {
    pjrt::Execution run;
    ExpectEmptyExecution(run);
    {
      auto client = pjrt::Client::Create(plugin);
      auto exe = client.Compile(VectorAddProgram());
      auto a = FilledBuffer(client, -2.f), b = FilledBuffer(client, 1.25f);
      run = exe.ExecuteAsync({&a, &b});
    }
    // All submitting handles have been released. Only the completion and
    // its outputs retain the client until the result is consumed.
    pjrt::Execution moved(std::move(run));
    ExpectEmptyExecution(run);
    EXPECT_EQ(Stats(*plugin).waits, waits);
    auto out = moved.Wait();
    EXPECT_EQ(out.at(0).ToHostAs<float>(), std::vector<float>(32 * 128, -0.75f));
    ExpectEmptyExecution(moved);
  }
  EXPECT_EQ(Stats(*plugin).waits, waits + 1);
  EXPECT_EQ(LiveObjects(*plugin), 0);
}

TEST(AsyncMoveAssignmentDrainsReplacedExecution) {
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  {
    auto client = pjrt::Client::Create(plugin);
    auto exe = client.Compile(VectorAddProgram());
    auto a = FilledBuffer(client, 2.f), b = FilledBuffer(client, 3.f);
    const auto before = Stats(*plugin);
    FailNextCompletion(*plugin, true, false);
    auto slot = exe.ExecuteAsync({&a, &a});
    auto next = exe.ExecuteAsync({&a, &b});
    slot = std::move(next);
    ExpectEmptyExecution(next);
    EXPECT_EQ(Stats(*plugin).waits, before.waits + 1);
    EXPECT_EQ(Stats(*plugin).last_waited, before.dispatched + 1);
    auto result = slot.Wait();
    EXPECT_EQ(result.at(0).ToHostAs<float>(), std::vector<float>(32 * 128, 5.f));
    EXPECT_EQ(Stats(*plugin).waits, before.waits + 2);
    EXPECT_EQ(Stats(*plugin).last_waited, before.dispatched + 2);
  }
  EXPECT_EQ(LiveObjects(*plugin), 0);
}

TEST(AsyncCompletionErrorsAndNoThrowDrain) {
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  {
    auto client = pjrt::Client::Create(plugin);
    auto exe = client.Compile(VectorAddProgram());
    auto a = FilledBuffer(client, 3.f);
    const int baseline = LiveObjects(*plugin);
    for (auto [await_error, destroy_error] :
         {std::pair{true, false}, std::pair{false, true}, std::pair{true, true}}) {
      int waits = Stats(*plugin).waits;
      FailNextCompletion(*plugin, await_error, destroy_error);
      {
        auto run = exe.ExecuteAsync({&a, &a});
        EXPECT_EQ(Stats(*plugin).waits, waits);
        bool threw = false;
        try {
          run.Wait();
        } catch (const pjrt::Error& e) {
          threw = true;
          EXPECT_EQ(e.code(), PJRT_Error_Code_INTERNAL);
          // The execution error takes precedence over a cleanup error.
          const char* expected = await_error ? "late execution error" : "execution event destroy error";
          EXPECT_TRUE(std::string(e.what()).find(expected) != std::string::npos);
        }
        EXPECT_TRUE(threw);
        ExpectEmptyExecution(run);
      }
      EXPECT_EQ(Stats(*plugin).waits, waits + 1);
      EXPECT_EQ(LiveObjects(*plugin), baseline);

      FailNextCompletion(*plugin, await_error, destroy_error);
      { auto abandoned = exe.ExecuteAsync({&a, &a}); }
      EXPECT_EQ(Stats(*plugin).waits, waits + 2);
      EXPECT_EQ(LiveObjects(*plugin), baseline);
    }
    // Submit-time failures have no completion to drain.
    int waits = Stats(*plugin).waits;
    bool threw = false;
    try { (void)exe.ExecuteAsync({&a}); } catch (const pjrt::Error&) { threw = true; }
    EXPECT_TRUE(threw);
    EXPECT_EQ(Stats(*plugin).waits, waits);
    EXPECT_EQ(LiveObjects(*plugin), baseline);

    auto foreign = FilledBuffer(pjrt::Client::Create(plugin), 1.f);
    pjrt::Buffer empty;
    for (const auto* invalid : std::vector<const pjrt::Buffer*>{nullptr, &empty, &foreign}) {
      bool rejected = false;
      try { (void)exe.ExecuteAsync({&a, invalid}); } catch (const pjrt::Error& e) {
        rejected = true;
        EXPECT_EQ(e.code(), PJRT_Error_Code_INVALID_ARGUMENT);
      }
      EXPECT_TRUE(rejected);
    }
    EXPECT_EQ(Stats(*plugin).waits, waits);
  }
  EXPECT_EQ(LiveObjects(*plugin), 0);
}

TEST(CompileErrorIsReportedAndDestroyed) {
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  {
    auto client = pjrt::Client::Create(plugin);
    bool threw = false;
    try { client.Compile("module {}"); } catch (const pjrt::Error& e) {
      threw = true;
      EXPECT_EQ(e.code(), PJRT_Error_Code_INVALID_ARGUMENT);
      EXPECT_TRUE(std::string(e.what()).find("PJRT_Client_Compile: [mock-pjrt]") != std::string::npos);
    }
    EXPECT_TRUE(threw);
  }
  EXPECT_EQ(LiveObjects(*plugin), 0);
}

TEST(GraphOfTwoKernelsRunsAsOneProgram) {
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  {
    auto client = pjrt::Client::Create(plugin);
    std::string add = VectorAddProgram();
    runtime::Graph g("two_adds");
    auto x = g.Input("f32", {32, 128});
    auto y = g.Input("f32", {32, 128});
    auto z = g.Input("f32", {32, 128});
    auto s = g.Call(add, {x, y})[0];
    auto t = g.Call(add, {s, z})[0];
    g.Output(t);
    g.Output(s);
    auto exe = client.Compile(g.ToStableHlo());
    EXPECT_EQ(exe.NumOutputs(), size_t(2));
    std::vector<float> a(32 * 128), b(32 * 128), c(32 * 128);
    for (size_t i = 0; i < a.size(); ++i) { a[i] = float(i); b[i] = 2.0f; c[i] = -0.25f * float(i); }
    auto ba = client.FromHost(a.data(), PJRT_Buffer_Type_F32, {32, 128});
    auto bb = client.FromHost(b.data(), PJRT_Buffer_Type_F32, {32, 128});
    auto bc = client.FromHost(c.data(), PJRT_Buffer_Type_F32, {32, 128});
    auto outs = exe.Execute({&ba, &bb, &bc});
    EXPECT_EQ(outs.size(), size_t(2));
    auto r0 = outs[0].ToHostAs<float>(), r1 = outs[1].ToHostAs<float>();
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += r0[i] != (a[i] + b[i]) + c[i] || r1[i] != a[i] + b[i];
    EXPECT_EQ(bad, size_t(0));
  }
  EXPECT_EQ(LiveObjects(*plugin), 0);
}

TEST(DonatedInputIsDeletedAfterExecute) {
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  {
    auto client = pjrt::Client::Create(plugin);
    runtime::Graph g("acc");
    auto x = g.Input("f32", {32, 128});
    auto y = g.Input("f32", {32, 128});
    g.Output(g.Call(VectorAddProgram(), {x, y})[0], x);
    auto exe = client.Compile(g.ToStableHlo());
    std::vector<float> a(32 * 128, 1.0f), b(32 * 128, 0.5f);
    auto ba = client.FromHost(a.data(), PJRT_Buffer_Type_F32, {32, 128});
    auto bb = client.FromHost(b.data(), PJRT_Buffer_Type_F32, {32, 128});
    EXPECT_TRUE(!ba.IsDeleted());
    auto r = exe.Execute({&ba, &bb})[0].ToHostAs<float>();
    EXPECT_TRUE(r[0] == 1.5f && r.back() == 1.5f);
    EXPECT_TRUE(ba.IsDeleted());
    EXPECT_TRUE(!bb.IsDeleted());
    bool threw = false;
    try { exe.Execute({&ba, &bb}); } catch (const pjrt::Error&) { threw = true; }
    EXPECT_TRUE(threw);
  }
  EXPECT_EQ(LiveObjects(*plugin), 0);
}

TEST(CompileCachedHitsAndRecoversFromBadFiles) {
  namespace fs = std::filesystem;
  fs::path dir = fs::temp_directory_path() / ("tuda_pjrt_cache_test_" + std::to_string(getpid()));
  fs::remove_all(dir);
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  {
    auto client = pjrt::Client::Create(plugin);
    EXPECT_STREQ(client.PlatformVersion(), "mock-1");
    std::string program = VectorAddProgram();
    std::string opts = pjrt::CompileOptions{}.Serialize();
    std::string key = client.CacheKey(program, opts);
    EXPECT_EQ(key.size(), size_t(16 + 5));
    EXPECT_TRUE(key != client.CacheKey(program + " ", opts));
    bool hit = true;
    auto e1 = client.CompileCached(program, dir.string(), opts, "mlir", &hit);
    EXPECT_TRUE(!hit);
    EXPECT_TRUE(fs::exists(dir / key));
    auto e2 = client.CompileCached(program, dir.string(), opts, "mlir", &hit);
    EXPECT_TRUE(hit);
    // The cached executable runs.
    std::vector<float> x(32 * 128, 1.5f), y(32 * 128, 2.0f);
    auto bx = client.FromHost(x.data(), PJRT_Buffer_Type_F32, {32, 128});
    auto by = client.FromHost(y.data(), PJRT_Buffer_Type_F32, {32, 128});
    auto r = e2.Execute({&bx, &by})[0].ToHostAs<float>();
    EXPECT_TRUE(r.size() == x.size() && r[0] == 3.5f && r.back() == 3.5f);
    // A corrupt file is recompiled and replaced.
    { std::ofstream(dir / key, std::ios::binary | std::ios::trunc) << "garbage"; }
    auto e3 = client.CompileCached(program, dir.string(), opts, "mlir", &hit);
    EXPECT_TRUE(!hit);
    client.CompileCached(program, dir.string(), opts, "mlir", &hit);
    EXPECT_TRUE(hit);
    // Serialize/Deserialize directly.
    auto e4 = client.Deserialize(e1.Serialize());
    EXPECT_EQ(e4.NumOutputs(), size_t(1));
  }
  EXPECT_EQ(LiveObjects(*plugin), 0);
  fs::remove_all(dir);
}

// A kernel with a run-time row grid: leading s32[] extent, then x + y over
// `rows` rows (the mock adds 8 * extent rows).
static std::string DynAddProgram(int64_t rows) {
  pack::BackendConfig cfg;
  cfg.body = "TUDA-PLACEHOLDER";
  std::string t = "f32[" + std::to_string(rows) + ",128]";
  return pack::StableHloCustomCallBuilder("dyn_add")
      .AddOperand(*pack::TensorType::Parse("s32[]"))
      .AddOperand(*pack::TensorType::Parse(t))
      .AddOperand(*pack::TensorType::Parse(t))
      .AddResult(*pack::TensorType::Parse(t))
      .SetBackendConfig(cfg)
      .Build();
}

// One program per bucket; n arrives as an s32 input, the graph computes the
// grid extent ceil(n / 8), rows past it are not computed.
static std::string DynGraph(int64_t bucket) {
  runtime::Graph g("dyn");
  auto n = g.Input("s32", {});
  auto x = g.Input("f32", {bucket, 128});
  auto y = g.Input("f32", {bucket, 128});
  auto e = g.CeilDiv(n, 8);
  auto s = g.Call(DynAddProgram(bucket), {e, x, y})[0];
  g.Output(g.Call(DynAddProgram(bucket), {e, s, y})[0]);
  return g.ToStableHlo();
}

TEST(BucketedProgramCompilesOncePerBucket) {
  namespace fs = std::filesystem;
  fs::path dir = fs::temp_directory_path() / ("tuda_bucket_test_" + std::to_string(getpid()));
  fs::remove_all(dir);
  auto plugin = pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  {
    auto client = pjrt::Client::Create(plugin);
    int built = 0;
    auto build = [&](int64_t b) { ++built; return DynGraph(b); };
    runtime::BucketedProgram prog(client, runtime::Buckets({64, 32}), build, dir.string());
    for (int64_t n : {1, 13, 32, 20, 33, 64, 50, 7}) {
      auto e = prog.Get(n);
      EXPECT_EQ(e.bucket, n <= 32 ? int64_t(32) : int64_t(64));
      std::vector<float> xs(size_t(n) * 128), ys(size_t(n) * 128);
      for (size_t i = 0; i < xs.size(); ++i) { xs[i] = float(i % 1000); ys[i] = 0.5f; }
      auto px = runtime::PadRows(xs.data(), n, 128 * 4, e.bucket);
      auto py = runtime::PadRows(ys.data(), n, 128 * 4, e.bucket);
      int32_t n32 = int32_t(n);
      auto bn = client.FromHost(&n32, PJRT_Buffer_Type_S32, {});
      auto bx = client.FromHost(px.data(), PJRT_Buffer_Type_F32, {e.bucket, 128});
      auto by = client.FromHost(py.data(), PJRT_Buffer_Type_F32, {e.bucket, 128});
      auto r = e.exe->Execute({&bn, &bx, &by})[0].ToHostAs<float>();
      // The first n rows are x + 2y; rows from ceil(n / 8) * 8 on were never computed.
      size_t bad = 0;
      for (size_t i = 0; i < xs.size(); ++i) bad += r[i] != xs[i] + 1.0f;
      size_t done = size_t((n + 7) / 8 * 8) * 128;
      for (size_t i = done; i < r.size(); ++i) bad += r[i] != 0.0f;
      EXPECT_EQ(bad, size_t(0));
    }
    EXPECT_EQ(built, 2);
    EXPECT_EQ(prog.stats().compiles, 2);
    EXPECT_EQ(prog.stats().cache_loads, 0);
    EXPECT_EQ(prog.stats().reuses, 6);
    // A second process (here: a second BucketedProgram) loads from the cache.
    runtime::BucketedProgram again(client, runtime::Buckets({32, 64}), build, dir.string());
    again.Get(40);
    again.Get(5);
    EXPECT_EQ(again.stats().compiles, 0);
    EXPECT_EQ(again.stats().cache_loads, 2);
    bool threw = false;
    try { prog.Get(65); } catch (const std::out_of_range&) { threw = true; }
    EXPECT_TRUE(threw);
  }
  EXPECT_EQ(LiveObjects(*plugin), 0);
  fs::remove_all(dir);
}

TEST(BucketsAndPadRows) {
  runtime::Buckets b({4096, 1024, 16384});
  EXPECT_EQ(b.For(1), int64_t(1024));
  EXPECT_EQ(b.For(1024), int64_t(1024));
  EXPECT_EQ(b.For(1025), int64_t(4096));
  EXPECT_EQ(b.max(), int64_t(16384));
  bool t1 = false, t2 = false, t3 = false;
  try { b.For(0); } catch (const std::out_of_range&) { t1 = true; }
  try { runtime::Buckets({8, 8}); } catch (const std::invalid_argument&) { t2 = true; }
  int x[3] = {1, 2, 3};
  try { runtime::PadRows(x, 3, 4, 2); } catch (const std::invalid_argument&) { t3 = true; }
  EXPECT_TRUE(t1 && t2 && t3);
  auto p = runtime::PadRows(x, 3, 4, 5);
  EXPECT_EQ(p.size(), size_t(20));
  EXPECT_TRUE(p[8] == 3 && p[12] == 0 && p[19] == 0);
}

TUDA_TEST_MAIN()
