// tuda::runtime::Graph: module text and error checks (no plugin needed).
#include <limits>
#include <stdexcept>
#include <string>

#include "test_harness.h"
#include "tuda/pack/stablehlo_builder.h"
#include "tuda/runtime/graph.h"

using namespace tuda;

static std::string Kernel(const char* name, const char* a, const char* b, const char* r) {
  pack::BackendConfig cfg;
  cfg.body = "BODY{\"x\"}";  // braces and quotes inside the backend_config string
  return pack::StableHloCustomCallBuilder(name)
      .AddOperand(*pack::TensorType::Parse(a))
      .AddOperand(*pack::TensorType::Parse(b))
      .AddResult(*pack::TensorType::Parse(r))
      .SetBackendConfig(cfg)
      .Build();
}

template <typename F> static bool Throws(F f, const char* needle) {
  try { f(); } catch (const std::invalid_argument& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return true;
    std::fprintf(stderr, "  wrong message: %s\n", e.what());
    return false;
  }
  return false;
}

TEST(ParseCustomCall) {
  std::string m = Kernel("k", "f32[8,128]", "s32[]", "bf16[4,8,128]");
  runtime::CustomCallOp op = runtime::ParseCustomCall(m);
  EXPECT_EQ(op.operand_types, (std::vector<std::string>{"tensor<8x128xf32>", "tensor<i32>"}));
  EXPECT_EQ(op.result_types, (std::vector<std::string>{"tensor<4x8x128xbf16>"}));
  EXPECT_TRUE(op.attributes.front() == '{' && op.attributes.back() == '}');
  EXPECT_TRUE(op.attributes.find("kernel_name = \"k\"") != std::string::npos);
  EXPECT_TRUE(op.attributes.find("result_layouts") != std::string::npos);
  // The whole op text reappears unchanged in the module.
  EXPECT_TRUE(m.find(op.attributes) != std::string::npos);
}

TEST(ParseMultiResult) {
  pack::BackendConfig cfg;
  cfg.body = "B";
  std::string m = pack::StableHloCustomCallBuilder("two")
                      .AddOperand(*pack::TensorType::Parse("f32[8,128]"))
                      .AddResult(*pack::TensorType::Parse("f32[8,128]"))
                      .AddResult(*pack::TensorType::Parse("s32[8,128]"))
                      .SetBackendConfig(cfg)
                      .Build();
  auto op = runtime::ParseCustomCall(m);
  EXPECT_EQ(op.result_types, (std::vector<std::string>{"tensor<8x128xf32>", "tensor<8x128xi32>"}));
  runtime::Graph g;
  auto x = g.Input("f32", {8, 128});
  auto r = g.Call(m, {x});
  EXPECT_EQ(r.size(), size_t(2));
  EXPECT_STREQ(r[1].ssa, "%v0#1");
  g.Output(r[1]);
  g.Output(r[0]);
  std::string t = g.ToStableHlo();
  EXPECT_TRUE(t.find("%v0:2 = stablehlo.custom_call @tpu_custom_call(%arg0) {") != std::string::npos);
  EXPECT_TRUE(t.find("-> (tensor<8x128xi32>, tensor<8x128xf32>) {") != std::string::npos);
  EXPECT_TRUE(t.find("return %v0#1, %v0#0 : tensor<8x128xi32>, tensor<8x128xf32>") != std::string::npos);
}

TEST(ChainTwoKernels) {
  std::string mm = Kernel("matmul", "f32[128,128]", "f32[128,128]", "f32[128,128]");
  std::string add = Kernel("vector_add", "f32[128,128]", "f32[128,128]", "f32[128,128]");
  runtime::Graph g("mlp");
  auto x = g.Input("f32", {128, 128});
  auto w = g.Input("f32", {128, 128});
  auto b = g.Input("f32", {128, 128});
  auto y = g.Call(mm, {x, w})[0];
  auto z = g.Call(add, {y, b})[0];
  g.Output(z);
  EXPECT_EQ(g.num_calls(), size_t(2));
  std::string t = g.ToStableHlo();
  EXPECT_TRUE(t.rfind("module @mlp attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n", 0) == 0);
  EXPECT_TRUE(t.find("func.func public @main(%arg0: tensor<128x128xf32>, %arg1: tensor<128x128xf32>, "
                     "%arg2: tensor<128x128xf32>) -> tensor<128x128xf32> {") != std::string::npos);
  EXPECT_TRUE(t.find("%v0 = stablehlo.custom_call @tpu_custom_call(%arg0, %arg1) {") != std::string::npos);
  EXPECT_TRUE(t.find("%v1 = stablehlo.custom_call @tpu_custom_call(%v0, %arg2) {") != std::string::npos);
  EXPECT_TRUE(t.find("kernel_name = \"matmul\"") < t.find("kernel_name = \"vector_add\""));
  EXPECT_TRUE(t.find("return %v1 : tensor<128x128xf32>") != std::string::npos);
  // A one-call graph is the kernel module up to names.
  runtime::Graph one("tuda_vector_add");
  auto p = one.Input("f32", {128, 128});
  auto q = one.Input("f32", {128, 128});
  one.Output(one.Call(add, {p, q})[0]);
  std::string expect = add;
  expect.replace(expect.find("%0 ="), 4, "%v0 =");
  expect.replace(expect.find("return %0"), 9, "return %v0");
  EXPECT_STREQ(one.ToStableHlo(), expect);
}

TEST(Errors) {
  std::string add = Kernel("vector_add", "f32[8,128]", "f32[8,128]", "f32[8,128]");
  runtime::Graph g;
  auto x = g.Input("f32", {8, 128});
  auto h = g.Input("bf16", {8, 128});
  EXPECT_TRUE(Throws([&] { g.Call(add, {x}); }, "takes 2 operands, got 1"));
  EXPECT_TRUE(Throws([&] { g.Call(add, {x, h}); }, "operand 1 is tensor<8x128xbf16>, the kernel wants tensor<8x128xf32>"));
  runtime::Graph other;
  auto o = other.Input("f32", {8, 128});
  EXPECT_TRUE(Throws([&] { g.Call(add, {x, o}); }, "not from this graph"));
  EXPECT_TRUE(Throws([&] { g.ToStableHlo(); }, "no outputs"));
  EXPECT_TRUE(Throws([&] { g.Input("f99", {1}); }, "unknown dtype"));
  EXPECT_TRUE(Throws([&] { runtime::ParseCustomCall("module {}"); }, "no stablehlo.custom_call"));
  EXPECT_TRUE(Throws([&] { runtime::ParseCustomCall(add + add); }, "more than one"));
  g.Call(add, {x, x});
  EXPECT_TRUE(Throws([&] { g.Input("f32", {1}); }, "before the first Call"));
}

TEST(OutputReusesInputBuffer) {
  std::string add = Kernel("vector_add", "f32[8,128]", "f32[8,128]", "f32[8,128]");
  runtime::Graph g;
  auto x = g.Input("f32", {8, 128});
  auto y = g.Input("f32", {8, 128});
  auto h = g.Input("bf16", {8, 128});
  auto s = g.Call(add, {x, y})[0];
  auto t = g.Call(add, {s, y})[0];
  g.Output(s);
  g.Output(t, y);
  std::string m = g.ToStableHlo();
  EXPECT_TRUE(m.find("@main(%arg0: tensor<8x128xf32>, %arg1: tensor<8x128xf32> {tf.aliasing_output = 1 : i32}, "
                     "%arg2: tensor<8x128xbf16>) -> (tensor<8x128xf32>, tensor<8x128xf32>)") != std::string::npos);
  EXPECT_TRUE(Throws([&] { g.Output(s, s); }, "must be a graph input"));
  EXPECT_TRUE(Throws([&] { g.Output(s, h); }, "cannot reuse the buffer of %arg2 (tensor<8x128xbf16>)"));
  EXPECT_TRUE(Throws([&] { g.Output(s, y); }, "already reused"));
}

TEST(KernelAliasCarriesIntoGraph) {
  pack::BackendConfig cfg;
  cfg.body = "B";
  std::string acc = pack::StableHloCustomCallBuilder("acc")
                        .AddOperand(*pack::TensorType::Parse("f32[8,128]"))
                        .AddOperand(*pack::TensorType::Parse("f32[8,128]"))
                        .AddResult(*pack::TensorType::Parse("f32[8,128]"))
                        .AddInputOutputAlias(0, 0)
                        .SetBackendConfig(cfg)
                        .Build();
  runtime::Graph g;
  auto x = g.Input("f32", {8, 128});
  auto y = g.Input("f32", {8, 128});
  g.Output(g.Call(acc, {x, y})[0], x);
  std::string m = g.ToStableHlo();
  EXPECT_TRUE(m.find("output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], "
                     "operand_index = 0, operand_tuple_indices = []>]") != std::string::npos);
  EXPECT_TRUE(m.find("%arg0: tensor<8x128xf32> {tf.aliasing_output = 0 : i32}") != std::string::npos);
}

TEST(ScalarOpsForRunTimeExtents) {
  pack::BackendConfig cfg;
  cfg.body = "B";
  std::string dyn = pack::StableHloCustomCallBuilder("dyn")
                        .AddOperand(*pack::TensorType::Parse("s32[]"))
                        .AddOperand(*pack::TensorType::Parse("s32[1]"))
                        .AddOperand(*pack::TensorType::Parse("f32[4096,128]"))
                        .AddResult(*pack::TensorType::Parse("f32[4096,128]"))
                        .SetBackendConfig(cfg)
                        .Build();
  runtime::Graph g("dyn");
  auto n = g.Input("s32", {});
  auto x = g.Input("f32", {4096, 128});
  auto e = g.CeilDiv(n, 2048);
  EXPECT_STREQ(g.CeilDiv(n, 2048).ssa, e.ssa);  // same value, no new op
  EXPECT_STREQ(g.CeilDiv(n, 1).ssa, n.ssa);
  auto n1 = g.Reshape(n, {1});
  EXPECT_STREQ(n1.type, "tensor<1xi32>");
  EXPECT_STREQ(g.Reshape(n1, {1}).ssa, n1.ssa);
  auto y = g.Call(dyn, {e, n1, x})[0];
  g.Output(y);
  EXPECT_EQ(g.num_scalar_ops(), size_t(5));
  std::string t = g.ToStableHlo();
  EXPECT_TRUE(t.find("func.func public @main(%arg0: tensor<i32>, %arg1: tensor<4096x128xf32>)") != std::string::npos);
  EXPECT_TRUE(t.find("    %s0 = stablehlo.constant dense<2047> : tensor<i32>\n"
                     "    %s1 = stablehlo.add %arg0, %s0 : tensor<i32>\n"
                     "    %s2 = stablehlo.constant dense<2048> : tensor<i32>\n"
                     "    %s3 = stablehlo.divide %s1, %s2 : tensor<i32>\n"
                     "    %s4 = stablehlo.reshape %arg0 : (tensor<i32>) -> tensor<1xi32>\n"
                     "    %v0 = stablehlo.custom_call @tpu_custom_call(%s3, %s4, %arg1) {") != std::string::npos);
  EXPECT_TRUE(Throws([&] { g.CeilDiv(x, 8); }, "not an s32 scalar"));
  EXPECT_TRUE(Throws([&] { g.CeilDiv(n, 0); }, "divisor 0"));
  EXPECT_TRUE(Throws([&] { g.Reshape(x, {4096}); }, "524288 elements, not 4096"));
  EXPECT_TRUE(Throws([&] { g.Call(dyn, {n1, n1, x}); }, "operand 0 is tensor<1xi32>"));
  runtime::Graph other;
  auto m = other.Input("s32", {});
  EXPECT_TRUE(Throws([&] { g.CeilDiv(m, 8); }, "not from this graph"));
}

TEST(TensorOpsForInGraphConditioningAndEuler) {
  runtime::Graph g("cond_euler");
  auto t = g.Input("f32", {});
  auto dt = g.Input("f32", {});
  auto lat = g.Input("f32", {4, 8});
  auto w = g.Input("bf16", {2, 8});
  auto b = g.Input("bf16", {2});

  auto freq = g.FloatConstant1D({1.0f, 0.5f, 0.25f, 0.125f});
  auto args = g.Multiply(g.BroadcastInDim(t, {4}, {}), freq);
  auto emb = g.Concatenate({g.Cosine(args), g.Sine(args)}, 0);
  EXPECT_STREQ(emb.type, "tensor<8xf32>");
  auto emb_bf = g.Convert(emb, "bf16");
  auto h = g.Add(g.DotGeneral(w, emb_bf, {}, {}, {1}, {0}, "f32"), g.Convert(b, "f32"));
  EXPECT_STREQ(h.type, "tensor<2xf32>");
  auto h_sig = g.Tanh(g.Multiply(h, g.Logistic(h)));
  auto h0 = g.Slice(h_sig, {0}, {1});
  EXPECT_STREQ(h0.type, "tensor<1xf32>");
  auto next = g.Add(lat, g.Multiply(g.BroadcastInDim(dt, {4, 8}, {}), g.Negate(g.Exp(lat))));
  g.Output(next, lat);
  std::string m = g.ToStableHlo();
  EXPECT_TRUE(m.find("stablehlo.cosine") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.sine") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.concatenate") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.dot_general") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.slice") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.logistic") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.tanh") != std::string::npos);
  EXPECT_TRUE(m.find("{tf.aliasing_output = 0 : i32}") != std::string::npos);
  EXPECT_TRUE(Throws([&] { g.Add(lat, emb); }, "type mismatch"));
  EXPECT_TRUE(Throws([&] { g.Slice(lat, {0, 0}, {5, 8}); }, "out of bounds"));
  EXPECT_TRUE(Throws([&] { g.DotGeneral(w, lat, {}, {}, {1}, {0}, "f32"); }, "contract dim mismatch"));
}

TEST(ParseMlirTensorTypeAndInputMlirType) {
  auto s = runtime::ParseMlirTensorType("tensor<i32>");
  EXPECT_EQ(s.dims.size(), size_t(0));
  EXPECT_STREQ(s.elem, "i32");
  auto m = runtime::ParseMlirTensorType("tensor<4608x3840xbf16>");
  EXPECT_EQ(m.dims, (std::vector<int64_t>{4608, 3840}));
  EXPECT_STREQ(m.elem, "bf16");
  auto q = runtime::ParseMlirTensorType("tensor<20480x3840xi8>");
  EXPECT_EQ(q.dims, (std::vector<int64_t>{20480, 3840}));
  EXPECT_STREQ(q.elem, "i8");
  EXPECT_TRUE(Throws([&] { runtime::ParseMlirTensorType("tensor<4x?xf32>"); }, "dimension"));
  EXPECT_TRUE(Throws([&] { runtime::ParseMlirTensorType("tensor<4xf99>"); }, "unknown MLIR"));

  runtime::Graph g("mlir_inputs");
  auto n = g.InputMlirType("tensor<i32>");
  auto x = g.InputMlirType("tensor<8x128xbf16>");
  EXPECT_STREQ(n.type, "tensor<i32>");
  EXPECT_STREQ(x.type, "tensor<8x128xbf16>");
  EXPECT_EQ(g.inputs().size(), size_t(2));
}

TEST(Transpose) {
  runtime::Graph g("transpose");
  auto x3 = g.Input("bf16", {2, 3, 4});
  auto t3 = g.Transpose(x3, {1, 0, 2});
  EXPECT_STREQ(t3.type, "tensor<3x2x4xbf16>");
  EXPECT_STREQ(g.Transpose(x3, {0, 1, 2}).ssa, x3.ssa);
  auto x4 = g.Input("f32", {2, 3, 4, 5});
  auto t4 = g.Transpose(x4, {0, 2, 1, 3});
  EXPECT_STREQ(t4.type, "tensor<2x4x3x5xf32>");
  g.Output(t3);
  g.Output(t4);
  std::string m = g.ToStableHlo();
  EXPECT_TRUE(m.find("stablehlo.transpose %arg0, dims = [1, 0, 2] : "
                     "(tensor<2x3x4xbf16>) -> tensor<3x2x4xbf16>") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.transpose %arg1, dims = [0, 2, 1, 3] : "
                     "(tensor<2x3x4x5xf32>) -> tensor<2x4x3x5xf32>") != std::string::npos);
  EXPECT_TRUE(Throws([&] { g.Transpose(x3, {0, 1}); }, "perm length mismatch"));
  EXPECT_TRUE(Throws([&] { g.Transpose(x3, {0, 1, 1}); }, "invalid or duplicate axis"));
  EXPECT_TRUE(Throws([&] { g.Transpose(x3, {0, 1, 3}); }, "invalid or duplicate axis"));
}

TEST(RoutingAndProxyGraphOps) {
  runtime::Graph g("routing_ops");
  auto scores = g.Input("f32", {2, 4, 8});
  auto mask = g.Input("pred", {2, 4, 8});
  auto idx = g.Iota({2, 4, 8}, 2, "s32");
  auto neg_inf = g.BroadcastInDim(g.FloatConstant(-std::numeric_limits<float>::infinity()), {2, 4, 8}, {});
  auto masked = g.Select(mask, scores, neg_inf);
  auto [sk, sv] = g.SortKeyValue(masked, idx, 2, /*descending=*/true, /*is_stable=*/true);
  EXPECT_STREQ(sk.type, "tensor<2x4x8xf32>");
  EXPECT_STREQ(sv.type, "tensor<2x4x8xi32>");
  auto smax = g.ReduceMax(masked, {2});
  EXPECT_STREQ(smax.type, "tensor<2x4xf32>");
  auto ssum = g.ReduceSum(g.Convert(mask, "s32"), {2});
  EXPECT_STREQ(ssum.type, "tensor<2x4xi32>");
  auto any_m = g.ReduceOr(mask, {2});
  EXPECT_STREQ(any_m.type, "tensor<2x4xi1>");
  auto cs = g.CumSum(g.Convert(mask, "s32"), 2);
  EXPECT_STREQ(cs.type, "tensor<2x4x8xi32>");
  auto dst = g.BroadcastInDim(g.Constant(0), {2, 4, 8}, {});
  auto sc = g.ScatterLastDim(dst, sv, idx);
  EXPECT_STREQ(sc.type, "tensor<2x4x8xi32>");
  auto pd = g.Pad(smax, g.FloatConstant(0.0f), {0, 0}, {0, 4});
  EXPECT_STREQ(pd.type, "tensor<2x8xf32>");
  auto l = g.Log(g.Maximum(g.Abs(pd), g.BroadcastInDim(g.FloatConstant(1e-6f), {2, 8}, {})));
  auto cmp = g.Compare(ssum, g.BroadcastInDim(g.Constant(1), {2, 4}, {}), "GE");
  auto not_cmp = g.Not(cmp);
  auto both = g.And(cmp, g.Or(cmp, not_cmp));
  g.Output(sc);
  g.Output(l);
  g.Output(both);
  std::string m = g.ToStableHlo();
  EXPECT_TRUE(m.find("stablehlo.iota dim = 2") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.select") != std::string::npos);
  EXPECT_TRUE(m.find("\"stablehlo.sort\"") != std::string::npos);
  EXPECT_TRUE(m.find("\"stablehlo.reduce\"(") != std::string::npos);
  EXPECT_TRUE(m.find("\"stablehlo.reduce_window\"") != std::string::npos);
  EXPECT_TRUE(m.find("\"stablehlo.scatter\"") != std::string::npos);
  EXPECT_TRUE(m.find("update_window_dims = []") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.pad") != std::string::npos);
  EXPECT_TRUE(m.find("stablehlo.log") != std::string::npos);
  EXPECT_TRUE(m.find("0xFF800000") != std::string::npos);
}

TUDA_TEST_MAIN()
