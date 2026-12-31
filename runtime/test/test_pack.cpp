// Tests for tuda_pack: base64, backend_config JSON, StableHLO custom-call text.
//
// The backend_config goldens were produced by running jax's own
// CustomCallBackendConfig.to_json (jax/_src/tpu_custom_call.py @ e3ce09b,
// extracted standalone) on the same inputs.
#include <string>

#include "test_harness.h"
#include "tuda/pack/backend_config.h"
#include "tuda/pack/base64.h"
#include "tuda/pack/stablehlo_builder.h"

using namespace tuda::pack;

TEST(Base64Rfc4648Vectors) {
  EXPECT_STREQ(Base64Encode(""), "");
  EXPECT_STREQ(Base64Encode("f"), "Zg==");
  EXPECT_STREQ(Base64Encode("fo"), "Zm8=");
  EXPECT_STREQ(Base64Encode("foo"), "Zm9v");
  EXPECT_STREQ(Base64Encode("foob"), "Zm9vYg==");
  EXPECT_STREQ(Base64Encode("fooba"), "Zm9vYmE=");
  EXPECT_STREQ(Base64Encode("foobar"), "Zm9vYmFy");
  EXPECT_STREQ(Base64Encode(std::string("\xff\xfe\x00\x80", 4)), "//4AgA==");
  EXPECT_STREQ(Base64Encode("ML\xEFR"), "TUzvUg==");
}

TEST(BackendConfigBodyOnly) {
  EXPECT_STREQ(BackendConfig::BodyOnly("TUDA-PLACEHOLDER").ToJson(),
               "{\"custom_call_config\": {\"body\": \"VFVEQS1QTEFDRUhPTERFUg==\"}}");
}

TEST(BackendConfigPallasDefaults) {
  BackendConfig c;
  c.body = "TUDA-PLACEHOLDER";
  EXPECT_STREQ(c.ToJson(),
               "{\"custom_call_config\": {\"body\": \"VFVEQS1QTEFDRUhPTERFUg==\", "
               "\"serialization_format\": 1, \"needs_layout_passes\": true}}");
}

TEST(BackendConfigAllFields) {
  BackendConfig c;
  for (int i = 0; i < 256; ++i) c.body += char(i);
  c.has_communication = true;
  c.collective_id = 7;
  c.cost_estimate = CostEstimate{1, 2, 3, 4};
  c.needs_hlo_passes = true;
  c.serialization_format = 1;
  c.needs_layout_passes = true;
  c.shape_invariant_numerics = false;
  c.allow_input_fusion = std::vector<bool>{true, false};
  c.internal_scratch_in_bytes = 4096;
  c.output_memory_spaces = std::vector<std::optional<MemorySpace>>{MemorySpace::kVmem, std::nullopt, MemorySpace::kHbm};
  c.input_memory_spaces = std::vector<std::optional<MemorySpace>>{MemorySpace::kHbm, MemorySpace::kSmem, std::nullopt, MemorySpace::kVmem};
  c.disable_bounds_checks = true;
  c.disable_semaphore_checks = true;
  c.skip_device_barrier = true;
  c.debug_locations = "dbg";
  c.vmem_limit_bytes = 33554432;
  c.flags = std::vector<std::pair<std::string, FlagValue>>{
      {"XLA_TPU_FOO", true}, {"N", int64_t(3)}, {"D", 0.5}, {"E", 1e-05},
      {"F", 1e16}, {"G", 123.0}, {"H", 0.0001234}};
  EXPECT_STREQ(c.ToJson(), "{\"custom_call_config\": {\"body\": \"AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8gISIjJCUmJygpKissLS4vMDEyMzQ1Njc4OTo7PD0+P0BBQkNERUZHSElKS0xNTk9QUVJTVFVWV1hZWltcXV5fYGFiY2RlZmdoaWprbG1ub3BxcnN0dXZ3eHl6e3x9fn+AgYKDhIWGh4iJiouMjY6PkJGSk5SVlpeYmZqbnJ2en6ChoqOkpaanqKmqq6ytrq+wsbKztLW2t7i5uru8vb6/wMHCw8TFxsfIycrLzM3Oz9DR0tPU1dbX2Nna29zd3t/g4eLj5OXm5+jp6uvs7e7v8PHy8/T19vf4+fr7/P3+/w==\", \"has_communication\": true, \"collective_id\": 7, \"cost_estimate\": {\n\"bytes_accessed\":3,\n\"flops\":1,\n\"remote_bytes_transferred\":4,\n\"transcendentals\":2\n}, \"needs_hlo_passes\": true, \"serialization_format\": 1, \"needs_layout_passes\": true, \"shape_invariant_numerics\": false, \"allow_input_fusion\": [true,false], \"internal_scratch_in_bytes\": 4096, \"output_memory_space_colors\": [{\"color\":1,\"shape_index\":[0]},{\"color\":0,\"shape_index\":[2]}], \"input_memory_space_colors\": [{\"operand_index\":0,\"color\":0},{\"operand_index\":3,\"color\":1}], \"disable_bounds_checks\": true, \"disable_semaphore_checks\": true, \"skip_device_barrier\": true, \"debug_locations\": \"ZGJn\"}, \"scoped_memory_configs\": [{\"memory_space\":1, \"offset\": 0, \"size\": 33554432}], \"flag_configs\": [{\"flag_type\": \"XLA_TPU_FOO\", \"value\": {\"boolean_value\": true}},{\"flag_type\": \"N\", \"value\": {\"integer_value\": 3}},{\"flag_type\": \"D\", \"value\": {\"double_value\": 0.5}},{\"flag_type\": \"E\", \"value\": {\"double_value\": 1e-05}},{\"flag_type\": \"F\", \"value\": {\"double_value\": 1e+16}},{\"flag_type\": \"G\", \"value\": {\"double_value\": 123.0}},{\"flag_type\": \"H\", \"value\": {\"double_value\": 0.0001234}}]}");
}

TEST(BackendConfigSingleOutputMemorySpace) {
  BackendConfig c = BackendConfig::BodyOnly("TUDA-PLACEHOLDER");
  c.output_memory_spaces = std::vector<std::optional<MemorySpace>>{MemorySpace::kVmem};
  EXPECT_STREQ(c.ToJson(), "{\"custom_call_config\": {\"body\": \"VFVEQS1QTEFDRUhPTERFUg==\", \"output_memory_space_colors\": [{\"color\":1}]}}");
}

TEST(PythonFloatRepr) {
  EXPECT_STREQ(PythonFloatRepr(0.1), "0.1");
  EXPECT_STREQ(PythonFloatRepr(1.0), "1.0");
  EXPECT_STREQ(PythonFloatRepr(-2.5), "-2.5");
  EXPECT_STREQ(PythonFloatRepr(1e15), "1000000000000000.0");
  EXPECT_STREQ(PythonFloatRepr(1e16), "1e+16");
  EXPECT_STREQ(PythonFloatRepr(1.5e-7), "1.5e-07");
  EXPECT_STREQ(PythonFloatRepr(0.0001), "0.0001");
  EXPECT_STREQ(PythonFloatRepr(1.0 / 3), "0.3333333333333333");
  EXPECT_STREQ(PythonFloatRepr(1e300), "1e+300");
}

TEST(TensorTypeParse) {
  auto t = TensorType::Parse("f32[32,128]");
  EXPECT_TRUE(t.has_value());
  if (t) EXPECT_STREQ(t->ToMlir(), "tensor<32x128xf32>");
  EXPECT_STREQ(TensorType::Parse("bf16[8]")->ToMlir(), "tensor<8xbf16>");
  EXPECT_STREQ(TensorType::Parse("s32[]")->ToMlir(), "tensor<i32>");
  EXPECT_STREQ(TensorType::Parse("u8[2,3]")->ToMlir(), "tensor<2x3xui8>");
  EXPECT_STREQ(TensorType::Parse("pred[4]")->ToMlir(), "tensor<4xi1>");
  EXPECT_TRUE(!TensorType::Parse("f32"));
  EXPECT_TRUE(!TensorType::Parse("f33[1]"));
  EXPECT_TRUE(!TensorType::Parse("f32[1,]"));
  EXPECT_TRUE(!TensorType::Parse("f32[a]"));
  EXPECT_TRUE(!TensorType::Parse("f32[-1]"));
  EXPECT_TRUE(!TensorType::Parse("s32[8,9223372036854775808]"));
}

TEST(EscapeMlirString) {
  EXPECT_STREQ(EscapeMlirString("a\"b\\c\n\x01\xff"), "a\\\"b\\\\c\\0A\\01\\FF");
}

TEST(StableHloVectorAddGolden) {
  StableHloCustomCallBuilder b("vector_add");
  BackendConfig c;
  c.body = "TUDA-PLACEHOLDER";
  b.AddOperand(*TensorType::Parse("f32[32,128]"))
      .AddOperand(*TensorType::Parse("f32[32,128]"))
      .AddResult(*TensorType::Parse("f32[32,128]"))
      .SetBackendConfig(c);
  const char* want =
      "module @tuda_vector_add attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n"
      "  func.func public @main(%arg0: tensor<32x128xf32>, %arg1: tensor<32x128xf32>) -> tensor<32x128xf32> {\n"
      "    %0 = stablehlo.custom_call @tpu_custom_call(%arg0, %arg1) {api_version = 1 : i32, "
      "backend_config = \"{\\\"custom_call_config\\\": {\\\"body\\\": \\\"VFVEQS1QTEFDRUhPTERFUg==\\\", "
      "\\\"serialization_format\\\": 1, \\\"needs_layout_passes\\\": true}}\", "
      "kernel_name = \"vector_add\", "
      "operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>], "
      "result_layouts = [dense<[1, 0]> : tensor<2xindex>]} "
      ": (tensor<32x128xf32>, tensor<32x128xf32>) -> tensor<32x128xf32>\n"
      "    return %0 : tensor<32x128xf32>\n"
      "  }\n"
      "}\n";
  EXPECT_STREQ(b.Build(), want);
}

TEST(StableHloAliasesSideEffectMultiResult) {
  StableHloCustomCallBuilder b("k");
  b.AddOperand(*TensorType::Parse("f32[8,128]"))
      .AddOperand(*TensorType::Parse("s32[]"))
      .AddResult(*TensorType::Parse("f32[8,128]"))
      .AddResult(*TensorType::Parse("bf16[16]"))
      .AddInputOutputAlias(0, 0)
      .SetHasSideEffect(true)
      .SetKernelMetadata("{}")
      .SetBackendConfig(BackendConfig::BodyOnly("x"));
  const char* want =
      "module @tuda_k attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n"
      "  func.func public @main(%arg0: tensor<8x128xf32>, %arg1: tensor<i32>) -> (tensor<8x128xf32>, tensor<16xbf16>) {\n"
      "    %0:2 = stablehlo.custom_call @tpu_custom_call(%arg0, %arg1) {api_version = 1 : i32, "
      "backend_config = \"{\\\"custom_call_config\\\": {\\\"body\\\": \\\"eA==\\\"}}\", "
      "has_side_effect = true, kernel_name = \"k\", mhlo.frontend_attributes = {kernel_metadata = \"{}\"}, "
      "operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<> : tensor<0xindex>], "
      "output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>], "
      "result_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>]} "
      ": (tensor<8x128xf32>, tensor<i32>) -> (tensor<8x128xf32>, tensor<16xbf16>)\n"
      "    return %0#0, %0#1 : tensor<8x128xf32>, tensor<16xbf16>\n"
      "  }\n"
      "}\n";
  EXPECT_STREQ(b.Build(), want);
}

TEST(StableHloSingleResultAliasHasEmptyTupleIndex) {
  StableHloCustomCallBuilder b("inplace");
  b.AddOperand(*TensorType::Parse("f32[8,128]")).AddResult(*TensorType::Parse("f32[8,128]")).AddInputOutputAlias(0, 0);
  std::string s = b.Build();
  EXPECT_TRUE(s.find("output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []") != std::string::npos);
}

TEST(StableHloRejectsBadInput) {
  bool threw = false;
  try { StableHloCustomCallBuilder("k").AddOperand(*TensorType::Parse("f32[1]")).Build(); } catch (const std::invalid_argument&) { threw = true; }
  EXPECT_TRUE(threw);
  threw = false;
  try {
    StableHloCustomCallBuilder("k").AddResult(*TensorType::Parse("f32[1]")).AddInputOutputAlias(3, 0).Build();
  } catch (const std::invalid_argument&) { threw = true; }
  EXPECT_TRUE(threw);
}

TEST(StableHloAliasContract) {
  auto f = *TensorType::Parse("f32[8,128]");
  auto rejects = [](const StableHloCustomCallBuilder& b) {
    try { b.Build(); } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  StableHloCustomCallBuilder b("k");
  b.AddOperand(f).AddOperand(f).AddResult(f).AddResult(f).AddInputOutputAlias(0, 1);
  auto other = b;
  EXPECT_TRUE(rejects(other.AddInputOutputAlias(1, 1)));
  other = b;
  EXPECT_TRUE(rejects(other.AddInputOutputAlias(0, 0)));
  EXPECT_TRUE(!rejects(b.AddInputOutputAlias(1, 0)));
  for (const char* result : {"bf16[8,128]", "f32[128,8]"})
    EXPECT_TRUE(rejects(StableHloCustomCallBuilder("k").AddOperand(f)
                        .AddResult(*TensorType::Parse(result)).AddInputOutputAlias(0, 0)));
}

TUDA_TEST_MAIN()
