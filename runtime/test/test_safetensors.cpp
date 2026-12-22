// Unit tests for tuda::runtime::SafeTensorsFile and SaveSafeTensors.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "test_harness.h"
#include "tuda/runtime/safetensors.h"

using namespace tuda::runtime;

template <typename F>
static bool Throws(F f, const char* needle) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) return true;
    std::fprintf(stderr, "  wrong message: %s\n", e.what());
    return false;
  }
  return false;
}

TEST(RoundTripAndMetadata) {
  const std::string path = "/tmp/tuda_test_safetensors.safetensors";
  std::vector<float> f32 = {1.0f, -2.5f, 3.25f, 4.0f, 5.0f, 6.0f};
  std::vector<uint16_t> bf16 = {0x3f80, 0x4000, 0xc080, 0x0000};
  std::vector<int8_t> i8 = {-128, -1, 0, 1, 127};
  std::vector<SafeTensorWrite> out = {
      {"w.f32", "F32", {2, 3}, f32.data(), f32.size() * sizeof(float)},
      {"w.bf16", "BF16", {2, 2}, bf16.data(), bf16.size() * sizeof(uint16_t)},
      {"w.i8", "I8", {1, 5}, i8.data(), i8.size() * sizeof(int8_t)},
      {"w.empty", "F32", {0, 4}, nullptr, 0},
  };
  SaveSafeTensors(path, out, {{"format", "tuda_test"}, {"note", "a\"b\\c"}});

  SafeTensorsFile sf = SafeTensorsFile::Open(path);
  EXPECT_TRUE(sf.Has("w.f32"));
  EXPECT_TRUE(!sf.Has("missing"));
  EXPECT_EQ(sf.Names().size(), size_t(4));
  EXPECT_STREQ(sf.Metadata().at("format"), "tuda_test");
  EXPECT_STREQ(sf.Metadata().at("note"), "a\"b\\c");

  const auto& tf = sf.Get("w.f32");
  EXPECT_STREQ(tf.dtype, "F32");
  EXPECT_EQ(tf.pjrt_type, PJRT_Buffer_Type_F32);
  EXPECT_EQ(tf.shape, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(sf.DataSize("w.f32"), f32.size() * sizeof(float));
  EXPECT_TRUE(std::memcmp(sf.DataPtr("w.f32"), f32.data(), f32.size() * sizeof(float)) == 0);

  const auto& tb = sf.Get("w.bf16");
  EXPECT_EQ(tb.pjrt_type, PJRT_Buffer_Type_BF16);
  EXPECT_TRUE(std::memcmp(sf.DataPtr("w.bf16"), bf16.data(), bf16.size() * 2) == 0);

  const auto& ti = sf.Get("w.i8");
  EXPECT_EQ(ti.pjrt_type, PJRT_Buffer_Type_S8);
  EXPECT_TRUE(std::memcmp(sf.DataPtr("w.i8"), i8.data(), i8.size()) == 0);

  // Verify sequential pread ReadInto + Prefetch match mmap bytes exactly.
  sf.Prefetch("w.f32");
  std::vector<float> f32_read(f32.size(), 0.0f);
  sf.ReadInto("w.f32", f32_read.data(), f32_read.size() * sizeof(float));
  EXPECT_TRUE(std::memcmp(f32_read.data(), f32.data(), f32.size() * sizeof(float)) == 0);
  std::vector<int8_t> i8_read(i8.size(), 0);
  sf.ReadInto("w.i8", i8_read.data(), i8_read.size());
  EXPECT_TRUE(std::memcmp(i8_read.data(), i8.data(), i8.size()) == 0);

  EXPECT_EQ(sf.DataSize("w.empty"), size_t(0));
  std::remove(path.c_str());
}

TEST(RejectsMalformed) {
  const std::string path = "/tmp/tuda_test_bad.safetensors";
  auto write_raw = [&](const std::string& header, const std::string& data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    uint64_t n = header.size();
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = uint8_t((n >> (8 * i)) & 0xff);
    f.write(reinterpret_cast<const char*>(b), 8);
    f.write(header.data(), std::streamsize(header.size()));
    f.write(data.data(), std::streamsize(data.size()));
  };
  write_raw(R"({"x":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}})", "12345678");
  EXPECT_TRUE(Throws([&] { SafeTensorsFile::Open(path); }, "out of bounds"));

  write_raw(R"({"x":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", "12345678");
  EXPECT_TRUE(Throws([&] { SafeTensorsFile::Open(path); }, "byte size mismatch"));

  write_raw(R"({"x":{"dtype":"F99","shape":[1],"data_offsets":[0,4]}})", "1234");
  EXPECT_TRUE(Throws([&] { SafeTensorsFile::Open(path); }, "unsupported dtype"));

  // Truncated header len > file size
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    uint8_t b[8] = {0xff, 0xff, 0, 0, 0, 0, 0, 0};
    f.write(reinterpret_cast<const char*>(b), 8);
  }
  EXPECT_TRUE(Throws([&] { SafeTensorsFile::Open(path); }, "exceeds file size"));
  std::remove(path.c_str());
}

TUDA_TEST_MAIN()
