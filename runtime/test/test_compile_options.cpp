// Byte-level tests of the hand-written protobuf encoder / CompileOptionsProto.
#include <string>

#include "test_harness.h"
#include "tuda/runtime/compile_options.h"

using tuda::pjrt::CompileOptions;
using tuda::pjrt::ProtoWriter;

static std::string Varint(uint64_t v) {
  std::string s;
  ProtoWriter::AppendVarint(s, v);
  return s;
}

TEST(VarintEncoding) {
  EXPECT_STREQ(Varint(0), std::string("\x00", 1));
  EXPECT_STREQ(Varint(1), "\x01");
  EXPECT_STREQ(Varint(127), "\x7f");
  EXPECT_STREQ(Varint(128), "\x80\x01");
  EXPECT_STREQ(Varint(300), "\xac\x02");
  EXPECT_STREQ(Varint(~0ull), "\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01");
}

TEST(FieldEncoding) {
  ProtoWriter w;
  w.Int64(1, 150).Bool(2, true).Bytes(3, "abc").Int64(16, 1);
  // field 16 needs a 2-byte tag: (16 << 3) | 0 = 128 -> 80 01.
  EXPECT_STREQ(w.data(), "\x08\x96\x01\x10\x01\x1a\x03" "abc" "\x80\x01\x01");
}

TEST(DefaultCompileOptionsBytes) {
  // CompileOptionsProto { executable_build_options (3) {
  //   device_ordinal (1) = -1, num_replicas (4) = 1, num_partitions (5) = 1 } }
  const std::string want =
      "\x1a\x0f"                                          // field 3, LEN 15
      "\x08\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01"      // device_ordinal = -1 (10-byte varint)
      "\x20\x01"                                          // num_replicas = 1
      "\x28\x01";                                         // num_partitions = 1
  EXPECT_EQ(want.size(), size_t(17));
  EXPECT_STREQ(CompileOptions{}.Serialize(), want);
}

TEST(CustomReplicaCounts) {
  CompileOptions o;
  o.num_replicas = 2;
  o.num_partitions = 4;
  o.device_ordinal = 0;
  EXPECT_STREQ(o.Serialize(), std::string("\x1a\x06\x08\x00\x20\x02\x28\x04", 8));
}

TUDA_TEST_MAIN()
