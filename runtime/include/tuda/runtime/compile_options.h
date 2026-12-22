// Hand-encoded serialized `xla.CompileOptionsProto` (protobuf wire format, no
// protobuf dependency) for PJRT_Client_Compile.
//
// Field numbers (openxla/xla @ f762b64, xla/pjrt/proto/compile_options.proto):
//   CompileOptionsProto:          executable_build_options = 3 (message)
//   ExecutableBuildOptionsProto:  device_ordinal = 1 (int64), num_replicas = 4 (int64),
//                                 num_partitions = 5 (int64)
#pragma once

#include <cstdint>
#include <string>

namespace tuda::pjrt {

// Minimal protobuf writer: varint and length-delimited fields only.
class ProtoWriter {
 public:
  ProtoWriter& Varint(uint32_t field, uint64_t v);  // wire type 0
  ProtoWriter& Int64(uint32_t field, int64_t v) { return Varint(field, uint64_t(v)); }
  ProtoWriter& Bool(uint32_t field, bool v) { return Varint(field, v ? 1 : 0); }
  ProtoWriter& Bytes(uint32_t field, const std::string& v);  // wire type 2
  const std::string& data() const { return data_; }

  static void AppendVarint(std::string& out, uint64_t v);

 private:
  std::string data_;
};

struct CompileOptions {
  int64_t num_replicas = 1;
  int64_t num_partitions = 1;
  int64_t device_ordinal = -1;  // -1: let PJRT pick (XLA default)

  std::string Serialize() const;
};

}  // namespace tuda::pjrt
