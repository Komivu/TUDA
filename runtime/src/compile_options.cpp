#include "tuda/runtime/compile_options.h"

namespace tuda::pjrt {

void ProtoWriter::AppendVarint(std::string& out, uint64_t v) {
  while (v >= 0x80) {
    out += char(uint8_t(v) | 0x80);
    v >>= 7;
  }
  out += char(uint8_t(v));
}

ProtoWriter& ProtoWriter::Varint(uint32_t field, uint64_t v) {
  AppendVarint(data_, uint64_t(field) << 3 | 0);
  AppendVarint(data_, v);
  return *this;
}

ProtoWriter& ProtoWriter::Bytes(uint32_t field, const std::string& v) {
  AppendVarint(data_, uint64_t(field) << 3 | 2);
  AppendVarint(data_, v.size());
  data_ += v;
  return *this;
}

std::string CompileOptions::Serialize() const {
  ProtoWriter build;  // xla.ExecutableBuildOptionsProto
  build.Int64(1, device_ordinal).Int64(4, num_replicas).Int64(5, num_partitions);
  ProtoWriter opts;   // xla.CompileOptionsProto
  opts.Bytes(3, build.data());
  return opts.data();
}

}  // namespace tuda::pjrt
