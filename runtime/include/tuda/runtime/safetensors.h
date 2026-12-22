// Zero-dependency safetensors reader (POSIX mmap) and writer in plain C++17.
//
//   auto st = tuda::runtime::SafeTensorsFile::Open("weights.safetensors");
//   auto buf = st.ToDevice(client, "blocks.0.wqkv");
//
// Supported dtypes: BF16, F16, F32, F64, I8, U8, I16, U16, I32, U32, I64, U64,
// and BOOL. The file remains mapped for the lifetime of SafeTensorsFile.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "tuda/runtime/pjrt.h"

namespace tuda::runtime {

struct SafeTensorInfo {
  std::string name;
  std::string dtype;  // safetensors tag, e.g. "BF16", "F32", "I8"
  PJRT_Buffer_Type pjrt_type = PJRT_Buffer_Type_INVALID;
  std::vector<int64_t> shape;
  size_t elem_bytes = 0;
  size_t data_offset = 0;  // relative to start of data section (after header)
  size_t data_size = 0;
};

struct SafeTensorWrite {
  std::string name;
  std::string dtype;  // safetensors tag, e.g. "BF16", "F32", "I8"
  std::vector<int64_t> shape;
  const void* data = nullptr;
  size_t data_size = 0;
};

class SafeTensorsFile {
 public:
  SafeTensorsFile() = default;
  SafeTensorsFile(SafeTensorsFile&& o) noexcept;
  SafeTensorsFile& operator=(SafeTensorsFile&& o) noexcept;
  SafeTensorsFile(const SafeTensorsFile&) = delete;
  SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;
  ~SafeTensorsFile();

  // Opens and mmaps a .safetensors file, validating header JSON and offsets.
  static SafeTensorsFile Open(const std::string& path);

  bool Has(const std::string& name) const;
  const SafeTensorInfo& Get(const std::string& name) const;
  std::vector<std::string> Names() const;
  const std::map<std::string, std::string>& Metadata() const { return metadata_; }

  const void* DataPtr(const std::string& name) const;
  size_t DataSize(const std::string& name) const;

  // Reads a tensor via explicit sequential pread() into `dst` (avoids 4 KB
  // random mmap page-fault stalls on slow network/overlay filesystems).
  void ReadInto(const std::string& name, void* dst, size_t dst_size) const;
  // Advises the OS to prefetch pages for `name` (posix_fadvise + madvise).
  void Prefetch(const std::string& name) const noexcept;

  // Uploads the tensor straight from the mapped pages to the PJRT device.
  tuda::pjrt::Buffer ToDevice(tuda::pjrt::Client& client, const std::string& name) const;
  // Sequential pread() into a reusable host staging buffer, then uploads to
  // the PJRT device (safe against cold mmap stalls on overlayfs / FUSE).
  tuda::pjrt::Buffer ToDeviceBuffered(tuda::pjrt::Client& client, const std::string& name,
                                      std::vector<uint8_t>* scratch) const;

 private:
  void Close() noexcept;

  const uint8_t* mapping_ = nullptr;
  size_t file_size_ = 0;
  size_t data_base_ = 0;
  int fd_ = -1;
  std::map<std::string, SafeTensorInfo> tensors_;
  std::map<std::string, std::string> metadata_;
};

// Writes tensors and optional string metadata in standard safetensors format.
void SaveSafeTensors(const std::string& path,
                     const std::vector<SafeTensorWrite>& tensors,
                     const std::map<std::string, std::string>& metadata = {});

}  // namespace tuda::runtime
