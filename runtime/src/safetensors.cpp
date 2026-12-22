#include "tuda/runtime/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tuda::runtime {
namespace {

[[noreturn]] void Fail(const std::string& msg) {
  throw std::runtime_error("tuda safetensors: " + msg);
}

bool DTypeInfo(std::string_view tag, PJRT_Buffer_Type* pjrt, size_t* elem_bytes) {
  if (tag == "BF16") { *pjrt = PJRT_Buffer_Type_BF16; *elem_bytes = 2; return true; }
  if (tag == "F16")  { *pjrt = PJRT_Buffer_Type_F16;  *elem_bytes = 2; return true; }
  if (tag == "F32")  { *pjrt = PJRT_Buffer_Type_F32;  *elem_bytes = 4; return true; }
  if (tag == "F64")  { *pjrt = PJRT_Buffer_Type_F64;  *elem_bytes = 8; return true; }
  if (tag == "I8")   { *pjrt = PJRT_Buffer_Type_S8;   *elem_bytes = 1; return true; }
  if (tag == "U8")   { *pjrt = PJRT_Buffer_Type_U8;   *elem_bytes = 1; return true; }
  if (tag == "I16")  { *pjrt = PJRT_Buffer_Type_S16;  *elem_bytes = 2; return true; }
  if (tag == "U16")  { *pjrt = PJRT_Buffer_Type_U16;  *elem_bytes = 2; return true; }
  if (tag == "I32")  { *pjrt = PJRT_Buffer_Type_S32;  *elem_bytes = 4; return true; }
  if (tag == "U32")  { *pjrt = PJRT_Buffer_Type_U32;  *elem_bytes = 4; return true; }
  if (tag == "I64")  { *pjrt = PJRT_Buffer_Type_S64;  *elem_bytes = 8; return true; }
  if (tag == "U64")  { *pjrt = PJRT_Buffer_Type_U64;  *elem_bytes = 8; return true; }
  if (tag == "BOOL") { *pjrt = PJRT_Buffer_Type_PRED; *elem_bytes = 1; return true; }
  return false;
}

std::string EscapeJson(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out += kHex[(c >> 4) & 0xf];
          out += kHex[c & 0xf];
        } else {
          out.push_back(char(c));
        }
    }
  }
  return out;
}

bool CheckedMul(size_t a, size_t b, size_t* out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  *out = a * b;
  return true;
}

class JsonParser {
 public:
  explicit JsonParser(std::string_view s) : s_(s) {}

  void SkipWs() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n'))
      ++pos_;
  }

  bool Peek(char c) {
    SkipWs();
    return pos_ < s_.size() && s_[pos_] == c;
  }

  void Expect(char c) {
    SkipWs();
    if (pos_ >= s_.size() || s_[pos_] != c)
      Fail("expected '" + std::string(1, c) + "' at offset " + std::to_string(pos_));
    ++pos_;
  }

  void SkipEof() {
    SkipWs();
    if (pos_ != s_.size()) Fail("trailing garbage in header at offset " + std::to_string(pos_));
  }

  std::string ParseString() {
    Expect('"');
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) Fail("unterminated string escape");
        char e = s_[pos_++];
        switch (e) {
          case '"':  out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/':  out.push_back('/'); break;
          case 'b':  out.push_back('\b'); break;
          case 'f':  out.push_back('\f'); break;
          case 'n':  out.push_back('\n'); break;
          case 'r':  out.push_back('\r'); break;
          case 't':  out.push_back('\t'); break;
          case 'u': {
            if (pos_ + 4 > s_.size()) Fail("short \\u escape");
            uint32_t cp = 0;
            for (int i = 0; i < 4; ++i) {
              char h = s_[pos_++];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= uint32_t(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= uint32_t(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') cp |= uint32_t(h - 'A' + 10);
              else Fail("invalid \\u hex digit");
            }
            if (cp < 0x80) out.push_back(char(cp));
            else if (cp < 0x800) {
              out.push_back(char(0xC0 | (cp >> 6)));
              out.push_back(char(0x80 | (cp & 0x3F)));
            } else {
              out.push_back(char(0xE0 | (cp >> 12)));
              out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
              out.push_back(char(0x80 | (cp & 0x3F)));
            }
            break;
          }
          default: Fail("invalid string escape");
        }
      } else {
        out.push_back(c);
      }
    }
    Fail("unterminated JSON string");
  }

  uint64_t ParseUInt64() {
    SkipWs();
    if (pos_ >= s_.size() || !std::isdigit((unsigned char)s_[pos_]))
      Fail("expected unsigned integer at offset " + std::to_string(pos_));
    uint64_t v = 0;
    while (pos_ < s_.size() && std::isdigit((unsigned char)s_[pos_])) {
      uint64_t d = uint64_t(s_[pos_++] - '0');
      if (v > (std::numeric_limits<uint64_t>::max() - d) / 10)
        Fail("integer overflow in header");
      v = v * 10 + d;
    }
    return v;
  }

  void ParseMetadata(std::map<std::string, std::string>* md) {
    Expect('{');
    if (Peek('}')) {
      ++pos_;
      return;
    }
    while (true) {
      std::string k = ParseString();
      Expect(':');
      (*md)[std::move(k)] = ParseString();
      if (Peek(',')) {
        ++pos_;
        continue;
      }
      Expect('}');
      break;
    }
  }

  SafeTensorInfo ParseTensor(const std::string& name) {
    SafeTensorInfo info;
    info.name = name;
    bool has_dtype = false, has_shape = false, has_offsets = false;
    uint64_t start = 0, end = 0;
    Expect('{');
    if (Peek('}')) Fail("empty entry for tensor " + name);
    while (true) {
      std::string key = ParseString();
      Expect(':');
      if (key == "dtype") {
        info.dtype = ParseString();
        if (!DTypeInfo(info.dtype, &info.pjrt_type, &info.elem_bytes))
          Fail("unsupported dtype '" + info.dtype + "' for tensor " + name);
        has_dtype = true;
      } else if (key == "shape") {
        Expect('[');
        if (!Peek(']')) {
          while (true) {
            uint64_t d = ParseUInt64();
            if (d > uint64_t(std::numeric_limits<int64_t>::max()))
              Fail("shape dim overflows int64 for tensor " + name);
            info.shape.push_back(int64_t(d));
            if (Peek(',')) {
              ++pos_;
              continue;
            }
            break;
          }
        }
        Expect(']');
        has_shape = true;
      } else if (key == "data_offsets") {
        Expect('[');
        start = ParseUInt64();
        Expect(',');
        end = ParseUInt64();
        Expect(']');
        has_offsets = true;
      } else {
        Fail("unknown field '" + key + "' in tensor " + name);
      }
      if (Peek(',')) {
        ++pos_;
        continue;
      }
      Expect('}');
      break;
    }
    if (!has_dtype || !has_shape || !has_offsets)
      Fail("incomplete header entry for tensor " + name);
    if (end < start) Fail("negative data range for tensor " + name);
    info.data_offset = size_t(start);
    info.data_size = size_t(end - start);
    return info;
  }

 private:
  std::string_view s_;
  size_t pos_ = 0;
};

}  // namespace

SafeTensorsFile::SafeTensorsFile(SafeTensorsFile&& o) noexcept
    : mapping_(o.mapping_),
      file_size_(o.file_size_),
      data_base_(o.data_base_),
      fd_(o.fd_),
      tensors_(std::move(o.tensors_)),
      metadata_(std::move(o.metadata_)) {
  o.mapping_ = nullptr;
  o.file_size_ = 0;
  o.data_base_ = 0;
  o.fd_ = -1;
}

SafeTensorsFile& SafeTensorsFile::operator=(SafeTensorsFile&& o) noexcept {
  if (this != &o) {
    Close();
    mapping_ = o.mapping_;
    file_size_ = o.file_size_;
    data_base_ = o.data_base_;
    fd_ = o.fd_;
    tensors_ = std::move(o.tensors_);
    metadata_ = std::move(o.metadata_);
    o.mapping_ = nullptr;
    o.file_size_ = 0;
    o.data_base_ = 0;
    o.fd_ = -1;
  }
  return *this;
}

SafeTensorsFile::~SafeTensorsFile() { Close(); }

void SafeTensorsFile::Close() noexcept {
  if (mapping_ && file_size_ > 0) {
    munmap(const_cast<uint8_t*>(mapping_), file_size_);
  }
  if (fd_ >= 0) close(fd_);
  mapping_ = nullptr;
  file_size_ = 0;
  data_base_ = 0;
  fd_ = -1;
}

SafeTensorsFile SafeTensorsFile::Open(const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) Fail("cannot open '" + path + "'");
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size < 8) {
    close(fd);
    Fail("file '" + path + "' is too small to be safetensors");
  }
  size_t file_size = size_t(st.st_size);
  void* ptr = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (ptr == MAP_FAILED) {
    close(fd);
    Fail("mmap failed for '" + path + "'");
  }
  SafeTensorsFile sf;
  sf.fd_ = fd;
  sf.mapping_ = static_cast<const uint8_t*>(ptr);
  sf.file_size_ = file_size;

  uint64_t header_len = 0;
  for (int i = 0; i < 8; ++i) header_len |= uint64_t(sf.mapping_[i]) << (8 * i);
  if (header_len > file_size - 8)
    Fail("header length exceeds file size in '" + path + "'");
  sf.data_base_ = 8 + size_t(header_len);
  size_t data_bytes = file_size - sf.data_base_;

  std::string_view header(reinterpret_cast<const char*>(sf.mapping_ + 8), size_t(header_len));
  JsonParser p(header);
  p.Expect('{');
  if (!p.Peek('}')) {
    while (true) {
      std::string name = p.ParseString();
      p.Expect(':');
      if (name == "__metadata__") {
        p.ParseMetadata(&sf.metadata_);
      } else {
        SafeTensorInfo info = p.ParseTensor(name);
        if (info.data_offset > data_bytes || info.data_size > data_bytes - info.data_offset)
          Fail("data_offsets out of bounds for tensor " + name);
        size_t numel = 1;
        for (int64_t d : info.shape) {
          if (!CheckedMul(numel, size_t(d), &numel))
            Fail("element count overflow for tensor " + name);
        }
        size_t expected_bytes = 0;
        if (!CheckedMul(numel, info.elem_bytes, &expected_bytes) || expected_bytes != info.data_size)
          Fail("byte size mismatch for tensor " + name);
        if (!sf.tensors_.emplace(std::move(name), std::move(info)).second)
          Fail("duplicate tensor name in header");
      }
      if (p.Peek(',')) {
        p.Expect(',');
        continue;
      }
      break;
    }
  }
  p.Expect('}');
  p.SkipEof();
  return sf;
}

bool SafeTensorsFile::Has(const std::string& name) const {
  return tensors_.find(name) != tensors_.end();
}

const SafeTensorInfo& SafeTensorsFile::Get(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) Fail("tensor not found: " + name);
  return it->second;
}

std::vector<std::string> SafeTensorsFile::Names() const {
  std::vector<std::string> out;
  out.reserve(tensors_.size());
  for (const auto& [k, _] : tensors_) out.push_back(k);
  return out;
}

const void* SafeTensorsFile::DataPtr(const std::string& name) const {
  const SafeTensorInfo& info = Get(name);
  return mapping_ + data_base_ + info.data_offset;
}

size_t SafeTensorsFile::DataSize(const std::string& name) const {
  return Get(name).data_size;
}

void SafeTensorsFile::ReadInto(const std::string& name, void* dst, size_t dst_size) const {
  const SafeTensorInfo& info = Get(name);
  if (dst_size < info.data_size)
    Fail("ReadInto buffer too small for tensor " + name);
  if (info.data_size == 0) return;
  if (fd_ < 0) {
    std::memcpy(dst, mapping_ + data_base_ + info.data_offset, info.data_size);
    return;
  }
  uint8_t* out = static_cast<uint8_t*>(dst);
  size_t remaining = info.data_size;
  off_t off = static_cast<off_t>(data_base_ + info.data_offset);
  while (remaining > 0) {
    size_t chunk = remaining > (64u << 20) ? (64u << 20) : remaining;
    ssize_t n = pread(fd_, out, chunk, off);
    if (n < 0) {
      if (errno == EINTR) continue;
      Fail("pread failed for tensor " + name);
    }
    if (n == 0) Fail("unexpected EOF during pread for tensor " + name);
    out += size_t(n);
    off += n;
    remaining -= size_t(n);
  }
}

void SafeTensorsFile::Prefetch(const std::string& name) const noexcept {
  auto it = tensors_.find(name);
  if (it == tensors_.end() || it->second.data_size == 0) return;
  const size_t off = data_base_ + it->second.data_offset;
  const size_t len = it->second.data_size;
#if defined(POSIX_FADV_WILLNEED)
  if (fd_ >= 0) (void)posix_fadvise(fd_, static_cast<off_t>(off), static_cast<off_t>(len), POSIX_FADV_WILLNEED);
#endif
  if (mapping_) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t aligned = off & ~(page - 1);
    const size_t span = (off - aligned) + len;
    (void)madvise(const_cast<uint8_t*>(mapping_ + aligned), span, MADV_WILLNEED);
  }
}

tuda::pjrt::Buffer SafeTensorsFile::ToDevice(tuda::pjrt::Client& client,
                                             const std::string& name) const {
  const SafeTensorInfo& info = Get(name);
  return client.FromHost(mapping_ + data_base_ + info.data_offset, info.pjrt_type, info.shape);
}

tuda::pjrt::Buffer SafeTensorsFile::ToDeviceBuffered(tuda::pjrt::Client& client,
                                                     const std::string& name,
                                                     std::vector<uint8_t>* scratch) const {
  const SafeTensorInfo& info = Get(name);
  if (info.data_size == 0)
    return client.FromHost(nullptr, info.pjrt_type, info.shape);
  if (scratch) {
    if (scratch->size() < info.data_size) scratch->resize(info.data_size);
    ReadInto(name, scratch->data(), info.data_size);
    return client.FromHost(scratch->data(), info.pjrt_type, info.shape);
  }
  std::vector<uint8_t> tmp(info.data_size);
  ReadInto(name, tmp.data(), info.data_size);
  return client.FromHost(tmp.data(), info.pjrt_type, info.shape);
}

void SaveSafeTensors(const std::string& path,
                     const std::vector<SafeTensorWrite>& tensors,
                     const std::map<std::string, std::string>& metadata) {
  std::string header = "{";
  bool first = true;
  if (!metadata.empty()) {
    header += "\"__metadata__\":{";
    bool mf = true;
    for (const auto& [k, v] : metadata) {
      if (!mf) header += ",";
      mf = false;
      header += "\"" + EscapeJson(k) + "\":\"" + EscapeJson(v) + "\"";
    }
    header += "}";
    first = false;
  }
  size_t offset = 0;
  for (const auto& t : tensors) {
    PJRT_Buffer_Type pjrt = PJRT_Buffer_Type_INVALID;
    size_t elem_bytes = 0;
    if (!DTypeInfo(t.dtype, &pjrt, &elem_bytes))
      Fail("unsupported dtype '" + t.dtype + "' for save");
    size_t numel = 1;
    for (int64_t d : t.shape) {
      if (d < 0 || !CheckedMul(numel, size_t(d), &numel))
        Fail("bad shape for tensor " + t.name);
    }
    size_t expected = 0;
    if (!CheckedMul(numel, elem_bytes, &expected) || expected != t.data_size)
      Fail("byte size mismatch for tensor " + t.name);
    if (!first) header += ",";
    first = false;
    header += "\"" + EscapeJson(t.name) + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i)
      header += (i ? "," : "") + std::to_string(t.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + t.data_size) + "]}";
    offset += t.data_size;
  }
  header += "}";

  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) Fail("cannot write '" + path + "'");
  uint64_t hlen = uint64_t(header.size());
  uint8_t len_bytes[8];
  for (int i = 0; i < 8; ++i) len_bytes[i] = uint8_t((hlen >> (8 * i)) & 0xff);
  f.write(reinterpret_cast<const char*>(len_bytes), 8);
  f.write(header.data(), std::streamsize(header.size()));
  for (const auto& t : tensors) {
    if (t.data_size > 0) {
      if (!t.data) Fail("null data pointer for tensor " + t.name);
      f.write(static_cast<const char*>(t.data), std::streamsize(t.data_size));
    }
  }
  if (!f) Fail("write failed for '" + path + "'");
}

}  // namespace tuda::runtime
