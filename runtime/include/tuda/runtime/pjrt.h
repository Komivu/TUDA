// Thin RAII C++ wrapper over the PJRT C API (third_party/pjrt/.../pjrt_c_api.h).
//
//   auto plugin = tuda::pjrt::Plugin::Load("/path/to/libtpu.so");
//   auto client = tuda::pjrt::Client::Create(plugin);
//   auto exe = client.Compile(stablehlo_text);
//   auto a = client.FromHost(host_a.data(), PJRT_Buffer_Type_F32, {32, 128});
//   auto outs = exe.Execute({&a, &b});
//   std::vector<float> r = outs[0].ToHostAs<float>();
//
// Every PJRT_Error* is converted to a tuda::pjrt::Error (message from
// PJRT_Error_Message, code from PJRT_Error_GetCode) and destroyed.
// Single-device execution only (v0).
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tuda/runtime/compile_options.h"
#include "tuda/runtime/kernel_desc.h"
#include "xla/pjrt/c/pjrt_c_api.h"

namespace tuda::pjrt {

class Error : public std::runtime_error {
 public:
  Error(const std::string& msg, PJRT_Error_Code code = PJRT_Error_Code_UNKNOWN)
      : std::runtime_error(msg), code_(code) {}
  PJRT_Error_Code code() const { return code_; }

 private:
  PJRT_Error_Code code_;
};

// A dlopen'ed PJRT plugin. The library is never dlclose'd (plugins such as
// libtpu do not support unloading; jax does the same).
class Plugin {
 public:
  // dlopen + dlsym("GetPjrtApi") + major-version check + PJRT_Plugin_Initialize.
  static std::shared_ptr<Plugin> Load(const std::string& path);

  const PJRT_Api* api() const { return api_; }
  int major_version() const { return api_->pjrt_api_version.major_version; }
  int minor_version() const { return api_->pjrt_api_version.minor_version; }
  const std::string& path() const { return path_; }
  // dlsym on the plugin handle (nullptr if missing).
  void* Symbol(const char* name) const;

  // Throws Error if `err` is non-null (destroying it first).
  void Check(PJRT_Error* err, const char* what) const;

 private:
  Plugin() = default;
  std::string path_;
  void* handle_ = nullptr;
  const PJRT_Api* api_ = nullptr;
};
using PluginPtr = std::shared_ptr<Plugin>;
using PjrtPlugin = Plugin;

struct ClientState;  // shared by Client, Buffer and Executable (keeps client alive)

class Buffer {
 public:
  Buffer() = default;
  Buffer(Buffer&& o) noexcept;
  Buffer& operator=(Buffer&& o) noexcept;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer();

  PJRT_Buffer* get() const { return buffer_; }
  std::vector<int64_t> Dimensions() const;
  PJRT_Buffer_Type ElementType() const;
  // True once the buffer was donated to an executable that writes an output
  // into it (an input aliased with tf.aliasing_output / Graph::Output(v, x)).
  bool IsDeleted() const;
  // Address of the device memory, to see whether two buffers share it.
  uintptr_t DevicePointer() const;
  // Device-to-host copy, blocking (PJRT_Event_Await).
  std::vector<uint8_t> ToHost() const;
  void ToHost(void* dst, size_t dst_size) const;
  template <typename T>
  std::vector<T> ToHostAs() const {
    std::vector<uint8_t> raw = ToHost();
    std::vector<T> out(raw.size() / sizeof(T));
    if (!out.empty()) std::memcpy(out.data(), raw.data(), out.size() * sizeof(T));
    return out;
  }

 private:
  friend class Client;
  friend class Executable;
  Buffer(std::shared_ptr<ClientState> s, PJRT_Buffer* b) : state_(std::move(s)), buffer_(b) {}
  std::shared_ptr<ClientState> state_;
  PJRT_Buffer* buffer_ = nullptr;
};

// One submitted single-device execution. Move-only; Wait consumes it, even
// on a device error. Dropping an unwaited execution drains it (may block)
// and discards its outputs and errors. Use Wait to observe completion errors.
class [[nodiscard]] Execution {
 public:
  Execution() = default;
  Execution(Execution&& other) noexcept;
  Execution& operator=(Execution&& other) noexcept;
  Execution(const Execution&) = delete;
  Execution& operator=(const Execution&) = delete;
  ~Execution() noexcept;

  std::vector<Buffer> Wait();
  // The output handles, before the execution completes. They may be passed to
  // later submissions on the same client, which PJRT runs after this one, so a
  // dependent chain needs no host wait between its calls. Wait still reports
  // this execution's errors and then returns no outputs.
  std::vector<Buffer> TakeOutputs();

 private:
  friend class Executable;
  Execution(std::shared_ptr<ClientState> state, PJRT_Event* event,
            std::vector<Buffer> outputs) noexcept
      : state_(std::move(state)), event_(event), outputs_(std::move(outputs)) {}
  std::shared_ptr<ClientState> state_;
  PJRT_Event* event_ = nullptr;
  std::vector<Buffer> outputs_;
};

class Executable {
 public:
  Executable() = default;
  Executable(Executable&& o) noexcept;
  Executable& operator=(Executable&& o) noexcept;
  Executable(const Executable&) = delete;
  Executable& operator=(const Executable&) = delete;
  ~Executable();

  PJRT_LoadedExecutable* get() const { return exe_; }
  size_t NumOutputs() const;
  // Enqueue without a host wait. PJRT holds device resources until completion;
  // argument handles need only survive submission. A donated buffer is consumed
  // at dispatch and must not be reused. The plugin may apply backpressure.
  Execution ExecuteAsync(const std::vector<const Buffer*>& args) const;
  // Runs on the compiled device(s) with one argument list (single device) and
  // waits for completion.
  std::vector<Buffer> Execute(const std::vector<const Buffer*>& args) const;
  // The compiled program as bytes (PJRT_Executable_Serialize), for
  // Client::Deserialize. Only valid with the same plugin build.
  std::string Serialize() const;

 private:
  friend class Client;
  Executable(std::shared_ptr<ClientState> s, PJRT_LoadedExecutable* e) : state_(std::move(s)), exe_(e) {}
  std::shared_ptr<ClientState> state_;
  PJRT_LoadedExecutable* exe_ = nullptr;
  // Arity never changes. Keep metadata queries off the steady-state path.
  mutable std::atomic<size_t> num_outputs_{SIZE_MAX};
};

class Client {
 public:
  static Client Create(PluginPtr plugin);

  PJRT_Client* get() const;
  const PJRT_Api* api() const;
  std::string PlatformName() const;
  // e.g. libtpu's build version; "" if the plugin doesn't report one.
  std::string PlatformVersion() const;
  std::vector<PJRT_Device*> AddressableDevices() const;

  // `code` is StableHLO (text or bytecode), `format` the PJRT program format.
  Executable Compile(std::string_view code,
                     const std::string& compile_options = CompileOptions{}.Serialize(),
                     std::string_view format = "mlir") const;

  // Loads an executable that Executable::Serialize wrote
  // (PJRT_Executable_DeserializeAndLoad).
  Executable Deserialize(std::string_view bytes) const;

  // Compile with an on-disk cache in `cache_dir` (created if missing). The key
  // hashes the program, the compile options, the format, the platform name
  // and version and the PJRT API version, so a new libtpu misses. A cache
  // file that fails to load is recompiled and replaced. Without
  // Serialize/DeserializeAndLoad in the plugin this is plain Compile.
  // `*hit` (optional) tells whether the executable came from the cache.
  Executable CompileCached(std::string_view code, const std::string& cache_dir,
                           const std::string& compile_options = CompileOptions{}.Serialize(),
                           std::string_view format = "mlir", bool* hit = nullptr) const;
  // The file name CompileCached uses for these inputs (16 hex digits + ".pjrt").
  std::string CacheKey(std::string_view code, const std::string& compile_options,
                       std::string_view format = "mlir") const;

  // Host-to-device copy of a dense row-major array; `device` null = first
  // addressable device. Blocks until the host buffer may be reused.
  Buffer FromHost(const void* data, PJRT_Buffer_Type type, const std::vector<int64_t>& dims,
                  PJRT_Device* device = nullptr) const;

  // Descriptor for one buffer in a pipelined FromHostBatch transfer.
  struct HostBufferView {
    const void* data = nullptr;
    PJRT_Buffer_Type type = PJRT_Buffer_Type_INVALID;
    std::vector<int64_t> dims;
  };

  // Pipelined host-to-device batch transfer: enqueues all transfers first, then
  // awaits every `done_with_host_buffer` event so the plugin can overlap DMAs.
  std::vector<Buffer> FromHostBatch(const std::vector<HostBufferView>& buffers,
                                    PJRT_Device* device = nullptr) const;

 private:
  explicit Client(std::shared_ptr<ClientState> s) : state_(std::move(s)) {}
  std::shared_ptr<ClientState> state_;
};

// Helpers for tuda-cc kernel descriptors (tuda/runtime/kernel_desc.h).
inline PJRT_Buffer_Type BufferType(const tuda::runtime::TensorDesc& t) {
  struct E { const char* n; PJRT_Buffer_Type t; };
  static const E kTable[] = {
      {"pred", PJRT_Buffer_Type_PRED}, {"s8", PJRT_Buffer_Type_S8},
      {"s16", PJRT_Buffer_Type_S16},   {"s32", PJRT_Buffer_Type_S32},
      {"s64", PJRT_Buffer_Type_S64},   {"u8", PJRT_Buffer_Type_U8},
      {"u16", PJRT_Buffer_Type_U16},   {"u32", PJRT_Buffer_Type_U32},
      {"u64", PJRT_Buffer_Type_U64},   {"f16", PJRT_Buffer_Type_F16},
      {"bf16", PJRT_Buffer_Type_BF16}, {"f32", PJRT_Buffer_Type_F32},
      {"f64", PJRT_Buffer_Type_F64},
      {"f8e4m3fn", PJRT_Buffer_Type_F8E4M3FN},
      {"f8e5m2", PJRT_Buffer_Type_F8E5M2}, {"s4", PJRT_Buffer_Type_S4},
      {"f4e2m1fn", PJRT_Buffer_Type_F4E2M1FN}};
  for (const E& e : kTable)
    if (std::strcmp(e.n, t.dtype) == 0) return e.t;
  throw Error(std::string("unknown dtype ") + t.dtype);
}

inline std::vector<int64_t> Dims(const tuda::runtime::TensorDesc& t) {
  return std::vector<int64_t>(t.dims, t.dims + t.rank);
}

}  // namespace tuda::pjrt
