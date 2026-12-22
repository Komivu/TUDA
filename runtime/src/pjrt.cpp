#include "tuda/runtime/pjrt.h"

#include <dlfcn.h>

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

namespace tuda::pjrt {

// Calls api->NAME(&args) after checking that the plugin's PJRT_Api is large
// enough to contain NAME (older plugins have a smaller struct_size) and that the
// entry is set. Every *_Args gets its struct_size from the *_STRUCT_SIZE macro.
#define TUDA_PJRT_FN(api, NAME)                                                         \
  ((api)->struct_size >= offsetof(PJRT_Api, NAME) + sizeof(void*) && (api)->NAME       \
       ? (api)->NAME                                                                    \
       : throw Error("PJRT plugin does not implement " #NAME, PJRT_Error_Code_UNIMPLEMENTED))

#define TUDA_PJRT_ARGS(TYPE, var) \
  TYPE var;                       \
  std::memset(&var, 0, sizeof var); \
  var.struct_size = TYPE##_STRUCT_SIZE

namespace {

void DestroyError(const PJRT_Api* api, PJRT_Error* error) noexcept {
  if (!error) return;
  TUDA_PJRT_ARGS(PJRT_Error_Destroy_Args, d);
  d.error = error;
  api->PJRT_Error_Destroy(&d);
}

std::string TakeErrorMessage(const PJRT_Api* api, PJRT_Error* err, PJRT_Error_Code* code) {
  TUDA_PJRT_ARGS(PJRT_Error_Message_Args, m);
  m.error = err;
  api->PJRT_Error_Message(&m);
  std::string msg(m.message ? m.message : "", m.message ? m.message_size : 0);
  *code = PJRT_Error_Code_UNKNOWN;
  if (api->PJRT_Error_GetCode) {
    TUDA_PJRT_ARGS(PJRT_Error_GetCode_Args, c);
    c.error = err;
    PJRT_Error* e2 = api->PJRT_Error_GetCode(&c);
    if (!e2) *code = c.code;
    else DestroyError(api, e2);
  }
  DestroyError(api, err);
  return msg;
}

void AwaitAndDestroy(const Plugin& p, PJRT_Event* ev, const char* what) {
  if (!ev) return;
  const PJRT_Api* api = p.api();
  TUDA_PJRT_ARGS(PJRT_Event_Await_Args, a);
  a.event = ev;
  PJRT_Error* err = TUDA_PJRT_FN(api, PJRT_Event_Await)(&a);
  TUDA_PJRT_ARGS(PJRT_Event_Destroy_Args, d);
  d.event = ev;
  PJRT_Error* derr = TUDA_PJRT_FN(api, PJRT_Event_Destroy)(&d);
  if (err) {
    DestroyError(api, derr);
    p.Check(err, what);
  }
  p.Check(derr, "PJRT_Event_Destroy");
}

}  // namespace

// ----------------------------------------------------------------- Plugin --

std::shared_ptr<Plugin> Plugin::Load(const std::string& path) {
  void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) throw Error("dlopen(" + path + ") failed: " + dlerror(), PJRT_Error_Code_NOT_FOUND);
  using GetApiFn = const PJRT_Api* (*)();
  auto get_api = reinterpret_cast<GetApiFn>(dlsym(h, "GetPjrtApi"));
  if (!get_api) throw Error(path + " does not export GetPjrtApi", PJRT_Error_Code_NOT_FOUND);
  const PJRT_Api* api = get_api();
  if (!api) throw Error("GetPjrtApi() returned null", PJRT_Error_Code_INTERNAL);
  if (api->pjrt_api_version.major_version != PJRT_API_MAJOR)
    throw Error("PJRT major version mismatch: plugin " +
                    std::to_string(api->pjrt_api_version.major_version) + ", TUDA built with " +
                    std::to_string(PJRT_API_MAJOR),
                PJRT_Error_Code_FAILED_PRECONDITION);
  if (!api->PJRT_Error_Message || !api->PJRT_Error_Destroy)
    throw Error("PJRT plugin lacks PJRT_Error_Message/Destroy", PJRT_Error_Code_UNIMPLEMENTED);

  std::shared_ptr<Plugin> p(new Plugin());
  p->path_ = path;
  p->handle_ = h;
  p->api_ = api;
  TUDA_PJRT_ARGS(PJRT_Plugin_Initialize_Args, init);
  p->Check(TUDA_PJRT_FN(api, PJRT_Plugin_Initialize)(&init), "PJRT_Plugin_Initialize");
  return p;
}

void* Plugin::Symbol(const char* name) const { return dlsym(handle_, name); }

void Plugin::Check(PJRT_Error* err, const char* what) const {
  if (!err) return;
  PJRT_Error_Code code;
  std::string msg = TakeErrorMessage(api_, err, &code);
  throw Error(std::string(what) + ": " + msg, code);
}

// ----------------------------------------------------------------- Client --

struct ClientState {
  PluginPtr plugin;
  PJRT_Client* client = nullptr;
  ~ClientState() {
    if (!client) return;
    TUDA_PJRT_ARGS(PJRT_Client_Destroy_Args, d);
    d.client = client;
    if (PJRT_Error* e = plugin->api()->PJRT_Client_Destroy(&d)) {
      PJRT_Error_Code c;
      TakeErrorMessage(plugin->api(), e, &c);  // destructor: swallow
    }
  }
};

Client Client::Create(PluginPtr plugin) {
  const PJRT_Api* api = plugin->api();
  TUDA_PJRT_ARGS(PJRT_Client_Create_Args, a);
  plugin->Check(TUDA_PJRT_FN(api, PJRT_Client_Create)(&a), "PJRT_Client_Create");
  auto s = std::make_shared<ClientState>();
  s->plugin = std::move(plugin);
  s->client = a.client;
  return Client(std::move(s));
}

PJRT_Client* Client::get() const { return state_->client; }
const PJRT_Api* Client::api() const { return state_->plugin->api(); }

std::string Client::PlatformName() const {
  TUDA_PJRT_ARGS(PJRT_Client_PlatformName_Args, a);
  a.client = get();
  state_->plugin->Check(TUDA_PJRT_FN(api(), PJRT_Client_PlatformName)(&a), "PJRT_Client_PlatformName");
  return std::string(a.platform_name, a.platform_name_size);
}

std::string Client::PlatformVersion() const {
  if (api()->struct_size < offsetof(PJRT_Api, PJRT_Client_PlatformVersion) + sizeof(void*) ||
      !api()->PJRT_Client_PlatformVersion)
    return "";
  TUDA_PJRT_ARGS(PJRT_Client_PlatformVersion_Args, a);
  a.client = get();
  state_->plugin->Check(api()->PJRT_Client_PlatformVersion(&a), "PJRT_Client_PlatformVersion");
  return std::string(a.platform_version ? a.platform_version : "", a.platform_version_size);
}

std::vector<PJRT_Device*> Client::AddressableDevices() const {
  TUDA_PJRT_ARGS(PJRT_Client_AddressableDevices_Args, a);
  a.client = get();
  state_->plugin->Check(TUDA_PJRT_FN(api(), PJRT_Client_AddressableDevices)(&a),
                        "PJRT_Client_AddressableDevices");
  return {a.addressable_devices, a.addressable_devices + a.num_addressable_devices};
}

Executable Client::Compile(std::string_view code, const std::string& compile_options,
                           std::string_view format) const {
  std::string code_copy(code);  // PJRT_Program::code is non-const char*
  TUDA_PJRT_ARGS(PJRT_Program, prog);
  prog.code = code_copy.data();
  prog.code_size = code_copy.size();
  prog.format = format.data();
  prog.format_size = format.size();
  TUDA_PJRT_ARGS(PJRT_Client_Compile_Args, a);
  a.client = get();
  a.program = &prog;
  a.compile_options = compile_options.data();
  a.compile_options_size = compile_options.size();
  state_->plugin->Check(TUDA_PJRT_FN(api(), PJRT_Client_Compile)(&a), "PJRT_Client_Compile");
  return Executable(state_, a.executable);
}

Executable Client::Deserialize(std::string_view bytes) const {
  TUDA_PJRT_ARGS(PJRT_Executable_DeserializeAndLoad_Args, a);
  a.client = get();
  a.serialized_executable = bytes.data();
  a.serialized_executable_size = bytes.size();
  state_->plugin->Check(TUDA_PJRT_FN(api(), PJRT_Executable_DeserializeAndLoad)(&a),
                        "PJRT_Executable_DeserializeAndLoad");
  return Executable(state_, a.loaded_executable);
}

namespace {
// FNV-1a, 64 bit, over length-prefixed fields.
struct Fnv {
  uint64_t h = 1469598103934665603ull;
  void Bytes(const void* p, size_t n) {
    auto* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
  }
  void Field(std::string_view s) {
    uint64_t n = s.size();
    Bytes(&n, sizeof n);
    Bytes(s.data(), s.size());
  }
};
}  // namespace

std::string Client::CacheKey(std::string_view code, const std::string& compile_options,
                             std::string_view format) const {
  Fnv f;
  f.Field("tuda-pjrt-cache-v1");
  f.Field(PlatformName());
  f.Field(PlatformVersion());
  f.Field(std::to_string(api()->pjrt_api_version.major_version) + "." +
          std::to_string(api()->pjrt_api_version.minor_version));
  f.Field(format);
  f.Field(compile_options);
  f.Field(code);
  char hex[17];
  std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(f.h));
  return std::string(hex) + ".pjrt";
}

Executable Client::CompileCached(std::string_view code, const std::string& cache_dir,
                                 const std::string& compile_options, std::string_view format,
                                 bool* hit) const {
  namespace fs = std::filesystem;
  if (hit) *hit = false;
  fs::path file = fs::path(cache_dir) / CacheKey(code, compile_options, format);
  {
    std::ifstream in(file, std::ios::binary);
    if (in) {
      std::ostringstream ss;
      ss << in.rdbuf();
      try {
        Executable e = Deserialize(ss.str());
        if (hit) *hit = true;
        return e;
      } catch (const Error&) {
        // Stale or foreign file: fall through, recompile and replace it.
      }
    }
  }
  Executable exe = Compile(code, compile_options, format);
  std::string bytes;
  try {
    bytes = exe.Serialize();
  } catch (const Error& e) {
    if (e.code() == PJRT_Error_Code_UNIMPLEMENTED) return exe;
    throw;
  }
  std::error_code ec;
  fs::create_directories(cache_dir, ec);
  fs::path tmp = file;
  tmp += ".tmp" + std::to_string(reinterpret_cast<uintptr_t>(&exe));
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), bytes.size());
    if (!out) {
      fs::remove(tmp, ec);
      return exe;  // a cache we can't write is not an error
    }
  }
  fs::rename(tmp, file, ec);  // atomic on POSIX: readers see old or new file
  if (ec) fs::remove(tmp, ec);
  return exe;
}

Buffer Client::FromHost(const void* data, PJRT_Buffer_Type type, const std::vector<int64_t>& dims,
                        PJRT_Device* device) const {
  if (!device) {
    auto devs = AddressableDevices();
    if (devs.empty()) throw Error("no addressable PJRT devices", PJRT_Error_Code_UNAVAILABLE);
    device = devs[0];
  }
  TUDA_PJRT_ARGS(PJRT_Client_BufferFromHostBuffer_Args, a);
  a.client = get();
  a.data = data;
  a.type = type;
  a.dims = dims.data();
  a.num_dims = dims.size();
  a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
  a.device = device;
  state_->plugin->Check(TUDA_PJRT_FN(api(), PJRT_Client_BufferFromHostBuffer)(&a),
                        "PJRT_Client_BufferFromHostBuffer");
  Buffer buf(state_, a.buffer);  // owns the buffer before we can throw again
  AwaitAndDestroy(*state_->plugin, a.done_with_host_buffer, "BufferFromHostBuffer (done_with_host_buffer)");
  return buf;
}

std::vector<Buffer> Client::FromHostBatch(const std::vector<HostBufferView>& buffers,
                                          PJRT_Device* device) const {
  if (buffers.empty()) return {};
  if (!device) {
    auto devs = AddressableDevices();
    if (devs.empty()) throw Error("no addressable PJRT devices", PJRT_Error_Code_UNAVAILABLE);
    device = devs[0];
  }
  const PJRT_Api* a_api = api();
  auto fn = TUDA_PJRT_FN(a_api, PJRT_Client_BufferFromHostBuffer);
  std::vector<Buffer> out;
  std::vector<PJRT_Event*> events;
  out.reserve(buffers.size());
  events.reserve(buffers.size());

  auto cleanup_events = [&]() {
    for (PJRT_Event* ev : events) {
      if (!ev) continue;
      if (a_api->PJRT_Event_Await) {
        TUDA_PJRT_ARGS(PJRT_Event_Await_Args, aw);
        aw.event = ev;
        if (PJRT_Error* e = a_api->PJRT_Event_Await(&aw)) {
          PJRT_Error_Code c;
          TakeErrorMessage(a_api, e, &c);
        }
      }
      if (a_api->PJRT_Event_Destroy) {
        TUDA_PJRT_ARGS(PJRT_Event_Destroy_Args, d);
        d.event = ev;
        if (PJRT_Error* e = a_api->PJRT_Event_Destroy(&d)) {
          PJRT_Error_Code c;
          TakeErrorMessage(a_api, e, &c);
        }
      }
    }
    events.clear();
  };

  try {
    for (const HostBufferView& hv : buffers) {
      TUDA_PJRT_ARGS(PJRT_Client_BufferFromHostBuffer_Args, a);
      a.client = get();
      a.data = hv.data;
      a.type = hv.type;
      a.dims = hv.dims.data();
      a.num_dims = hv.dims.size();
      a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
      a.device = device;
      state_->plugin->Check(fn(&a), "PJRT_Client_BufferFromHostBuffer");
      out.push_back(Buffer(state_, a.buffer));
      events.push_back(a.done_with_host_buffer);
    }
    for (size_t i = 0; i < events.size(); ++i) {
      PJRT_Event* ev = events[i];
      events[i] = nullptr;
      AwaitAndDestroy(*state_->plugin, ev, "BufferFromHostBuffer (done_with_host_buffer)");
    }
  } catch (...) {
    cleanup_events();
    throw;
  }
  return out;
}

// ----------------------------------------------------------------- Buffer --

Buffer::Buffer(Buffer&& o) noexcept : state_(std::move(o.state_)), buffer_(o.buffer_) { o.buffer_ = nullptr; }
Buffer& Buffer::operator=(Buffer&& o) noexcept {
  Buffer tmp(std::move(o));  // old value is released by tmp's destructor
  std::swap(state_, tmp.state_);
  std::swap(buffer_, tmp.buffer_);
  return *this;
}
Buffer::~Buffer() {
  if (!buffer_) return;
  const PJRT_Api* api = state_->plugin->api();
  TUDA_PJRT_ARGS(PJRT_Buffer_Destroy_Args, d);
  d.buffer = buffer_;
  if (PJRT_Error* e = api->PJRT_Buffer_Destroy(&d)) {
    PJRT_Error_Code c;
    TakeErrorMessage(api, e, &c);
  }
  buffer_ = nullptr;
}

std::vector<int64_t> Buffer::Dimensions() const {
  TUDA_PJRT_ARGS(PJRT_Buffer_Dimensions_Args, a);
  a.buffer = buffer_;
  state_->plugin->Check(TUDA_PJRT_FN(state_->plugin->api(), PJRT_Buffer_Dimensions)(&a),
                        "PJRT_Buffer_Dimensions");
  return {a.dims, a.dims + a.num_dims};
}

bool Buffer::IsDeleted() const {
  TUDA_PJRT_ARGS(PJRT_Buffer_IsDeleted_Args, a);
  a.buffer = buffer_;
  state_->plugin->Check(TUDA_PJRT_FN(state_->plugin->api(), PJRT_Buffer_IsDeleted)(&a),
                        "PJRT_Buffer_IsDeleted");
  return a.is_deleted;
}

uintptr_t Buffer::DevicePointer() const {
  TUDA_PJRT_ARGS(PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args, a);
  a.buffer = buffer_;
  state_->plugin->Check(
      TUDA_PJRT_FN(state_->plugin->api(), PJRT_Buffer_OpaqueDeviceMemoryDataPointer)(&a),
      "PJRT_Buffer_OpaqueDeviceMemoryDataPointer");
  return reinterpret_cast<uintptr_t>(a.device_memory_ptr);
}

PJRT_Buffer_Type Buffer::ElementType() const {
  TUDA_PJRT_ARGS(PJRT_Buffer_ElementType_Args, a);
  a.buffer = buffer_;
  state_->plugin->Check(TUDA_PJRT_FN(state_->plugin->api(), PJRT_Buffer_ElementType)(&a),
                        "PJRT_Buffer_ElementType");
  return a.type;
}

void Buffer::ToHost(void* dst, size_t dst_size) const {
  TUDA_PJRT_ARGS(PJRT_Buffer_ToHostBuffer_Args, a);
  a.src = buffer_;
  a.dst = dst;
  a.dst_size = dst_size;
  state_->plugin->Check(TUDA_PJRT_FN(state_->plugin->api(), PJRT_Buffer_ToHostBuffer)(&a),
                        "PJRT_Buffer_ToHostBuffer");
  AwaitAndDestroy(*state_->plugin, a.event, "PJRT_Buffer_ToHostBuffer (event)");
}

std::vector<uint8_t> Buffer::ToHost() const {
  TUDA_PJRT_ARGS(PJRT_Buffer_ToHostBuffer_Args, q);  // dst == nullptr: size query
  q.src = buffer_;
  state_->plugin->Check(TUDA_PJRT_FN(state_->plugin->api(), PJRT_Buffer_ToHostBuffer)(&q),
                        "PJRT_Buffer_ToHostBuffer (size query)");
  std::vector<uint8_t> out(q.dst_size);
  ToHost(out.data(), out.size());
  return out;
}

// ------------------------------------------------------------- Executable --

Executable::Executable(Executable&& o) noexcept
    : state_(std::move(o.state_)), exe_(std::exchange(o.exe_, nullptr)),
      num_outputs_(o.num_outputs_.exchange(SIZE_MAX)) {}
Executable& Executable::operator=(Executable&& o) noexcept {
  Executable tmp(std::move(o));  // old value is released by tmp's destructor
  std::swap(state_, tmp.state_);
  std::swap(exe_, tmp.exe_);
  num_outputs_.store(tmp.num_outputs_.load());
  return *this;
}
Executable::~Executable() {
  if (!exe_) return;
  const PJRT_Api* api = state_->plugin->api();
  TUDA_PJRT_ARGS(PJRT_LoadedExecutable_Destroy_Args, d);
  d.executable = exe_;
  if (PJRT_Error* e = api->PJRT_LoadedExecutable_Destroy(&d)) {
    PJRT_Error_Code c;
    TakeErrorMessage(api, e, &c);
  }
  exe_ = nullptr;
}

size_t Executable::NumOutputs() const {
  if (!exe_) throw std::logic_error("NumOutputs on empty executable");
  size_t cached = num_outputs_.load(std::memory_order_relaxed);
  if (cached != SIZE_MAX) return cached;
  const Plugin& p = *state_->plugin;
  TUDA_PJRT_ARGS(PJRT_LoadedExecutable_GetExecutable_Args, g);
  g.loaded_executable = exe_;
  p.Check(TUDA_PJRT_FN(p.api(), PJRT_LoadedExecutable_GetExecutable)(&g),
          "PJRT_LoadedExecutable_GetExecutable");
  TUDA_PJRT_ARGS(PJRT_Executable_NumOutputs_Args, n);
  n.executable = g.executable;
  PJRT_Error* err = TUDA_PJRT_FN(p.api(), PJRT_Executable_NumOutputs)(&n);
  TUDA_PJRT_ARGS(PJRT_Executable_Destroy_Args, d);  // GetExecutable result is owned by us
  d.executable = g.executable;
  PJRT_Error* derr = TUDA_PJRT_FN(p.api(), PJRT_Executable_Destroy)(&d);
  if (err) {
    DestroyError(p.api(), derr);
    p.Check(err, "PJRT_Executable_NumOutputs");
  }
  p.Check(derr, "PJRT_Executable_Destroy");
  num_outputs_.store(n.num_outputs, std::memory_order_relaxed);
  return n.num_outputs;
}

std::string Executable::Serialize() const {
  const Plugin& p = *state_->plugin;
  TUDA_PJRT_ARGS(PJRT_LoadedExecutable_GetExecutable_Args, g);
  g.loaded_executable = exe_;
  p.Check(TUDA_PJRT_FN(p.api(), PJRT_LoadedExecutable_GetExecutable)(&g),
          "PJRT_LoadedExecutable_GetExecutable");
  TUDA_PJRT_ARGS(PJRT_Executable_Destroy_Args, d);
  d.executable = g.executable;
  PJRT_Error* err = nullptr;
  std::string out;
  try {
    TUDA_PJRT_ARGS(PJRT_Executable_Serialize_Args, a);
    a.executable = g.executable;
    err = TUDA_PJRT_FN(p.api(), PJRT_Executable_Serialize)(&a);
    if (!err) {
      out.assign(a.serialized_bytes, a.serialized_bytes_size);
      if (a.serialized_executable_deleter) a.serialized_executable_deleter(a.serialized_executable);
    }
  } catch (...) {
    if (PJRT_Error* e = p.api()->PJRT_Executable_Destroy(&d)) { TUDA_PJRT_ARGS(PJRT_Error_Destroy_Args, ed); ed.error = e; p.api()->PJRT_Error_Destroy(&ed); }
    throw;
  }
  PJRT_Error* derr = TUDA_PJRT_FN(p.api(), PJRT_Executable_Destroy)(&d);
  p.Check(err, "PJRT_Executable_Serialize");
  p.Check(derr, "PJRT_Executable_Destroy");
  return out;
}

Execution::Execution(Execution&& o) noexcept
    : state_(std::move(o.state_)), event_(std::exchange(o.event_, nullptr)),
      outputs_(std::move(o.outputs_)) {}

Execution& Execution::operator=(Execution&& o) noexcept {
  Execution tmp(std::move(o));
  state_.swap(tmp.state_);
  std::swap(event_, tmp.event_);
  outputs_.swap(tmp.outputs_);
  return *this;  // tmp drains the old invocation before releasing its buffers
}

Execution::~Execution() noexcept {
  if (!state_) return;
  try {
    Wait();
  } catch (...) {
    // Wait already consumed the event. Destructors cannot report device errors.
  }
}

std::vector<Buffer> Execution::TakeOutputs() {
  if (!state_) throw std::logic_error("TakeOutputs on empty or already consumed execution");
  return std::exchange(outputs_, {});
}

std::vector<Buffer> Execution::Wait() {
  if (!state_) throw std::logic_error("Wait on empty or already consumed execution");
  auto state = std::move(state_);
  auto outputs = std::move(outputs_);
  AwaitAndDestroy(*state->plugin, std::exchange(event_, nullptr),
                  "PJRT_LoadedExecutable_Execute (device_complete_event)");
  return outputs;
}

Execution Executable::ExecuteAsync(const std::vector<const Buffer*>& args) const {
  size_t num_outputs = NumOutputs();
  const Plugin& p = *state_->plugin;
  std::vector<PJRT_Buffer*> arg_list;
  arg_list.reserve(args.size());
  for (const Buffer* b : args) {
    if (!b || !b->get() || b->state_ != state_)
      throw Error("ExecuteAsync: empty argument or different PJRT client",
                  PJRT_Error_Code_INVALID_ARGUMENT);
    arg_list.push_back(b->get());
  }
  PJRT_Buffer* const* arg_lists[1] = {arg_list.data()};
  std::vector<PJRT_Buffer*> out_list(num_outputs, nullptr);
  PJRT_Buffer** out_lists[1] = {out_list.data()};
  PJRT_Event* done[1] = {nullptr};
  // Allocate all ownership slots before dispatch. No allocation can fail
  // between a successful PJRT call and taking ownership of the outputs.
  std::vector<Buffer> outputs;
  outputs.reserve(num_outputs);

  TUDA_PJRT_ARGS(PJRT_ExecuteOptions, opts);
  TUDA_PJRT_ARGS(PJRT_LoadedExecutable_Execute_Args, a);
  a.executable = exe_;
  a.options = &opts;
  a.argument_lists = arg_lists;
  a.num_devices = 1;
  a.num_args = arg_list.size();
  a.output_lists = out_lists;
  a.device_complete_events = done;
  p.Check(TUDA_PJRT_FN(p.api(), PJRT_LoadedExecutable_Execute)(&a), "PJRT_LoadedExecutable_Execute");

  for (PJRT_Buffer* b : out_list) outputs.push_back(Buffer(state_, b));
  return Execution(state_, done[0], std::move(outputs));
}

std::vector<Buffer> Executable::Execute(const std::vector<const Buffer*>& args) const {
  return ExecuteAsync(args).Wait();
}

}  // namespace tuda::pjrt
