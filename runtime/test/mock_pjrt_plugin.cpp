// TEST DOUBLE -- NOT A REAL PJRT PLUGIN.
//
// A tiny in-process "device" implementing just enough of the PJRT C API for the
// TUDA runtime tests: compile only checks that the program wraps a
// `tpu_custom_call` and records it; execute treats every custom call as an
// elementwise f32 add of its two same-shaped operands (what examples/vector_add
// computes) and follows the program's SSA values, so a single kernel and a
// tuda::runtime::Graph of several calls can be checked end to end without a
// TPU. Serialize/DeserializeAndLoad round-trip the program text. Every *_Args struct_size is checked
// against the *_STRUCT_SIZE macro of the header we were built with.
//
// With TUDA_MOCK_PJRT_TRACE=1 the value of an op is instead a hash of its text
// and of its operands' values, and buffers hold bytes derived from that hash.
// This runs any program that tuda::runtime::Graph emits. It checks no shapes
// and no arithmetic, but two ways of cutting a model into programs give equal
// bytes only if every op sees the same operands in the same order.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "xla/pjrt/c/pjrt_c_api.h"

// PJRT_Error and PJRT_Executable are header-defined (vtable first); the mock
// extends them by embedding the public struct as the first member.
struct MockError { PJRT_Error base; PJRT_Error_Code code; std::string msg; };
struct PJRT_Event {
  int execution = 0;  // 0 for an unrelated host/device copy
  bool fail_completion = false;
  bool fail_destroy = false;
};
struct PJRT_Device { int id = 0; };
struct PJRT_Client { PJRT_Device device; PJRT_Device* devices[1] = {&device}; };
struct PJRT_Buffer {
  PJRT_Buffer_Type type;
  std::vector<int64_t> dims;
  std::vector<char> data;
  bool deleted = false;
  uint64_t trace = 0;  // value hash of a traced result; 0 = hash the data
};
struct PJRT_LoadedExecutable { std::string program; size_t num_outputs = 1; };
struct PJRT_SerializedExecutable { std::string bytes; };
struct MockExecutable { PJRT_Executable base; size_t num_outputs; std::string program; };

namespace {

std::atomic<int> g_live{0};  // live clients + buffers + executables + events + errors
std::atomic<int> g_dispatches{0}, g_execution_waits{0}, g_last_waited{0}, g_output_queries{0};
bool g_fail_next_completion = false, g_fail_next_destroy = false;
std::string g_last_program, g_last_options;
const char kSerializedMagic[] = "tuda-mock-executable\n";

// Number of values the program's main returns ("return %a, %b : ...").
size_t CountOutputs(const std::string& code) {
  size_t r = code.rfind("return ");
  if (r == std::string::npos) return 1;
  size_t end = code.find(" : ", r);
  size_t n = 1;
  for (size_t i = r; i < end; ++i) n += code[i] == ',';
  return n;
}

const MockError* AsMock(const PJRT_Error* e) { return reinterpret_cast<const MockError*>(e); }
void VtDestroy(PJRT_Error* e);
void VtMessage(const PJRT_Error* e, const char** m, size_t* n) { *m = AsMock(e)->msg.data(); *n = AsMock(e)->msg.size(); }
PJRT_Error_Code VtCode(const PJRT_Error* e) { return AsMock(e)->code; }
const PJRT_Error_FunctionTable kErrorVtable = {PJRT_Error_FunctionTable_STRUCT_SIZE, sizeof(MockError),
                                               nullptr, VtDestroy, VtMessage, VtCode, nullptr};
const PJRT_Executable_FunctionTable kExecutableVtable = {PJRT_Executable_FunctionTable_STRUCT_SIZE, nullptr,
                                                         PJRT_Executable_STRUCT_SIZE, nullptr, nullptr, nullptr};

PJRT_Error* Err(PJRT_Error_Code c, std::string m) {
  ++g_live;
  return &(new MockError{{&kErrorVtable}, c, "[mock-pjrt] " + std::move(m)})->base;
}
void VtDestroy(PJRT_Error* e) {
  if (!e) return;
  --g_live;
  delete reinterpret_cast<MockError*>(e);
}

#define CHECK_SIZE(args, TYPE)                                                            \
  if ((args)->struct_size != TYPE##_STRUCT_SIZE)                                           \
    return Err(PJRT_Error_Code_INVALID_ARGUMENT, #TYPE ".struct_size = " +                 \
                                                    std::to_string((args)->struct_size) + \
                                                    ", want " + std::to_string(TYPE##_STRUCT_SIZE))

template <typename T> T* Track(T* p) { ++g_live; return p; }
template <typename T> void Untrack(T* p) { if (p) { --g_live; delete p; } }
PJRT_Event* ReadyEvent() { return Track(new PJRT_Event()); }

size_t ElemSize(PJRT_Buffer_Type t) {
  switch (t) {
    case PJRT_Buffer_Type_PRED: case PJRT_Buffer_Type_S8: case PJRT_Buffer_Type_U8: return 1;
    case PJRT_Buffer_Type_S16: case PJRT_Buffer_Type_U16: case PJRT_Buffer_Type_F16:
    case PJRT_Buffer_Type_BF16: return 2;
    case PJRT_Buffer_Type_S32: case PJRT_Buffer_Type_U32: case PJRT_Buffer_Type_F32: return 4;
    case PJRT_Buffer_Type_S64: case PJRT_Buffer_Type_U64: case PJRT_Buffer_Type_F64: return 8;
    default: return 0;
  }
}

void ErrorDestroy(PJRT_Error_Destroy_Args* a) { VtDestroy(a->error); }
void ErrorMessage(PJRT_Error_Message_Args* a) { VtMessage(a->error, &a->message, &a->message_size); }
PJRT_Error* ErrorGetCode(PJRT_Error_GetCode_Args* a) { a->code = VtCode(a->error); return nullptr; }

PJRT_Error* PluginInitialize(PJRT_Plugin_Initialize_Args* a) { CHECK_SIZE(a, PJRT_Plugin_Initialize_Args); return nullptr; }

PJRT_Error* EventDestroy(PJRT_Event_Destroy_Args* a) {
  CHECK_SIZE(a, PJRT_Event_Destroy_Args);
  bool fail = a->event && a->event->fail_destroy;
  Untrack(a->event);
  return fail ? Err(PJRT_Error_Code_INTERNAL, "execution event destroy error") : nullptr;
}
PJRT_Error* EventIsReady(PJRT_Event_IsReady_Args* a) { CHECK_SIZE(a, PJRT_Event_IsReady_Args); a->is_ready = true; return nullptr; }
PJRT_Error* CompletionError(PJRT_Event* event) {
  return event->fail_completion ? Err(PJRT_Error_Code_INTERNAL, "late execution error") : nullptr;
}
PJRT_Error* EventError(PJRT_Event_Error_Args* a) {
  CHECK_SIZE(a, PJRT_Event_Error_Args);
  return CompletionError(a->event);
}
PJRT_Error* EventAwait(PJRT_Event_Await_Args* a) {
  CHECK_SIZE(a, PJRT_Event_Await_Args);
  if (a->event->execution) {
    ++g_execution_waits;
    g_last_waited = a->event->execution;
  }
  return CompletionError(a->event);
}

PJRT_Error* ClientCreate(PJRT_Client_Create_Args* a) { CHECK_SIZE(a, PJRT_Client_Create_Args); a->client = Track(new PJRT_Client()); return nullptr; }
PJRT_Error* ClientDestroy(PJRT_Client_Destroy_Args* a) { CHECK_SIZE(a, PJRT_Client_Destroy_Args); Untrack(a->client); return nullptr; }
PJRT_Error* ClientPlatformName(PJRT_Client_PlatformName_Args* a) {
  CHECK_SIZE(a, PJRT_Client_PlatformName_Args);
  static const char kName[] = "tuda-mock";
  a->platform_name = kName;
  a->platform_name_size = sizeof(kName) - 1;
  return nullptr;
}
PJRT_Error* ClientDevices(PJRT_Client_Devices_Args* a) {
  CHECK_SIZE(a, PJRT_Client_Devices_Args);
  a->devices = a->client->devices;
  a->num_devices = 1;
  return nullptr;
}
PJRT_Error* ClientAddressableDevices(PJRT_Client_AddressableDevices_Args* a) {
  CHECK_SIZE(a, PJRT_Client_AddressableDevices_Args);
  a->addressable_devices = a->client->devices;
  a->num_addressable_devices = 1;
  return nullptr;
}

PJRT_Error* ClientCompile(PJRT_Client_Compile_Args* a) {
  CHECK_SIZE(a, PJRT_Client_Compile_Args);
  CHECK_SIZE(a->program, PJRT_Program);
  std::string format(a->program->format, a->program->format_size);
  if (format != "mlir") return Err(PJRT_Error_Code_INVALID_ARGUMENT, "unsupported program format '" + format + "'");
  std::string code(a->program->code, a->program->code_size);
  g_last_program = code;
  g_last_options.assign(a->compile_options, a->compile_options_size);
  if (code.find("stablehlo.custom_call @tpu_custom_call") == std::string::npos)
    return Err(PJRT_Error_Code_INVALID_ARGUMENT, "program has no stablehlo.custom_call @tpu_custom_call");
  if (code.find("backend_config = \"{\\\"custom_call_config\\\": {\\\"body\\\": \\\"") == std::string::npos)
    return Err(PJRT_Error_Code_INVALID_ARGUMENT, "tpu_custom_call has no custom_call_config.body");
  if (g_last_options.empty()) return Err(PJRT_Error_Code_INVALID_ARGUMENT, "empty compile_options");
  a->executable = Track(new PJRT_LoadedExecutable{code, CountOutputs(code)});
  return nullptr;
}

PJRT_Error* ClientPlatformVersion(PJRT_Client_PlatformVersion_Args* a) {
  CHECK_SIZE(a, PJRT_Client_PlatformVersion_Args);
  static const char kVersion[] = "mock-1";
  a->platform_version = kVersion;
  a->platform_version_size = sizeof(kVersion) - 1;
  return nullptr;
}

void DeleteSerialized(PJRT_SerializedExecutable* s) { Untrack(s); }


PJRT_Error* DeserializeAndLoad(PJRT_Executable_DeserializeAndLoad_Args* a) {
  CHECK_SIZE(a, PJRT_Executable_DeserializeAndLoad_Args);
  std::string bytes(a->serialized_executable, a->serialized_executable_size);
  std::string magic(kSerializedMagic);
  if (bytes.compare(0, magic.size(), magic) != 0)
    return Err(PJRT_Error_Code_INVALID_ARGUMENT, "not a serialized mock executable");
  std::string code = bytes.substr(magic.size());
  a->loaded_executable = Track(new PJRT_LoadedExecutable{code, CountOutputs(code)});
  return nullptr;
}

PJRT_Error* BufferFromHostBuffer(PJRT_Client_BufferFromHostBuffer_Args* a) {
  CHECK_SIZE(a, PJRT_Client_BufferFromHostBuffer_Args);
  if (a->byte_strides) return Err(PJRT_Error_Code_UNIMPLEMENTED, "byte_strides");
  size_t es = ElemSize(a->type);
  if (!es) return Err(PJRT_Error_Code_UNIMPLEMENTED, "element type");
  auto* b = Track(new PJRT_Buffer{a->type, std::vector<int64_t>(a->dims, a->dims + a->num_dims), {}});
  size_t n = es;
  for (int64_t d : b->dims) n *= size_t(d);
  b->data.assign(static_cast<const char*>(a->data), static_cast<const char*>(a->data) + n);
  a->buffer = b;
  a->done_with_host_buffer = ReadyEvent();
  return nullptr;
}

PJRT_Error* BufferDestroy(PJRT_Buffer_Destroy_Args* a) { CHECK_SIZE(a, PJRT_Buffer_Destroy_Args); Untrack(a->buffer); return nullptr; }
PJRT_Error* BufferElementType(PJRT_Buffer_ElementType_Args* a) { CHECK_SIZE(a, PJRT_Buffer_ElementType_Args); a->type = a->buffer->type; return nullptr; }
PJRT_Error* BufferDimensions(PJRT_Buffer_Dimensions_Args* a) {
  CHECK_SIZE(a, PJRT_Buffer_Dimensions_Args);
  a->dims = a->buffer->dims.data();
  a->num_dims = a->buffer->dims.size();
  return nullptr;
}
PJRT_Error* BufferIsDeleted(PJRT_Buffer_IsDeleted_Args* a) {
  CHECK_SIZE(a, PJRT_Buffer_IsDeleted_Args);
  a->is_deleted = a->buffer->deleted;
  return nullptr;
}
PJRT_Error* BufferToHostBuffer(PJRT_Buffer_ToHostBuffer_Args* a) {
  CHECK_SIZE(a, PJRT_Buffer_ToHostBuffer_Args);
  if (a->src->deleted) return Err(PJRT_Error_Code_FAILED_PRECONDITION, "buffer was donated");
  if (a->host_layout) return Err(PJRT_Error_Code_UNIMPLEMENTED, "host_layout");
  size_t need = a->src->data.size();
  if (!a->dst) { a->dst_size = need; return nullptr; }
  if (a->dst_size < need) return Err(PJRT_Error_Code_INVALID_ARGUMENT, "dst_size too small");
  std::memcpy(a->dst, a->src->data.data(), need);
  a->event = ReadyEvent();
  return nullptr;
}

PJRT_Error* LoadedExecutableDestroy(PJRT_LoadedExecutable_Destroy_Args* a) { CHECK_SIZE(a, PJRT_LoadedExecutable_Destroy_Args); Untrack(a->executable); return nullptr; }
PJRT_Error* LoadedExecutableGetExecutable(PJRT_LoadedExecutable_GetExecutable_Args* a) {
  CHECK_SIZE(a, PJRT_LoadedExecutable_GetExecutable_Args);
  a->executable = &Track(new MockExecutable{{&kExecutableVtable}, a->loaded_executable->num_outputs,
                                                a->loaded_executable->program})->base;
  return nullptr;
}
MockExecutable* AsMock(PJRT_Executable* e) { return reinterpret_cast<MockExecutable*>(e); }
PJRT_Error* ExecutableNumOutputs(PJRT_Executable_NumOutputs_Args* a) {
  CHECK_SIZE(a, PJRT_Executable_NumOutputs_Args);
  ++g_output_queries;
  a->num_outputs = AsMock(a->executable)->num_outputs;
  return nullptr;
}
PJRT_Error* ExecutableDestroy(PJRT_Executable_Destroy_Args* a) { CHECK_SIZE(a, PJRT_Executable_Destroy_Args); Untrack(AsMock(a->executable)); return nullptr; }
PJRT_Error* ExecutableSerialize(PJRT_Executable_Serialize_Args* a) {
  CHECK_SIZE(a, PJRT_Executable_Serialize_Args);
  auto* s = Track(new PJRT_SerializedExecutable{kSerializedMagic + AsMock(const_cast<PJRT_Executable*>(a->executable))->program});
  a->serialized_executable = s;
  a->serialized_bytes = s->bytes.data();
  a->serialized_bytes_size = s->bytes.size();
  a->serialized_executable_deleter = DeleteSerialized;
  return nullptr;
}

using Values = std::map<std::string, const PJRT_Buffer*>;

// "%a, %b" -> {"%a", "%b"}
std::vector<std::string> SplitNames(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) {
    size_t b = t.find('%');
    size_t e = t.find_last_not_of(' ');
    if (b != std::string::npos) out.push_back(t.substr(b, e + 1 - b));
  }
  return out;
}

bool TraceMode() {
  static const bool on = [] {
    const char* e = std::getenv("TUDA_MOCK_PJRT_TRACE");
    return e && std::string(e) == "1";
  }();
  return on;
}

uint64_t Hash(uint64_t h, const void* data, size_t n) {  // FNV-1a
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ULL;
  return h;
}
uint64_t Hash(uint64_t h, uint64_t v) { return Hash(h, &v, sizeof v); }
constexpr uint64_t kHashSeed = 0xcbf29ce484222325ULL;

uint64_t TraceOf(const PJRT_Buffer& b) {
  if (b.trace) return b.trace;
  uint64_t h = Hash(kHashSeed, uint64_t(b.type));
  for (int64_t d : b.dims) h = Hash(h, uint64_t(d));
  return Hash(h, b.data.data(), b.data.size()) | 1;
}

// A result of MLIR type `type`, filled from `trace`. Floats stay finite and small.
PJRT_Buffer* TracedBuffer(const std::string& type, uint64_t trace) {
  static const std::map<std::string, PJRT_Buffer_Type> kTypes = {
      {"i1", PJRT_Buffer_Type_PRED}, {"i8", PJRT_Buffer_Type_S8},    {"i32", PJRT_Buffer_Type_S32},
      {"f16", PJRT_Buffer_Type_F16}, {"bf16", PJRT_Buffer_Type_BF16}, {"f32", PJRT_Buffer_Type_F32}};
  if (type.rfind("tensor<", 0) != 0) return nullptr;
  std::string inner = type.substr(7, type.find('>') - 7);
  std::vector<int64_t> dims;
  for (size_t x; std::isdigit((unsigned char)inner[0]) && (x = inner.find('x')) != std::string::npos;
       inner = inner.substr(x + 1))
    dims.push_back(std::stoll(inner.substr(0, x)));
  auto it = kTypes.find(inner);
  if (it == kTypes.end()) return nullptr;
  const size_t es = ElemSize(it->second);
  size_t n = 1;
  for (int64_t d : dims) n *= size_t(d);
  auto* b = Track(new PJRT_Buffer{it->second, std::move(dims), std::vector<char>(n * es), false, trace});
  uint64_t state = trace;
  for (size_t i = 0; i < n; ++i) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t bits = uint32_t(state >> 32);
    if (b->type == PJRT_Buffer_Type_BF16) bits = 0x3c00 | (bits & 0x817f);
    else if (b->type == PJRT_Buffer_Type_F16) bits = 0x3400 | (bits & 0x83ff);
    else if (b->type == PJRT_Buffer_Type_F32) bits = 0x3e000000 | (bits & 0x807fffff);
    else if (b->type == PJRT_Buffer_Type_PRED) bits &= 1;
    std::memcpy(b->data.data() + i * es, &bits, es);
  }
  return b;
}

// The value of the SSA name at text[*i] ("%s4", "%v2#1"); moves *i past it.
// 0 for a name that is not a value of main, such as a region argument.
uint64_t TraceName(const std::string& text, size_t* i, const std::map<std::string, uint64_t>& vals) {
  size_t e = *i + 1;
  while (e < text.size() && (std::isalnum((unsigned char)text[e]) || text[e] == '_')) ++e;
  auto it = vals.find(text.substr(*i, e - *i));
  if (it == vals.end()) return 0;
  uint64_t h = it->second;
  if (e < text.size() && text[e] == '#') {
    size_t digits = ++e;
    while (e < text.size() && std::isdigit((unsigned char)text[e])) ++e;
    h = Hash(h, text.data() + digits, e - digits) | 1;
  }
  *i = e;
  return h;
}

// Hash of `text` with every value of main replaced by its own hash.
uint64_t TraceOp(const std::string& text, const std::map<std::string, uint64_t>& vals) {
  uint64_t h = kHashSeed;
  for (size_t i = 0; i < text.size();) {
    uint64_t v = text[i] == '%' ? TraceName(text, &i, vals) : 0;
    h = v ? Hash(h, v) : Hash(h, &text[i++], 1);
  }
  return h | 1;
}

PJRT_Error* TraceExecute(const std::string& code, PJRT_LoadedExecutable_Execute_Args* a) {
  std::map<std::string, uint64_t> vals;
  for (size_t i = 0; i < a->num_args; ++i)
    vals["%arg" + std::to_string(i)] = TraceOf(*a->argument_lists[0][i]);
  std::stringstream lines(code);
  std::string line, op;
  auto finish_op = [&] {
    if (op.empty()) return;
    size_t eq = op.find(" = ");
    std::string name = op.substr(0, std::min(eq, op.find(':')));  // "%v2:2 = ..." has two results
    vals[name] = TraceOp(op.substr(eq + 3), vals);
    op.clear();
  };
  while (std::getline(lines, line)) {
    // Graph prints one op per 4-space line; regions continue it below.
    const bool ret = line.rfind("    return ", 0) == 0;
    if (ret || line.rfind("    %", 0) == 0) finish_op();
    if (ret) {
      size_t colon = line.find(" : ");
      std::stringstream names(line.substr(11, colon - 11)), types(line.substr(colon + 3));
      std::string n, t;
      for (size_t i = 0; std::getline(names, n, ',') && std::getline(types, t, ','); ++i) {
        size_t at = n.find('%');
        uint64_t v = TraceName(n, &at, vals);
        if (!v) return Err(PJRT_Error_Code_INVALID_ARGUMENT, "unknown value " + n);
        PJRT_Buffer* b = TracedBuffer(t.substr(t.find('t')), v);
        if (!b) return Err(PJRT_Error_Code_UNIMPLEMENTED, "mock cannot trace a result of type " + t);
        a->output_lists[0][i] = b;
      }
      return nullptr;
    }
    if (line.rfind("    ", 0) == 0 && line.rfind("    %", 0) == 0) op = line.substr(4);
    else if (!op.empty()) op += line;
  }
  return Err(PJRT_Error_Code_INVALID_ARGUMENT, "program has no return");
}

PJRT_Error* LoadedExecutableExecute(PJRT_LoadedExecutable_Execute_Args* a) {
  CHECK_SIZE(a, PJRT_LoadedExecutable_Execute_Args);
  if (a->options) CHECK_SIZE(a->options, PJRT_ExecuteOptions);
  if (a->num_devices != 1) return Err(PJRT_Error_Code_UNIMPLEMENTED, "num_devices != 1");
  PJRT_Buffer* const* args = a->argument_lists[0];
  const std::string& code = a->executable->program;
  Values vals;
  for (size_t i = 0; i < a->num_args; ++i) {
    if (args[i]->deleted) return Err(PJRT_Error_Code_INVALID_ARGUMENT, "argument was donated");
    vals["%arg" + std::to_string(i)] = args[i];
  }
  // Arguments marked {tf.aliasing_output = K : i32} are donated: deleted after the run.
  std::vector<size_t> donated;
  if (size_t m = code.find("@main("); m != std::string::npos) {
    std::string sig = code.substr(m, code.find('\n', m) - m);
    for (size_t i = 0; i < a->num_args; ++i) {
      size_t p = sig.find("%arg" + std::to_string(i) + ":");
      size_t q = sig.find("%arg" + std::to_string(i + 1) + ":");
      if (p != std::string::npos &&
          sig.substr(p, q == std::string::npos ? std::string::npos : q - p).find("tf.aliasing_output") !=
              std::string::npos)
        donated.push_back(i);
    }
  }
  auto complete = [&]() -> PJRT_Error* {
    for (size_t i : donated) args[i]->deleted = true;
    // The arithmetic is eager, but keep completion (and any late error)
    // separate from dispatch. No timing assumptions or background threads.
    ++g_dispatches;
    if (a->device_complete_events) {
      a->device_complete_events[0] =
          Track(new PJRT_Event{g_dispatches, g_fail_next_completion, g_fail_next_destroy});
      g_fail_next_completion = g_fail_next_destroy = false;
    }
    return nullptr;
  };
  if (TraceMode()) {
    if (PJRT_Error* e = TraceExecute(code, a)) return e;
    return complete();
  }
  std::vector<PJRT_Buffer*> temps;  // custom-call results that are not outputs
  auto cleanup = [&] { for (PJRT_Buffer* b : temps) Untrack(b); };
  std::stringstream lines(code);
  std::string line;
  const std::string call = " = stablehlo.custom_call @tpu_custom_call(";
  while (std::getline(lines, line)) {
    // s32 scalar ops (tuda::runtime::Graph::Constant / CeilDiv / Reshape).
    auto scalar_of = [&](const std::string& n, int32_t* v) {
      if (!vals.count(n) || vals[n]->type != PJRT_Buffer_Type_S32 || vals[n]->data.size() != 4) return false;
      std::memcpy(v, vals[n]->data.data(), 4);
      return true;
    };
    auto set_scalar = [&](const std::string& n, int32_t v, std::vector<int64_t> dims) {
      auto* o = Track(new PJRT_Buffer{PJRT_Buffer_Type_S32, std::move(dims), std::vector<char>(4)});
      std::memcpy(o->data.data(), &v, 4);
      temps.push_back(o);
      vals[n] = o;
    };
    if (size_t eq = line.find(" = stablehlo."); eq != std::string::npos && line.find(call) == std::string::npos) {
      size_t b = line.find('%');
      std::string res = line.substr(b, eq - b);
      std::string op = line.substr(eq + 13);
      int32_t x = 0, y = 0;
      if (op.rfind("constant dense<", 0) == 0) {
        set_scalar(res, std::stoi(op.substr(15)), {});
        continue;
      }
      auto two = [&](size_t skip) {
        std::vector<std::string> in = SplitNames(op.substr(skip, op.find(" : ") - skip));
        return in.size() == 2 && scalar_of(in[0], &x) && scalar_of(in[1], &y);
      };
      if (op.rfind("add ", 0) == 0 && two(4)) { set_scalar(res, x + y, {}); continue; }
      if (op.rfind("divide ", 0) == 0 && two(7) && y != 0) { set_scalar(res, x / y, {}); continue; }
      if (op.rfind("reshape ", 0) == 0 && scalar_of(op.substr(8, op.find(" : ") - 8), &x)) {
        set_scalar(res, x, op.find("-> tensor<1xi32>") != std::string::npos ? std::vector<int64_t>{1}
                                                                            : std::vector<int64_t>{});
        continue;
      }
      cleanup();
      return Err(PJRT_Error_Code_UNIMPLEMENTED, "mock cannot evaluate: " + line);
    }
    size_t at = line.find(call);
    if (at != std::string::npos) {
      size_t b = line.find('%');
      std::string res = line.substr(b, at - b);
      size_t close = line.find(')', at + call.size());
      std::vector<std::string> in = SplitNames(line.substr(at + call.size(), close - at - call.size()));
      int64_t rows_limit = -1;  // leading s32[] grid extent: 8-row blocks
      while (in.size() > 2) {
        int32_t e = 0;
        if (!scalar_of(in[0], &e)) break;
        rows_limit = rows_limit < 0 ? int64_t(e) * 8 : std::min<int64_t>(rows_limit, int64_t(e) * 8);
        in.erase(in.begin());
      }
      if (in.size() != 2 || !vals.count(in[0]) || !vals.count(in[1])) {
        cleanup();
        return Err(PJRT_Error_Code_UNIMPLEMENTED, "mock executes only 2-input vector adds");
      }
      const PJRT_Buffer* x = vals[in[0]];
      const PJRT_Buffer* y = vals[in[1]];
      if (x->type != PJRT_Buffer_Type_F32 || y->type != PJRT_Buffer_Type_F32 || x->dims != y->dims) {
        cleanup();
        return Err(PJRT_Error_Code_UNIMPLEMENTED, "mock add needs two same-shaped f32 inputs");
      }
      auto* out = Track(new PJRT_Buffer{PJRT_Buffer_Type_F32, x->dims, std::vector<char>(x->data.size())});
      const float* xf = reinterpret_cast<const float*>(x->data.data());
      const float* yf = reinterpret_cast<const float*>(y->data.data());
      float* of = reinterpret_cast<float*>(out->data.data());
      size_t count = x->data.size() / sizeof(float);
      if (rows_limit >= 0 && !x->dims.empty()) {
        size_t row = count / size_t(std::max<int64_t>(x->dims[0], 1));
        count = std::min(count, size_t(std::max<int64_t>(rows_limit, 0)) * row);
      }
      for (size_t i = 0; i < count; ++i) of[i] = xf[i] + yf[i];
      temps.push_back(out);
      vals[res] = out;
      continue;
    }
    size_t r = line.find("return ");
    if (r != std::string::npos) {
      std::vector<std::string> outs = SplitNames(line.substr(r + 7, line.find(" : ", r) - r - 7));
      for (size_t i = 0; i < outs.size(); ++i) {
        if (!vals.count(outs[i])) { cleanup(); return Err(PJRT_Error_Code_INVALID_ARGUMENT, "unknown value " + outs[i]); }
        const PJRT_Buffer* v = vals[outs[i]];
        a->output_lists[0][i] = Track(new PJRT_Buffer{v->type, v->dims, v->data});  // a copy, like XLA
      }
      cleanup();
      return complete();
    }
  }
  cleanup();
  return Err(PJRT_Error_Code_INVALID_ARGUMENT, "program has no return");
}

PJRT_Api MakeApi() {
  PJRT_Api api;
  std::memset(&api, 0, sizeof api);
  api.struct_size = PJRT_Api_STRUCT_SIZE;
  api.pjrt_api_version.struct_size = PJRT_Api_Version_STRUCT_SIZE;
  api.pjrt_api_version.major_version = PJRT_API_MAJOR;
  api.pjrt_api_version.minor_version = PJRT_API_MINOR;
  api.PJRT_Error_Destroy = ErrorDestroy;
  api.PJRT_Error_Message = ErrorMessage;
  api.PJRT_Error_GetCode = ErrorGetCode;
  api.PJRT_Plugin_Initialize = PluginInitialize;
  api.PJRT_Event_Destroy = EventDestroy;
  api.PJRT_Event_IsReady = EventIsReady;
  api.PJRT_Event_Error = EventError;
  api.PJRT_Event_Await = EventAwait;
  api.PJRT_Client_Create = ClientCreate;
  api.PJRT_Client_Destroy = ClientDestroy;
  api.PJRT_Client_PlatformName = ClientPlatformName;
  api.PJRT_Client_Devices = ClientDevices;
  api.PJRT_Client_AddressableDevices = ClientAddressableDevices;
  api.PJRT_Client_Compile = ClientCompile;
  api.PJRT_Client_BufferFromHostBuffer = BufferFromHostBuffer;
  api.PJRT_Buffer_Destroy = BufferDestroy;
  api.PJRT_Buffer_ElementType = BufferElementType;
  api.PJRT_Buffer_Dimensions = BufferDimensions;
  api.PJRT_Buffer_ToHostBuffer = BufferToHostBuffer;
  api.PJRT_Buffer_IsDeleted = BufferIsDeleted;
  api.PJRT_LoadedExecutable_Destroy = LoadedExecutableDestroy;
  api.PJRT_LoadedExecutable_GetExecutable = LoadedExecutableGetExecutable;
  api.PJRT_LoadedExecutable_Execute = LoadedExecutableExecute;
  api.PJRT_Executable_NumOutputs = ExecutableNumOutputs;
  api.PJRT_Executable_Destroy = ExecutableDestroy;
  api.PJRT_Executable_Serialize = ExecutableSerialize;
  api.PJRT_Executable_DeserializeAndLoad = DeserializeAndLoad;
  api.PJRT_Client_PlatformVersion = ClientPlatformVersion;
  return api;
}

}  // namespace

#define TUDA_MOCK_EXPORT extern "C" __attribute__((visibility("default")))

TUDA_MOCK_EXPORT const PJRT_Api* GetPjrtApi() {
  static const PJRT_Api api = MakeApi();
  return &api;
}

// Test-only introspection hooks (looked up with dlsym by the tests).
TUDA_MOCK_EXPORT const char* TudaMockPjrt_LastProgram() { return g_last_program.c_str(); }
TUDA_MOCK_EXPORT const char* TudaMockPjrt_LastCompileOptions(size_t* size) {
  *size = g_last_options.size();
  return g_last_options.data();
}
TUDA_MOCK_EXPORT int TudaMockPjrt_LiveObjects() { return g_live; }
TUDA_MOCK_EXPORT void TudaMockPjrt_ExecutionStats(int* dispatched, int* waits, int* last_waited,
                                              int* output_queries) {
  *dispatched = g_dispatches;
  *waits = g_execution_waits;
  *last_waited = g_last_waited;
  *output_queries = g_output_queries;
}
TUDA_MOCK_EXPORT void TudaMockPjrt_FailNextCompletion(bool fail_await, bool fail_destroy) {
  g_fail_next_completion = fail_await;
  g_fail_next_destroy = fail_destroy;
}
