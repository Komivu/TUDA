// Unified standalone C++17 inference engine for TUDA DiT models.
//
// Supports `zimage`, `dit-block`, `wan`, `h3`, and `attn` from a single binary,
// loading kernels either from a precompiled --bundle directory (zero compiler /
// zero Python at runtime) or compiling them dynamically on demand via
// tuda::runtime::JitCompiler (--jit, default when --bundle is omitted).
//
// Usage: tuda-engine <zimage|dit-block|wan|h3|attn> [options]
#include <unistd.h>
#include <climits>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "bench/dispatch.h"
#include "h3/routing.h"
#include "jit_policy.h"
#include "tuda/runtime/graph.h"
#include "tuda/runtime/jit.h"
#include "tuda/runtime/pjrt.h"
#include "tuda/runtime/plan_executor.h"
#include "tuda/runtime/plan_tuner.h"
#include "tuda/runtime/safetensors.h"

namespace fs = std::filesystem;
namespace plan = tuda::plan;
using tuda::engine::EmitH3DeviceRouting;
using tuda::engine::H3RoutedInputs;
using tuda::runtime::Graph;
using tuda::runtime::JitCompiler;
using tuda::runtime::JitKernelSpec;
using tuda::runtime::JitOptions;
using tuda::runtime::SafeTensorsFile;
using tuda::runtime::SafeTensorWrite;
using tuda::runtime::TunePolicy;
using tuda::runtime::Value;

namespace {

constexpr int64_t kAdalnDim = 256;
constexpr int64_t kPatchCols = 256;
constexpr int64_t kInChannels = 16;
constexpr int64_t kPatch = 2;
constexpr double kRopeTheta = 256.0;
constexpr int kAxesDims[3] = {32, 48, 48};
// Streamed H3 blocks loaded at once. Loading one takes longer than running it
// at 4096 rows; see docs/tuda-plan.md for the measurements.
constexpr int kH3Prefetch = 4;
constexpr const char* kVmemPackArgs[] = {"--vmem-limit-bytes", "104857600"};

std::string SelfDir() {
#ifdef __APPLE__
  char buf[PATH_MAX];
  uint32_t sz = sizeof buf;
  if (_NSGetExecutablePath(buf, &sz) == 0) {
    char real[PATH_MAX];
    const char* resolved = realpath(buf, real);
    std::string p(resolved ? resolved : buf);
    auto pos = p.rfind('/');
    return pos == std::string::npos ? "" : p.substr(0, pos);
  }
  return "";
#else
  char buf[PATH_MAX];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  if (n <= 0) return "";
  std::string p(buf, n);
  auto pos = p.rfind('/');
  return pos == std::string::npos ? "" : p.substr(0, pos);
#endif
}

std::string ReadFile(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p.string());
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Tiny JSON parser for bundle metadata (*_build.json) and tune DB lookup.
struct JsonVal {
  enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
  std::string str;
  std::vector<JsonVal> arr;
  std::vector<std::pair<std::string, JsonVal>> obj;
  const JsonVal* get(const std::string& k) const {
    for (const auto& [ok, ov] : obj)
      if (ok == k) return &ov;
    return nullptr;
  }
  int64_t as_int(int64_t def = 0) const {
    if (kind == Num || kind == Str) return std::stoll(str);
    if (kind == Bool) return str == "true" ? 1 : 0;
    return def;
  }
};

class MiniJson {
 public:
  explicit MiniJson(const std::string& s) : s_(s) {}
  JsonVal Parse() {
    JsonVal v = Value();
    SkipWs();
    if (p_ != s_.size()) throw std::runtime_error("trailing JSON text");
    return v;
  }

 private:
  void SkipWs() {
    while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\t' || s_[p_] == '\r'))
      ++p_;
  }
  bool Eat(char c) {
    SkipWs();
    if (p_ < s_.size() && s_[p_] == c) {
      ++p_;
      return true;
    }
    return false;
  }
  std::string ParseStr() {
    if (!Eat('"')) throw std::runtime_error("expected '\"' in JSON");
    std::string out;
    while (p_ < s_.size()) {
      char c = s_[p_++];
      if (c == '"') return out;
      if (c == '\\' && p_ < s_.size()) {
        char e = s_[p_++];
        switch (e) {
          case 'n': out += '\n'; break;
          case 't': out += '\t'; break;
          case 'r': out += '\r'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          default: out += e; break;
        }
      } else {
        out += c;
      }
    }
    throw std::runtime_error("unterminated JSON string");
  }
  JsonVal Value() {
    SkipWs();
    if (p_ >= s_.size()) throw std::runtime_error("unexpected end of JSON");
    JsonVal v;
    char c = s_[p_];
    if (c == '{') {
      ++p_;
      v.kind = JsonVal::Obj;
      if (Eat('}')) return v;
      do {
        std::string k = ParseStr();
        if (!Eat(':')) throw std::runtime_error("expected ':' in JSON");
        v.obj.emplace_back(std::move(k), Value());
      } while (Eat(','));
      if (!Eat('}')) throw std::runtime_error("expected '}' in JSON");
    } else if (c == '[') {
      ++p_;
      v.kind = JsonVal::Arr;
      if (Eat(']')) return v;
      do v.arr.push_back(Value());
      while (Eat(','));
      if (!Eat(']')) throw std::runtime_error("expected ']' in JSON");
    } else if (c == '"') {
      v.kind = JsonVal::Str;
      v.str = ParseStr();
    } else if (s_.compare(p_, 4, "true") == 0) {
      p_ += 4;
      v.kind = JsonVal::Bool;
      v.str = "true";
    } else if (s_.compare(p_, 5, "false") == 0) {
      p_ += 5;
      v.kind = JsonVal::Bool;
      v.str = "false";
    } else if (s_.compare(p_, 4, "null") == 0) {
      p_ += 4;
      v.kind = JsonVal::Null;
    } else {
      size_t start = p_;
      while (p_ < s_.size() && std::string("+-0123456789.eE").find(s_[p_]) != std::string::npos)
        ++p_;
      if (p_ == start) throw std::runtime_error("bad JSON token");
      v.kind = JsonVal::Num;
      v.str = s_.substr(start, p_ - start);
    }
    return v;
  }
  const std::string& s_;
  size_t p_ = 0;
};

int64_t DivCheck(const std::string& label, int64_t total, int64_t block) {
  if (block <= 0 || total % block != 0)
    throw std::runtime_error(label + ": " + std::to_string(total) +
                             " is not divisible by block " + std::to_string(block));
  return total / block;
}

const JsonVal* FindTuneEntryExact(const JsonVal& db, const std::string& kernel,
                                  const std::string& device,
                                  const std::vector<std::string>& ops,
                                  const std::vector<std::string>& res,
                                  const std::map<std::string, std::string>& defs) {
  auto to_vec = [](const JsonVal* a) {
    std::vector<std::string> out;
    if (a && a->kind == JsonVal::Arr)
      for (const auto& x : a->arr) out.push_back(x.str);
    return out;
  };
  const JsonVal* entries = db.get("entries");
  if (!entries || entries->kind != JsonVal::Arr) return nullptr;
  for (const auto& e : entries->arr) {
    const JsonVal* k = e.get("kernel");
    const JsonVal* d = e.get("device");
    const JsonVal* prob = e.get("problem");
    if (!k || k->str != kernel || !d || d->str != device || !prob) continue;
    if (to_vec(prob->get("operands")) != ops || to_vec(prob->get("results")) != res) continue;
    bool ok = true;
    if (const JsonVal* pd = prob->get("defines")) {
      for (const auto& [pk, pv] : pd->obj) {
        auto it = defs.find(pk);
        if (it == defs.end() || it->second != pv.str) {
          ok = false;
          break;
        }
      }
    }
    if (ok) return &e;
  }
  return nullptr;
}

const JsonVal* LookupTuneEntry(const JsonVal* db, const std::string& kernel,
                               const std::string& device,
                               const std::vector<std::string>& ops,
                               const std::vector<std::string>& res,
                               const std::map<std::string, std::string>& defs,
                               int64_t fa_s = 0, int64_t fa_h = 0) {
  if (!db || device.empty()) return nullptr;
  if (const auto* e = FindTuneEntryExact(*db, kernel, device, ops, res, defs)) return e;
  if (!ops.empty() && ops[0] == "s32[]") {
    size_t n = 0;
    while (n < ops.size() && (ops[n] == "s32[]" || ops[n] == "s32[1]")) ++n;
    if (n < ops.size()) {
      std::vector<std::string> rest(ops.begin() + long(n), ops.end());
      if (const auto* e = FindTuneEntryExact(*db, kernel, device, rest, res, defs)) return e;
    }
  }
  if (fa_s > 0 && fa_h > 0) {
    const JsonVal* entries = db->get("entries");
    if (entries && entries->kind == JsonVal::Arr) {
      for (const auto& e : entries->arr) {
        const JsonVal* k = e.get("kernel");
        const JsonVal* d = e.get("device");
        const JsonVal* prob = e.get("problem");
        if (!k || k->str != "flash_attention_dit" || !d || d->str != device || !prob) continue;
        const JsonVal* pd = prob->get("defines");
        if (!pd) continue;
        const JsonVal* fb_b = pd->get("FA_B");
        const JsonVal* fb_h = pd->get("FA_H");
        const JsonVal* fb_s = pd->get("FA_S");
        if ((!fb_b || fb_b->str == "1") && fb_h && fb_h->str == std::to_string(fa_h) && fb_s &&
            fb_s->str == std::to_string(fa_s)) {
          return &e;
        }
      }
    }
  }
  return nullptr;
}

void OverlayDefines(std::map<std::string, std::string>& target, const JsonVal* entry) {
  if (!entry) return;
  const JsonVal* defs = entry->get("defines");
  if (!defs || defs->kind != JsonVal::Obj) return;
  for (const auto& [k, v] : defs->obj) {
    if (target.count(k)) target[k] = v.str;
  }
}

struct EngineOptions {
  std::string model;  // zimage | dit-block | wan | h3 | attn
  std::string bundle_dir;
  bool use_jit = false;
  std::string device_preset;  // v5e | v6e
  std::string tune_db;
  std::string tune_device;
  std::string autotune = "db";  // off | db | miss
  std::string tuda_cc;
  std::string repo_root;
  std::string cache_dir;
  std::string plugin_path;

  bool print_mlir = false;
  std::string emit_mlir;
  bool bench = false;
  int warmup = 3;
  int iters = 10;
  int rounds = 1;
  int async_depth = 1;
  bool compare_window = false;
  std::string input_pattern;
  int graph_calls = 1;
  int host_calls = 1;
  int group_layers = 1;
  int inflight = 0;        // dependent dispatches in flight; 0 -> 1 (tuning: try up to 4)
  int prefetch = 0;        // h3: streamed blocks loaded at once; 0 -> kH3Prefetch. Tuning: largest to try
  bool tune_plan = false;  // measure dispatch plans instead of running the model
  int chain = 0;           // attn --tune-plan: dependent attention calls per run
  double max_p95_us = 0;
  bool rounds_set = false;
  bool check_output = false;

  // Shared model shape options
  int64_t bucket = 0;  // 0 -> model default (4608 for zimage, 4096 otherwise)
  int64_t hidden = 0;  // 0 -> model default (5376 for h3)
  int64_t heads = 0;   // 0 -> model default (30 zimage, 56 h3, 24 otherwise)
  int64_t ffn = 0;     // 0 -> model default (10240 zimage, 12288 dit-block, 14336 wan/h3)
  int64_t text_len = 512;
  int layers = 0;      // 0 -> 30 (50 for h3)
  int refiners = 2;
  int64_t t_hidden = 1024;
  int64_t time_dim = 0;   // 0 -> 8 for h3 (pruned AdaLN curve)
  int64_t mod_rows = 12;  // h3: 3 modalities * 4 unique timesteps
  int64_t rot_dim = 96;   // h3: partial 3-axis split-half RoPE
  int resident = 0;       // h3: blocks kept resident in HBM (0 streams all)
  int rot = 1;
  bool rot_set = false;
  bool fuse_res = false;
  bool fuse_res_set = false;
  bool dyn = false;
  bool dyn_set = false;
  bool fuse_q2_rms = false;
  bool fuse_q2_rms_set = false;
  int64_t token_count = 0;
  std::string graph_kind = "denoise";  // zimage: denoise | step; h3: block | step
  bool graph_kind_set = false;

  // Attention backend / standalone `attn` subcommand options
  std::string attn_kind = "dense";  // dense|int8|int8_pv|varlen|routed|nabla|dual-cross|rope-half
  bool causal = false;
  int64_t head_dim = 128;
  int64_t img_len = 256;
  int64_t max_seqs = 64;
  std::string self_attn = "dense";  // dense | varlen | routed
  bool self_attn_set = false;
  bool dual_cross = false;
  bool dual_cross_set = false;
  float kv_ratio = 0.33f;  // h3 routed attention top-k keep ratio (0..1)
  int dense_edges = 3;     // h3 routed: first/last N blocks stay dense (0 = all routed)
  int64_t ff13_block = 0;  // override ff13 interleave block size when streaming raw ckpts

  // Z-Image / H3 inference options
  std::string weights_path;
  std::string inputs_path;
  std::string out_path;
  std::string size = "1024x1024";
  int steps = 8;
  int seed = 42;
};

struct KernelBundle {
  std::map<std::string, std::string> modules;
  std::map<std::string, int64_t> rows;
  int64_t bucket = 0;
  int64_t hidden = 0;
  int64_t heads = 0;
  int64_t ffn = 0;
  int64_t text_len = 512;
  int64_t img_len = 256;
  int64_t max_seqs = 64;
  int64_t ff13_block = 0;
  int64_t time_dim = 8;
  int64_t mod_rows = 12;
  int64_t rot_dim = 96;
  int rot = 1;
  bool fuse_res = false;
  bool dyn = false;
  bool fuse_q2_rms = false;
  std::string self_attn = "dense";
  bool dual_cross = false;

  bool Has(const std::string& name) const { return modules.count(name) > 0; }
  const std::string& Get(const std::string& name) const {
    auto it = modules.find(name);
    if (it == modules.end()) throw std::runtime_error("bundle missing kernel '" + name + "'");
    return it->second;
  }
  tuda::runtime::CustomCallOp Sig(const std::string& name) const {
    return tuda::runtime::ParseCustomCall(Get(name));
  }
  int64_t Row(const std::string& key, int64_t fallback = 256) const {
    auto it = rows.find(key);
    return it != rows.end() ? it->second : fallback;
  }
};

std::string ResolveDevicePreset(const EngineOptions& opt) {
  if (!opt.device_preset.empty()) return opt.device_preset;
  std::string td = opt.tune_device;
  if (td.empty() && std::getenv("TUDA_TUNE_DEVICE")) td = std::getenv("TUDA_TUNE_DEVICE");
  std::transform(td.begin(), td.end(), td.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  if (td.find("v6") != std::string::npos) return "v6e";
  if (const char* env = std::getenv("TUDA_DEVICE"); env && *env) return env;
  return "v5e";
}

KernelBundle LoadBundleFromDirectory(const EngineOptions& opt) {
  KernelBundle kb;
  kb.fuse_res = opt.fuse_res;
  kb.dyn = opt.dyn;
  kb.fuse_q2_rms = opt.fuse_q2_rms;
  kb.rot = opt.rot;
  kb.self_attn = opt.self_attn;
  kb.dual_cross = opt.dual_cross;
  kb.img_len = opt.img_len;
  kb.max_seqs = opt.max_seqs;
  if (!fs::is_directory(opt.bundle_dir))
    throw std::runtime_error("bundle directory not found: " + opt.bundle_dir);
  for (const auto& entry : fs::directory_iterator(opt.bundle_dir)) {
    if (!entry.is_regular_file()) continue;
    std::string fname = entry.path().filename().string();
    const std::string suffix = ".stablehlo.mlir";
    if (fname.size() > suffix.size() &&
        fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) == 0) {
      std::string kname = fname.substr(0, fname.size() - suffix.size());
      kb.modules[kname] = ReadFile(entry.path());
    }
  }
  auto parse_build_json = [&](const fs::path& jp) {
    if (!fs::exists(jp)) return;
    JsonVal root = MiniJson(ReadFile(jp)).Parse();
    if (const auto* v = root.get("bucket")) kb.bucket = v->as_int();
    if (const auto* v = root.get("hidden")) kb.hidden = v->as_int();
    if (const auto* v = root.get("heads")) kb.heads = v->as_int();
    if (const auto* v = root.get("ffn")) kb.ffn = v->as_int();
    if (const auto* v = root.get("text_len")) kb.text_len = v->as_int();
    if (const auto* v = root.get("max_seqs")) kb.max_seqs = v->as_int();
    if (const auto* v = root.get("ff13_block")) kb.ff13_block = v->as_int();
    if (const auto* v = root.get("time_dim")) kb.time_dim = v->as_int();
    if (const auto* v = root.get("mod_rows")) kb.mod_rows = v->as_int();
    if (const auto* v = root.get("rot_dim")) kb.rot_dim = v->as_int();
    if (const auto* v = root.get("rot"); v && !opt.rot_set) kb.rot = int(v->as_int());
    if (const auto* v = root.get("self_attn"); v && !opt.self_attn_set) kb.self_attn = v->str;
    if (const auto* v = root.get("fuse_res"); v && !opt.fuse_res_set) kb.fuse_res = v->as_int() != 0;
    if (const auto* v = root.get("dyn"); v && !opt.dyn_set) kb.dyn = v->as_int() != 0;
    if (const auto* v = root.get("fuse_q2_rms"); v && !opt.fuse_q2_rms_set)
      kb.fuse_q2_rms = v->as_int() != 0;
    if (const auto* rm = root.get("rows"); rm && rm->kind == JsonVal::Obj) {
      for (const auto& [rk, rv] : rm->obj) kb.rows[rk] = rv.as_int();
    }
  };
  if (opt.model == "zimage") {
    parse_build_json(fs::path(opt.bundle_dir) / "zimage_build.json");
    if (!opt.fuse_res_set && kb.Has("gemm_o_res_mod")) kb.fuse_res = true;
  } else if (opt.model == "h3") {
    parse_build_json(fs::path(opt.bundle_dir) / "h3_build.json");
    kb.dyn = true;
    if (!opt.self_attn_set && kb.Has("attn_self")) {
      auto sa = kb.Sig("attn_self");
      if (sa.operand_types.size() == 9) {
        kb.self_attn = "routed";
      } else if (sa.operand_types.size() >= 5 &&
                 sa.operand_types[0].find("xi32>") != std::string::npos &&
                 sa.operand_types[1] == "tensor<1xi32>") {
        kb.self_attn = "varlen";
      } else {
        kb.self_attn = "dense";
      }
    }
  } else if (opt.model != "attn") {
    parse_build_json(fs::path(opt.bundle_dir) / "block_build.json");
    if (!opt.dyn_set && kb.Has("ln_mod")) {
      auto sig = kb.Sig("ln_mod");
      if (!sig.operand_types.empty() && sig.operand_types[0] == "tensor<i32>") kb.dyn = true;
    }
    if (!opt.fuse_q2_rms_set && kb.Has("gemm_q2_rms")) kb.fuse_q2_rms = true;
    if (!opt.self_attn_set && kb.Has("attn_self")) {
      auto sa = kb.Sig("attn_self");
      if (sa.operand_types.size() >= 5 &&
          sa.operand_types[0].find("xi32>") != std::string::npos &&
          sa.operand_types[1] == "tensor<1xi32>") {
        kb.self_attn = "varlen";
      }
    }
    if (!opt.dual_cross_set && kb.Has("attn_cross")) {
      auto ac = kb.Sig("attn_cross");
      size_t lead = kb.dyn ? 1 : 0;
      if (ac.operand_types.size() == lead + 5) kb.dual_cross = true;
    }
  }
  return kb;
}

KernelBundle BuildBundleWithJit(const EngineOptions& opt) {
  std::string dev = ResolveDevicePreset(opt);
  std::string repo = opt.repo_root;
  if (repo.empty()) {
#ifdef TUDA_ENGINE_SOURCE_ROOT
    if (fs::is_directory(TUDA_ENGINE_SOURCE_ROOT)) repo = TUDA_ENGINE_SOURCE_ROOT;
#endif
    if (repo.empty()) repo = ".";
  }
  JitOptions jopt;
  jopt.cache_dir = opt.cache_dir;
  std::string self_dir = SelfDir();
  jopt.tuda_cc_path = opt.tuda_cc;
  if (jopt.tuda_cc_path.empty() && !self_dir.empty() &&
      fs::exists(fs::path(self_dir) / "tuda-cc"))
    jopt.tuda_cc_path = (fs::path(self_dir) / "tuda-cc").string();
#ifdef TUDA_ENGINE_DEFAULT_CC
  if (jopt.tuda_cc_path.empty() && fs::exists(TUDA_ENGINE_DEFAULT_CC))
    jopt.tuda_cc_path = TUDA_ENGINE_DEFAULT_CC;
#endif
  jopt.tune_db_path = opt.tune_db;
  if (jopt.tune_db_path.empty() && std::getenv("TUDA_TUNE_DB"))
    jopt.tune_db_path = std::getenv("TUDA_TUNE_DB");
  if (!jopt.tune_db_path.empty() && !fs::exists(jopt.tune_db_path) && !self_dir.empty()) {
    fs::path sdk_db = fs::path(self_dir) / "../share/tuda/tune" / jopt.tune_db_path;
    if (fs::exists(sdk_db)) jopt.tune_db_path = sdk_db.string();
  }
  jopt.tune_device = opt.tune_device;
  if (jopt.tune_device.empty() && std::getenv("TUDA_TUNE_DEVICE"))
    jopt.tune_device = std::getenv("TUDA_TUNE_DEVICE");
  if (jopt.tune_device.empty())
    jopt.tune_device = dev == "v6e" ? "TPU v6 lite" : "TPU v5 lite";
  if (!self_dir.empty() && fs::exists(fs::path(self_dir) / "tuda-tune")) {
    jopt.tuda_tune_path = (fs::path(self_dir) / "tuda-tune").string();
  } else {
    jopt.tuda_tune_path = (fs::path(repo) / "compiler/tuda-tune/tuda_tune.py").string();
  }
  // Resolved models, shared-grid companions and fixed fused epilogues must not
  // re-enter the tuner just because their translation unit declares knobs.
  if (opt.autotune != "off" && opt.autotune != "db" && opt.autotune != "miss")
    throw std::invalid_argument("--autotune must be off, db or miss");
  jopt.tune_policy = TunePolicy::kOff;
  JitCompiler jit(jopt);
  if (opt.autotune == "miss" && jopt.tune_db_path.empty())
    jopt.tune_db_path = (fs::path(jit.options().cache_dir) / "jit_tune_db.json").string();
  jopt.tune_policy = TunePolicy::kAutoTuneOnMiss;
  JitCompiler online(jopt);

  JsonVal db_storage;
  const JsonVal* db_ptr = nullptr;
  if (opt.autotune != "off" && !jopt.tune_db_path.empty() && fs::exists(jopt.tune_db_path)) {
    db_storage = MiniJson(ReadFile(jopt.tune_db_path)).Parse();
    db_ptr = &db_storage;
  }
  const auto& tune_dev = jopt.tune_device;
  using Defines = std::map<std::string, std::string>;
  std::map<std::string, Defines> chosen;
  auto tile = [&](const std::string& name, const std::string& key, int64_t fallback) -> int64_t {
    auto it = chosen.find(name);
    return it != chosen.end() && it->second.count(key)
               ? std::stoll(it->second.at(key)) : fallback;
  };

  std::string inc_dir = (fs::path(repo) / "include").string();
  std::string zi_src = (fs::path(repo) / "engine/zimage/zimage_kernels.cpp").string();
  std::string blk_src = (fs::path(repo) / "engine/block/dit_block_kernels.cpp").string();
  std::string gemm_src = (fs::path(repo) / "engine/w8a8_convrot_gemm_kernel.cpp").string();

  auto compile = [&](const std::string& src, const std::string& kname,
                     const std::vector<std::string>& ops, const std::vector<std::string>& res,
                     const std::map<std::string, std::string>& defs) {
    JitKernelSpec spec;
    spec.source_path = src;
    spec.kernel_name = kname;
    spec.operands = ops;
    spec.results = res;
    spec.include_dirs = {inc_dir};
    spec.pack_args = {kVmemPackArgs[0], kVmemPackArgs[1]};
    auto effective = defs;
    // Reuse offline canonical entries for renamed graph kernels. Search
    // results generated online use the actual kernel name and signature.
    std::string canonical = kname;
    if (defs.count("GM_NAME") && !defs.count("GM_Q2_RMS")) canonical = "w8a8_convrot_gemm";
    if (defs.count("VFA_CAP")) canonical = "varlen_flash_attention";
    if (defs.count("RFA_S")) canonical = "routed_flash_attention";
    if (defs.count("DCA_S")) canonical = "dual_cross_attention";
    const auto* entry = LookupTuneEntry(db_ptr, kname, tune_dev, ops, res, defs);
    if (!entry && canonical != kname)
      entry = LookupTuneEntry(db_ptr, canonical, tune_dev, ops, res, defs);
    if (entry) OverlayDefines(effective, entry);
    const bool search = !entry && opt.autotune == "miss" &&
                        tuda::engine::PrepareSearch(spec, effective);
    if (!search) spec.defines.assign(effective.begin(), effective.end());
    auto artifact = (search ? online : jit).CompileToStableHlo(spec);
    if (search && artifact.tune_source != "tune_db")
      throw std::runtime_error("autotune: winner not applied for " + kname +
                               " on " + tune_dev + "; check the actual TPU device kind");
    for (const auto& [k, v] : artifact.resolved_defines) effective[k] = v;
    chosen[kname] = std::move(effective);
    return artifact.stablehlo;
  };

  KernelBundle kb;
  kb.rot = opt.rot;
  if (opt.model == "attn") {
    int64_t S = opt.bucket > 0 ? opt.bucket : 4096;
    int64_t H = opt.heads > 0 ? opt.heads : 24;
    int64_t D = opt.head_dim > 0 ? opt.head_dim : 128;
    int64_t padD = ((D + 127) / 128) * 128;
    int64_t L1 = opt.text_len > 0 ? opt.text_len : 512;
    int64_t L2 = opt.img_len > 0 ? opt.img_len : 256;
    int64_t MS = opt.max_seqs > 0 ? opt.max_seqs : 64;
    kb.bucket = S;
    kb.heads = H;
    kb.text_len = L1;
    kb.img_len = L2;
    kb.max_seqs = MS;
    std::string k = opt.attn_kind;
    auto pick_blk = [](int64_t len, int64_t pref) {
      for (int64_t c : {pref, int64_t(1024), int64_t(512), int64_t(256), int64_t(128)})
        if (c > 0 && c <= len && len % c == 0) return c;
      return len;
    };
    if (k == "dense") {
      int64_t bq = pick_blk(S, dev == "v6e" ? 2048 : 2048);
      int64_t bk = pick_blk(S, dev == "v6e" ? 2048 : 1024);
      std::string sh = "bf16[1," + std::to_string(H) + "," + std::to_string(S) + ",128]";
      std::map<std::string, std::string> d = {
          {"FA_B", "1"}, {"FA_H", std::to_string(H)}, {"FA_S", std::to_string(S)},
          {"FA_BQ", std::to_string(bq)}, {"FA_BK", std::to_string(bk)},
          {"FA_NQ", std::to_string(DivCheck("FA_BQ", S, bq))},
          {"FA_NK", std::to_string(DivCheck("FA_BK", S, bk))},
          {"FA_EXP2", dev == "v6e" ? "1" : "0"}, {"FA_T", "0"},
          {"FA_ONES", dev == "v6e" ? "1" : "0"}, {"FA_NKC", "1"}};
      kb.modules["flash_attention_dit"] =
          compile((fs::path(repo) / "engine/flash_attention_dit_kernel.cpp").string(),
                  "flash_attention_dit", {sh, sh, sh}, {sh}, d);
    } else if (k == "int8" || k == "int8_pv") {
      int qpv = (k == "int8_pv") ? 1 : 0;
      int64_t bq = pick_blk(S, 1024), bk = pick_blk(S, 1024);
      int64_t nq = DivCheck("IFA_BQ", S, bq), nk = DivCheck("IFA_BK", S, bk);
      int64_t nqr = DivCheck("IFA_QROWS", S, 128);
      std::string s8 = "s8[" + std::to_string(H) + "," + std::to_string(S) + ",128]";
      std::string bf = "bf16[" + std::to_string(H) + "," + std::to_string(S) + ",128]";
      std::string sc = "f32[" + std::to_string(H) + ",1," + std::to_string(S) + "]";
      std::vector<std::string> ops = {s8, s8, qpv ? s8 : bf, sc, sc};
      if (qpv) {
        ops.push_back("f32[" + std::to_string(H) + "," + std::to_string(nk) + ",1,128]");
        ops.push_back("s32[" + std::to_string(H) + "," + std::to_string(nk) + ",1,128]");
      }
      std::map<std::string, std::string> d = {
          {"IFA_H", std::to_string(H)}, {"IFA_S", std::to_string(S)},
          {"IFA_BQ", std::to_string(bq)}, {"IFA_BK", std::to_string(bk)},
          {"IFA_NQ", std::to_string(nq)}, {"IFA_NK", std::to_string(nk)},
          {"IFA_NQROWS", std::to_string(nqr)}, {"IFA_QPV", std::to_string(qpv)},
          {"IFA_LIVE", "0"}, {"IFA_DYN", "0"}, {"IFA_EXP2", "1"}, {"IFA_ONES", "1"}};
      kb.modules["int8_flash_attention"] =
          compile((fs::path(repo) / "engine/int8_flash_attention_kernel.cpp").string(),
                  "int8_flash_attention", ops, {bf}, d);
    } else if (k == "varlen") {
      int64_t bq = pick_blk(S, 256), bk = pick_blk(S, 256);
      std::string bf = "bf16[" + std::to_string(S) + "," + std::to_string(H * 128) + "]";
      std::map<std::string, std::string> d = {
          {"VFA_CAP", std::to_string(S)}, {"VFA_H", std::to_string(H)},
          {"VFA_BQ", std::to_string(bq)}, {"VFA_BK", std::to_string(bk)},
          {"VFA_MAX_SEQS", std::to_string(MS)}, {"VFA_CAUSAL", opt.causal ? "1" : "0"},
          {"VFA_DYN", "0"}, {"VFA_EXP2", "1"}, {"VFA_ONES", "1"}};
      kb.modules["varlen_flash_attention"] =
          compile((fs::path(repo) / "engine/varlen_flash_attention_kernel.cpp").string(),
                  "varlen_flash_attention",
                  {"s32[" + std::to_string(MS + 1) + "]", "s32[1]", bf, bf, bf}, {bf}, d);
    } else if (k == "routed") {
      int64_t bq = pick_blk(S, 1024), bk = pick_blk(S, 1024);
      int64_t nq = DivCheck("RFA_BQ", S, bq), nk = DivCheck("RFA_BK", S, bk);
      int64_t sub = (((S / 64) + 127) / 128) * 128;
      std::string qsh = "bf16[" + std::to_string(H) + "," + std::to_string(nq) + "," + std::to_string(bq) + ",128]";
      std::string ksh = "bf16[" + std::to_string(H) + "," + std::to_string(nk) + "," + std::to_string(bk) + ",128]";
      std::string psh = "bf16[" + std::to_string(H) + "," + std::to_string(sub) + ",128]";
      std::string bsh = "f32[" + std::to_string(H) + "," + std::to_string(nq) + ",1," + std::to_string(sub) + "]";
      std::map<std::string, std::string> d = {
          {"RFA_H", std::to_string(H)}, {"RFA_S", std::to_string(S)},
          {"RFA_BQ", std::to_string(bq)}, {"RFA_BK", std::to_string(bk)},
          {"RFA_NQ", std::to_string(nq)}, {"RFA_NK", std::to_string(nk)},
          {"RFA_GROUP", "64"}, {"RFA_PROXY", "1"}, {"RFA_LIVE", "1"},
          {"RFA_EXP2", "1"}, {"RFA_ONES", "1"}};
      kb.modules["routed_flash_attention"] =
          compile((fs::path(repo) / "engine/routed_flash_attention_kernel.cpp").string(),
                  "routed_flash_attention",
                  {"s32[" + std::to_string(H) + "," + std::to_string(nq) + "]", "s32[1]",
                   "s32[" + std::to_string(H) + "," + std::to_string(nq) + "," + std::to_string(nk) + "]",
                   qsh, ksh, ksh, psh, psh, bsh},
                  {qsh}, d);
    } else if (k == "nabla") {
      int64_t blk = pick_blk(S, 1024);
      int64_t nb = DivCheck("NFA_BLK", S, blk);
      std::string tsh = "bf16[1," + std::to_string(H) + "," + std::to_string(nb) + "," +
                        std::to_string(blk) + "," + std::to_string(padD) + "]";
      std::map<std::string, std::string> d = {
          {"NFA_B", "1"}, {"NFA_H", std::to_string(H)}, {"NFA_S", std::to_string(S)},
          {"NFA_BLK", std::to_string(blk)}, {"NFA_NB", std::to_string(nb)},
          {"NFA_D", std::to_string(D)}, {"NFA_EXP2", "1"}, {"NFA_ONES", "1"}};
      kb.modules["nabla_flash_attention"] =
          compile((fs::path(repo) / "engine/nabla_flash_attention_kernel.cpp").string(),
                  "nabla_flash_attention",
                  {"s32[1," + std::to_string(H) + "," + std::to_string(nb) + "]",
                   "s32[1," + std::to_string(H) + "," + std::to_string(nb) + "," + std::to_string(nb) + "]",
                   tsh, tsh, tsh},
                  {tsh}, d);
    } else if (k == "dual-cross") {
      int64_t bq = pick_blk(S, 1024);
      int64_t nq = DivCheck("DCA_BQ", S, bq);
      std::string qsh = "bf16[" + std::to_string(S) + "," + std::to_string(H * 128) + "]";
      std::string kv1 = "bf16[" + std::to_string(H) + "," + std::to_string(L1) + ",128]";
      std::string kv2 = "bf16[" + std::to_string(H) + "," + std::to_string(L2) + ",128]";
      std::map<std::string, std::string> d = {
          {"DCA_S", std::to_string(S)}, {"DCA_H", std::to_string(H)}, {"DCA_D", "128"},
          {"DCA_BQ", std::to_string(bq)}, {"DCA_NQ", std::to_string(nq)},
          {"DCA_L1", std::to_string(L1)}, {"DCA_L2", std::to_string(L2)},
          {"DCA_VALID1", std::to_string(L1)}, {"DCA_VALID2", std::to_string(L2)},
          {"DCA_EXP2", "1"}, {"DCA_ONES", "1"}, {"DCA_DYN", "0"}};
      kb.modules["dual_cross_attention"] =
          compile((fs::path(repo) / "engine/dit_attention_aux_kernel.cpp").string(),
                  "dual_cross_attention", {qsh, kv1, kv1, kv2, kv2}, {qsh}, d);
    } else if (k == "rope-half") {
      int64_t bs = pick_blk(S, 1024);
      int64_t ns = DivCheck("RA_BS", S, bs);
      std::string tb = "f32[" + std::to_string(S) + ",128]";
      std::string xs = "bf16[" + std::to_string(H) + "," + std::to_string(S) + ",128]";
      std::map<std::string, std::string> d = {
          {"RA_H", std::to_string(H)}, {"RA_S", std::to_string(S)}, {"RA_D", "128"},
          {"RA_BS", std::to_string(bs)}, {"RA_NS", std::to_string(ns)},
          {"RA_NUM", "2"}, {"RA_DYN", "0"}, {"RA_LIVE", "0"}};
      kb.modules["rope_half"] =
          compile((fs::path(repo) / "engine/dit_attention_aux_kernel.cpp").string(),
                  "rope_half", {tb, tb, xs, xs}, {xs, xs}, d);
    } else {
      throw std::invalid_argument("unknown --kind '" + k + "'");
    }
    return kb;
  }
  if (opt.model == "zimage") {
    int64_t S = opt.bucket > 0 ? opt.bucket : 4608;
    int64_t H = opt.heads > 0 ? opt.heads : 30;
    int64_t F = opt.ffn > 0 ? opt.ffn : 10240;
    int64_t P = 256, C = H * 128, Q = 3 * C, BS = 256;
    kb.bucket = S, kb.heads = H, kb.ffn = F, kb.fuse_res = opt.fuse_res;

    std::map<std::string, std::string> ew_t = {{"ZI_BS", std::to_string(BS)}};
    std::map<std::string, std::string> ew_prob = {
        {"ZI_S", std::to_string(S)}, {"ZI_H", std::to_string(H)}, {"ZI_DYN", "1"}};
    OverlayDefines(ew_t, LookupTuneEntry(db_ptr, "rms_mod", tune_dev,
                                         {"s32[]", "bf16[" + std::to_string(S) + "," + std::to_string(C) + "]",
                                          "f32[1," + std::to_string(C) + "]"},
                                         {"bf16[" + std::to_string(S) + "," + std::to_string(C) + "]"}, ew_prob));
    BS = std::stoll(ew_t["ZI_BS"]);
    int64_t NS = DivCheck("ZI_BS", S, BS);

    std::map<std::string, std::string> fa_t =
        dev == "v6e"
            ? std::map<std::string, std::string>{{"FA_BQ", "2304"}, {"FA_BK", "1536"}, {"FA_EXP2", "1"},
                                                 {"FA_T", "0"}, {"FA_ONES", "1"}, {"FA_NKC", "1"}}
            : std::map<std::string, std::string>{{"FA_BQ", "2304"}, {"FA_BK", "1152"}, {"FA_EXP2", "0"},
                                                 {"FA_T", "0"}, {"FA_ONES", "0"}, {"FA_NKC", "1"}};
    std::map<std::string, std::string> fa_prob = {
        {"DB_S", std::to_string(S)}, {"DB_H", std::to_string(H)}, {"DB_DYN", "1"},
        {"FA_KV_DYN", "1"}, {"FA_NAME", "attn"}, {"FA_VOFF", std::to_string(2 * H)},
        {"FA_SKV", std::to_string(S)}};
    std::string bfSC = "bf16[" + std::to_string(S) + "," + std::to_string(C) + "]";
    std::string bfSQ = "bf16[" + std::to_string(S) + "," + std::to_string(Q) + "]";
    OverlayDefines(fa_t, LookupTuneEntry(db_ptr, "attn", tune_dev,
                                         {"s32[]", "s32[]", "s32[1]", bfSC, bfSC, bfSQ}, {bfSC},
                                         fa_prob, S, H));
    int64_t fa_bq = std::stoll(fa_t["FA_BQ"]), fa_bk = std::stoll(fa_t["FA_BK"]);
    int64_t fa_nq = DivCheck("FA_BQ", S, fa_bq), fa_nk = DivCheck("FA_BK", S, fa_bk);

    std::map<std::string, std::string> zi_defs = {
        {"ZI_S", std::to_string(S)}, {"ZI_H", std::to_string(H)},
        {"ZI_BS", std::to_string(BS)}, {"ZI_NS", std::to_string(NS)}};
    std::string f1C = "f32[1," + std::to_string(C) + "]";
    kb.modules["rms_mod"] = compile(zi_src, "rms_mod", {"s32[]", bfSC, f1C}, {bfSC}, zi_defs);
    BS = tile("rms_mod", "ZI_BS", BS);
    NS = DivCheck("ZI_BS", S, BS);
    zi_defs["ZI_BS"] = std::to_string(BS);
    zi_defs["ZI_NS"] = std::to_string(NS);
    if (!kb.fuse_res) {
      kb.modules["res_norm_mod"] = compile(zi_src, "res_norm_mod", {"s32[]", bfSC, bfSC, f1C, f1C},
                                           {bfSC, bfSC}, zi_defs);
      kb.modules["res_norm"] = compile(zi_src, "res_norm", {"s32[]", bfSC, bfSC, f1C}, {bfSC}, zi_defs);
    }
    std::string fS128 = "f32[" + std::to_string(S) + ",128]";
    kb.modules["qk_headnorm_rope"] = compile(zi_src, "qk_headnorm_rope",
                                             {"s32[]", bfSQ, bfSQ, "f32[1,128]", "f32[1,128]", fS128, fS128},
                                             {bfSC, bfSC}, zi_defs);
    kb.modules["merge_rows"] = compile(zi_src, "merge_rows", {"s32[]", "s32[1]", bfSC, bfSC}, {bfSC}, zi_defs);

    std::map<std::string, std::string> db_defs = {
        {"DB_S", std::to_string(S)}, {"DB_H", std::to_string(H)},
        {"DB_BS", std::to_string(BS)}, {"DB_NS", std::to_string(NS)}, {"DB_DYN", "1"},
        {"FA_EXP2", fa_t["FA_EXP2"]}, {"FA_T", fa_t["FA_T"]},
        {"FA_ONES", fa_t["FA_ONES"]}, {"FA_NKC", fa_t["FA_NKC"]},
        {"FA_SKV", std::to_string(S)}, {"FA_BQ", std::to_string(fa_bq)},
        {"FA_BK", std::to_string(fa_bk)}, {"FA_NQ", std::to_string(fa_nq)},
        {"FA_NK", std::to_string(fa_nk)}};
    kb.modules["ln_mod"] = compile(blk_src, "ln_mod", {"s32[]", bfSC, f1C, f1C}, {bfSC}, db_defs);
    auto attn_defs = db_defs;
    attn_defs["FA_KV_DYN"] = "1";
    attn_defs["FA_NAME"] = "attn";
    attn_defs["FA_VOFF"] = std::to_string(2 * H);
    kb.modules["attn"] = compile(blk_src, "attn", {"s32[]", "s32[]", "s32[1]", bfSC, bfSC, bfSQ}, {bfSC}, attn_defs);

    auto resolve_gemm = [&](int64_t K, int64_t N, int epi, int bias,
                            std::map<std::string, std::string> t) {
      int64_t NO = epi == 3 ? N / 2 : N;
      std::vector<std::string> ops = {
          "s32[]", "bf16[" + std::to_string(S) + "," + std::to_string(K) + "]",
          "s8[" + std::to_string(N) + "," + std::to_string(K) + "]",
          "f32[1," + std::to_string(N) + "]", "bf16[256,256]"};
      if (bias) ops.push_back("f32[1," + std::to_string(N) + "]");
      std::vector<std::string> res = {"bf16[" + std::to_string(S) + "," + std::to_string(NO) + "]"};
      std::map<std::string, std::string> prob = {
          {"TUDA_MAX_BLOCK_BYTES", "104857600"}, {"GM_DYN", "1"},
          {"GM_M", std::to_string(S)}, {"GM_K", std::to_string(K)}, {"GM_N", std::to_string(N)},
          {"GM_BIAS", std::to_string(bias)}, {"GM_EPI", std::to_string(epi)},
          {"GM_ROT", std::to_string(opt.rot)}};
      OverlayDefines(t, LookupTuneEntry(db_ptr, "w8a8_convrot_gemm", tune_dev, ops, res, prob));
      return std::tuple{t, ops, res};
    };
    auto build_gemm = [&](const std::string& name, int64_t K, int64_t N, int epi, int bias,
                          const std::map<std::string, std::string>& def_t) {
      auto [t, ops, res] = resolve_gemm(K, N, epi, bias, def_t);
      int64_t bm = std::stoll(t["GM_BM"]), bn = std::stoll(t["GM_BN"]);
      std::map<std::string, std::string> gd = {
          {"TUDA_MAX_BLOCK_BYTES", "104857600"}, {"GM_NAME", name}, {"GM_DYN", "1"},
          {"GM_M", std::to_string(S)}, {"GM_K", std::to_string(K)}, {"GM_N", std::to_string(N)},
          {"GM_BIAS", std::to_string(bias)}, {"GM_EPI", std::to_string(epi)},
          {"GM_ROT", std::to_string(opt.rot)}, {"GM_BM", std::to_string(bm)},
          {"GM_BN", std::to_string(bn)}, {"GM_NM", std::to_string(DivCheck(name + ".BM", S, bm))},
          {"GM_NN", std::to_string(DivCheck(name + ".BN", N, bn))},
          {"GM_KC", t["GM_KC"]}, {"GM_NBUF", t["GM_NBUF"]}};
      kb.modules[name] = compile(gemm_src, name, ops, res, gd);
      return std::pair{tile(name, "GM_BM", bm), tile(name, "GM_BN", bn)};
    };

    auto ge_p = build_gemm("gemm_embed", P, C, 0, 1,
                           dev == "v6e"
                               ? std::map<std::string, std::string>{{"GM_BM", "1152"}, {"GM_BN", "1280"}, {"GM_KC", std::to_string(P)}, {"GM_NBUF", "0"}}
                               : std::map<std::string, std::string>{{"GM_BM", "512"}, {"GM_BN", "1280"}, {"GM_KC", std::to_string(P)}, {"GM_NBUF", "0"}});
    auto gq_p = build_gemm("gemm_qkv", C, Q, 0, 0,
                           dev == "v6e"
                               ? std::map<std::string, std::string>{{"GM_BM", "1152"}, {"GM_BN", "640"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "2"}}
                               : std::map<std::string, std::string>{{"GM_BM", "384"}, {"GM_BN", "1280"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "0"}});
    auto gf_p = build_gemm("gemm_ff13", C, 2 * F, 3, 0,
                           dev == "v6e"
                               ? std::map<std::string, std::string>{{"GM_BM", "1152"}, {"GM_BN", "1024"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "2"}}
                               : std::map<std::string, std::string>{{"GM_BM", "384"}, {"GM_BN", "2048"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "0"}});
    auto gh_p = build_gemm("gemm_head", C, P, 0, 1,
                           dev == "v6e"
                               ? std::map<std::string, std::string>{{"GM_BM", "1152"}, {"GM_BN", std::to_string(P)}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "0"}}
                               : std::map<std::string, std::string>{{"GM_BM", "512"}, {"GM_BN", std::to_string(P)}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "0"}});
    int64_t go_bm = 0, g2_bm = 0;
    if (kb.fuse_res) {
      auto [go_t, _1, _2] = resolve_gemm(
          C, C, 0, 0,
          dev == "v6e"
              ? std::map<std::string, std::string>{{"GM_BM", "768"}, {"GM_BN", "640"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "2"}}
              : std::map<std::string, std::string>{{"GM_BM", "384"}, {"GM_BN", "640"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "2"}});
      go_bm = std::stoll(go_t["GM_BM"]);
      int64_t go_bn = std::stoll(go_t["GM_BN"]);
      std::map<std::string, std::string> od = {
          {"TUDA_MAX_BLOCK_BYTES", "104857600"}, {"GM_ZIMAGE_RES", "2"},
          {"GM_RES_NAME", "gemm_o_res_mod"}, {"GM_DYN", "1"},
          {"GM_M", std::to_string(S)}, {"GM_K", std::to_string(C)}, {"GM_N", std::to_string(C)},
          {"GM_BM", std::to_string(go_bm)}, {"GM_BN", std::to_string(go_bn)},
          {"GM_NM", std::to_string(DivCheck("gemm_o_res_mod.BM", S, go_bm))},
          {"GM_NN", std::to_string(DivCheck("gemm_o_res_mod.BN", C, go_bn))},
          {"GM_KC", go_t["GM_KC"]}, {"GM_NBUF", go_t["GM_NBUF"]},
          {"GM_BIAS", "0"}, {"GM_EPI", "0"}, {"GM_ROT", std::to_string(opt.rot)}};
      kb.modules["gemm_o_res_mod"] = compile(
          gemm_src, "gemm_o_res_mod",
          {"s32[]", bfSC, "s8[" + std::to_string(C) + "," + std::to_string(C) + "]", f1C,
           "bf16[256,256]", bfSC, f1C, f1C},
          {bfSC, bfSC}, od);

      auto [g2_t, _3, _4] = resolve_gemm(
          F, C, 0, 0,
          dev == "v6e"
              ? std::map<std::string, std::string>{{"GM_BM", "512"}, {"GM_BN", "384"}, {"GM_KC", std::to_string(F)}, {"GM_NBUF", "3"}}
              : std::map<std::string, std::string>{{"GM_BM", "384"}, {"GM_BN", "384"}, {"GM_KC", std::to_string(F)}, {"GM_NBUF", "2"}});
      g2_bm = std::stoll(g2_t["GM_BM"]);
      int64_t g2_bn = std::stoll(g2_t["GM_BN"]);
      std::string bfSF = "bf16[" + std::to_string(S) + "," + std::to_string(F) + "]";
      std::string s8CF = "s8[" + std::to_string(C) + "," + std::to_string(F) + "]";
      std::map<std::string, std::string> f2d = {
          {"TUDA_MAX_BLOCK_BYTES", "104857600"}, {"GM_ZIMAGE_RES", "2"},
          {"GM_RES_NAME", "gemm_ff2_res_mod"}, {"GM_DYN", "1"},
          {"GM_M", std::to_string(S)}, {"GM_K", std::to_string(F)}, {"GM_N", std::to_string(C)},
          {"GM_BM", std::to_string(g2_bm)}, {"GM_BN", std::to_string(g2_bn)},
          {"GM_NM", std::to_string(DivCheck("gemm_ff2_res_mod.BM", S, g2_bm))},
          {"GM_NN", std::to_string(DivCheck("gemm_ff2_res_mod.BN", C, g2_bn))},
          {"GM_KC", g2_t["GM_KC"]}, {"GM_NBUF", g2_t["GM_NBUF"]},
          {"GM_BIAS", "0"}, {"GM_EPI", "0"}, {"GM_ROT", std::to_string(opt.rot)}};
      kb.modules["gemm_ff2_res_mod"] = compile(
          gemm_src, "gemm_ff2_res_mod", {"s32[]", bfSF, s8CF, f1C, "bf16[256,256]", bfSC, f1C, f1C},
          {bfSC, bfSC}, f2d);
      f2d["GM_ZIMAGE_RES"] = "1";
      f2d["GM_RES_NAME"] = "gemm_ff2_res";
      kb.modules["gemm_ff2_res"] = compile(
          gemm_src, "gemm_ff2_res", {"s32[]", bfSF, s8CF, f1C, "bf16[256,256]", bfSC, f1C},
          {bfSC}, f2d);
    } else {
      auto go_p = build_gemm("gemm_o", C, C, 0, 0,
                             dev == "v6e"
                                 ? std::map<std::string, std::string>{{"GM_BM", "1152"}, {"GM_BN", "640"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "2"}}
                                 : std::map<std::string, std::string>{{"GM_BM", "1152"}, {"GM_BN", "1280"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "0"}});
      auto g2_p = build_gemm("gemm_ff2", F, C, 0, 0,
                             dev == "v6e"
                                 ? std::map<std::string, std::string>{{"GM_BM", "512"}, {"GM_BN", "384"}, {"GM_KC", std::to_string(F)}, {"GM_NBUF", "3"}}
                                 : std::map<std::string, std::string>{{"GM_BM", "384"}, {"GM_BN", "384"}, {"GM_KC", std::to_string(F)}, {"GM_NBUF", "2"}});
      go_bm = go_p.first;
      g2_bm = g2_p.first;
    }
    fa_bq = tile("attn", "FA_BQ", fa_bq);
    fa_bk = tile("attn", "FA_BK", fa_bk);
    kb.rows = {{"ew", BS}, {"fa_q", fa_bq}, {"fa_kv", fa_bk}, {"embed", ge_p.first},
               {"qkv", gq_p.first}, {"o", go_bm}, {"ff13", gf_p.first},
               {"ff2", g2_bm}, {"head", gh_p.first}};
    kb.ff13_block = gf_p.second;
    return kb;
  }

  if (opt.model == "h3") {
    int64_t S = opt.bucket > 0 ? opt.bucket : 4096;
    int64_t C = opt.hidden > 0 ? opt.hidden : 5376;
    int64_t H = opt.heads > 0 ? opt.heads : 56;
    int64_t F = opt.ffn > 0 ? opt.ffn : 14336;
    int64_t TD = opt.time_dim > 0 ? opt.time_dim : 8;
    int64_t MR = opt.mod_rows > 0 ? opt.mod_rows : 12;
    int64_t RD = opt.rot_dim;
    int64_t MS = opt.max_seqs > 0 ? opt.max_seqs : 64;
    int64_t A = H * 128, Q = 3 * A;
    std::string sa_mode = opt.self_attn;
    if (sa_mode != "varlen" && sa_mode != "dense" && sa_mode != "routed")
      throw std::invalid_argument("h3 --self-attn must be varlen, dense, or routed");
    auto pick_div = [](int64_t total, int64_t pref, std::initializer_list<int64_t> cands,
                       int64_t align = 1) -> int64_t {
      if (pref > 0 && total % pref == 0 && pref % align == 0) return pref;
      for (int64_t c : cands)
        if (c > 0 && c <= total && total % c == 0 && c % align == 0) return c;
      return total;
    };
    auto clamp_nbuf = [](int nb, int64_t total_n, int64_t bn) {
      return (nb >= 2 && (total_n / bn) < (nb - 1)) ? 0 : nb;
    };
    auto routed_smem_ok = [](int64_t s, int64_t h, int64_t bq, int64_t bk,
                             int64_t max_smem = 786432) -> bool {
      if (bq <= 0 || bk <= 0 || s % bq != 0 || s % bk != 0) return false;
      int64_t nq = s / bq, nk = s / bk;
      // Check both unpadded C++ SmemRef limit (786432 B) and Mosaic TPU
      // (8, 128) sublane/lane tile-padded SMEM allocation (<= 1 MiB hardware SMEM).
      if (h * nq * nk * 4 > max_smem) return false;
      int64_t nq_pad = ((nq + 7) / 8) * 8;
      int64_t nk_pad = ((nk + 127) / 128) * 128;
      return h * nq_pad * nk_pad * 4 <= 983040;
    };
    auto pick_routed_bk = [&](int64_t s, int64_t h, int64_t bq, int64_t pref) -> int64_t {
      if (routed_smem_ok(s, h, bq, pref)) return pref;
      for (int64_t c : {512, 1024, 1536, 2048, 3072, 4096, 256, 128})
        if (c > 0 && c <= s && routed_smem_ok(s, h, bq, c)) return c;
      return s;
    };

    auto best_h3_entry = [&](const std::string& kernel, auto&& accept_fn, auto&& rank_fn)
        -> const JsonVal* {
      if (!db_ptr || tune_dev.empty()) return nullptr;
      const JsonVal* entries = db_ptr->get("entries");
      if (!entries || entries->kind != JsonVal::Arr) return nullptr;
      const JsonVal* best = nullptr;
      std::tuple<int, int, int, int64_t> best_rank = {-1, -1, -1, 0};
      for (const auto& e : entries->arr) {
        const JsonVal* k = e.get("kernel");
        const JsonVal* d = e.get("device");
        const JsonVal* prob = e.get("problem");
        const JsonVal* defs = e.get("defines");
        if (!k || k->str != kernel || !d || d->str != tune_dev || !prob || !defs) continue;
        const JsonVal* pd = prob->get("defines");
        if (!pd || !accept_fn(*pd, *defs)) continue;
        auto rk = rank_fn(*pd, *defs);
        if (!best || rk > best_rank) {
          best = &e;
          best_rank = rk;
        }
      }
      return best;
    };
    auto get_i64 = [](const JsonVal& obj, const std::string& key, int64_t fallback = -1) -> int64_t {
      const JsonVal* v = obj.get(key);
      if (!v || v->str.empty()) return fallback;
      char* end = nullptr;
      long long n = std::strtoll(v->str.c_str(), &end, 10);
      return (end && *end == '\0') ? int64_t(n) : fallback;
    };
    auto has_key = [](const JsonVal& obj, const std::string& key) -> bool {
      return obj.get(key) != nullptr;
    };

    int64_t BS = pick_div(S, (dev == "v6e" && C > 4096) ? 128 : 256, {256, 128}, 16);
    std::string h3_src = (fs::path(repo) / "engine/h3/h3_kernels.cpp").string();
    std::string bfSC = "bf16[" + std::to_string(S) + "," + std::to_string(C) + "]";
    std::string bfSA = "bf16[" + std::to_string(S) + "," + std::to_string(A) + "]";
    std::string bfSQ = "bf16[" + std::to_string(S) + "," + std::to_string(Q) + "]";
    std::string f1C = "f32[1," + std::to_string(C) + "]";
    std::string fMC = "f32[" + std::to_string(MR) + ",1," + std::to_string(C) + "]";
    std::string sIdx = "s32[" + std::to_string(S) + ",128]";
    std::string fS128 = "f32[" + std::to_string(S) + ",128]";
    {
      std::map<std::string, std::string> ew_t = {{"H3_BS", std::to_string(BS)}};
      std::map<std::string, std::string> ew_prob = {
          {"H3_S", std::to_string(S)}, {"H3_C", std::to_string(C)},
          {"H3_H", std::to_string(H)}, {"H3_MOD_ROWS", std::to_string(MR)}, {"H3_DYN", "1"}};
      const JsonVal* ew_e = LookupTuneEntry(
          db_ptr, "h3_rms_mod", tune_dev, {"s32[]", bfSC, sIdx, f1C, fMC, fMC}, {bfSC}, ew_prob);
      if (!ew_e) {
        ew_e = best_h3_entry(
            "h3_rms_mod",
            [&](const JsonVal& pd, const JsonVal& defs) {
              int64_t bs = get_i64(defs, "H3_BS", 0);
              return get_i64(pd, "H3_C") == C && get_i64(pd, "H3_H") == H &&
                     get_i64(pd, "H3_MOD_ROWS") == MR && bs > 0 && S % bs == 0;
            },
            [&](const JsonVal& pd, const JsonVal&) {
              int64_t cs = get_i64(pd, "H3_S", -1);
              return std::tuple{0, cs == S ? 1 : 0, cs <= S ? 1 : 0, cs <= S ? cs : -cs};
            });
      }
      OverlayDefines(ew_t, ew_e);
      BS = std::stoll(ew_t["H3_BS"]);
    }
    int64_t NS = DivCheck("H3_BS", S, BS);
    std::map<std::string, std::string> h3_defs = {
        {"TUDA_MAX_BLOCK_BYTES", "104857600"},
        {"H3_S", std::to_string(S)}, {"H3_C", std::to_string(C)},
        {"H3_H", std::to_string(H)}, {"H3_BS", std::to_string(BS)},
        {"H3_NS", std::to_string(NS)}, {"H3_MOD_ROWS", std::to_string(MR)},
        {"H3_ROT_DIM", std::to_string(RD)}, {"H3_DYN", "1"}};
    kb.modules["h3_rms_mod"] =
        compile(h3_src, "h3_rms_mod", {"s32[]", bfSC, sIdx, f1C, fMC, fMC}, {bfSC}, h3_defs);
    BS = tile("h3_rms_mod", "H3_BS", BS);
    NS = DivCheck("H3_BS", S, BS);
    h3_defs["H3_BS"] = std::to_string(BS);
    h3_defs["H3_NS"] = std::to_string(NS);
    kb.modules["h3_gated_res_mod"] =
        compile(h3_src, "h3_gated_res_mod",
                {"s32[]", bfSC, bfSC, sIdx, fMC, f1C, fMC, fMC}, {bfSC, bfSC}, h3_defs);
    kb.modules["h3_gated_res"] =
        compile(h3_src, "h3_gated_res", {"s32[]", bfSC, bfSC, sIdx, fMC}, {bfSC}, h3_defs);
    kb.modules["h3_qk_norm_rope"] =
        compile(h3_src, "h3_qk_norm_rope",
                {"s32[]", bfSQ, bfSQ, "f32[1,128]", "f32[1,128]", fS128, fS128},
                {bfSA, bfSA}, h3_defs);

    int64_t fa_bq = 0, fa_bk = 0;
    if (sa_mode == "varlen") {
      fa_bq = pick_div(S, 2048, {2048, 1536, 1024, 512, 256, 128});
      fa_bk = pick_div(S, dev == "v6e" ? 2048 : 512, {2048, 1536, 1024, 512, 256, 128});
      std::map<std::string, std::string> vd_t = {
          {"VFA_BQ", std::to_string(fa_bq)}, {"VFA_BK", std::to_string(fa_bk)},
          {"VFA_EXP2", dev == "v6e" ? "1" : "0"}, {"VFA_ONES", dev == "v6e" ? "1" : "0"}};
      std::map<std::string, std::string> vprob = {
          {"VFA_CAP", std::to_string(S)}, {"VFA_H", std::to_string(H)},
          {"VFA_MAX_SEQS", std::to_string(MS)}, {"VFA_CAUSAL", "0"}, {"VFA_DYN", "0"}};
      std::vector<std::string> vops = {
          "s32[" + std::to_string(MS + 1) + "]", "s32[1]", bfSA, bfSA, bfSQ};
      const JsonVal* ve =
          LookupTuneEntry(db_ptr, "varlen_flash_attention", tune_dev, vops, {bfSA}, vprob);
      if (!ve) {
        ve = best_h3_entry(
            "varlen_flash_attention",
            [&](const JsonVal& pd, const JsonVal& defs) {
              int64_t bq = get_i64(defs, "VFA_BQ", 0), bk = get_i64(defs, "VFA_BK", 0);
              return get_i64(pd, "VFA_H") == H && get_i64(pd, "VFA_CAUSAL", 0) == 0 &&
                     bq > 0 && bk > 0 && S % bq == 0 && S % bk == 0;
            },
            [&](const JsonVal& pd, const JsonVal&) {
              int64_t cap = get_i64(pd, "VFA_CAP", -1);
              return std::tuple{0, cap == S ? 1 : 0, cap <= S ? 1 : 0, cap <= S ? cap : -cap};
            });
      }
      OverlayDefines(vd_t, ve);
      fa_bq = std::stoll(vd_t["VFA_BQ"]);
      fa_bk = std::stoll(vd_t["VFA_BK"]);
      std::map<std::string, std::string> vd = {
          {"VFA_NAME", "attn_self"}, {"VFA_CAP", std::to_string(S)}, {"VFA_H", std::to_string(H)},
          {"VFA_BQ", std::to_string(fa_bq)}, {"VFA_BK", std::to_string(fa_bk)},
          {"VFA_MAX_SEQS", std::to_string(MS)}, {"VFA_CAUSAL", "0"}, {"VFA_DYN", "0"},
          {"VFA_EXP2", vd_t["VFA_EXP2"]}, {"VFA_ONES", vd_t["VFA_ONES"]},
          {"VFA_VOFF", std::to_string(2 * H)}, {"VFA_V_HEADS", std::to_string(3 * H)}};
      kb.modules["attn_self"] = compile(
          (fs::path(repo) / "engine/varlen_flash_attention_kernel.cpp").string(),
          "attn_self", vops, {bfSA}, vd);
    } else if (sa_mode == "routed") {
      fa_bq = pick_div(S, dev == "v6e" ? 1024 : 2048, {2048, 1536, 1024, 512, 256, 128});
      if (!routed_smem_ok(S, H, fa_bq, pick_routed_bk(S, H, fa_bq, dev == "v6e" ? 1024 : 512))) {
        // If even largest BK overflows padded SMEM (e.g. 73k with 56*ceil(36,8)*128*4 > 1 MiB),
        // widen BQ so ceil(NQ, 8) drops into hardware SMEM budget.
        for (int64_t cq : {3072, 4096, 2048, 1536, 1024}) {
          if (cq > 0 && cq <= S && S % cq == 0 &&
              routed_smem_ok(S, H, cq, pick_routed_bk(S, H, cq, dev == "v6e" ? 1024 : 512))) {
            fa_bq = cq;
            break;
          }
        }
      }
      fa_bk = pick_routed_bk(S, H, fa_bq, dev == "v6e" ? 1024 : 512);
      std::map<std::string, std::string> rd_t = {
          {"RFA_BQ", std::to_string(fa_bq)}, {"RFA_BK", std::to_string(fa_bk)},
          {"RFA_EXP2", "1"}, {"RFA_ONES", dev == "v6e" ? "1" : "0"}};
      const JsonVal* re = best_h3_entry(
          "routed_flash_attention",
          [&](const JsonVal& pd, const JsonVal& defs) {
            int64_t bq = get_i64(defs, "RFA_BQ", 0), bk = get_i64(defs, "RFA_BK", 0);
            return get_i64(pd, "RFA_H") == H && get_i64(pd, "RFA_GROUP", 64) == 64 &&
                   get_i64(pd, "RFA_PROXY", 1) == 1 && get_i64(pd, "RFA_LIVE", 1) == 1 &&
                   routed_smem_ok(S, H, bq, bk);
          },
          [&](const JsonVal& pd, const JsonVal&) {
            int64_t rs = get_i64(pd, "RFA_S", -1);
            return std::tuple{0, rs == S ? 1 : 0, rs <= S ? 1 : 0, rs <= S ? rs : -rs};
          });
      OverlayDefines(rd_t, re);
      fa_bq = std::stoll(rd_t["RFA_BQ"]);
      fa_bk = std::stoll(rd_t["RFA_BK"]);
      int64_t nq = DivCheck("RFA_BQ", S, fa_bq), nk = DivCheck("RFA_BK", S, fa_bk);
      int64_t sub = (((S / 64) + 127) / 128) * 128;
      std::string qsh = "bf16[" + std::to_string(H) + "," + std::to_string(nq) + "," +
                        std::to_string(fa_bq) + ",128]";
      std::string ksh = "bf16[" + std::to_string(H) + "," + std::to_string(nk) + "," +
                        std::to_string(fa_bk) + ",128]";
      std::string psh = "bf16[" + std::to_string(H) + "," + std::to_string(sub) + ",128]";
      std::string bsh = "f32[" + std::to_string(H) + "," + std::to_string(nq) + ",1," +
                        std::to_string(sub) + "]";
      std::map<std::string, std::string> rd = {
          {"TUDA_MAX_SMEM_BYTES", "786432"},
          {"RFA_NAME", "attn_self"}, {"RFA_H", std::to_string(H)}, {"RFA_S", std::to_string(S)},
          {"RFA_BQ", std::to_string(fa_bq)}, {"RFA_BK", std::to_string(fa_bk)},
          {"RFA_NQ", std::to_string(nq)}, {"RFA_NK", std::to_string(nk)},
          {"RFA_GROUP", "64"}, {"RFA_PROXY", "1"}, {"RFA_LIVE", "1"},
          {"RFA_EXP2", rd_t["RFA_EXP2"]}, {"RFA_ONES", rd_t["RFA_ONES"]}};
      kb.modules["attn_self"] = compile(
          (fs::path(repo) / "engine/routed_flash_attention_kernel.cpp").string(),
          "attn_self",
          {"s32[" + std::to_string(H) + "," + std::to_string(nq) + "]", "s32[1]",
           "s32[" + std::to_string(H) + "," + std::to_string(nq) + "," + std::to_string(nk) + "]",
           qsh, ksh, ksh, psh, psh, bsh},
          {qsh}, rd);
    } else {
      fa_bq = pick_div(S, 2048, {2048, 1536, 1024, 512, 256, 128});
      fa_bk = pick_div(S, dev == "v6e" ? 2048 : 1024, {2048, 1536, 1024, 512, 256, 128});
      std::map<std::string, std::string> fa_t = {
          {"FA_BQ", std::to_string(fa_bq)}, {"FA_BK", std::to_string(fa_bk)},
          {"FA_EXP2", dev == "v6e" ? "1" : "0"}, {"FA_T", "0"},
          {"FA_ONES", dev == "v6e" ? "1" : "0"}, {"FA_NKC", "1"}};
      std::map<std::string, std::string> fa_prob = {
          {"DB_S", std::to_string(S)}, {"DB_H", std::to_string(H)}, {"DB_DYN", "1"},
          {"FA_KV_DYN", "1"}, {"FA_NAME", "attn_self"}, {"FA_VOFF", std::to_string(2 * H)},
          {"FA_SKV", std::to_string(S)}};
      OverlayDefines(fa_t, LookupTuneEntry(db_ptr, "attn_self", tune_dev,
                                           {"s32[]", "s32[]", "s32[1]", bfSA, bfSA, bfSQ}, {bfSA},
                                           fa_prob, S, H));
      fa_bq = std::stoll(fa_t["FA_BQ"]);
      fa_bk = std::stoll(fa_t["FA_BK"]);
      std::map<std::string, std::string> dd = {
          {"DB_S", std::to_string(S)}, {"DB_H", std::to_string(H)},
          {"DB_BS", std::to_string(BS)}, {"DB_NS", std::to_string(NS)},
          {"DB_DYN", "1"}, {"FA_KV_DYN", "1"}, {"FA_NAME", "attn_self"},
          {"FA_SKV", std::to_string(S)}, {"FA_VOFF", std::to_string(2 * H)},
          {"FA_BQ", std::to_string(fa_bq)}, {"FA_BK", std::to_string(fa_bk)},
          {"FA_NQ", std::to_string(DivCheck("FA_BQ", S, fa_bq))},
          {"FA_NK", std::to_string(DivCheck("FA_BK", S, fa_bk))},
          {"FA_EXP2", fa_t["FA_EXP2"]}, {"FA_T", fa_t["FA_T"]},
          {"FA_ONES", fa_t["FA_ONES"]}, {"FA_NKC", fa_t["FA_NKC"]}};
      kb.modules["attn_self"] = compile(blk_src, "attn_self",
                                        {"s32[]", "s32[]", "s32[1]", bfSA, bfSA, bfSQ}, {bfSA}, dd);
    }

    auto build_h3_gemm = [&](const std::string& name, int64_t K, int64_t N, int epi,
                             int64_t bm, int64_t bn, int64_t kc, int nbuf) {
      int64_t NO = (epi == 3) ? N / 2 : N;
      std::vector<std::string> ops = {
          "s32[]", "bf16[" + std::to_string(S) + "," + std::to_string(K) + "]",
          "s8[" + std::to_string(N) + "," + std::to_string(K) + "]",
          "f32[1," + std::to_string(N) + "]", "bf16[256,256]"};
      std::vector<std::string> res = {"bf16[" + std::to_string(S) + "," + std::to_string(NO) + "]"};
      std::map<std::string, std::string> t = {
          {"GM_BM", std::to_string(bm)}, {"GM_BN", std::to_string(bn)},
          {"GM_KC", std::to_string(kc)}, {"GM_NBUF", std::to_string(nbuf)}};
      std::map<std::string, std::string> prob = {
          {"TUDA_MAX_BLOCK_BYTES", "104857600"}, {"GM_DYN", "1"},
          {"GM_M", std::to_string(S)}, {"GM_K", std::to_string(K)}, {"GM_N", std::to_string(N)},
          {"GM_BIAS", "0"}, {"GM_EPI", std::to_string(epi)}, {"GM_ROT", std::to_string(opt.rot)}};
      const JsonVal* ge = LookupTuneEntry(db_ptr, "w8a8_convrot_gemm", tune_dev, ops, res, prob);
      if (!ge) {
        ge = best_h3_entry(
            "w8a8_convrot_gemm",
            [&](const JsonVal& pd, const JsonVal& defs) {
              int64_t ck = get_i64(pd, "GM_K", -1), cn = get_i64(pd, "GM_N", -1);
              int64_t cbm = get_i64(defs, "GM_BM", 0), cbn = get_i64(defs, "GM_BN", 0);
              if (ck != K || cn != N || cbm <= 0 || cbn <= 0 || S % cbm != 0 || N % cbn != 0)
                return false;
              bool has_epi = has_key(pd, "GM_EPI"), has_bias = has_key(pd, "GM_BIAS"),
                   has_rot = has_key(pd, "GM_ROT");
              if (has_epi ? get_i64(pd, "GM_EPI") != epi : epi != 0) return false;
              if (has_bias ? get_i64(pd, "GM_BIAS") != 0 : false) return false;
              if (has_rot && get_i64(pd, "GM_ROT") != opt.rot) return false;
              return true;
            },
            [&](const JsonVal& pd, const JsonVal&) {
              int64_t cm = get_i64(pd, "GM_M", -1);
              bool exact_all = has_key(pd, "GM_EPI") && has_key(pd, "GM_BIAS") &&
                               has_key(pd, "GM_ROT") && get_i64(pd, "GM_DYN", 0) == 1;
              return std::tuple{exact_all ? 1 : 0, cm == S ? 1 : 0, cm <= S ? 1 : 0,
                                cm <= S ? cm : -cm};
            });
      }
      OverlayDefines(t, ge);
      bm = std::stoll(t["GM_BM"]);
      bn = std::stoll(t["GM_BN"]);
      kc = std::stoll(t["GM_KC"]);
      nbuf = int(std::stoll(t["GM_NBUF"]));
      std::map<std::string, std::string> gd = {
          {"TUDA_MAX_BLOCK_BYTES", "104857600"}, {"GM_NAME", name}, {"GM_DYN", "1"},
          {"GM_M", std::to_string(S)}, {"GM_K", std::to_string(K)}, {"GM_N", std::to_string(N)},
          {"GM_BIAS", "0"}, {"GM_EPI", std::to_string(epi)}, {"GM_ROT", std::to_string(opt.rot)},
          {"GM_BM", std::to_string(bm)}, {"GM_BN", std::to_string(bn)},
          {"GM_NM", std::to_string(DivCheck(name + ".BM", S, bm))},
          {"GM_NN", std::to_string(DivCheck(name + ".BN", N, bn))},
          {"GM_KC", std::to_string(kc)}, {"GM_NBUF", std::to_string(clamp_nbuf(nbuf, N, bn))}};
      kb.modules[name] = compile(gemm_src, name, ops, res, gd);
      return std::pair{tile(name, "GM_BM", bm), tile(name, "GM_BN", bn)};
    };
    int64_t gq_bm = pick_div(S, 1024, {1024, 512, 384, 256, 128}, 128);
    int64_t gq_bn = pick_div(Q, dev == "v6e" ? 768 : 1024, {1024, 768, 640, 512, 384, 256, 128}, 128);
    int64_t go_bm = pick_div(S, 1024, {1024, 512, 384, 256, 128}, 128);
    int64_t go_bn = pick_div(C, 768, {1024, 768, 640, 512, 384, 256, 128}, 128);
    int64_t gf_bm = pick_div(S, 1024, {1024, 512, 384, 256, 128}, 128);
    int64_t gf_bn = pick_div(2 * F, dev == "v6e" ? 1024 : 256, {256, 512, 768, 1024}, 256);
    int64_t g2_bm = pick_div(S, 512, {1024, 512, 384, 256, 128}, 128);
    int64_t g2_bn = pick_div(C, dev == "v6e" ? 256 : 384, {1024, 768, 640, 512, 384, 256, 128}, 128);
    int64_t kc_c = pick_div(C, C, {5376, 3584, 1792, 1536, 1024, 768, 512, 256}, 256);
    int64_t kc_a = pick_div(A, A, {7168, 3584, 1792, 1024, 512, 256}, 256);
    int64_t kc_f = pick_div(F, F, {14336, 7168, 3584, 1792, 1024, 512, 256}, 256);

    auto gq_p = build_h3_gemm("gemm_qkv", C, Q, 0, gq_bm, gq_bn, kc_c, dev == "v6e" ? 2 : 0);
    auto go_p = build_h3_gemm("gemm_o", A, C, 0, go_bm, go_bn, kc_a, dev == "v6e" ? 2 : 3);
    auto gf_p = build_h3_gemm("gemm_ff13", C, 2 * F, 3, gf_bm, gf_bn, kc_c, dev == "v6e" ? 2 : 4);
    auto g2_p = build_h3_gemm("gemm_ff2", F, C, 0, g2_bm, g2_bn, kc_f, 3);

    kb.bucket = S;
    kb.hidden = C;
    kb.heads = H;
    kb.ffn = F;
    kb.time_dim = TD;
    kb.mod_rows = MR;
    kb.rot_dim = RD;
    kb.max_seqs = MS;
    kb.dyn = true;
    kb.self_attn = sa_mode;
    kb.ff13_block = gf_p.second;
    fa_bq = tile("attn_self", "FA_BQ", fa_bq);
    fa_bk = tile("attn_self", "FA_BK", fa_bk);
    kb.rows = {{"ew", BS}, {"fa_q", fa_bq}, {"fa_kv", fa_bk},
               {"qkv", gq_p.first}, {"o", go_p.first}, {"ff13", gf_p.first}, {"ff2", g2_p.first}};
    return kb;
  }

  // dit-block or wan
  int64_t S = opt.bucket > 0 ? opt.bucket : 4096;
  int64_t H = opt.heads > 0 ? opt.heads : 24;
  int64_t L = opt.text_len;
  int64_t L2 = opt.img_len > 0 ? opt.img_len : 256;
  int64_t MS = opt.max_seqs > 0 ? opt.max_seqs : 64;
  int64_t F = opt.ffn > 0 ? opt.ffn : (opt.model == "wan" ? 14336 : 12288);
  int64_t P = 256, C = H * 128, Q = 3 * C, BS = 256;
  int64_t NS = DivCheck("DB_BS", S, BS);
  bool dyn = (opt.model == "dit-block") && opt.dyn;
  kb.bucket = S, kb.heads = H, kb.ffn = F, kb.text_len = L, kb.img_len = L2,
  kb.max_seqs = MS, kb.dyn = dyn, kb.fuse_q2_rms = opt.fuse_q2_rms,
  kb.self_attn = opt.self_attn, kb.dual_cross = opt.dual_cross;

  std::string bfSC = "bf16[" + std::to_string(S) + "," + std::to_string(C) + "]";
  std::string bfSQ = "bf16[" + std::to_string(S) + "," + std::to_string(Q) + "]";
  std::string bfLC = "bf16[" + std::to_string(L) + "," + std::to_string(C) + "]";
  std::string f1C = "f32[1," + std::to_string(C) + "]";
  std::string bS128 = "bf16[" + std::to_string(S) + ",128]";

  std::map<std::string, std::string> fa_t =
      dev == "v6e"
          ? std::map<std::string, std::string>{{"FA_BQ", "2048"}, {"FA_BK", "2048"}, {"FA_EXP2", "1"},
                                               {"FA_T", "0"}, {"FA_ONES", "1"}, {"FA_NKC", "1"}}
          : std::map<std::string, std::string>{{"FA_BQ", "2048"}, {"FA_BK", "1024"}, {"FA_EXP2", "0"},
                                               {"FA_T", "0"}, {"FA_ONES", "0"}, {"FA_NKC", "1"}};
  std::vector<std::string> sa_ops =
      dyn ? std::vector<std::string>{"s32[]", "s32[]", "s32[1]", bfSC, bfSC, bfSQ}
          : std::vector<std::string>{bfSC, bfSC, bfSQ};
  std::map<std::string, std::string> fa_prob = {
      {"DB_S", std::to_string(S)}, {"DB_H", std::to_string(H)},
      {"DB_BS", std::to_string(BS)}, {"DB_NS", std::to_string(NS)},
      {"FA_NAME", "attn_self"}, {"FA_SKV", std::to_string(S)}, {"FA_VOFF", std::to_string(2 * H)}};
  OverlayDefines(fa_t, LookupTuneEntry(db_ptr, "attn_self", tune_dev, sa_ops, {bfSC}, fa_prob, S, H));
  int64_t fa_bq = std::stoll(fa_t["FA_BQ"]), fa_bk = std::stoll(fa_t["FA_BK"]);
  int64_t fa_nq = DivCheck("FA_BQ", S, fa_bq), fa_nk = DivCheck("FA_BK", S, fa_bk);
  int64_t fa2_bq = 2048;

  std::vector<std::string> lead = dyn ? std::vector<std::string>{"s32[]"} : std::vector<std::string>{};
  auto with_lead = [&](std::vector<std::string> v) {
    v.insert(v.begin(), lead.begin(), lead.end());
    return v;
  };
  std::map<std::string, std::string> base_d = {
      {"DB_S", std::to_string(S)}, {"DB_H", std::to_string(H)},
      {"DB_BS", std::to_string(BS)}, {"DB_NS", std::to_string(NS)},
      {"FA_EXP2", fa_t["FA_EXP2"]}, {"FA_T", fa_t["FA_T"]},
      {"FA_ONES", fa_t["FA_ONES"]}, {"FA_NKC", fa_t["FA_NKC"]}};
  if (dyn) base_d["DB_DYN"] = "1";

  auto el_d = base_d;
  el_d["FA_BQ"] = std::to_string(fa_bq), el_d["FA_BK"] = std::to_string(fa_bk);
  el_d["FA_NQ"] = std::to_string(fa_nq), el_d["FA_NK"] = std::to_string(fa_nk);
  kb.modules["ln_mod"] = compile(blk_src, "ln_mod", with_lead({bfSC, f1C, f1C}), {bfSC}, el_d);
  kb.modules["qk_norm_rope"] = compile(blk_src, "qk_norm_rope",
                                       with_lead({bfSQ, bfSQ, f1C, f1C, bS128, bS128}), {bfSC, bfSC}, el_d);
  kb.modules["rms_norm"] = compile(blk_src, "rms_norm", with_lead({bfSC, f1C}), {bfSC}, el_d);

  if (kb.self_attn == "varlen") {
    int64_t vbq = (S >= 256 && S % 256 == 0) ? 256 : 128;
    std::map<std::string, std::string> vd = {
        {"VFA_CAP", std::to_string(S)}, {"VFA_H", std::to_string(H)},
        {"VFA_BQ", std::to_string(vbq)}, {"VFA_BK", std::to_string(vbq)},
        {"VFA_MAX_SEQS", std::to_string(MS)}, {"VFA_CAUSAL", opt.causal ? "1" : "0"},
        {"VFA_DYN", "0"}, {"VFA_EXP2", "1"}, {"VFA_ONES", "1"}};
    kb.modules["attn_self"] = compile(
        (fs::path(repo) / "engine/varlen_flash_attention_kernel.cpp").string(),
        "varlen_flash_attention",
        {"s32[" + std::to_string(MS + 1) + "]", "s32[1]", bfSC, bfSC, bfSC}, {bfSC}, vd);
  } else {
    auto sa_d = el_d;
    sa_d["FA_NAME"] = "attn_self", sa_d["FA_SKV"] = std::to_string(S), sa_d["FA_VOFF"] = std::to_string(2 * H);
    if (dyn) sa_d["FA_KV_DYN"] = "1";
    kb.modules["attn_self"] = compile(blk_src, "attn_self", sa_ops, {bfSC}, sa_d);
  }

  if (kb.dual_cross) {
    int64_t dbq = (S >= fa2_bq && S % fa2_bq == 0) ? fa2_bq : ((S >= 1024 && S % 1024 == 0) ? 1024 : 256);
    fa2_bq = dbq;
    std::string kv1 = "bf16[" + std::to_string(H) + "," + std::to_string(L) + ",128]";
    std::string kv2 = "bf16[" + std::to_string(H) + "," + std::to_string(L2) + ",128]";
    std::map<std::string, std::string> dd = {
        {"DCA_NAME", "attn_cross"}, {"DCA_S", std::to_string(S)}, {"DCA_H", std::to_string(H)},
        {"DCA_D", "128"}, {"DCA_BQ", std::to_string(dbq)},
        {"DCA_NQ", std::to_string(DivCheck("DCA_BQ", S, dbq))},
        {"DCA_L1", std::to_string(L)}, {"DCA_L2", std::to_string(L2)},
        {"DCA_VALID1", std::to_string(L)}, {"DCA_VALID2", std::to_string(L2)},
        {"DCA_EXP2", "1"}, {"DCA_ONES", "1"}, {"DCA_DYN", dyn ? "1" : "0"}};
    kb.modules["attn_cross"] = compile(
        (fs::path(repo) / "engine/dit_attention_aux_kernel.cpp").string(),
        "attn_cross", with_lead({bfSC, kv1, kv1, kv2, kv2}), {bfSC}, dd);
  } else {
    auto ac_d = base_d;
    ac_d["FA_NAME"] = "attn_cross", ac_d["FA_SKV"] = std::to_string(L);
    ac_d["FA_BQ"] = std::to_string(fa2_bq), ac_d["FA_BK"] = std::to_string(L);
    ac_d["FA_NQ"] = std::to_string(DivCheck("FA2_BQ", S, fa2_bq)), ac_d["FA_NK"] = "1";
    kb.modules["attn_cross"] = compile(blk_src, "attn_cross", with_lead({bfSC, bfLC, bfLC}), {bfSC}, ac_d);
  }

  auto build_blk_gemm = [&](const std::string& name, int64_t K, int64_t N, int epi,
                            std::map<std::string, std::string> t) {
    auto ops = with_lead({"bf16[" + std::to_string(S) + "," + std::to_string(K) + "]",
                          "s8[" + std::to_string(N) + "," + std::to_string(K) + "]",
                          "f32[1," + std::to_string(N) + "]", "bf16[256,256]",
                          "f32[1," + std::to_string(N) + "]"});
    if (epi == 2) {
      ops.push_back("bf16[" + std::to_string(S) + "," + std::to_string(N) + "]");
      ops.push_back("f32[1," + std::to_string(N) + "]");
    }
    std::vector<std::string> res = {"bf16[" + std::to_string(S) + "," + std::to_string(N) + "]"};
    std::map<std::string, std::string> prob = {
        {"TUDA_MAX_BLOCK_BYTES", "104857600"}, {"GM_M", std::to_string(S)},
        {"GM_K", std::to_string(K)}, {"GM_N", std::to_string(N)},
        {"GM_BIAS", "1"}, {"GM_EPI", std::to_string(epi)},
        {"GM_ROT", std::to_string(opt.rot)}};
    OverlayDefines(t, LookupTuneEntry(db_ptr, "w8a8_convrot_gemm", tune_dev, ops, res, prob));
    int64_t bm = std::stoll(t["GM_BM"]), bn = std::stoll(t["GM_BN"]);
    std::map<std::string, std::string> gd = {
        {"TUDA_MAX_BLOCK_BYTES", "104857600"}, {"GM_NAME", name},
        {"GM_DYN", dyn ? "1" : "0"}, {"GM_M", std::to_string(S)},
        {"GM_K", std::to_string(K)}, {"GM_N", std::to_string(N)},
        {"GM_BIAS", "1"}, {"GM_EPI", std::to_string(epi)},
        {"GM_ROT", std::to_string(opt.rot)}, {"GM_BM", std::to_string(bm)},
        {"GM_BN", std::to_string(bn)}, {"GM_NM", std::to_string(DivCheck(name + ".BM", S, bm))},
        {"GM_NN", std::to_string(DivCheck(name + ".BN", N, bn))},
        {"GM_KC", t["GM_KC"]}, {"GM_NBUF", t["GM_NBUF"]}};
    kb.modules[name] = compile(gemm_src, name, ops, res, gd);
    return tile(name, "GM_BM", bm);
  };
  auto gq_t = dev == "v6e"
                  ? std::map<std::string, std::string>{{"GM_BM", "2048"}, {"GM_BN", "512"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "2"}}
                  : std::map<std::string, std::string>{{"GM_BM", "1024"}, {"GM_BN", "1024"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "0"}};
  auto go_t = dev == "v6e"
                  ? std::map<std::string, std::string>{{"GM_BM", "2048"}, {"GM_BN", "512"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "2"}}
                  : std::map<std::string, std::string>{{"GM_BM", "1024"}, {"GM_BN", "512"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "3"}};
  auto g1_t = dev == "v6e"
                  ? std::map<std::string, std::string>{{"GM_BM", "2048"}, {"GM_BN", "512"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "3"}}
                  : std::map<std::string, std::string>{{"GM_BM", "1024"}, {"GM_BN", "1024"}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "0"}};
  auto g2_t = dev == "v6e"
                  ? std::map<std::string, std::string>{{"GM_BM", "512"}, {"GM_BN", "512"}, {"GM_KC", std::to_string(F)}, {"GM_NBUF", F == 12288 ? "4" : "3"}}
                  : std::map<std::string, std::string>{{"GM_BM", "512"}, {"GM_BN", "256"}, {"GM_KC", std::to_string(F)}, {"GM_NBUF", "2"}};

  int64_t gq_bm = build_blk_gemm("gemm_qkv", C, Q, 0, gq_t);
  int64_t go_bm = build_blk_gemm("gemm_o", C, C, 2, go_t);
  build_blk_gemm("gemm_q2", C, C, 0, go_t);
  build_blk_gemm("gemm_o2", C, C, 2, go_t);
  int64_t g1_bm = build_blk_gemm("gemm_ff1", C, F, 1, g1_t);
  int64_t g2_bm = build_blk_gemm("gemm_ff2", F, C, 2, g2_t);
  if (kb.fuse_q2_rms) {
    int64_t bm = std::stoll(go_t["GM_BM"]), bn = std::stoll(go_t["GM_BN"]);
    std::map<std::string, std::string> qd = {
        {"TUDA_MAX_BLOCK_BYTES", "104857600"}, {"GM_NAME", "gemm_q2_unused"},
        {"GM_Q2_RMS", "1"}, {"GM_DYN", dyn ? "1" : "0"},
        {"GM_M", std::to_string(S)}, {"GM_K", std::to_string(C)}, {"GM_N", std::to_string(C)},
        {"GM_BM", std::to_string(bm)}, {"GM_BN", std::to_string(bn)},
        {"GM_NM", std::to_string(DivCheck("gemm_q2_rms.BM", S, bm))},
        {"GM_NN", std::to_string(DivCheck("gemm_q2_rms.BN", C, bn))},
        {"GM_KC", go_t["GM_KC"]}, {"GM_NBUF", go_t["GM_NBUF"]},
        {"GM_BIAS", "1"}, {"GM_EPI", "0"}, {"GM_ROT", std::to_string(opt.rot)}};
    kb.modules["gemm_q2_rms"] = compile(
        gemm_src, "gemm_q2_rms",
        with_lead({bfSC, "s8[" + std::to_string(C) + "," + std::to_string(C) + "]", f1C,
                   "bf16[256,256]", f1C, f1C}),
        {bfSC}, qd);
  }
  if (opt.model == "wan") {
    auto gp_t = dev == "v6e"
                    ? std::map<std::string, std::string>{{"GM_BM", "2048"}, {"GM_BN", "1024"}, {"GM_KC", std::to_string(P)}, {"GM_NBUF", "0"}}
                    : std::map<std::string, std::string>{{"GM_BM", "1024"}, {"GM_BN", "1024"}, {"GM_KC", std::to_string(P)}, {"GM_NBUF", "0"}};
    auto gh_t = dev == "v6e"
                    ? std::map<std::string, std::string>{{"GM_BM", "2048"}, {"GM_BN", std::to_string(P)}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "0"}}
                    : std::map<std::string, std::string>{{"GM_BM", "1024"}, {"GM_BN", std::to_string(P)}, {"GM_KC", std::to_string(C)}, {"GM_NBUF", "0"}};
    build_blk_gemm("gemm_patch", P, C, 0, gp_t);
    build_blk_gemm("gemm_head", C, P, 0, gh_t);
  }
  fa_bq = tile("attn_self", "FA_BQ", fa_bq);
  fa_bk = tile("attn_self", "FA_BK", fa_bk);
  fa2_bq = tile("attn_cross", kb.dual_cross ? "DCA_BQ" : "FA_BQ", fa2_bq);
  kb.rows = {{"gq2", tile(kb.fuse_q2_rms ? "gemm_q2_rms" : "gemm_q2", "GM_BM", go_bm)},
             {"go2", tile("gemm_o2", "GM_BM", go_bm)}, {"ln", BS}, {"fa_q", fa_bq}, {"fa_kv", fa_bk}, {"fa2_q", fa2_bq},
             {"gqkv", gq_bm}, {"go", go_bm}, {"gff1", g1_bm}, {"gff2", g2_bm}};
  return kb;
}

Value SiluBf16(Graph& g, const Value& x_bf16) {
  Value xf = g.Convert(x_bf16, "f32");
  return g.Convert(g.Multiply(xf, g.Logistic(xf)), "bf16");
}

struct BuiltGraph {
  std::string mlir;
  std::vector<std::string> input_types;
  int donated_input_idx = -1;
};

BuiltGraph BuildZImageDenoise(const KernelBundle& kb, int layers, int refiners, int64_t t_hidden) {
  auto ge_sig = kb.Sig("gemm_embed");
  auto rm_sig = kb.Sig("rms_mod");
  auto mr_sig = kb.Sig("merge_rows");
  auto qk_sig = kb.Sig("qk_headnorm_rope");
  auto gq_sig = kb.Sig("gemm_qkv");
  auto gh_sig = kb.Sig("gemm_head");
  auto gf_sig = kb.Sig("gemm_ff13");
  auto go_sig = kb.Sig(kb.fuse_res ? "gemm_o_res_mod" : "gemm_o");
  auto g2_sig = kb.Sig(kb.fuse_res ? "gemm_ff2_res_mod" : "gemm_ff2");

  const int64_t S = tuda::runtime::ParseMlirTensorType(ge_sig.operand_types[1]).dims[0];
  const int64_t C = tuda::runtime::ParseMlirTensorType(rm_sig.operand_types[1]).dims[1];
  const int64_t L = int64_t(refiners + layers);

  Graph g("zimage_denoise_step");
  Value n = g.Input("s32", {});
  Value n_img = g.Input("s32", {});
  Value t = g.Input("f32", {});
  Value step_delta = g.Input("f32", {});
  Value latent_f32 = g.Input("f32", {S, kPatchCols});

  auto in = [&](const tuda::runtime::CustomCallOp& sig, size_t i) {
    return g.InputMlirType(sig.operand_types[1 + i]);
  };
  Value cap = in(mr_sig, 2);
  Value cos_t = in(qk_sig, 4);
  Value sin_t = in(qk_sig, 5);
  Value had = in(gq_sig, 3);
  Value we = in(ge_sig, 1), se = in(ge_sig, 2), be = in(ge_sig, 4);
  Value wh = in(gh_sig, 1), sh = in(gh_sig, 2), bh = in(gh_sig, 4);
  Value b_final = in(rm_sig, 1);

  Value t_mlp0_w = g.Input("bf16", {t_hidden, kAdalnDim});
  Value t_mlp0_b = g.Input("bf16", {t_hidden});
  Value t_mlp2_w = g.Input("bf16", {kAdalnDim, t_hidden});
  Value t_mlp2_b = g.Input("bf16", {kAdalnDim});
  Value mod_w = g.Input("bf16", {L, 4 * C, kAdalnDim});
  Value mod_b = g.Input("bf16", {L, 4 * C});
  Value norms = g.Input("f32", {L, 4, C});
  Value final_mod_w = g.Input("bf16", {C, kAdalnDim});
  Value final_mod_b = g.Input("bf16", {C});

  struct LW { Value qn, kn, wqkv, sqkv, wo, so, w13, s13, w2, s2; };
  std::vector<LW> ls;
  ls.reserve(size_t(L));
  for (int64_t l = 0; l < L; ++l) {
    ls.push_back({in(qk_sig, 2), in(qk_sig, 3), in(gq_sig, 1), in(gq_sig, 2),
                  in(go_sig, 1), in(go_sig, 2), in(gf_sig, 1), in(gf_sig, 2),
                  in(g2_sig, 1), in(g2_sig, 2)});
  }

  const int64_t half = kAdalnDim / 2;
  const size_t nHalf = size_t(half);
  std::vector<float> freqs(nHalf);
  for (int64_t i = 0; i < half; ++i)
    freqs[size_t(i)] = float(std::exp(-std::log(10000.0) * double(i) / double(half)));
  Value t_scaled = g.Multiply(t, g.FloatConstant(1000.0f));
  Value ang = g.Multiply(g.BroadcastInDim(t_scaled, {half}, {}), g.FloatConstant1D(freqs));
  Value emb = g.Reshape(g.Convert(g.Concatenate({g.Cosine(ang), g.Sine(ang)}, 0), "bf16"),
                        {1, kAdalnDim});
  Value h0_f = g.Add(g.DotGeneral(emb, t_mlp0_w, {}, {}, {1}, {1}, "f32"),
                     g.BroadcastInDim(g.Convert(t_mlp0_b, "f32"), {1, t_hidden}, {1}));
  Value h0 = SiluBf16(g, g.Convert(h0_f, "bf16"));
  Value adaln_2d = g.Convert(
      g.Add(g.DotGeneral(h0, t_mlp2_w, {}, {}, {1}, {1}, "f32"),
            g.BroadcastInDim(g.Convert(t_mlp2_b, "f32"), {1, kAdalnDim}, {1})),
      "bf16");
  Value adaln = g.Reshape(adaln_2d, {kAdalnDim});
  Value mod_bf = g.Convert(
      g.Add(g.DotGeneral(mod_w, adaln, {}, {}, {2}, {0}, "f32"), g.Convert(mod_b, "f32")),
      "bf16");
  Value one_bf = g.BroadcastInDim(g.Convert(g.FloatConstant(1.0f), "bf16"), {1, C}, {});

  const size_t nL = size_t(L);
  std::vector<Value> a1(nL), gw1(nL), a2(nL), gw2(nL);
  for (int64_t l = 0; l < L; ++l) {
    Value s_msa = g.Slice(mod_bf, {l, 0}, {l + 1, C});
    Value g_msa = g.Slice(mod_bf, {l, C}, {l + 1, 2 * C});
    Value s_mlp = g.Slice(mod_bf, {l, 2 * C}, {l + 1, 3 * C});
    Value g_mlp = g.Slice(mod_bf, {l, 3 * C}, {l + 1, 4 * C});
    Value n0 = g.Reshape(g.Slice(norms, {l, 0, 0}, {l + 1, 1, C}), {1, C});
    Value n1 = g.Reshape(g.Slice(norms, {l, 1, 0}, {l + 1, 2, C}), {1, C});
    Value n2 = g.Reshape(g.Slice(norms, {l, 2, 0}, {l + 1, 3, C}), {1, C});
    Value n3 = g.Reshape(g.Slice(norms, {l, 3, 0}, {l + 1, 4, C}), {1, C});
    a1[size_t(l)] = g.Multiply(n0, g.Convert(g.Add(one_bf, s_msa), "f32"));
    gw1[size_t(l)] = g.Multiply(g.Convert(g.Tanh(g_msa), "f32"), n1);
    a2[size_t(l)] = g.Multiply(n2, g.Convert(g.Add(one_bf, s_mlp), "f32"));
    gw2[size_t(l)] = g.Multiply(g.Convert(g.Tanh(g_mlp), "f32"), n3);
  }
  Value fl_bf = g.Convert(
      g.Add(g.DotGeneral(SiluBf16(g, adaln_2d), final_mod_w, {}, {}, {1}, {1}, "f32"),
            g.BroadcastInDim(g.Convert(final_mod_b, "f32"), {1, C}, {1})),
      "bf16");
  Value a_final = g.Convert(g.Add(one_bf, fl_bf), "f32");

  auto make_ext = [&](const Value& cnt) {
    return std::tuple{
        g.CeilDiv(cnt, kb.Row("ew", 256)), g.CeilDiv(cnt, kb.Row("fa_q", 2304)),
        g.CeilDiv(cnt, kb.Row("fa_kv", 1536)), g.Reshape(cnt, {1}),
        g.CeilDiv(cnt, kb.Row("qkv", 1152)), g.CeilDiv(cnt, kb.Row("o", 1152)),
        g.CeilDiv(cnt, kb.Row("ff13", 1152)), g.CeilDiv(cnt, kb.Row("ff2", 512))};
  };
  auto ei = make_ext(n_img), ea = make_ext(n);
  Value latent_bf = g.Convert(latent_f32, "bf16");
  Value x = g.Call(kb.Get("gemm_embed"),
                   {g.CeilDiv(n_img, kb.Row("embed", 1152)), latent_bf, we, se, had, be})[0];
  Value m;
  for (int64_t l = 0; l < L; ++l) {
    const LW& W = ls[size_t(l)];
    const auto& [ew, fa_q, fa_kv, len1, e_qkv, e_o, e_ff13, e_ff2] = l < refiners ? ei : ea;
    if (l == refiners) x = g.Call(kb.Get("merge_rows"), {std::get<0>(ea), g.Reshape(n_img, {1}), x, cap})[0];
    if (l == 0 || l == refiners) m = g.Call(kb.Get("rms_mod"), {ew, x, a1[size_t(l)]})[0];
    Value qkv = g.Call(kb.Get("gemm_qkv"), {e_qkv, m, W.wqkv, W.sqkv, had})[0];
    auto qk = g.Call(kb.Get("qk_headnorm_rope"), {ew, qkv, qkv, W.qn, W.kn, cos_t, sin_t});
    Value att = g.Call(kb.Get("attn"), {fa_q, fa_kv, len1, qk[0], qk[1], qkv})[0];
    bool last = l == refiners - 1 || l == L - 1;
    if (kb.fuse_res) {
      auto om = g.Call(kb.Get("gemm_o_res_mod"), {e_o, att, W.wo, W.so, had, x, gw1[size_t(l)], a2[size_t(l)]});
      Value h = g.Call(kb.Get("gemm_ff13"), {e_ff13, om[1], W.w13, W.s13, had})[0];
      if (last) {
        x = g.Call(kb.Get("gemm_ff2_res"), {e_ff2, h, W.w2, W.s2, had, om[0], gw2[size_t(l)]})[0];
      } else {
        auto fm = g.Call(kb.Get("gemm_ff2_res_mod"),
                         {e_ff2, h, W.w2, W.s2, had, om[0], gw2[size_t(l)], a1[size_t(l + 1)]});
        x = fm[0], m = fm[1];
      }
    } else {
      Value o = g.Call(kb.Get("gemm_o"), {e_o, att, W.wo, W.so, had})[0];
      auto rm = g.Call(kb.Get("res_norm_mod"), {ew, x, o, gw1[size_t(l)], a2[size_t(l)]});
      Value h = g.Call(kb.Get("gemm_ff13"), {e_ff13, rm[1], W.w13, W.s13, had})[0];
      Value f = g.Call(kb.Get("gemm_ff2"), {e_ff2, h, W.w2, W.s2, had})[0];
      if (last) {
        x = g.Call(kb.Get("res_norm"), {ew, rm[0], f, gw2[size_t(l)]})[0];
      } else {
        auto rm2 = g.Call(kb.Get("res_norm_mod"), {ew, rm[0], f, gw2[size_t(l)], a1[size_t(l + 1)]});
        x = rm2[0], m = rm2[1];
      }
    }
  }
  Value mf = g.Call(kb.Get("ln_mod"), {std::get<0>(ei), x, a_final, b_final})[0];
  Value out_bf = g.Call(kb.Get("gemm_head"),
                        {g.CeilDiv(n_img, kb.Row("head", 1152)), mf, wh, sh, had, bh})[0];
  Value out_valid = g.Convert(g.Slice(out_bf, {0, 0}, {S, 64}), "f32");
  Value out_pad = g.BroadcastInDim(g.FloatConstant(0.0f), {S, kPatchCols - 64}, {});
  Value out_f32 = g.Concatenate({out_valid, out_pad}, 1);
  Value next_lat = g.Add(latent_f32,
                         g.Multiply(g.BroadcastInDim(step_delta, {S, kPatchCols}, {}),
                                    g.Negate(out_f32)));
  g.Output(next_lat, latent_f32);
  BuiltGraph bg;
  bg.mlir = g.ToStableHlo();
  for (const auto& iv : g.inputs()) bg.input_types.push_back(iv.type);
  bg.donated_input_idx = 4;
  return bg;
}

BuiltGraph BuildZImageStep(const KernelBundle& kb, int layers, int refiners) {
  auto ge_sig = kb.Sig("gemm_embed");
  auto rm_sig = kb.Sig("rms_mod");
  auto mr_sig = kb.Sig("merge_rows");
  auto qk_sig = kb.Sig("qk_headnorm_rope");
  auto gq_sig = kb.Sig("gemm_qkv");
  auto gh_sig = kb.Sig("gemm_head");
  auto gf_sig = kb.Sig("gemm_ff13");
  auto go_sig = kb.Sig(kb.fuse_res ? "gemm_o_res_mod" : "gemm_o");
  auto g2_sig = kb.Sig(kb.fuse_res ? "gemm_ff2_res_mod" : "gemm_ff2");
  Graph g("zimage_step");
  Value n = g.Input("s32", {}), n_img = g.Input("s32", {});
  auto in = [&](const tuda::runtime::CustomCallOp& sig, size_t i) {
    return g.InputMlirType(sig.operand_types[1 + i]);
  };
  Value latent = in(ge_sig, 0), cap = in(mr_sig, 2);
  Value cos_t = in(qk_sig, 4), sin_t = in(qk_sig, 5), had = in(gq_sig, 3);
  Value we = in(ge_sig, 1), se = in(ge_sig, 2), be = in(ge_sig, 4);
  Value wh = in(gh_sig, 1), sh = in(gh_sig, 2), bh = in(gh_sig, 4);
  Value a_final = in(rm_sig, 1), b_final = in(rm_sig, 1);
  struct LW { Value a1, gw1, a2, gw2, qn, kn, wqkv, sqkv, wo, so, w13, s13, w2, s2; };
  std::vector<LW> ls;
  for (int l = 0; l < refiners + layers; ++l) {
    ls.push_back({in(rm_sig, 1), in(rm_sig, 1), in(rm_sig, 1), in(rm_sig, 1),
                  in(qk_sig, 2), in(qk_sig, 3), in(gq_sig, 1), in(gq_sig, 2),
                  in(go_sig, 1), in(go_sig, 2), in(gf_sig, 1), in(gf_sig, 2),
                  in(g2_sig, 1), in(g2_sig, 2)});
  }
  auto make_ext = [&](const Value& cnt) {
    return std::tuple{
        g.CeilDiv(cnt, kb.Row("ew", 256)), g.CeilDiv(cnt, kb.Row("fa_q", 2304)),
        g.CeilDiv(cnt, kb.Row("fa_kv", 1536)), g.Reshape(cnt, {1}),
        g.CeilDiv(cnt, kb.Row("qkv", 1152)), g.CeilDiv(cnt, kb.Row("o", 1152)),
        g.CeilDiv(cnt, kb.Row("ff13", 1152)), g.CeilDiv(cnt, kb.Row("ff2", 512))};
  };
  auto ei = make_ext(n_img), ea = make_ext(n);
  Value x = g.Call(kb.Get("gemm_embed"),
                   {g.CeilDiv(n_img, kb.Row("embed", 1152)), latent, we, se, had, be})[0];
  Value m;
  for (int l = 0; l < refiners + layers; ++l) {
    const LW& L = ls[size_t(l)];
    const auto& [ew, fa_q, fa_kv, len1, e_qkv, e_o, e_ff13, e_ff2] = l < refiners ? ei : ea;
    if (l == refiners) x = g.Call(kb.Get("merge_rows"), {std::get<0>(ea), g.Reshape(n_img, {1}), x, cap})[0];
    if (l == 0 || l == refiners) m = g.Call(kb.Get("rms_mod"), {ew, x, L.a1})[0];
    Value qkv = g.Call(kb.Get("gemm_qkv"), {e_qkv, m, L.wqkv, L.sqkv, had})[0];
    auto qk = g.Call(kb.Get("qk_headnorm_rope"), {ew, qkv, qkv, L.qn, L.kn, cos_t, sin_t});
    Value att = g.Call(kb.Get("attn"), {fa_q, fa_kv, len1, qk[0], qk[1], qkv})[0];
    bool last = l == refiners - 1 || l == refiners + layers - 1;
    if (kb.fuse_res) {
      auto om = g.Call(kb.Get("gemm_o_res_mod"), {e_o, att, L.wo, L.so, had, x, L.gw1, L.a2});
      Value h = g.Call(kb.Get("gemm_ff13"), {e_ff13, om[1], L.w13, L.s13, had})[0];
      if (last) x = g.Call(kb.Get("gemm_ff2_res"), {e_ff2, h, L.w2, L.s2, had, om[0], L.gw2})[0];
      else {
        auto fm = g.Call(kb.Get("gemm_ff2_res_mod"),
                         {e_ff2, h, L.w2, L.s2, had, om[0], L.gw2, ls[size_t(l + 1)].a1});
        x = fm[0], m = fm[1];
      }
    } else {
      Value o = g.Call(kb.Get("gemm_o"), {e_o, att, L.wo, L.so, had})[0];
      auto rm = g.Call(kb.Get("res_norm_mod"), {ew, x, o, L.gw1, L.a2});
      Value h = g.Call(kb.Get("gemm_ff13"), {e_ff13, rm[1], L.w13, L.s13, had})[0];
      Value f = g.Call(kb.Get("gemm_ff2"), {e_ff2, h, L.w2, L.s2, had})[0];
      if (last) x = g.Call(kb.Get("res_norm"), {ew, rm[0], f, L.gw2})[0];
      else {
        auto rm2 = g.Call(kb.Get("res_norm_mod"), {ew, rm[0], f, L.gw2, ls[size_t(l + 1)].a1});
        x = rm2[0], m = rm2[1];
      }
    }
  }
  Value mf = g.Call(kb.Get("ln_mod"), {std::get<0>(ei), x, a_final, b_final})[0];
  g.Output(g.Call(kb.Get("gemm_head"),
                  {g.CeilDiv(n_img, kb.Row("head", 1152)), mf, wh, sh, had, bh})[0]);
  BuiltGraph bg;
  bg.mlir = g.ToStableHlo();
  for (const auto& iv : g.inputs()) bg.input_types.push_back(iv.type);
  return bg;
}

const std::string& AttnModule(const EngineOptions& opt, const KernelBundle& kb) {
  if (kb.modules.size() == 1) return kb.modules.begin()->second;
  return kb.Get(opt.attn_kind == "dense" ? "flash_attention_dit"
                : (opt.attn_kind == "int8" || opt.attn_kind == "int8_pv") ? "int8_flash_attention"
                : opt.attn_kind == "varlen" ? "varlen_flash_attention"
                : opt.attn_kind == "routed" ? "routed_flash_attention"
                : opt.attn_kind == "nabla" ? "nabla_flash_attention"
                : opt.attn_kind == "dual-cross" ? "dual_cross_attention"
                : opt.attn_kind == "rope-half" ? "rope_half"
                : opt.attn_kind);
}

// Chains and output checks feed Q <- attention(Q, K, V) back into itself.
void RequireDenseChain(const tuda::runtime::CustomCallOp& sig) {
  if (sig.result_types.size() != 1 ||
      sig.operand_types != std::vector<std::string>(3, sig.result_types.front()))
    throw std::invalid_argument("dense dispatch benchmark needs matching Q/K/V and output shapes");
  auto type = tuda::runtime::ParseMlirTensorType(sig.result_types.front());
  if (type.elem != "bf16" || type.dims.size() != 4 || type.dims.back() != 128)
    throw std::invalid_argument("expected dense bf16[B,H,S,128] inputs");
}

BuiltGraph BuildAttnGraph(const EngineOptions& opt, const KernelBundle& kb) {
  const std::string& kmod = AttnModule(opt, kb);
  auto sig = tuda::runtime::ParseCustomCall(kmod);
  if (opt.graph_calls > 1 || opt.host_calls > 1 || opt.check_output) RequireDenseChain(sig);
  std::string gname = "attn_" + opt.attn_kind;
  std::replace(gname.begin(), gname.end(), '-', '_');
  Graph g(gname);
  std::vector<Value> args;
  args.reserve(sig.operand_types.size());
  for (const auto& ty : sig.operand_types) args.push_back(g.InputMlirType(ty));
  auto outs = g.Call(kmod, args);
  // A true dependency, not K identical calls that XLA could CSE or discard.
  for (int i = 1; i < opt.graph_calls; ++i) {
    args[0] = outs[0];
    outs = g.Call(kmod, args);
  }
  for (const auto& r : outs) g.Output(r);
  BuiltGraph bg;
  bg.mlir = g.ToStableHlo();
  for (const auto& iv : g.inputs()) bg.input_types.push_back(iv.type);
  return bg;
}

BuiltGraph BuildDitBlock(const KernelBundle& kb) {
  auto ln_s = kb.Sig("ln_mod"), ac_s = kb.Sig("attn_cross"), qk_s = kb.Sig("qk_norm_rope");
  auto gq_s = kb.Sig("gemm_qkv"), go_s = kb.Sig("gemm_o"), gq2_s = kb.Sig("gemm_q2");
  auto go2_s = kb.Sig("gemm_o2"), g1_s = kb.Sig("gemm_ff1"), g2_s = kb.Sig("gemm_ff2");
  const size_t D = kb.dyn ? 1 : 0;
  const bool is_varlen = (kb.self_attn == "varlen");
  auto x_ty = tuda::runtime::ParseMlirTensorType(ln_s.operand_types[D + 0]);
  const int64_t S = x_ty.dims[0], C = x_ty.dims[1];

  Graph g(kb.dyn ? "dit_block_dyn" : "dit_block");
  Value n, cu_seqlens, num_seqs;
  if (kb.dyn) n = g.Input("s32", {});
  if (is_varlen) {
    auto sa_s = kb.Sig("attn_self");
    cu_seqlens = g.InputMlirType(sa_s.operand_types[0]);
    num_seqs = g.InputMlirType(sa_s.operand_types[1]);
  }
  Value x = g.InputMlirType(ln_s.operand_types[D + 0]);
  Value k_text = g.InputMlirType(ac_s.operand_types[D + 1]);
  Value v_text = g.InputMlirType(ac_s.operand_types[D + 2]);
  Value k_img, v_img;
  if (kb.dual_cross) {
    k_img = g.InputMlirType(ac_s.operand_types[D + 3]);
    v_img = g.InputMlirType(ac_s.operand_types[D + 4]);
  }
  auto vec = [&] { return g.InputMlirType(ln_s.operand_types[D + 1]); };
  Value shift1 = vec(), a1 = vec(), gate1 = vec(), n2_w = vec(), n2_b = vec();
  Value shift3 = vec(), a3 = vec(), gate3 = vec(), ones = vec();
  Value cos_t = g.InputMlirType(qk_s.operand_types[D + 4]);
  Value sin_t = g.InputMlirType(qk_s.operand_types[D + 5]);
  Value had = g.InputMlirType(gq_s.operand_types[D + 3]);
  auto w_in = [&](const tuda::runtime::CustomCallOp& s, size_t i) {
    return g.InputMlirType(s.operand_types[D + i]);
  };
  Value wqkv = w_in(gq_s, 1), sqkv = w_in(gq_s, 2), bqkv = w_in(gq_s, 4);
  Value nq = vec(), nk = vec();
  Value wo = w_in(go_s, 1), so = w_in(go_s, 2), bo = w_in(go_s, 4);
  Value wq2 = w_in(gq2_s, 1), sq2 = w_in(gq2_s, 2), bq2 = w_in(gq2_s, 4);
  Value nq2 = vec();
  Value wo2 = w_in(go2_s, 1), so2 = w_in(go2_s, 2), bo2 = w_in(go2_s, 4);
  Value w1 = w_in(g1_s, 1), s1 = w_in(g1_s, 2), b1 = w_in(g1_s, 4);
  Value w2 = w_in(g2_s, 1), s2 = w_in(g2_s, 2), b2 = w_in(g2_s, 4);

  auto call_k = [&](const std::string& name, const std::vector<Value>& lead,
                    std::vector<Value> args) {
    if (kb.dyn) args.insert(args.begin(), lead.begin(), lead.end());
    return g.Call(kb.Get(name), args);
  };
  Value e_ln, e_qkv, e_o, e_gq2, e_o2, e_ff1, e_ff2, e_q, e_kv, e_q2, n1;
  if (kb.dyn) {
    e_ln = g.CeilDiv(n, kb.Row("ln", 256));
    e_qkv = g.CeilDiv(n, kb.Row("gqkv", 1024));
    const auto go = kb.Row("go", 1024);
    e_o = g.CeilDiv(n, go);
    e_gq2 = kb.Row("gq2", go) == go ? e_o : g.CeilDiv(n, kb.Row("gq2"));
    e_o2 = kb.Row("go2", go) == go ? e_o : g.CeilDiv(n, kb.Row("go2"));
    e_ff1 = g.CeilDiv(n, kb.Row("gff1", 1024));
    e_ff2 = g.CeilDiv(n, kb.Row("gff2", 512));
    e_q = g.CeilDiv(n, kb.Row("fa_q", 2048));
    e_kv = g.CeilDiv(n, kb.Row("fa_kv", 1024));
    e_q2 = g.CeilDiv(n, kb.Row("fa2_q", 2048));
    n1 = g.Reshape(n, {1});
  }
  Value m1 = call_k("ln_mod", {e_ln}, {x, a1, shift1})[0];
  Value qkv = call_k("gemm_qkv", {e_qkv}, {m1, wqkv, sqkv, had, bqkv})[0];
  auto qk = call_k("qk_norm_rope", {e_ln}, {qkv, qkv, nq, nk, cos_t, sin_t});
  Value att;
  if (is_varlen) {
    Value v_self = g.Slice(qkv, {0, 2 * C}, {S, 3 * C});
    att = g.Call(kb.Get("attn_self"), {cu_seqlens, num_seqs, qk[0], qk[1], v_self})[0];
  } else {
    att = kb.dyn ? g.Call(kb.Get("attn_self"), {e_q, e_kv, n1, qk[0], qk[1], qkv})[0]
                 : g.Call(kb.Get("attn_self"), {qk[0], qk[1], qkv})[0];
  }
  Value h1 = call_k("gemm_o", {e_o}, {att, wo, so, had, bo, x, gate1})[0];
  Value n2 = call_k("ln_mod", {e_ln}, {h1, n2_w, n2_b})[0];
  Value q2;
  if (kb.fuse_q2_rms) {
    q2 = call_k("gemm_q2_rms", {e_gq2}, {n2, wq2, sq2, had, bq2, nq2})[0];
  } else {
    Value q2_raw = call_k("gemm_q2", {e_gq2}, {n2, wq2, sq2, had, bq2})[0];
    q2 = call_k("rms_norm", {e_ln}, {q2_raw, nq2})[0];
  }
  Value att2 = kb.dual_cross
                   ? call_k("attn_cross", {e_q2}, {q2, k_text, v_text, k_img, v_img})[0]
                   : call_k("attn_cross", {e_q2}, {q2, k_text, v_text})[0];
  Value h2 = call_k("gemm_o2", {e_o2}, {att2, wo2, so2, had, bo2, h1, ones})[0];
  Value m3 = call_k("ln_mod", {e_ln}, {h2, a3, shift3})[0];
  Value u = call_k("gemm_ff1", {e_ff1}, {m3, w1, s1, had, b1})[0];
  g.Output(call_k("gemm_ff2", {e_ff2}, {u, w2, s2, had, b2, h2, gate3})[0]);
  BuiltGraph bg;
  bg.mlir = g.ToStableHlo();
  for (const auto& iv : g.inputs()) bg.input_types.push_back(iv.type);
  return bg;
}

// The H3 block stack with one stage per block and one weight unit per layer.
// Inputs: n, the attention inputs (varlen: cu_seqlens, num_seqs; routed:
// protected_kv, kv_ratio), x, adaln_in, mod_idx, cos, sin, had. The program
// refers to `kb`, which must outlive it.
plan::Program BuildH3Program(const KernelBundle& kb, int layers, int64_t time_dim) {
  auto rm_s = kb.Sig("h3_rms_mod");
  auto qk_s = kb.Sig("h3_qk_norm_rope");
  auto sa_s = kb.Sig("attn_self");
  auto gq_s = kb.Sig("gemm_qkv");
  auto go_s = kb.Sig("gemm_o");
  auto gf_s = kb.Sig("gemm_ff13");
  auto g2_s = kb.Sig("gemm_ff2");
  auto x_ty = tuda::runtime::ParseMlirTensorType(rm_s.operand_types[1]);
  const int64_t S = x_ty.dims[0], C = x_ty.dims[1];
  const int64_t mod_rows = tuda::runtime::ParseMlirTensorType(rm_s.operand_types[4]).dims[0];
  if (mod_rows <= 0 || mod_rows % 3 != 0)
    throw std::runtime_error("h3: mod_rows must be a positive multiple of 3");
  const int64_t t_buckets = mod_rows / 3;
  const int64_t A = tuda::runtime::ParseMlirTensorType(qk_s.result_types[0]).dims[1];
  const int64_t H = A / 128;
  const bool is_varlen = (kb.self_attn == "varlen");
  const bool is_routed = (kb.self_attn == "routed");

  int64_t rfa_bq = 0, rfa_bk = 0, rfa_nk = 0;
  if (is_routed) {
    rfa_bq = tuda::runtime::ParseMlirTensorType(sa_s.operand_types[3]).dims[2];
    rfa_bk = tuda::runtime::ParseMlirTensorType(sa_s.operand_types[4]).dims[2];
    rfa_nk = S / rfa_bk;
  }

  auto emit_block = [=, &kb](Graph& g, const std::vector<Value>& in) -> std::vector<Value> {
    size_t next = 0;
    auto take = [&] { return in.at(next++); };
    Value n = take();
    Value cu_seqlens, num_seqs;
    Value protected_kv, kv_ratio;
    if (is_varlen) {
      cu_seqlens = take();
      num_seqs = take();
    } else if (is_routed) {
      protected_kv = take();
      kv_ratio = take();
    }
    Value x = take(), adaln_in = take(), mod_idx_1d = take();
    Value cos_t = take(), sin_t = take(), had = take();
    struct H3LW {
      Value norm1_w, norm2_w, adaln_w, adaln_b, qn, kn;
      Value wqkv, sqkv, wo, so, w13, s13, w2, s2;
    };
    // Braced initializers evaluate left to right.
    const H3LW W{take(), take(), take(), take(), take(), take(), take(),
                 take(), take(), take(), take(), take(), take(), take()};

    // Graph reuses equal ops, so later blocks of a group share these.
    Value mod_idx = g.BroadcastInDim(mod_idx_1d, {S, 128}, {0});
    Value e_ew = g.CeilDiv(n, kb.Row("ew", 256));
    Value e_qkv = g.CeilDiv(n, kb.Row("qkv", 512));
    Value e_o = g.CeilDiv(n, kb.Row("o", 512));
    Value e_ff13 = g.CeilDiv(n, kb.Row("ff13", 512));
    Value e_ff2 = g.CeilDiv(n, kb.Row("ff2", 512));
    Value e_q, e_kv, n1;
    if (!is_varlen && !is_routed) {
      e_q = g.CeilDiv(n, kb.Row("fa_q", 1024));
      e_kv = g.CeilDiv(n, kb.Row("fa_kv", 1024));
      n1 = g.Reshape(n, {1});
    }

    Value proj = g.Add(g.DotGeneral(adaln_in, W.adaln_w, {}, {}, {1}, {1}, "f32"),
                       g.BroadcastInDim(W.adaln_b, {t_buckets, 18 * C}, {1}));
    Value proj3 = g.Reshape(proj, {mod_rows, 6, C});
    auto mslice = [&](int64_t slot) { return g.Slice(proj3, {0, slot, 0}, {mod_rows, slot + 1, C}); };
    Value shift_msa = mslice(0), scale_msa = mslice(1), gate_msa = mslice(2);
    Value shift_mlp = mslice(3), scale_mlp = mslice(4), gate_mlp = mslice(5);

    Value m1 = g.Call(kb.Get("h3_rms_mod"), {e_ew, x, mod_idx, W.norm1_w, scale_msa, shift_msa})[0];
    Value qkv = g.Call(kb.Get("gemm_qkv"), {e_qkv, m1, W.wqkv, W.sqkv, had})[0];
    auto qk = g.Call(kb.Get("h3_qk_norm_rope"), {e_ew, qkv, qkv, W.qn, W.kn, cos_t, sin_t});
    Value att;
    if (is_varlen) {
      att = g.Call(kb.Get("attn_self"), {cu_seqlens, num_seqs, qk[0], qk[1], qkv})[0];
    } else if (is_routed) {
      int64_t nq = S / rfa_bq;
      Value q_h = g.Transpose(g.Reshape(qk[0], {S, H, 128}), {1, 0, 2});
      Value k_h = g.Transpose(g.Reshape(qk[1], {S, H, 128}), {1, 0, 2});
      Value v_flat = g.Slice(qkv, {0, 2 * A}, {S, 3 * A});
      Value v_h = g.Transpose(g.Reshape(v_flat, {S, H, 128}), {1, 0, 2});
      // The kernel may take fewer heads per call than the model has: its SMEM
      // route table grows as heads * NQ * NK and overflows on long sequences.
      const int64_t hg = tuda::runtime::ParseMlirTensorType(sa_s.operand_types[0]).dims[0];
      if (hg <= 0 || H % hg) throw std::runtime_error("h3: attn_self heads must divide the model's");
      for (int64_t h0 = 0; h0 < H; h0 += hg) {
        auto part = [&](Value t) { return hg == H ? t : g.Slice(t, {h0, 0, 0}, {h0 + hg, S, 128}); };
        Value q_p = part(q_h), k_p = part(k_h), v_p = part(v_h);
        H3RoutedInputs rt = EmitH3DeviceRouting(g, q_p, k_p, v_p, n, protected_kv, kv_ratio,
                                                hg, S, rfa_bq, rfa_bk, /*group=*/64);
        Value att4 = g.Call(kb.Get("attn_self"),
                            {rt.counts, rt.live1, rt.route,
                             g.Reshape(q_p, {hg, nq, rfa_bq, 128}),
                             g.Reshape(k_p, {hg, rfa_nk, rfa_bk, 128}),
                             g.Reshape(v_p, {hg, rfa_nk, rfa_bk, 128}),
                             rt.kp, rt.vp, rt.bias})[0];
        Value a = g.Reshape(g.Transpose(g.Reshape(att4, {hg, S, 128}), {1, 0, 2}), {S, hg * 128});
        att = h0 == 0 ? a : g.Concatenate({att, a}, 1);
      }
    } else {
      att = g.Call(kb.Get("attn_self"), {e_q, e_kv, n1, qk[0], qk[1], qkv})[0];
    }
    Value o = g.Call(kb.Get("gemm_o"), {e_o, att, W.wo, W.so, had})[0];
    auto rm = g.Call(kb.Get("h3_gated_res_mod"),
                     {e_ew, x, o, mod_idx, gate_msa, W.norm2_w, scale_mlp, shift_mlp});
    Value h = g.Call(kb.Get("gemm_ff13"), {e_ff13, rm[1], W.w13, W.s13, had})[0];
    Value f = g.Call(kb.Get("gemm_ff2"), {e_ff2, h, W.w2, W.s2, had})[0];
    return g.Call(kb.Get("h3_gated_res"), {e_ew, rm[0], f, mod_idx, gate_mlp});
  };

  using tuda::runtime::TensorTypeFor;
  plan::Program p("h3");
  const int block = p.AddKind("h3_block", emit_block, "h3_step");
  std::vector<int> common{p.Input(TensorTypeFor("s32", {}))};
  if (is_varlen) {
    common.push_back(p.Input(sa_s.operand_types[0]));
    common.push_back(p.Input(sa_s.operand_types[1]));
  } else if (is_routed) {
    common.push_back(p.Input(TensorTypeFor("s32", {rfa_nk})));
    common.push_back(p.Input(TensorTypeFor("f32", {})));
  }
  const size_t x_at = common.size();
  common.push_back(p.Input(TensorTypeFor("bf16", {S, C})));
  common.push_back(p.Input(TensorTypeFor("f32", {t_buckets, time_dim})));
  common.push_back(p.Input(TensorTypeFor("s32", {S})));
  common.push_back(p.Input(qk_s.operand_types[5]));
  common.push_back(p.Input(qk_s.operand_types[6]));
  common.push_back(p.Input(gq_s.operand_types[4]));
  // The order of H3LW, and of upload_staged_block in RunH3Inference.
  const std::vector<std::string> weights = {
      TensorTypeFor("f32", {1, C}), TensorTypeFor("f32", {1, C}),
      TensorTypeFor("f32", {18 * C, time_dim}), TensorTypeFor("f32", {18 * C}),
      qk_s.operand_types[3], qk_s.operand_types[4], gq_s.operand_types[2], gq_s.operand_types[3],
      go_s.operand_types[2], go_s.operand_types[3], gf_s.operand_types[2], gf_s.operand_types[3],
      g2_s.operand_types[2], g2_s.operand_types[3]};
  for (int l = 0; l < layers; ++l) {
    std::vector<int> operands = common;
    for (int w : p.Weights(weights)) operands.push_back(w);
    common[x_at] = p.Stage(block, operands)[0];
  }
  p.Output(common[x_at]);
  return p;
}

BuiltGraph BuildH3Graph(const KernelBundle& kb, int layers, int64_t time_dim, const std::string& name) {
  auto m = plan::EmitSegment(BuildH3Program(kb, layers, time_dim), {0, layers}, name);
  BuiltGraph bg;
  bg.mlir = std::move(m.stablehlo);
  bg.input_types = std::move(m.input_types);
  return bg;
}

BuiltGraph BuildH3Block(const KernelBundle& kb, int64_t time_dim) {
  return BuildH3Graph(kb, 1, time_dim, "h3_block");
}

BuiltGraph BuildH3Step(const KernelBundle& kb, int layers, int64_t time_dim) {
  return BuildH3Graph(kb, layers, time_dim, "h3_step");
}

BuiltGraph BuildWanModel(const KernelBundle& kb, int layers) {
  auto ln_s = kb.Sig("ln_mod"), gp_s = kb.Sig("gemm_patch"), gh_s = kb.Sig("gemm_head");
  auto qk_s = kb.Sig("qk_norm_rope"), gq_s = kb.Sig("gemm_qkv"), go_s = kb.Sig("gemm_o");
  auto gq2_s = kb.Sig("gemm_q2"), go2_s = kb.Sig("gemm_o2"), g1_s = kb.Sig("gemm_ff1");
  auto g2_s = kb.Sig("gemm_ff2"), ac_s = kb.Sig("attn_cross");
  const bool is_varlen = (kb.self_attn == "varlen");
  auto x_ty = tuda::runtime::ParseMlirTensorType(ln_s.operand_types[0]);
  const int64_t S = x_ty.dims[0], C = x_ty.dims[1];
  Graph g("wan_model");
  Value cu_seqlens, num_seqs;
  if (is_varlen) {
    auto sa_s = kb.Sig("attn_self");
    cu_seqlens = g.InputMlirType(sa_s.operand_types[0]);
    num_seqs = g.InputMlirType(sa_s.operand_types[1]);
  }
  auto vec = [&] { return g.InputMlirType(ln_s.operand_types[1]); };
  Value latent = g.InputMlirType(gp_s.operand_types[0]);
  Value cos_t = g.InputMlirType(qk_s.operand_types[4]);
  Value sin_t = g.InputMlirType(qk_s.operand_types[5]);
  Value had = g.InputMlirType(gq_s.operand_types[3]);
  Value ones = vec();
  Value wp = g.InputMlirType(gp_s.operand_types[1]), sp = g.InputMlirType(gp_s.operand_types[2]),
        bp = g.InputMlirType(gp_s.operand_types[4]);
  Value head_a = vec(), head_shift = vec();
  Value wh = g.InputMlirType(gh_s.operand_types[1]), sh = g.InputMlirType(gh_s.operand_types[2]),
        bh = g.InputMlirType(gh_s.operand_types[4]);
  struct LW {
    Value k_text, v_text, k_img, v_img, shift1, a1, gate1, n2_w, n2_b, shift3, a3, gate3, nq, nk, nq2;
    std::vector<Value> qkv, o, q2, o2, f1, f2;
  };
  auto w3 = [&](const tuda::runtime::CustomCallOp& s) {
    return std::vector<Value>{g.InputMlirType(s.operand_types[1]),
                              g.InputMlirType(s.operand_types[2]),
                              g.InputMlirType(s.operand_types[4])};
  };
  std::vector<LW> ls;
  for (int l = 0; l < layers; ++l) {
    Value ki, vi;
    if (kb.dual_cross) {
      ki = g.InputMlirType(ac_s.operand_types[3]);
      vi = g.InputMlirType(ac_s.operand_types[4]);
    }
    ls.push_back({g.InputMlirType(ac_s.operand_types[1]), g.InputMlirType(ac_s.operand_types[2]),
                  ki, vi,
                  vec(), vec(), vec(), vec(), vec(), vec(), vec(), vec(), vec(), vec(), vec(),
                  w3(gq_s), w3(go_s), w3(gq2_s), w3(go2_s), w3(g1_s), w3(g2_s)});
  }
  Value x = g.Call(kb.Get("gemm_patch"), {latent, wp, sp, had, bp})[0];
  for (const LW& L : ls) {
    Value m1 = g.Call(kb.Get("ln_mod"), {x, L.a1, L.shift1})[0];
    Value qkv = g.Call(kb.Get("gemm_qkv"), {m1, L.qkv[0], L.qkv[1], had, L.qkv[2]})[0];
    auto qk = g.Call(kb.Get("qk_norm_rope"), {qkv, qkv, L.nq, L.nk, cos_t, sin_t});
    Value att;
    if (is_varlen) {
      Value v_self = g.Slice(qkv, {0, 2 * C}, {S, 3 * C});
      att = g.Call(kb.Get("attn_self"), {cu_seqlens, num_seqs, qk[0], qk[1], v_self})[0];
    } else {
      att = g.Call(kb.Get("attn_self"), {qk[0], qk[1], qkv})[0];
    }
    Value h1 = g.Call(kb.Get("gemm_o"), {att, L.o[0], L.o[1], had, L.o[2], x, L.gate1})[0];
    Value n2 = g.Call(kb.Get("ln_mod"), {h1, L.n2_w, L.n2_b})[0];
    Value q2_raw = g.Call(kb.Get("gemm_q2"), {n2, L.q2[0], L.q2[1], had, L.q2[2]})[0];
    Value q2 = g.Call(kb.Get("rms_norm"), {q2_raw, L.nq2})[0];
    Value att2 = kb.dual_cross
                     ? g.Call(kb.Get("attn_cross"), {q2, L.k_text, L.v_text, L.k_img, L.v_img})[0]
                     : g.Call(kb.Get("attn_cross"), {q2, L.k_text, L.v_text})[0];
    Value h2 = g.Call(kb.Get("gemm_o2"), {att2, L.o2[0], L.o2[1], had, L.o2[2], h1, ones})[0];
    Value m3 = g.Call(kb.Get("ln_mod"), {h2, L.a3, L.shift3})[0];
    Value u = g.Call(kb.Get("gemm_ff1"), {m3, L.f1[0], L.f1[1], had, L.f1[2]})[0];
    x = g.Call(kb.Get("gemm_ff2"), {u, L.f2[0], L.f2[1], had, L.f2[2], h2, L.gate3})[0];
  }
  Value mf = g.Call(kb.Get("ln_mod"), {x, head_a, head_shift})[0];
  g.Output(g.Call(kb.Get("gemm_head"), {mf, wh, sh, had, bh})[0]);
  BuiltGraph bg;
  bg.mlir = g.ToStableHlo();
  for (const auto& iv : g.inputs()) bg.input_types.push_back(iv.type);
  return bg;
}

std::pair<PJRT_Buffer_Type, size_t> PjrtTypeForMlir(const std::string& elem) {
  if (elem == "f32") return {PJRT_Buffer_Type_F32, 4};
  if (elem == "bf16") return {PJRT_Buffer_Type_BF16, 2};
  if (elem == "f16") return {PJRT_Buffer_Type_F16, 2};
  if (elem == "i8") return {PJRT_Buffer_Type_S8, 1};
  if (elem == "ui8") return {PJRT_Buffer_Type_U8, 1};
  if (elem == "i16") return {PJRT_Buffer_Type_S16, 2};
  if (elem == "ui16") return {PJRT_Buffer_Type_U16, 2};
  if (elem == "i32") return {PJRT_Buffer_Type_S32, 4};
  if (elem == "ui32") return {PJRT_Buffer_Type_U32, 4};
  if (elem == "i1") return {PJRT_Buffer_Type_PRED, 1};
  throw std::runtime_error("unsupported MLIR element type for --bench: " + elem);
}

// The PJRT platform as JSON fields. The key hashes platform, plugin build and
// API version with a fixed empty program, so it does not depend on the graph.
std::string PlatformJson(const tuda::pjrt::Client& client) {
  std::string version;
  for (char c : client.PlatformVersion()) {
    if (c == '"' || c == '\\') version += '\\';
    if (c == '\n') version += "\\n";
    else if ((unsigned char)c >= 0x20) version += c;
  }
  return "\"pjrt_platform_key\": \"" + client.CacheKey("", "") + "\", \"pjrt_platform_version\": \"" +
         version + "\"";
}

// Measures dispatch plans for `program` on the attached device and prints one
// JSON line. It stores nothing and changes no default.
int TunePlan(const EngineOptions& opt, const tuda::pjrt::Client& client, const plan::Program& program,
             int resident, const std::vector<const tuda::pjrt::Buffer*>& inputs,
             plan::WeightStore* weights, const plan::ExecutorOptions& exec_opt,
             std::vector<size_t> valid_bytes = {}) {
  plan::TuneOptions tune;
  tune.valid_bytes = std::move(valid_bytes);
  tune.warmup = opt.warmup;
  tune.iters = opt.iters;
  tune.rounds = tune.holdout_rounds = opt.rounds;
  tune.max_p95_us = opt.max_p95_us;
  tune.executor = exec_opt;
  auto candidates = plan::EnumeratePlans(program, resident, opt.inflight > 0 ? opt.inflight : 4,
                                         opt.async_depth, opt.prefetch > 0 ? opt.prefetch : kH3Prefetch);
  auto result = plan::Tune(client, program, candidates, inputs, weights, tune);
  std::cout << "{\"model\": \"" << opt.model << "\", \"stages\": " << program.stages().size()
            << ", \"resident\": " << resident << ", \"warmup\": " << opt.warmup
            << ", \"iters\": " << opt.iters << ", \"rounds\": " << opt.rounds;
  if (opt.model == "attn") {
    std::vector<uint16_t> words(result.reference.at(0).size() / sizeof(uint16_t));
    std::memcpy(words.data(), result.reference[0].data(), words.size() * sizeof(uint16_t));
    std::cout << ", \"input_pattern\": \"" << opt.input_pattern << "\", \"bf16_fnv1a64\": \""
              << tuda::bench::Fingerprint(words) << "\"";
  }
  std::cout << ", " << PlatformJson(client) << ", \"tuning\": " << result.ToJson() << "}\n";
  return 0;
}

int TuneAttnPlan(const EngineOptions& opt, const KernelBundle& kb) {
  const std::string& kmod = AttnModule(opt, kb);
  auto sig = tuda::runtime::ParseCustomCall(kmod);
  RequireDenseChain(sig);
  plan::Program program("attn_dense");
  // One name for every size, like --graph-calls, to share its cache entries.
  const int attention = program.AddKind(
      "attn_dense", [&](Graph& g, const std::vector<Value>& in) { return g.Call(kmod, in); }, "attn_dense");
  int q = program.Input(sig.operand_types[0]);
  const int k = program.Input(sig.operand_types[1]), v = program.Input(sig.operand_types[2]);
  for (int i = 0; i < opt.chain; ++i) q = program.Stage(attention, {q, k, v})[0];
  program.Output(q);

  std::string plugin_path = opt.plugin_path;
  if (plugin_path.empty()) {
    if (const char* e = std::getenv("TUDA_PJRT_PLUGIN"); e && *e) plugin_path = e;
    else throw std::invalid_argument("pass --plugin /path/to/libtpu.so or set TUDA_PJRT_PLUGIN");
  }
  auto client = tuda::pjrt::Client::Create(tuda::pjrt::Plugin::Load(plugin_path));
  const auto dims = tuda::runtime::ParseMlirTensorType(sig.result_types[0]).dims;
  std::vector<tuda::pjrt::Buffer> bufs;
  for (int i = 0; i < 3; ++i)
    bufs.push_back(client.FromHost(tuda::bench::DenseInput(i, dims, opt.input_pattern).data(),
                                   PJRT_Buffer_Type_BF16, dims));
  plan::ExecutorOptions exec_opt;
  exec_opt.cache_dir = opt.cache_dir;
  return TunePlan(opt, client, program, /*resident=*/0, {&bufs[0], &bufs[1], &bufs[2]}, nullptr, exec_opt);
}

int RunBench(const EngineOptions& opt, const KernelBundle& kb, const BuiltGraph& bg) {
  if (opt.async_depth > 1 && bg.donated_input_idx >= 0)
    throw std::invalid_argument("cannot reuse a donated input across independent async submissions");
  std::string plugin_path = opt.plugin_path;
  if (plugin_path.empty()) {
    if (const char* e = std::getenv("TUDA_PJRT_PLUGIN"); e && *e) plugin_path = e;
    else throw std::runtime_error("--bench requires --plugin /path/to/libtpu.so or $TUDA_PJRT_PLUGIN");
  }
  auto plugin = tuda::pjrt::Plugin::Load(plugin_path);
  auto client = tuda::pjrt::Client::Create(plugin);
  auto ms_since = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  auto tc0 = std::chrono::steady_clock::now();
  bool cache_hit = false;
  auto exe = opt.cache_dir.empty()
                 ? client.Compile(bg.mlir)
                 : client.CompileCached(bg.mlir, opt.cache_dir,
                                        tuda::pjrt::CompileOptions{}.Serialize(), "mlir",
                                        &cache_hit);
  double compile_ms = ms_since(tc0);

  int64_t tok = opt.token_count > 0 ? opt.token_count : (kb.bucket > 0 ? kb.bucket : 4096);
  std::vector<tuda::pjrt::Buffer> bufs;
  bufs.reserve(bg.input_types.size());
  for (size_t i = 0; i < bg.input_types.size(); ++i) {
    auto pt = tuda::runtime::ParseMlirTensorType(bg.input_types[i]);
    auto [ptype, elem_bytes] = PjrtTypeForMlir(pt.elem);
    size_t count = 1;
    for (int64_t d : pt.dims) count *= size_t(d);
    std::vector<uint8_t> raw(count * elem_bytes, 0);
    if (opt.check_output) {
      std::memcpy(raw.data(), tuda::bench::DenseInput(int(i), pt.dims, opt.input_pattern).data(), raw.size());
    } else if (pt.elem == "i32" && pt.dims.empty()) {
      int32_t v = int32_t(tok);
      if (opt.model == "zimage" && i == 0) v = int32_t(std::min<int64_t>(tok + 64, kb.bucket > 0 ? kb.bucket : tok));
      else if (opt.model == "zimage" && i == 1) v = int32_t(std::min<int64_t>(tok, kb.bucket > 0 ? kb.bucket : tok));
      std::memcpy(raw.data(), &v, sizeof(v));
    } else if (opt.model == "h3" && pt.elem == "i32" &&
               i == (kb.self_attn == "dense" ? 3u : 5u)) {
      // Per-token AdaLN indices, NOT cu_seqlens. Zero selects video/timestep 0.
    } else if (pt.elem == "i32" && pt.dims.size() == 1 && pt.dims[0] == 1) {
      int32_t v = (kb.self_attn == "varlen" || (opt.model == "attn" && opt.attn_kind == "varlen"))
                      ? 1
                      : int32_t(tok);
      std::memcpy(raw.data(), &v, sizeof(v));
    } else if (opt.model == "h3" && kb.self_attn == "routed" && i == 1 &&
               pt.elem == "i32" && pt.dims.size() == 1) {
      // protected_kv[nk]: protect tail live tile only (typical swap video routing).
      std::vector<int32_t> vals(count, 0);
      auto sa_s = kb.Sig("attn_self");
      int64_t bk = tuda::runtime::ParseMlirTensorType(sa_s.operand_types[4]).dims[2];
      int64_t tail = std::min<int64_t>(int64_t(count) - 1, std::max<int64_t>(0, (tok - 1) / bk));
      vals[size_t(tail)] = 1;
      std::memcpy(raw.data(), vals.data(), raw.size());
    } else if (opt.model == "h3" && kb.self_attn == "routed" && i == 2 &&
               pt.elem == "f32" && pt.dims.empty()) {
      float fv = opt.kv_ratio;
      std::memcpy(raw.data(), &fv, sizeof(fv));
    } else if (pt.elem == "i32" && pt.dims.size() == 1 && pt.dims[0] > 1) {
      std::vector<int32_t> vals(size_t(pt.dims[0]), int32_t(tok));
      vals[0] = 0;
      std::memcpy(raw.data(), vals.data(), raw.size());
    } else if (opt.model == "attn" && pt.elem == "i32" &&
               ((opt.attn_kind == "routed" && pt.dims.size() == 2) ||
                (opt.attn_kind == "nabla" && pt.dims.size() == 3))) {
      std::vector<int32_t> vals(count, 1);
      std::memcpy(raw.data(), vals.data(), raw.size());
    } else if (opt.model == "zimage" && opt.graph_kind == "denoise" && pt.elem == "f32" && pt.dims.empty()) {
      float fv = i == 2 ? 0.5f : -0.1f;
      std::memcpy(raw.data(), &fv, sizeof(fv));
    }
    bufs.push_back(client.FromHost(raw.data(), ptype, pt.dims));
  }

  std::vector<const tuda::pjrt::Buffer*> args;
  for (const auto& buf : bufs) args.push_back(&buf);
  auto blocking = [&]() {
    auto outs = exe.Execute(args);
    // Compare the same Q <- attention(Q,K,V) recurrence against the graph.
    for (int i = 1; i < opt.host_calls; ++i)
      outs = exe.Execute({&outs.at(0), args.at(1), args.at(2)});
    return outs;
  };
  std::string fingerprint;
  if (opt.check_output) {
    // Separate validation from timing, and compare every event, not only
    // the last one. NumPy independently checks this reference via the digest.
    auto reference = blocking().at(0).ToHostAs<uint16_t>();
    fingerprint = tuda::bench::Fingerprint(reference);
    if (opt.async_depth > 1) {
      auto check = [&](const std::vector<tuda::pjrt::Buffer>& outs) {
        if (outs.at(0).ToHostAs<uint16_t>() != reference)
          throw std::runtime_error("asynchronous output differs from synchronous reference");
      };
      for (const auto& outs : tuda::bench::ExecuteGroup(exe, args, std::min(opt.iters, opt.async_depth)))
        check(outs);
      if (opt.compare_window) {
        int n = int(std::min<int64_t>(opt.iters, int64_t(opt.async_depth) * 2 + 1));
        tuda::bench::ExecuteWindow(exe, args, n, opt.async_depth, nullptr, check);
      }
    }
  }
  tuda::bench::DispatchStats stats, window, sync;
  std::vector<double> grouped_us, window_us;
  auto run_group = [&](int count) {
    if (count > 1) {
      tuda::bench::ExecuteGroup(exe, args, count);
    } else {
      auto outs = blocking();
      if (bg.donated_input_idx >= 0)
        bufs.at(size_t(bg.donated_input_idx)) = std::move(outs.at(0));
    }
  };
  if (!opt.compare_window) {
    stats.Measure(opt.warmup, opt.iters, opt.rounds, opt.async_depth,
                  opt.host_calls * opt.graph_calls, run_group);
  } else {
    // Same executable, buffers and process for all modes. Alternate order to
    // avoid measuring host drift as a difference between dispatch policies.
    auto run_window = [&](int count) {
      tuda::bench::ExecuteWindow(exe, args, count, opt.async_depth);
    };
    for (int r = 0; r < opt.rounds; ++r) {
      int warmup = r == 0 ? opt.warmup : 0;
      for (int i = 0; i < 3; ++i) {
        switch ((r / 2 % 3 + (r % 2 ? 2 - i : i)) % 3) {
          case 0: sync.Measure(warmup, opt.iters, 1, 1, opt.graph_calls, run_group); break;
          case 1: stats.Measure(warmup, opt.iters, 1, opt.async_depth, opt.graph_calls, run_group); break;
          case 2: window.Measure(warmup, opt.iters, 1, std::max(opt.iters, warmup),
                                 opt.graph_calls, run_window); break;
        }
      }
      // Sample request latency in separate passes, so that clock reads do not
      // affect raw throughput, but in every round and in alternating order.
      for (int i = 0; i < 2; ++i) {
        if ((r + i) % 2) {
          tuda::bench::ExecuteWindow(exe, args, opt.iters, opt.async_depth, &window_us);
        } else {
          for (int left = opt.iters; left > 0; left -= opt.async_depth)
            tuda::bench::ExecuteGroup(exe, args, std::min(left, opt.async_depth), &grouped_us);
        }
      }
    }
  }
  std::cout << "{\"model\": \"" << opt.model << "\", \"compile_ms\": " << compile_ms
            << ", \"cache_hit\": " << (cache_hit ? "true" : "false")
            << ", \"async_depth\": " << opt.async_depth << ", \"graph_calls\": " << opt.graph_calls
            << ", \"host_calls\": " << opt.host_calls << ", \"iters\": " << opt.iters
           << ", \"warmup\": " << opt.warmup << ", \"rounds\": " << opt.rounds;
  stats.Print(std::cout, opt.iters, opt.rounds);
  if (opt.check_output) {
    std::cout << ", \"bf16_fnv1a64\": \"" << fingerprint << "\", \"input_pattern\": \""
              << opt.input_pattern << "\", " << PlatformJson(client);
  }
  if (opt.compare_window) {
    auto print_observed = [](std::vector<double>& us) {
      std::sort(us.begin(), us.end());
      std::cout << ", \"observed_count\": " << us.size()
                << ", \"observed_median_us\": " << tuda::bench::Median(us)
                << ", \"observed_p95_us\": " << us[size_t(std::ceil(.95 * us.size())) - 1];
    };
    print_observed(grouped_us);
    std::cout << ", \"window\": {\"async_depth\": " << opt.async_depth;
    window.Print(std::cout, opt.iters, opt.rounds);
    print_observed(window_us);
    std::cout << "}, \"sync\": {\"async_depth\": 1";
    sync.Print(std::cout, opt.iters, opt.rounds);
    std::cout << "}";
  }
  std::cout << ", \"donated\": " << (bg.donated_input_idx >= 0 ? "true" : "false") << "}\n";
  return 0;
}

void BuildRopeTables(int64_t ht, int64_t wt, int64_t lp, int64_t S,
                     std::vector<float>* cos_out, std::vector<float>* sin_out) {
  const int64_t n_img = ht * wt;
  if (n_img + lp > S) throw std::invalid_argument("image + caption tokens exceed bucket " + std::to_string(S));
  cos_out->assign(size_t(S * 128), 0.0f);
  sin_out->assign(size_t(S * 128), 0.0f);
  std::vector<double> freqs[3];
  for (int a = 0; a < 3; ++a) {
    freqs[a].resize(size_t(kAxesDims[a] / 2));
    for (int j = 0; j < kAxesDims[a] / 2; ++j)
      freqs[a][size_t(j)] = 1.0 / std::pow(kRopeTheta, double(2 * j) / double(kAxesDims[a]));
  }
  auto fill_row = [&](int64_t row, int64_t p0, int64_t p1, int64_t p2) {
    int64_t pos[3] = {p0, p1, p2};
    int64_t col = 0;
    for (int a = 0; a < 3; ++a) {
      for (int j = 0; j < kAxesDims[a] / 2; ++j) {
        float ang = float(double(pos[a]) * freqs[a][size_t(j)]);
        float c = std::cos(ang), s = std::sin(ang);
        (*cos_out)[size_t(row * 128 + col)] = c;
        (*cos_out)[size_t(row * 128 + col + 1)] = c;
        (*sin_out)[size_t(row * 128 + col)] = -s;
        (*sin_out)[size_t(row * 128 + col + 1)] = s;
        col += 2;
      }
    }
  };
  for (int64_t r = 0; r < n_img; ++r) fill_row(r, lp + 1, r / wt, r % wt);
  for (int64_t i = 0; i < lp; ++i) fill_row(n_img + i, 1 + i, 0, 0);
}

std::vector<float> Patchify(const float* lat, int64_t h, int64_t w, int64_t S) {
  int64_t ht = h / kPatch, wt = w / kPatch;
  std::vector<float> rows(size_t(S * kPatchCols), 0.0f);
  for (int64_t ty = 0; ty < ht; ++ty)
    for (int64_t tx = 0; tx < wt; ++tx)
      for (int64_t ph = 0; ph < kPatch; ++ph)
        for (int64_t pw = 0; pw < kPatch; ++pw)
          for (int64_t c = 0; c < kInChannels; ++c)
            rows[size_t((ty * wt + tx) * kPatchCols + (ph * kPatch + pw) * kInChannels + c)] =
                lat[size_t((c * h + ty * kPatch + ph) * w + (tx * kPatch + pw))];
  return rows;
}

std::vector<float> Unpatchify(const float* rows, int64_t h, int64_t w) {
  int64_t ht = h / kPatch, wt = w / kPatch;
  std::vector<float> lat(size_t(kInChannels * h * w), 0.0f);
  for (int64_t ty = 0; ty < ht; ++ty)
    for (int64_t tx = 0; tx < wt; ++tx)
      for (int64_t ph = 0; ph < kPatch; ++ph)
        for (int64_t pw = 0; pw < kPatch; ++pw)
          for (int64_t c = 0; c < kInChannels; ++c)
            lat[size_t((c * h + ty * kPatch + ph) * w + (tx * kPatch + pw))] =
                rows[size_t((ty * wt + tx) * kPatchCols + (ph * kPatch + pw) * kInChannels + c)];
  return lat;
}

std::vector<float> FlowMatchSigmas(int steps, float shift = 3.0f) {
  std::vector<float> s(size_t(steps + 1), 0.0f);
  for (int i = 0; i < steps; ++i) {
    float lin = steps == 1 ? 1.0f : float(1.0 - (1.0 - 1.0 / double(steps)) * double(i) / double(steps - 1));
    s[size_t(i)] = (shift * lin) / (1.0f + (shift - 1.0f) * lin);
  }
  return s;
}

int RunZImageInference(const EngineOptions& opt, const KernelBundle& kb, int layers, int refiners) {
  std::string plugin_path = opt.plugin_path;
  if (plugin_path.empty()) {
    if (const char* env = std::getenv("TUDA_PJRT_PLUGIN"); env && *env) plugin_path = env;
    else throw std::invalid_argument("pass --plugin /path/to/libtpu.so or set TUDA_PJRT_PLUGIN");
  }
  size_t xpos = opt.size.find('x');
  if (xpos == std::string::npos) throw std::invalid_argument("bad --size " + opt.size);
  int64_t W = std::atoll(opt.size.substr(0, xpos).c_str());
  int64_t H = std::atoll(opt.size.substr(xpos + 1).c_str());
  int64_t h_lat = H / 8, w_lat = W / 8, ht = H / 16, wt = W / 16, n_img = ht * wt;
  const int64_t S = tuda::runtime::ParseMlirTensorType(kb.Sig("gemm_embed").operand_types[1]).dims[0];
  const int64_t C = tuda::runtime::ParseMlirTensorType(kb.Sig("rms_mod").operand_types[1]).dims[1];

  SafeTensorsFile wf = SafeTensorsFile::Open(opt.weights_path);
  if (kb.ff13_block > 0) {
    if (auto it = wf.Metadata().find("ff13_block"); it != wf.Metadata().end() && !it->second.empty()) {
      int64_t packed_ff13 = std::stoll(it->second);
      if (packed_ff13 != kb.ff13_block) {
        throw std::runtime_error("packed weights ff13_block (" + std::to_string(packed_ff13) +
                                 ") != engine bundle ff13_block (" + std::to_string(kb.ff13_block) + ")");
      }
    }
  }
  int64_t t_hidden = wf.Get("t_embedder.mlp.0.weight").shape[0];
  BuiltGraph bg = BuildZImageDenoise(kb, layers, refiners, t_hidden);

  auto plugin = tuda::pjrt::Plugin::Load(plugin_path);
  auto client = tuda::pjrt::Client::Create(plugin);
  auto ms_since = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };
  auto tc0 = std::chrono::steady_clock::now();
  bool cache_hit = false;
  auto exe = opt.cache_dir.empty()
                 ? client.Compile(bg.mlir)
                 : client.CompileCached(bg.mlir, opt.cache_dir,
                                        tuda::pjrt::CompileOptions{}.Serialize(), "mlir", &cache_hit);
  std::cout << (opt.cache_dir.empty() ? "compiled"
                                      : cache_hit ? "loaded from cache" : "compiled and cached")
            << " in " << ms_since(tc0) << " ms\n";

  int64_t lp = 64;
  std::vector<uint16_t> cap_rows(size_t(S * C), 0);
  std::vector<float> lat0(size_t(kInChannels * h_lat * w_lat), 0.0f);
  if (!opt.inputs_path.empty()) {
    SafeTensorsFile inf = SafeTensorsFile::Open(opt.inputs_path);
    if (inf.Has("cap")) {
      const auto& ci = inf.Get("cap");
      lp = ci.shape[0];
      if (n_img + lp > S) throw std::runtime_error("n_img + lp exceeds bucket S");
      std::memcpy(cap_rows.data() + size_t(n_img * C), inf.DataPtr("cap"), ci.data_size);
    }
    if (inf.Has("latent0")) {
      const auto& li = inf.Get("latent0");
      std::memcpy(lat0.data(), inf.DataPtr("latent0"), li.data_size);
    } else {
      std::mt19937 rng(static_cast<uint32_t>(opt.seed));
      std::normal_distribution<float> dist(0.0f, 1.0f);
      for (float& v : lat0) v = dist(rng);
    }
  } else {
    std::mt19937 rng(static_cast<uint32_t>(opt.seed));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (float& v : lat0) v = dist(rng);
  }
  int32_t n_val = int32_t(n_img + lp), n_img_val = int32_t(n_img);
  std::vector<float> cos_tab, sin_tab;
  BuildRopeTables(ht, wt, lp, S, &cos_tab, &sin_tab);
  std::vector<float> lat_rows = Patchify(lat0.data(), h_lat, w_lat, S);

  std::vector<tuda::pjrt::Buffer> bufs;
  bufs.push_back(client.FromHost(&n_val, PJRT_Buffer_Type_S32, {}));
  bufs.push_back(client.FromHost(&n_img_val, PJRT_Buffer_Type_S32, {}));
  tuda::pjrt::Buffer lat_buf = client.FromHost(lat_rows.data(), PJRT_Buffer_Type_F32, {S, kPatchCols});
  bufs.push_back(client.FromHost(cap_rows.data(), PJRT_Buffer_Type_BF16, {S, C}));
  bufs.push_back(client.FromHost(cos_tab.data(), PJRT_Buffer_Type_F32, {S, 128}));
  bufs.push_back(client.FromHost(sin_tab.data(), PJRT_Buffer_Type_F32, {S, 128}));
  for (const char* k : {"had", "we", "se", "be", "wh", "sh", "bh", "b_final",
                        "t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias",
                        "t_embedder.mlp.2.weight", "t_embedder.mlp.2.bias",
                        "mod_w", "mod_b", "norms",
                        "all_final_layer.2-1.adaLN_modulation.1.weight",
                        "all_final_layer.2-1.adaLN_modulation.1.bias"}) {
    bufs.push_back(wf.ToDevice(client, k));
  }
  for (int l = 0; l < refiners + layers; ++l) {
    std::string pre = "blocks." + std::to_string(l) + ".";
    for (const char* k : {"qn", "kn", "wqkv", "sqkv", "wo", "so", "w13", "s13", "w2", "s2"})
      bufs.push_back(wf.ToDevice(client, pre + k));
  }
  std::vector<float> sig = FlowMatchSigmas(opt.steps);
  for (int s = 0; s < opt.steps; ++s) {
    float t_val = (1000.0f - sig[size_t(s)] * 1000.0f) / 1000.0f;
    float d_val = sig[size_t(s + 1)] - sig[size_t(s)];
    auto t_buf = client.FromHost(&t_val, PJRT_Buffer_Type_F32, {});
    auto d_buf = client.FromHost(&d_val, PJRT_Buffer_Type_F32, {});
    std::vector<const tuda::pjrt::Buffer*> args = {&bufs[0], &bufs[1], &t_buf, &d_buf, &lat_buf};
    for (size_t i = 2; i < bufs.size(); ++i) args.push_back(&bufs[i]);
    auto ts0 = std::chrono::steady_clock::now();
    auto outs = exe.Execute(args);
    std::cout << "  step " << s << ": " << ms_since(ts0) << " ms\n";
    lat_buf = std::move(outs[0]);
  }
  std::vector<float> out_rows = lat_buf.ToHostAs<float>();
  std::vector<float> out_lat = Unpatchify(out_rows.data(), h_lat, w_lat);
  std::vector<SafeTensorWrite> save = {
      {"latent", "F32", {kInChannels, h_lat, w_lat}, out_lat.data(), out_lat.size() * sizeof(float)},
  };
  tuda::runtime::SaveSafeTensors(opt.out_path, save,
                                 {{"size", opt.size}, {"steps", std::to_string(opt.steps)}});
  std::cout << "wrote " << opt.out_path << "\n";
  return 0;
}

uint16_t FloatToBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

float Bf16ToFloat(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float F16ToFloat(uint16_t h) {
  uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
  uint32_t exp = (uint32_t(h) >> 10) & 0x1Fu;
  uint32_t mant = uint32_t(h) & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      u = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

std::vector<float> ReadAsFloat(const SafeTensorsFile& st, const std::string& name) {
  const auto& info = st.Get(name);
  size_t n = 1;
  for (int64_t d : info.shape) n *= size_t(d);
  std::vector<float> out(n, 0.0f);
  const void* ptr = st.DataPtr(name);
  if (info.dtype == "F32") {
    std::memcpy(out.data(), ptr, n * sizeof(float));
  } else if (info.dtype == "BF16") {
    const auto* bp = static_cast<const uint16_t*>(ptr);
    for (size_t i = 0; i < n; ++i) out[i] = Bf16ToFloat(bp[i]);
  } else if (info.dtype == "F16") {
    const auto* fp = static_cast<const uint16_t*>(ptr);
    for (size_t i = 0; i < n; ++i) out[i] = F16ToFloat(fp[i]);
  } else if (info.dtype == "I32") {
    const auto* ip = static_cast<const int32_t*>(ptr);
    for (size_t i = 0; i < n; ++i) out[i] = float(ip[i]);
  } else {
    throw std::runtime_error("h3: unsupported dtype " + info.dtype + " for " + name);
  }
  return out;
}

std::vector<int32_t> ReadAsInt32(const SafeTensorsFile& st, const std::string& name) {
  const auto& info = st.Get(name);
  size_t n = 1;
  for (int64_t d : info.shape) n *= size_t(d);
  std::vector<int32_t> out(n, 0);
  const void* ptr = st.DataPtr(name);
  if (info.dtype == "I32") {
    std::memcpy(out.data(), ptr, n * sizeof(int32_t));
  } else if (info.dtype == "I64") {
    const auto* ip = static_cast<const int64_t*>(ptr);
    for (size_t i = 0; i < n; ++i) {
      if (ip[i] < INT32_MIN || ip[i] > INT32_MAX)
        throw std::runtime_error("h3: int32 overflow in " + name);
      out[i] = int32_t(ip[i]);
    }
  } else if (info.dtype == "U8" || info.dtype == "BOOL") {
    const auto* up = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < n; ++i) out[i] = int32_t(up[i]);
  } else {
    throw std::runtime_error("h3: unsupported int dtype " + info.dtype + " for " + name);
  }
  return out;
}

void LinearF32Into(const float* x, int64_t rows, int64_t in_d,
                   const float* w, const float* b, int64_t out_d, float* y) {
  if (rows <= 0 || out_d <= 0) return;
  auto run_rows = [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* xr = x + size_t(r * in_d);
      float* yr = y + size_t(r * out_d);
      int64_t o = 0;
      for (; o + 3 < out_d; o += 4) {
        const float* w0 = w + size_t((o + 0) * in_d);
        const float* w1 = w + size_t((o + 1) * in_d);
        const float* w2 = w + size_t((o + 2) * in_d);
        const float* w3 = w + size_t((o + 3) * in_d);
        float a0 = b ? b[o + 0] : 0.0f;
        float a1 = b ? b[o + 1] : 0.0f;
        float a2 = b ? b[o + 2] : 0.0f;
        float a3 = b ? b[o + 3] : 0.0f;
        for (int64_t k = 0; k < in_d; ++k) {
          float xv = xr[k];
          a0 += xv * w0[k];
          a1 += xv * w1[k];
          a2 += xv * w2[k];
          a3 += xv * w3[k];
        }
        yr[o + 0] = a0;
        yr[o + 1] = a1;
        yr[o + 2] = a2;
        yr[o + 3] = a3;
      }
      for (; o < out_d; ++o) {
        const float* wo = w + size_t(o * in_d);
        float acc = b ? b[o] : 0.0f;
        for (int64_t k = 0; k < in_d; ++k) acc += xr[k] * wo[k];
        yr[o] = acc;
      }
    }
  };
  unsigned hw = std::thread::hardware_concurrency();
  int64_t n_threads = (rows > 1 && rows * in_d * out_d >= (1LL << 20) && hw > 1)
                          ? std::min<int64_t>(rows, std::min<int64_t>(16, hw))
                          : 1;
  if (n_threads <= 1) {
    run_rows(0, rows);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(size_t(n_threads - 1));
  int64_t chunk = (rows + n_threads - 1) / n_threads;
  for (int64_t t = 1; t < n_threads; ++t) {
    int64_t r0 = t * chunk;
    int64_t r1 = std::min(rows, r0 + chunk);
    if (r0 < r1) pool.emplace_back(run_rows, r0, r1);
  }
  run_rows(0, std::min(rows, chunk));
  for (auto& th : pool) th.join();
}

std::vector<float> LinearF32(const float* x, int64_t rows, int64_t in_d,
                             const float* w, const float* b, int64_t out_d) {
  std::vector<float> y(size_t(rows * out_d), 0.0f);
  LinearF32Into(x, rows, in_d, w, b, out_d, y.data());
  return y;
}

// Fused parallel linear projection + scatter to BF16 destination rows (avoids
// allocating a multi-hundred-MB FP32 intermediate on long sequences).
void ProjectScatterBf16(const float* x, int64_t rows, int64_t in_d,
                        const float* w, const float* b, int64_t out_d,
                        const int32_t* pos, uint16_t* dst_bf16) {
  if (rows <= 0 || out_d <= 0) return;
  auto run_rows = [&](int64_t r0, int64_t r1) {
    for (int64_t r = r0; r < r1; ++r) {
      const float* xr = x + size_t(r * in_d);
      uint16_t* dr = dst_bf16 + size_t(int64_t(pos[r]) * out_d);
      int64_t o = 0;
      for (; o + 3 < out_d; o += 4) {
        const float* w0 = w + size_t((o + 0) * in_d);
        const float* w1 = w + size_t((o + 1) * in_d);
        const float* w2 = w + size_t((o + 2) * in_d);
        const float* w3 = w + size_t((o + 3) * in_d);
        float a0 = b ? b[o + 0] : 0.0f;
        float a1 = b ? b[o + 1] : 0.0f;
        float a2 = b ? b[o + 2] : 0.0f;
        float a3 = b ? b[o + 3] : 0.0f;
        for (int64_t k = 0; k < in_d; ++k) {
          float xv = xr[k];
          a0 += xv * w0[k];
          a1 += xv * w1[k];
          a2 += xv * w2[k];
          a3 += xv * w3[k];
        }
        dr[o + 0] = FloatToBf16(a0);
        dr[o + 1] = FloatToBf16(a1);
        dr[o + 2] = FloatToBf16(a2);
        dr[o + 3] = FloatToBf16(a3);
      }
      for (; o < out_d; ++o) {
        const float* wo = w + size_t(o * in_d);
        float acc = b ? b[o] : 0.0f;
        for (int64_t k = 0; k < in_d; ++k) acc += xr[k] * wo[k];
        dr[o] = FloatToBf16(acc);
      }
    }
  };
  unsigned hw = std::thread::hardware_concurrency();
  int64_t n_threads = (rows > 1 && rows * in_d * out_d >= (1LL << 20) && hw > 1)
                          ? std::min<int64_t>(rows, std::min<int64_t>(16, hw))
                          : 1;
  if (n_threads <= 1) {
    run_rows(0, rows);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(size_t(n_threads - 1));
  int64_t chunk = (rows + n_threads - 1) / n_threads;
  for (int64_t t = 1; t < n_threads; ++t) {
    int64_t r0 = t * chunk;
    int64_t r1 = std::min(rows, r0 + chunk);
    if (r0 < r1) pool.emplace_back(run_rows, r0, r1);
  }
  run_rows(0, std::min(rows, chunk));
  for (auto& th : pool) th.join();
}

// Fused parallel final-layer RMSNorm + AdaLN modulation + linear projection +
// Euler update (`rows_inout += dt * pred`) with one scratch vector per thread.
void ApplyFinalLayerEuler(const uint16_t* x_out_bf, int64_t C,
                          const int32_t* pos, const int32_t* mask, int64_t n_tok,
                          const int32_t* inv_idx, const float* fl_mod, const float* fl_nw,
                          const float* fl_w, const float* fl_b, int64_t out_d,
                          float dt, float* rows_inout) {
  if (n_tok <= 0 || out_d <= 0) return;
  auto run_range = [&](int64_t i0, int64_t i1) {
    std::vector<float> row(size_t(C), 0.0f);
    for (int64_t i = i0; i < i1; ++i) {
      if (mask[i] == 0) continue;
      int64_t p = pos[i];
      const uint16_t* xp = x_out_bf + size_t(p * C);
      float ss = 0.0f;
      for (int64_t c = 0; c < C; ++c) {
        float v = Bf16ToFloat(xp[c]);
        row[size_t(c)] = v;
        ss += v * v;
      }
      float inv = 1.0f / std::sqrt(ss / float(C) + 1e-5f);
      int64_t ti = inv_idx[p];
      const float* sh_ptr = fl_mod + size_t(ti * 2 * C);
      const float* sc_ptr = sh_ptr + size_t(C);
      for (int64_t c = 0; c < C; ++c) {
        float nv = Bf16ToFloat(FloatToBf16(row[size_t(c)] * (inv * fl_nw[c])));
        row[size_t(c)] = nv * (1.0f + sc_ptr[c]) + sh_ptr[c];
      }
      float* dst = rows_inout + size_t(i * out_d);
      int64_t o = 0;
      for (; o + 3 < out_d; o += 4) {
        const float* w0 = fl_w + size_t((o + 0) * C);
        const float* w1 = fl_w + size_t((o + 1) * C);
        const float* w2 = fl_w + size_t((o + 2) * C);
        const float* w3 = fl_w + size_t((o + 3) * C);
        float a0 = fl_b[o + 0], a1 = fl_b[o + 1], a2 = fl_b[o + 2], a3 = fl_b[o + 3];
        for (int64_t k = 0; k < C; ++k) {
          float rv = row[size_t(k)];
          a0 += rv * w0[k];
          a1 += rv * w1[k];
          a2 += rv * w2[k];
          a3 += rv * w3[k];
        }
        dst[o + 0] += dt * a0;
        dst[o + 1] += dt * a1;
        dst[o + 2] += dt * a2;
        dst[o + 3] += dt * a3;
      }
      for (; o < out_d; ++o) {
        const float* wo = fl_w + size_t(o * C);
        float acc = fl_b[o];
        for (int64_t k = 0; k < C; ++k) acc += row[size_t(k)] * wo[k];
        dst[o] += dt * acc;
      }
    }
  };
  unsigned hw = std::thread::hardware_concurrency();
  int64_t n_threads = (n_tok > 1 && n_tok * C * out_d >= (1LL << 20) && hw > 1)
                          ? std::min<int64_t>(n_tok, std::min<int64_t>(16, hw))
                          : 1;
  if (n_threads <= 1) {
    run_range(0, n_tok);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(size_t(n_threads - 1));
  int64_t chunk = (n_tok + n_threads - 1) / n_threads;
  for (int64_t t = 1; t < n_threads; ++t) {
    int64_t i0 = t * chunk;
    int64_t i1 = std::min(n_tok, i0 + chunk);
    if (i0 < i1) pool.emplace_back(run_range, i0, i1);
  }
  run_range(0, std::min(n_tok, chunk));
  for (auto& th : pool) th.join();
}

std::vector<float> H3FlowSigmas(int steps, float shift) {
  std::vector<float> s(size_t(steps + 1), 0.0f);
  for (int i = 0; i < steps; ++i) {
    float lin = steps == 1 ? 1.0f : float(1.0 - double(i) / double(steps));
    s[size_t(i)] = (shift * lin) / (1.0f + (shift - 1.0f) * lin);
  }
  return s;
}

std::vector<float> H3TimeEmbed(const float* table, int64_t grid, int64_t dim,
                               const std::vector<float>& ts) {
  std::vector<float> out(size_t(ts.size()) * size_t(dim), 0.0f);
  for (size_t i = 0; i < ts.size(); ++i) {
    float t = std::max(0.0f, std::min(1.0f, ts[i]));
    float pos = t * float(grid - 1);
    int64_t lo = std::min<int64_t>(int64_t(std::floor(pos)), grid - 2);
    float frac = pos - float(lo);
    for (int64_t d = 0; d < dim; ++d) {
      float v0 = table[size_t(lo * dim + d)];
      float v1 = table[size_t((lo + 1) * dim + d)];
      out[i * size_t(dim) + size_t(d)] = v0 + frac * (v1 - v0);
    }
  }
  return out;
}

std::vector<uint16_t> BuildHadamard256Bf16(int rot) {
  std::vector<float> h(256 * 256, 0.0f);
  if (rot == 1) {
    // Sylvester H256 normalized by 1/16.
    h[0] = 1.0f;
    for (int sz = 1; sz < 256; sz *= 2) {
      for (int r = 0; r < sz; ++r) {
        for (int c = 0; c < sz; ++c) {
          float v = h[size_t(r * 256 + c)];
          h[size_t(r * 256 + c + sz)] = v;
          h[size_t((r + sz) * 256 + c)] = v;
          h[size_t((r + sz) * 256 + c + sz)] = -v;
        }
      }
    }
    for (float& v : h) v /= 16.0f;
  } else {
    // Regular H256 = H4^{kron 4} normalized by 1/16 (ComfyUI ConvRot).
    static constexpr float kH4[4][4] = {
        { 0.5f,  0.5f,  0.5f, -0.5f},
        { 0.5f,  0.5f, -0.5f,  0.5f},
        { 0.5f, -0.5f,  0.5f,  0.5f},
        {-0.5f,  0.5f,  0.5f,  0.5f},
    };
    for (int r = 0; r < 256; ++r) {
      for (int c = 0; c < 256; ++c) {
        float v = 1.0f;
        int rr = r, cc = c;
        for (int k = 0; k < 4; ++k) {
          v *= kH4[rr & 3][cc & 3];
          rr >>= 2;
          cc >>= 2;
        }
        h[size_t(r * 256 + c)] = v;
      }
    }
  }
  std::vector<uint16_t> out(256 * 256);
  for (size_t i = 0; i < out.size(); ++i) out[i] = FloatToBf16(h[i]);
  return out;
}

// Interleaves [2F, K] gate+up rows ([gate_0..F-1; up_0..F-1]) into `ff13_block`-row
// alternating [half gate, half up] chunks matching GM_EPI=3 SwiGLU.
template <typename T>
void InterleaveFf13Rows(const T* src, T* dst, int64_t ffn, int64_t cols, int64_t ff13_block) {
  if (ff13_block <= 0 || ff13_block % 2 != 0)
    throw std::runtime_error("h3: invalid ff13_block " + std::to_string(ff13_block));
  const int64_t half = ff13_block / 2;
  if (ffn % half != 0)
    throw std::runtime_error("h3: ffn " + std::to_string(ffn) +
                             " not divisible by ff13_block/2=" + std::to_string(half));
  const int64_t chunks = ffn / half;
  const T* gate = src;
  const T* up = src + size_t(ffn * cols);
  const size_t chunk_bytes = size_t(half * cols) * sizeof(T);
  auto copy_range = [&](int64_t c0, int64_t c1) {
    for (int64_t c = c0; c < c1; ++c) {
      std::memcpy(dst + size_t((2 * c) * half * cols), gate + size_t(c * half * cols), chunk_bytes);
      std::memcpy(dst + size_t((2 * c + 1) * half * cols), up + size_t(c * half * cols), chunk_bytes);
    }
  };
  unsigned hw = std::thread::hardware_concurrency();
  int64_t n_threads = (chunks >= 4 && size_t(ffn * cols) * sizeof(T) >= (4u << 20) && hw > 1)
                          ? std::min<int64_t>(chunks, std::min<int64_t>(8, hw))
                          : 1;
  if (n_threads <= 1) {
    copy_range(0, chunks);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(size_t(n_threads - 1));
  int64_t step = (chunks + n_threads - 1) / n_threads;
  for (int64_t t = 1; t < n_threads; ++t) {
    int64_t c0 = t * step;
    int64_t c1 = std::min(chunks, c0 + step);
    if (c0 < c1) pool.emplace_back(copy_range, c0, c1);
  }
  copy_range(0, std::min(chunks, step));
  for (auto& th : pool) th.join();
}

void BuildH3RopeTablesFromPositions(const float* pos_xyz, int64_t n_live, int64_t bucket,
                                    const float* inv_freq, int64_t freq_dim, int64_t rot_dim,
                                    std::vector<float>* cos_pad, std::vector<float>* sin_pad) {
  cos_pad->assign(size_t(bucket * 128), 1.0f);
  sin_pad->assign(size_t(bucket * 128), 0.0f);
  if (rot_dim <= 0) return;
  const int64_t half = rot_dim / 2;
  if (3 * freq_dim != half)
    throw std::runtime_error("h3: 3 * inv_freq != rot_dim / 2");
  for (int64_t r = 0; r < n_live; ++r) {
    float* cr = cos_pad->data() + size_t(r * 128);
    float* sr = sin_pad->data() + size_t(r * 128);
    for (int64_t ax = 0; ax < 3; ++ax) {
      float p = pos_xyz[size_t(r * 3 + ax)];
      for (int64_t f = 0; f < freq_dim; ++f) {
        int64_t idx = ax * freq_dim + f;
        float ang = p * inv_freq[size_t(f)];
        float c = std::cos(ang), s = std::sin(ang);
        cr[size_t(idx)] = c;
        cr[size_t(half + idx)] = c;
        sr[size_t(idx)] = -s;
        sr[size_t(half + idx)] = s;
      }
    }
  }
}

std::vector<float> ReadAsFloatPrefixed(const SafeTensorsFile& st, const std::string& pfx,
                                       const std::string& name) {
  std::string key = pfx + name;
  if (!st.Has(key) && !pfx.empty() && st.Has(name)) key = name;
  return ReadAsFloat(st, key);
}

// Reusable host-side staged H3 block buffers read via sequential pread()
// (avoids per-block ~570 MB mmap/page-zero/munmap churn and overlayfs random
// 4 KB mmap page-fault stalls inside PJRT H2D threads).
struct StagedH3Block {
  std::vector<float> norm1_w, norm2_w, adaln_w, adaln_b, qn, kn;
  std::vector<int8_t> wqkv, wo, w13, w2;
  std::vector<float> sqkv, so, s13, s2;
  std::vector<int8_t> fc1_raw;
  std::vector<float> fc1_s_raw;
  std::vector<uint8_t> tmp_bf16;
};

int RunH3Inference(const EngineOptions& opt, const KernelBundle& kb, int layers) {
  const int resident = std::clamp(opt.resident, 0, layers);
  const int group = opt.group_layers;
  if (group < 1 || (group > 1 && group > resident))
    throw std::invalid_argument("h3: --group-layers must be 1 or fit in the resident layer count");

  std::string plugin_path = opt.plugin_path;
  if (plugin_path.empty()) {
    if (const char* env = std::getenv("TUDA_PJRT_PLUGIN"); env && *env) plugin_path = env;
    else throw std::invalid_argument("pass --plugin /path/to/libtpu.so or set TUDA_PJRT_PLUGIN");
  }
  SafeTensorsFile wf = SafeTensorsFile::Open(opt.weights_path);
  SafeTensorsFile inf = SafeTensorsFile::Open(opt.inputs_path);

  // Auto-detect raw ComfyUI checkpoint (with optional model.diffusion_model. prefix)
  // vs pre-packed flat checkpoint (blocks.0.wqkv / blocks.0.w13).
  std::string wpfx;
  if (wf.Has("model.diffusion_model.blocks.0.attn.qkv_proj.weight") ||
      wf.Has("model.diffusion_model.blocks.0.wqkv")) {
    wpfx = "model.diffusion_model.";
  }
  const bool raw_ckpt = wf.Has(wpfx + "blocks.0.attn.qkv_proj.weight");
  const int64_t ff13_block =
      opt.ff13_block > 0 ? opt.ff13_block : (kb.ff13_block > 0 ? kb.ff13_block : 256);
  if (kb.ff13_block > 0 && ff13_block != kb.ff13_block)
    throw std::invalid_argument("h3: --ff13-block must match the compiled bundle");
  if (!raw_ckpt && kb.ff13_block > 0) {
    if (auto it = wf.Metadata().find("ff13_block"); it != wf.Metadata().end() && !it->second.empty()) {
      int64_t packed = std::stoll(it->second);
      if (packed != kb.ff13_block) {
        throw std::runtime_error("packed weights ff13_block (" + std::to_string(packed) +
                                 ") != bundle ff13_block (" + std::to_string(kb.ff13_block) + ")");
      }
    }
  }
  const int64_t S = tuda::runtime::ParseMlirTensorType(kb.Sig("h3_rms_mod").operand_types[1]).dims[0];
  const int64_t C = tuda::runtime::ParseMlirTensorType(kb.Sig("h3_rms_mod").operand_types[1]).dims[1];
  const int64_t A = tuda::runtime::ParseMlirTensorType(kb.Sig("h3_qk_norm_rope").result_types[0]).dims[1];
  const int64_t Q = 3 * A;
  const int64_t F = tuda::runtime::ParseMlirTensorType(kb.Sig("gemm_ff2").operand_types[1]).dims[1];
  const int64_t mod_rows =
      tuda::runtime::ParseMlirTensorType(kb.Sig("h3_rms_mod").operand_types[4]).dims[0];
  const int64_t t_buckets = mod_rows / 3;
  const std::string adaln_k0 =
      raw_ckpt ? (wpfx + "blocks.0.adaln_proj.linear.weight") : (wpfx + "blocks.0.adaln_w");
  const int64_t time_dim = opt.time_dim > 0 ? opt.time_dim : wf.Get(adaln_k0).shape.at(1);

  // Edge weights on host (tiny relative to 20 GB block stack).
  std::vector<float> adaln_tab;
  int64_t adaln_grid = 0;
  if (wf.Has(wpfx + "adaln_t_table")) {
    adaln_grid = wf.Get(wpfx + "adaln_t_table").shape.at(0);
    adaln_tab = ReadAsFloatPrefixed(wf, wpfx, "adaln_t_table");
  } else if (wf.Has("adaln_t_table")) {
    adaln_grid = wf.Get("adaln_t_table").shape.at(0);
    adaln_tab = ReadAsFloat(wf, "adaln_t_table");
  }
  auto vp_w = ReadAsFloatPrefixed(wf, wpfx, "video_patch_proj.weight");
  auto vp_b = ReadAsFloatPrefixed(wf, wpfx, "video_patch_proj.bias");
  auto ap_w = ReadAsFloatPrefixed(wf, wpfx, "audio_patch_proj.weight");
  auto ap_b = ReadAsFloatPrefixed(wf, wpfx, "audio_patch_proj.bias");
  auto fl_nw = ReadAsFloatPrefixed(wf, wpfx, "final_layer.norm.weight");
  auto fl_aw = ReadAsFloatPrefixed(wf, wpfx, "final_layer.adaln_proj.linear.weight");
  auto fl_ab = ReadAsFloatPrefixed(wf, wpfx, "final_layer.adaln_proj.linear.bias");
  auto fl_vw = ReadAsFloatPrefixed(wf, wpfx, "final_layer.video_out.weight");
  auto fl_vb = ReadAsFloatPrefixed(wf, wpfx, "final_layer.video_out.bias");
  auto fl_aw_o = ReadAsFloatPrefixed(wf, wpfx, "final_layer.audio_out.weight");
  auto fl_ab_o = ReadAsFloatPrefixed(wf, wpfx, "final_layer.audio_out.bias");
  const int64_t vid_dim = wf.Get(wf.Has(wpfx + "video_patch_proj.weight")
                                     ? (wpfx + "video_patch_proj.weight")
                                     : "video_patch_proj.weight").shape.at(1);
  const int64_t aud_dim = wf.Get(wf.Has(wpfx + "audio_patch_proj.weight")
                                     ? (wpfx + "audio_patch_proj.weight")
                                     : "audio_patch_proj.weight").shape.at(1);

  // The host projections and staged uploads use bundle dimensions, not
  // checkpoint dimensions. Validate their sizes before accessing raw pointers.
  auto require_size = [](const std::string& name, const auto& data, int64_t count) {
    if (count < 0 || data.size() != size_t(count))
      throw std::runtime_error("h3: invalid " + name + " size (expected " +
                               std::to_string(count) + ", got " + std::to_string(data.size()) + ")");
  };
  if (time_dim < 1 || adaln_grid < 2 || vid_dim < 1 || aud_dim < 1 ||
      kb.rot_dim < 0 || kb.rot_dim > 128)
    throw std::runtime_error("h3: invalid model dimensions or missing adaln_t_table");
  require_size("adaln_t_table", adaln_tab, adaln_grid * time_dim);
  require_size("video_patch_proj.weight", vp_w, C * vid_dim);
  require_size("video_patch_proj.bias", vp_b, C);
  require_size("audio_patch_proj.weight", ap_w, C * aud_dim);
  require_size("audio_patch_proj.bias", ap_b, C);
  require_size("final norm", fl_nw, C);
  require_size("final AdaLN weight", fl_aw, 2 * C * time_dim);
  require_size("final AdaLN bias", fl_ab, 2 * C);
  require_size("video output weight", fl_vw, vid_dim * C);
  require_size("video output bias", fl_vb, vid_dim);
  require_size("audio output weight", fl_aw_o, aud_dim * C);
  require_size("audio output bias", fl_ab_o, aud_dim);

  // Conditioned swap inputs.
  auto ref_text = ReadAsFloat(inf, "refined_text");
  auto video_rows = ReadAsFloat(inf, "video_rows");
  auto audio_rows = inf.Has("audio_rows") ? ReadAsFloat(inf, "audio_rows") : std::vector<float>{};
  auto text_pos = ReadAsInt32(inf, "text_positions");
  auto video_pos = ReadAsInt32(inf, "video_positions");
  auto audio_pos = inf.Has("audio_positions") ? ReadAsInt32(inf, "audio_positions") : std::vector<int32_t>{};
  auto vid_mask = ReadAsInt32(inf, "video_update_mask");
  auto aud_mask = inf.Has("audio_update_mask") ? ReadAsInt32(inf, "audio_update_mask") : std::vector<int32_t>{};
  auto token_tags = ReadAsInt32(inf, "token_tags");

  const int64_t n_live = int64_t(token_tags.size());
  if (n_live < 1 || n_live > S)
    throw std::runtime_error("h3: live length outside bucket " + std::to_string(S));
  std::vector<bool> occupied(size_t(n_live), false);
  auto check_positions = [&](const std::vector<int32_t>& positions) {
    for (int32_t p : positions) {
      if (p < 0 || p >= n_live || occupied[size_t(p)])
        throw std::runtime_error("h3: duplicate or out-of-range token position");
      occupied[size_t(p)] = true;
    }
  };
  check_positions(text_pos);
  check_positions(video_pos);
  check_positions(audio_pos);
  require_size("refined_text", ref_text, int64_t(text_pos.size()) * C);
  require_size("video_rows", video_rows, int64_t(video_pos.size()) * vid_dim);
  require_size("audio_rows", audio_rows, int64_t(audio_pos.size()) * aud_dim);
  require_size("video_update_mask", vid_mask, video_pos.size());
  require_size("audio_update_mask", aud_mask, audio_pos.size());
  std::vector<float> cos_pad(size_t(S * 128), 1.0f), sin_pad(size_t(S * 128), 0.0f);
  if (inf.Has("cos_t") && inf.Has("sin_t")) {
    auto cos_in = ReadAsFloat(inf, "cos_t");
    auto sin_in = ReadAsFloat(inf, "sin_t");
    if (cos_in.size() < size_t(n_live * 128) || sin_in.size() < size_t(n_live * 128))
      throw std::runtime_error("h3: short cosine or sine table");
    std::memcpy(cos_pad.data(), cos_in.data(), size_t(n_live * 128) * sizeof(float));
    std::memcpy(sin_pad.data(), sin_in.data(), size_t(n_live * 128) * sizeof(float));
  } else if (inf.Has("position_ids")) {
    auto pos_ids = ReadAsFloat(inf, "position_ids");
    if (pos_ids.size() < size_t(n_live * 3))
      throw std::runtime_error("h3: short position_ids");
    std::vector<float> inv_freq;
    if (wf.Has(wpfx + "rope.inv_freq")) inv_freq = ReadAsFloatPrefixed(wf, wpfx, "rope.inv_freq");
    else if (wf.Has("rope.inv_freq")) inv_freq = ReadAsFloat(wf, "rope.inv_freq");
    else {
      int64_t fd = std::max<int64_t>(1, kb.rot_dim / 6);
      inv_freq.resize(size_t(fd));
      for (int64_t i = 0; i < fd; ++i)
        inv_freq[size_t(i)] = float(std::exp(-std::log(10000.0) * double(i) / double(fd)));
    }
    BuildH3RopeTablesFromPositions(pos_ids.data(), n_live, S, inv_freq.data(),
                                   int64_t(inv_freq.size()), kb.rot_dim, &cos_pad, &sin_pad);
  } else {
    throw std::runtime_error("h3: inputs must provide either (cos_t, sin_t) or position_ids");
  }

  std::vector<float> v_sig = inf.Has("video_sigmas") ? ReadAsFloat(inf, "video_sigmas")
                                                     : H3FlowSigmas(opt.steps, 12.0f);
  std::vector<float> a_sig = inf.Has("audio_sigmas") ? ReadAsFloat(inf, "audio_sigmas")
                                                     : H3FlowSigmas(opt.steps, 3.0f);
  const int n_steps = int(v_sig.size()) - 1;
  if (n_steps < 1 || a_sig.size() != v_sig.size())
    throw std::runtime_error("h3: invalid video_sigmas / audio_sigmas");

  auto plugin = tuda::pjrt::Plugin::Load(plugin_path);
  auto client = tuda::pjrt::Client::Create(plugin);
  auto ms_since = [](std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  };

  // Upload static buffers.
  int32_t n_val = int32_t(n_live);
  auto n_buf = client.FromHost(&n_val, PJRT_Buffer_Type_S32, {});
  std::vector<tuda::pjrt::Buffer> attn_bufs;
  if (kb.self_attn == "varlen") {
    auto sa_s = kb.Sig("attn_self");
    int64_t max_p1 = tuda::runtime::ParseMlirTensorType(sa_s.operand_types[0]).dims[0];
    std::vector<int32_t> cu(size_t(max_p1), 0);
    cu[1] = int32_t(n_live);
    int32_t nseqs = 1;
    attn_bufs.push_back(client.FromHost(cu.data(), PJRT_Buffer_Type_S32, {max_p1}));
    attn_bufs.push_back(client.FromHost(&nseqs, PJRT_Buffer_Type_S32, {1}));
  } else if (kb.self_attn == "routed") {
    auto sa_s = kb.Sig("attn_self");
    int64_t rfa_bk = tuda::runtime::ParseMlirTensorType(sa_s.operand_types[4]).dims[2];
    int64_t rfa_nk = S / rfa_bk;
    std::vector<int32_t> prot(size_t(rfa_nk), 0);
    if (inf.Has("protected_kv")) {
      auto pin = ReadAsInt32(inf, "protected_kv");
      require_size("protected_kv", pin, rfa_nk);
      prot = std::move(pin);
    } else {
      // Protect non-video tokens (text, audio), frozen still refs, and live tail tile.
      for (int64_t i = 0; i < n_live; ++i) {
        if (token_tags[size_t(i)] != 0) prot[size_t(i / rfa_bk)] = 1;
      }
      if (n_live > 0) prot[size_t((n_live - 1) / rfa_bk)] = 1;
    }
    float ratio_val = opt.kv_ratio;
    attn_bufs.push_back(client.FromHost(prot.data(), PJRT_Buffer_Type_S32, {rfa_nk}));
    attn_bufs.push_back(client.FromHost(&ratio_val, PJRT_Buffer_Type_F32, {}));
  }
  auto cos_buf = client.FromHost(cos_pad.data(), PJRT_Buffer_Type_F32, {S, 128});
  auto sin_buf = client.FromHost(sin_pad.data(), PJRT_Buffer_Type_F32, {S, 128});
  tuda::pjrt::Buffer had_buf = [&]() {
    if (wf.Has("had")) return wf.ToDevice(client, "had");
    auto had_u16 = BuildHadamard256Bf16(kb.rot);
    return client.FromHost(had_u16.data(), PJRT_Buffer_Type_BF16, {256, 256});
  }();

  // Read one layer via sequential pread() into host staging memory (avoids
  // overlayfs random 4 KB mmap page-fault stalls inside PJRT H2D threads).
  auto read_f32_pread = [&](const std::string& name, std::vector<float>* out,
                            std::vector<uint8_t>* raw_tmp) {
    const auto& info = wf.Get(name);
    size_t n = 1;
    for (int64_t d : info.shape) n *= size_t(d);
    out->resize(n);
    if (info.dtype == "F32") {
      wf.ReadInto(name, out->data(), n * sizeof(float));
    } else if (info.dtype == "BF16") {
      raw_tmp->resize(info.data_size);
      wf.ReadInto(name, raw_tmp->data(), info.data_size);
      const auto* bp = reinterpret_cast<const uint16_t*>(raw_tmp->data());
      for (size_t i = 0; i < n; ++i) (*out)[i] = Bf16ToFloat(bp[i]);
    } else if (info.dtype == "F16") {
      raw_tmp->resize(info.data_size);
      wf.ReadInto(name, raw_tmp->data(), info.data_size);
      const auto* fp = reinterpret_cast<const uint16_t*>(raw_tmp->data());
      for (size_t i = 0; i < n; ++i) (*out)[i] = F16ToFloat(fp[i]);
    } else {
      throw std::runtime_error("h3: unsupported float weight dtype " + info.dtype + " for " + name);
    }
  };
  auto read_i8_pread = [&](const std::string& name, std::vector<int8_t>* out) {
    const auto& info = wf.Get(name);
    if (info.dtype != "I8")
      throw std::runtime_error("h3: expected I8 weight for " + name + ", got " + info.dtype);
    out->resize(info.data_size);
    wf.ReadInto(name, out->data(), info.data_size);
  };
  // Persistent reusable staging buffers, one per concurrent load: allocated on
  // first use and kept across blocks and steps (no per-block page churn).
  const int max_loads = opt.prefetch > 0 ? opt.prefetch : kH3Prefetch;
  std::vector<StagedH3Block> staged_slots(static_cast<size_t>(max_loads));
  std::vector<StagedH3Block*> free_slots;
  for (auto& slot : staged_slots) free_slots.push_back(&slot);
  std::mutex slots_mutex;
  auto stage_block_host = [&](int l, StagedH3Block* b) {
    std::string pre = wpfx + "blocks." + std::to_string(l) + ".";
    // Parallel pread() of the 4 large INT8 weight matrices (~384 MB/block).
    const std::string k_qkv = raw_ckpt ? (pre + "attn.qkv_proj.weight") : (pre + "wqkv");
    const std::string k_o = raw_ckpt ? (pre + "attn.out_proj.weight") : (pre + "wo");
    const std::string k_13 = raw_ckpt ? (pre + "mlp.fc1.weight") : (pre + "w13");
    const std::string k_2 = raw_ckpt ? (pre + "mlp.fc2.weight") : (pre + "w2");
    std::vector<int8_t>* dst_13 = raw_ckpt ? &b->fc1_raw : &b->w13;
    auto t_qkv = std::async(std::launch::async, [&]() { read_i8_pread(k_qkv, &b->wqkv); });
    auto t_o = std::async(std::launch::async, [&]() { read_i8_pread(k_o, &b->wo); });
    auto t_2 = std::async(std::launch::async, [&]() { read_i8_pread(k_2, &b->w2); });
    read_i8_pread(k_13, dst_13);
    if (raw_ckpt) {
      read_f32_pread(pre + "norm1.weight", &b->norm1_w, &b->tmp_bf16);
      read_f32_pread(pre + "norm2.weight", &b->norm2_w, &b->tmp_bf16);
      read_f32_pread(pre + "adaln_proj.linear.weight", &b->adaln_w, &b->tmp_bf16);
      read_f32_pread(pre + "adaln_proj.linear.bias", &b->adaln_b, &b->tmp_bf16);
      read_f32_pread(pre + "attn.q_norm.weight", &b->qn, &b->tmp_bf16);
      read_f32_pread(pre + "attn.k_norm.weight", &b->kn, &b->tmp_bf16);
      read_f32_pread(pre + "attn.qkv_proj.weight_scale", &b->sqkv, &b->tmp_bf16);
      read_f32_pread(pre + "attn.out_proj.weight_scale", &b->so, &b->tmp_bf16);
      read_f32_pread(pre + "mlp.fc1.weight_scale", &b->fc1_s_raw, &b->tmp_bf16);
      require_size(k_13, b->fc1_raw, 2 * F * C);
      require_size(pre + "mlp.fc1.weight_scale", b->fc1_s_raw, 2 * F);
      b->s13.resize(b->fc1_s_raw.size());
      InterleaveFf13Rows(b->fc1_s_raw.data(), b->s13.data(), F, 1, ff13_block);
      read_f32_pread(pre + "mlp.fc2.weight_scale", &b->s2, &b->tmp_bf16);
      b->w13.resize(b->fc1_raw.size());
      InterleaveFf13Rows(b->fc1_raw.data(), b->w13.data(), F, C, ff13_block);
    } else {
      read_f32_pread(pre + "norm1_w", &b->norm1_w, &b->tmp_bf16);
      read_f32_pread(pre + "norm2_w", &b->norm2_w, &b->tmp_bf16);
      read_f32_pread(pre + "adaln_w", &b->adaln_w, &b->tmp_bf16);
      read_f32_pread(pre + "adaln_b", &b->adaln_b, &b->tmp_bf16);
      read_f32_pread(pre + "qn", &b->qn, &b->tmp_bf16);
      read_f32_pread(pre + "kn", &b->kn, &b->tmp_bf16);
      read_f32_pread(pre + "sqkv", &b->sqkv, &b->tmp_bf16);
      read_f32_pread(pre + "so", &b->so, &b->tmp_bf16);
      read_f32_pread(pre + "s13", &b->s13, &b->tmp_bf16);
      read_f32_pread(pre + "s2", &b->s2, &b->tmp_bf16);
    }
    t_qkv.get();
    t_o.get();
    t_2.get();
    require_size(pre + "norm1", b->norm1_w, C);
    require_size(pre + "norm2", b->norm2_w, C);
    require_size(pre + "adaln_w", b->adaln_w, 18 * C * time_dim);
    require_size(pre + "adaln_b", b->adaln_b, 18 * C);
    require_size(pre + "qn", b->qn, 128);
    require_size(pre + "kn", b->kn, 128);
    require_size(k_qkv, b->wqkv, Q * C);
    require_size(pre + "sqkv", b->sqkv, Q);
    require_size(k_o, b->wo, C * A);
    require_size(pre + "so", b->so, C);
    require_size(k_13, b->w13, 2 * F * C);
    require_size(pre + "s13", b->s13, 2 * F);
    require_size(k_2, b->w2, C * F);
    require_size(pre + "s2", b->s2, C);
  };
  auto upload_staged_block = [&](const StagedH3Block& b) {
    return client.FromHostBatch({
        {b.norm1_w.data(), PJRT_Buffer_Type_F32, {1, C}},
        {b.norm2_w.data(), PJRT_Buffer_Type_F32, {1, C}},
        {b.adaln_w.data(), PJRT_Buffer_Type_F32, {18 * C, time_dim}},
        {b.adaln_b.data(), PJRT_Buffer_Type_F32, {18 * C}},
        {b.qn.data(), PJRT_Buffer_Type_F32, {1, 128}},
        {b.kn.data(), PJRT_Buffer_Type_F32, {1, 128}},
        {b.wqkv.data(), PJRT_Buffer_Type_S8, {Q, C}},
        {b.sqkv.data(), PJRT_Buffer_Type_F32, {1, Q}},
        {b.wo.data(), PJRT_Buffer_Type_S8, {C, A}},
        {b.so.data(), PJRT_Buffer_Type_F32, {1, C}},
        {b.w13.data(), PJRT_Buffer_Type_S8, {2 * F, C}},
        {b.s13.data(), PJRT_Buffer_Type_F32, {1, 2 * F}},
        {b.w2.data(), PJRT_Buffer_Type_S8, {C, F}},
        {b.s2.data(), PJRT_Buffer_Type_F32, {1, C}},
    });
  };
  const plan::Program program = BuildH3Program(kb, layers, time_dim);
  // At most max_loads calls overlap (plan::Plan::prefetch), so a slot is free.
  plan::WeightStore weights([&](int l) {
    struct Slot {
      std::vector<StagedH3Block*>& free;
      std::mutex& mutex;
      StagedH3Block* block;
      ~Slot() {
        std::lock_guard<std::mutex> lock(mutex);
        free.push_back(block);
      }
    };
    auto acquire = [&] {
      std::lock_guard<std::mutex> lock(slots_mutex);
      if (free_slots.empty()) throw std::logic_error("h3: more concurrent loads than staging slots");
      StagedH3Block* block = free_slots.back();
      free_slots.pop_back();
      return block;
    };
    Slot slot{free_slots, slots_mutex, acquire()};
    stage_block_host(l, slot.block);
    return upload_staged_block(*slot.block);
  });
  plan::ExecutorOptions exec_opt;
  exec_opt.cache_dir = opt.cache_dir;
  exec_opt.on_compile = [&](const plan::CompiledModule& m) {
    std::cout << (opt.cache_dir.empty() ? "compiled"
                                        : m.cache_hit ? "loaded from cache" : "compiled and cached")
              << " " << m.name << " (" << kb.self_attn << (raw_ckpt ? ", raw ckpt" : ", packed ckpt")
              << ") in " << m.ms << " ms\n";
  };
  // Compiles the plan and uploads the resident blocks.
  std::optional<plan::Executor> stack;
  if (!opt.tune_plan)
    stack.emplace(client, program, plan::MakePlan(program, group, resident, std::max(opt.inflight, 1), max_loads),
                  &weights, exec_opt);

  const int64_t n_t = int64_t(text_pos.size());
  const int64_t n_v = int64_t(video_pos.size());
  const int64_t n_a = int64_t(audio_pos.size());
  std::vector<uint16_t> x_bf16(size_t(S * C), 0);
  std::vector<int32_t> mod_idx(size_t(S), 0);
  std::vector<int32_t> inv_idx(size_t(n_live), 0);

  for (int step = 0; step < n_steps; ++step) {
    auto ts0 = std::chrono::steady_clock::now();
    float tv = 1.0f - v_sig[size_t(step)];
    float ta = 1.0f - a_sig[size_t(step)];
    std::vector<float> uniq_t(size_t(t_buckets), 0.0f);
    uniq_t[0] = tv;
    if (t_buckets > 1) uniq_t[1] = ta;
    auto adaln_in = H3TimeEmbed(adaln_tab.data(), adaln_grid, time_dim, uniq_t);

    std::fill(x_bf16.begin(), x_bf16.end(), uint16_t(0));
    std::fill(mod_idx.begin(), mod_idx.end(), int32_t(0));
    for (int64_t i = 0; i < n_t; ++i) {
      int64_t p = text_pos[size_t(i)];
      for (int64_t c = 0; c < C; ++c)
        x_bf16[size_t(p * C + c)] = FloatToBf16(ref_text[size_t(i * C + c)]);
      inv_idx[size_t(p)] = 0;
      mod_idx[size_t(p)] = 0 * 3 + 1;
    }
    ProjectScatterBf16(video_rows.data(), n_v, vid_dim, vp_w.data(), vp_b.data(), C,
                       video_pos.data(), x_bf16.data());
    for (int64_t i = 0; i < n_v; ++i) {
      int64_t p = video_pos[size_t(i)];
      int32_t ti = (vid_mask[size_t(i)] != 0) ? 0 : (t_buckets > 2 ? 2 : 0);
      inv_idx[size_t(p)] = ti;
      mod_idx[size_t(p)] = ti * 3 + 0;
    }
    if (n_a > 0) {
      ProjectScatterBf16(audio_rows.data(), n_a, aud_dim, ap_w.data(), ap_b.data(), C,
                         audio_pos.data(), x_bf16.data());
      for (int64_t i = 0; i < n_a; ++i) {
        int64_t p = audio_pos[size_t(i)];
        int32_t ti = (aud_mask[size_t(i)] != 0) ? (t_buckets > 1 ? 1 : 0)
                                                : (t_buckets > 3 ? 3 : 0);
        inv_idx[size_t(p)] = ti;
        mod_idx[size_t(p)] = ti * 3 + 2;
      }
    }

    auto x_buf = client.FromHost(x_bf16.data(), PJRT_Buffer_Type_BF16, {S, C});
    auto adaln_buf = client.FromHost(adaln_in.data(), PJRT_Buffer_Type_F32, {t_buckets, time_dim});
    auto midx_buf = client.FromHost(mod_idx.data(), PJRT_Buffer_Type_S32, {S});

    // In the order of BuildH3Program.
    std::vector<const tuda::pjrt::Buffer*> args{&n_buf};
    for (const auto& ab : attn_bufs) args.push_back(&ab);
    args.insert(args.end(), {&x_buf, &adaln_buf, &midx_buf, &cos_buf, &sin_buf, &had_buf});
    if (opt.tune_plan)  // rows past the live length are padding
      return TunePlan(opt, client, program, resident, args, &weights, exec_opt,
                      {size_t(n_live * C) * sizeof(uint16_t)});
    auto t_stack0 = std::chrono::steady_clock::now();
    // Free the embedded rows after the first dispatch, not after the stack.
    auto outs = stack->Run(args, [&](int i) {
      if (args[size_t(i)] == &x_buf) x_buf = tuda::pjrt::Buffer();
    });
    x_buf = std::move(outs.at(0));
    double stack_ms = ms_since(t_stack0);
    auto x_out_bf = x_buf.ToHostAs<uint16_t>();
    auto fl_mod = LinearF32(adaln_in.data(), t_buckets, time_dim, fl_aw.data(), fl_ab.data(), 2 * C);
    float dv = v_sig[size_t(step + 1)] - v_sig[size_t(step)];
    ApplyFinalLayerEuler(x_out_bf.data(), C, video_pos.data(), vid_mask.data(), n_v,
                         inv_idx.data(), fl_mod.data(), fl_nw.data(),
                         fl_vw.data(), fl_vb.data(), vid_dim, dv, video_rows.data());
    if (n_a > 0) {
      float da = a_sig[size_t(step + 1)] - a_sig[size_t(step)];
      ApplyFinalLayerEuler(x_out_bf.data(), C, audio_pos.data(), aud_mask.data(), n_a,
                           inv_idx.data(), fl_mod.data(), fl_nw.data(),
                           fl_aw_o.data(), fl_ab_o.data(), aud_dim, da, audio_rows.data());
    }
    std::cout << "  h3 step " << step << ": " << ms_since(ts0) << " ms (" << layers
              << "blk_stack=" << stack_ms << " ms";
    if (group > 1 || opt.inflight > 1)
      std::cout << ", num_dispatches=" << stack->schedule().steps.size();
    std::cout << ")\n" << std::flush;
  }

  std::vector<SafeTensorWrite> save = {
      {"video_rows", "F32", {n_v, vid_dim}, video_rows.data(), video_rows.size() * sizeof(float)},
      {"audio_rows", "F32", {n_a, aud_dim}, audio_rows.data(), audio_rows.size() * sizeof(float)},
  };
  tuda::runtime::SaveSafeTensors(opt.out_path, save,
                                 {{"model", "h3"}, {"steps", std::to_string(n_steps)}});
  std::cout << "wrote " << opt.out_path << "\n";
  return 0;
}

void PrintHelp() {
  std::cout
      << "Usage: tuda-engine <zimage|dit-block|wan|h3|attn> [options]\n\n"
         "Kernel source:\n"
         "  --bundle DIR          Load precompiled *.stablehlo.mlir + *_build.json\n"
         "  --jit                 Compile kernels on demand via JitCompiler (default)\n"
         "  --device v5e|v6e      Device preset for --jit\n"
         "  --tune-db FILE        Tuning DB JSON for --jit\n"
         "  --tune-device KIND    Device name in --tune-db (e.g. \"TPU v6 lite\")\n"
         "  --autotune off|db|miss\n"
         "  --tuda-cc PATH        Path to tuda-cc for --jit\n"
         "  --repo-root DIR       TUDA repo root for --jit headers/kernels\n"
         "  --cache DIR           Cache directory for JIT and PJRT executables\n\n"
         "Actions:\n"
         "  --print-mlir          Print assembled StableHLO (bodies elided)\n"
         "  --emit-mlir, -o FILE  Write full assembled StableHLO to FILE\n"
         "  --bench               Compile and benchmark on PJRT plugin\n"
         "  --plugin PATH         PJRT plugin path ($TUDA_PJRT_PLUGIN)\n"
         "  --warmup N / --iters N / --rounds N\n"
         "  --async-depth N       Submit N independent benchmarks per wait group (default 1)\n"
         "  --compare-window      Interleave sync, grouped and sliding-window runs at depth > 1\n"
         "  --input-pattern NAME  With --check-output or attn --tune-plan: walk (default), mixed or periodic\n"
         "  --graph-calls K       Chain K dense attention calls in one graph (Q <- output)\n"
         "  --host-calls K        Chain K blocking dispatches of the graph (default 1)\n"
         "  --check-output        Dense: deterministic inputs + verify output outside timing\n"
         "  --tune-plan           Measure dispatch plans and print the choice as JSON, for\n"
         "                        attn --kind dense --chain N or h3 --weights FILE --inputs FILE\n"
         "  --chain N             Dependent attention calls per run for --tune-plan\n"
         "  --max-p95-us F        --tune-plan: reject plans with a higher run latency\n\n"
         "Model & attention options:\n"
         "  --bucket N  --hidden N  --heads N  --ffn N  --text-len N  --layers N  --refiners N\n"
         "  --t-hidden N  --time-dim N  --mod-rows N  --rot-dim N  --resident N\n"
         "  --group-layers N      H3 inference: combine N resident blocks per device dispatch\n"
         "  --inflight N          H3 inference: queue N dependent dispatches without a host wait\n"
         "                        (default 1). With --tune-plan: largest value to try (default 4)\n"
         "  --prefetch N          H3: load N streamed blocks at once (default 4; each needs HBM for\n"
         "                        one block). With --tune-plan: largest value to try\n"
         "  --rot 0|1  --fuse-res  --dyn  --fuse-q2-rms  --token-count N\n"
         "  --graph-kind denoise|step|block  --weights FILE  --inputs FILE  --out FILE\n"
         "  --size WxH  --steps N  --seed N\n"
         "  --kind dense|int8|int8_pv|varlen|routed|nabla|dual-cross|rope-half\n"
         "  --causal  --head-dim N  --img-len N  --max-seqs N\n"
         "  --self-attn dense|varlen|routed  --dual-cross  --kv-ratio F  --ff13-block N\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      PrintHelp();
      return 2;
    }
    EngineOptions opt;
    std::string first = argv[1];
    if (first == "-h" || first == "--help") {
      PrintHelp();
      return 0;
    }
    if (first != "zimage" && first != "dit-block" && first != "wan" && first != "h3" &&
        first != "attn") {
      std::cerr << "tuda-engine: unknown model '" << first << "'\n";
      PrintHelp();
      return 2;
    }
    opt.model = first;
    for (int i = 2; i < argc; ++i) {
      std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        return argv[++i];
      };
      if (a == "-h" || a == "--help") { PrintHelp(); return 0; }
      else if (a == "--bundle") opt.bundle_dir = next();
      else if (a == "--jit") opt.use_jit = true;
      else if (a == "--device") opt.device_preset = next();
      else if (a == "--tune-db") opt.tune_db = next();
      else if (a == "--tune-device") opt.tune_device = next();
      else if (a == "--autotune") opt.autotune = next();
      else if (a == "--tuda-cc") opt.tuda_cc = next();
      else if (a == "--repo-root") opt.repo_root = next();
      else if (a == "--cache") opt.cache_dir = next();
      else if (a == "--plugin") opt.plugin_path = next();
      else if (a == "--print-mlir") opt.print_mlir = true;
      else if (a == "--emit-mlir" || a == "-o") opt.emit_mlir = next();
      else if (a == "--bench") opt.bench = true;
      else if (a == "--warmup") opt.warmup = std::atoi(next().c_str());
      else if (a == "--iters") opt.iters = std::atoi(next().c_str());
      else if (a == "--rounds") { opt.rounds = std::stoi(next()); opt.rounds_set = true; }
      else if (a == "--async-depth") opt.async_depth = std::stoi(next());
      else if (a == "--compare-window") opt.compare_window = true;
      else if (a == "--input-pattern") {
        opt.input_pattern = next();
        if (opt.input_pattern != "walk" && opt.input_pattern != "mixed" && opt.input_pattern != "periodic")
          throw std::invalid_argument("--input-pattern must be walk, mixed or periodic");
      }
      else if (a == "--graph-calls") opt.graph_calls = std::stoi(next());
      else if (a == "--host-calls") opt.host_calls = std::stoi(next());
      else if (a == "--group-layers") opt.group_layers = std::stoi(next());
      else if (a == "--inflight") {
        opt.inflight = std::stoi(next());
        if (opt.inflight < 1) throw std::invalid_argument("--inflight must be positive");
      }
      else if (a == "--prefetch") {
        opt.prefetch = std::stoi(next());
        if (opt.prefetch < 1) throw std::invalid_argument("--prefetch must be positive");
      }
      else if (a == "--tune-plan") opt.tune_plan = true;
      else if (a == "--chain") {
        opt.chain = std::stoi(next());
        if (opt.chain < 1) throw std::invalid_argument("--chain must be positive");
      }
      else if (a == "--max-p95-us") {
        opt.max_p95_us = std::stod(next());
        if (!(opt.max_p95_us > 0)) throw std::invalid_argument("--max-p95-us must be positive");
      }
      else if (a == "--check-output") opt.check_output = true;
      else if (a == "--bucket") opt.bucket = std::atoll(next().c_str());
      else if (a == "--hidden") opt.hidden = std::atoll(next().c_str());
      else if (a == "--heads") opt.heads = std::atoll(next().c_str());
      else if (a == "--ffn") opt.ffn = std::atoll(next().c_str());
      else if (a == "--text-len") opt.text_len = std::atoll(next().c_str());
      else if (a == "--layers") opt.layers = std::atoi(next().c_str());
      else if (a == "--refiners") opt.refiners = std::atoi(next().c_str());
      else if (a == "--t-hidden") opt.t_hidden = std::atoll(next().c_str());
      else if (a == "--time-dim") opt.time_dim = std::atoll(next().c_str());
      else if (a == "--mod-rows") opt.mod_rows = std::atoll(next().c_str());
      else if (a == "--rot-dim") opt.rot_dim = std::atoll(next().c_str());
      else if (a == "--resident") opt.resident = std::atoi(next().c_str());
      else if (a == "--rot") { opt.rot = std::atoi(next().c_str()); opt.rot_set = true; }
      else if (a == "--fuse-res") { opt.fuse_res = true; opt.fuse_res_set = true; }
      else if (a == "--dyn") { opt.dyn = true; opt.dyn_set = true; }
      else if (a == "--fuse-q2-rms") { opt.fuse_q2_rms = true; opt.fuse_q2_rms_set = true; }
      else if (a == "--token-count") opt.token_count = std::atoll(next().c_str());
      else if (a == "--graph-kind") { opt.graph_kind = next(); opt.graph_kind_set = true; }
      else if (a == "--weights") opt.weights_path = next();
      else if (a == "--inputs") opt.inputs_path = next();
      else if (a == "--out") opt.out_path = next();
      else if (a == "--size") opt.size = next();
      else if (a == "--steps") opt.steps = std::atoi(next().c_str());
      else if (a == "--seed") opt.seed = std::atoi(next().c_str());
      else if (a == "--kind") opt.attn_kind = next();
      else if (a == "--causal") opt.causal = true;
      else if (a == "--head-dim") opt.head_dim = std::atoll(next().c_str());
      else if (a == "--img-len") opt.img_len = std::atoll(next().c_str());
      else if (a == "--max-seqs") opt.max_seqs = std::atoll(next().c_str());
      else if (a == "--self-attn") { opt.self_attn = next(); opt.self_attn_set = true; }
      else if (a == "--dual-cross") { opt.dual_cross = true; opt.dual_cross_set = true; }
      else if (a == "--kv-ratio") opt.kv_ratio = std::strtof(next().c_str(), nullptr);
      else if (a == "--ff13-block") opt.ff13_block = std::atoll(next().c_str());
      else throw std::invalid_argument("unknown option: " + a);
    }

    if (opt.rounds < 1 || opt.async_depth < 1 || opt.host_calls < 1 ||
        opt.graph_calls < 1 || opt.group_layers < 1)
      throw std::invalid_argument("rounds, depth, calls and group size must be positive");
    const bool h3_run = opt.model == "h3" && !opt.weights_path.empty() && !opt.inputs_path.empty() &&
                        !opt.print_mlir && opt.emit_mlir.empty() && !opt.bench;
    if (opt.prefetch && !(h3_run && (opt.tune_plan || !opt.out_path.empty())))
      throw std::invalid_argument("--prefetch requires H3 inference or h3 --tune-plan");
    if (opt.tune_plan) {
      if (opt.model == "attn" ? opt.attn_kind != "dense" || !opt.chain || opt.print_mlir ||
                                    !opt.emit_mlir.empty() || opt.bench
                              : !h3_run)
        throw std::invalid_argument(
            "--tune-plan requires attn --kind dense --chain N, or h3 with weights and inputs");
      if (opt.graph_calls > 1 || opt.host_calls > 1 || opt.group_layers > 1 || opt.check_output ||
          opt.compare_window)
        throw std::invalid_argument("--tune-plan chooses the group sizes and checks outputs itself");
      if (opt.iters < opt.async_depth)
        throw std::invalid_argument("--tune-plan requires --iters >= --async-depth");
      if (opt.iters < 1) throw std::invalid_argument("--tune-plan requires --iters > 0");
      if (!opt.out_path.empty() || (opt.model == "h3" && opt.chain))
        throw std::invalid_argument("--tune-plan writes no --out file, and --chain is for attn only");
      if (!opt.rounds_set) opt.rounds = 8;
    } else if (opt.chain || opt.max_p95_us > 0) {
      throw std::invalid_argument("--chain and --max-p95-us require --tune-plan");
    } else if (opt.inflight && (!h3_run || opt.out_path.empty())) {
      throw std::invalid_argument("--inflight requires H3 inference or --tune-plan");
    }
    if (!opt.bench && !opt.tune_plan &&
        (opt.host_calls > 1 || opt.async_depth > 1 || opt.rounds > 1 || opt.check_output))
      throw std::invalid_argument("host calls, async depth, rounds and output checks require --bench");
    if (opt.compare_window && (opt.async_depth < 2 || opt.iters <= opt.async_depth))
      throw std::invalid_argument("--compare-window requires --iters > --async-depth > 1");
    if (!opt.input_pattern.empty() && !opt.check_output && !(opt.tune_plan && opt.model == "attn"))
      throw std::invalid_argument("--input-pattern requires --check-output or attn --tune-plan");
    if (opt.input_pattern.empty()) opt.input_pattern = "walk";
    if ((opt.graph_calls > 1 || opt.host_calls > 1 || opt.check_output) &&
        (opt.model != "attn" || opt.attn_kind != "dense"))
      throw std::invalid_argument("call chains and output checks require attn --kind dense");
    if (opt.host_calls > 1 && opt.async_depth > 1)
      throw std::invalid_argument("--host-calls is a synchronous baseline; use depth 1");
    if (opt.host_calls > INT_MAX / opt.graph_calls)
      throw std::invalid_argument("total attention calls per chain overflow");
    if (opt.group_layers > 1 && (opt.model != "h3" || opt.weights_path.empty() ||
                                opt.inputs_path.empty() || opt.out_path.empty() ||
                                opt.print_mlir || !opt.emit_mlir.empty() || opt.bench))
      throw std::invalid_argument("--group-layers requires H3 inference with weights, inputs and output");
    if (opt.token_count < 0 || opt.token_count > INT32_MAX ||
        opt.warmup < 0 || opt.iters < 0 || opt.steps < 1 || opt.steps == INT_MAX)
      throw std::invalid_argument("invalid token count or iteration count");
    if (!std::isfinite(opt.kv_ratio) || opt.kv_ratio < 0 || opt.kv_ratio > 1)
      throw std::invalid_argument("--kv-ratio must be between 0 and 1");
    if (opt.model == "h3") {
      if (!opt.rot_set) opt.rot = 0;
      if (!opt.self_attn_set) opt.self_attn = "varlen";
      if (!opt.graph_kind_set) opt.graph_kind = "block";
    }

    KernelBundle kb = opt.bundle_dir.empty() ? BuildBundleWithJit(opt)
                                             : LoadBundleFromDirectory(opt);
    if (opt.bench && kb.bucket > 0 && opt.token_count > kb.bucket)
      throw std::invalid_argument("--token-count exceeds the compiled bucket");
    int layers = opt.layers > 0 ? opt.layers : (opt.model == "h3" ? 50 : 30);
    if (opt.model == "zimage" && !opt.weights_path.empty() && !opt.out_path.empty() &&
        !opt.print_mlir && opt.emit_mlir.empty() && !opt.bench) {
      return RunZImageInference(opt, kb, layers, opt.refiners);
    }
    if (h3_run && (opt.tune_plan || !opt.out_path.empty())) return RunH3Inference(opt, kb, layers);
    if (opt.tune_plan) return TuneAttnPlan(opt, kb);

    BuiltGraph bg;
    if (opt.model == "attn") {
      bg = BuildAttnGraph(opt, kb);
    } else if (opt.model == "zimage") {
      bg = opt.graph_kind == "step" ? BuildZImageStep(kb, layers, opt.refiners)
                                    : BuildZImageDenoise(kb, layers, opt.refiners, opt.t_hidden);
    } else if (opt.model == "h3") {
      int64_t td = opt.time_dim > 0 ? opt.time_dim : kb.time_dim;
      bg = opt.graph_kind == "step" ? BuildH3Step(kb, layers, td) : BuildH3Block(kb, td);
    } else if (opt.model == "dit-block") {
      bg = BuildDitBlock(kb);
    } else {
      bg = BuildWanModel(kb, layers);
    }

    if (opt.print_mlir) {
      std::cout << std::regex_replace(bg.mlir, std::regex("\\\\\"body\\\\\": \\\\\"[^\\\\]*\\\\\""),
                                      "\\\"body\\\": \\\"...\\\"");
      return 0;
    }
    if (!opt.emit_mlir.empty()) {
      std::ofstream f(opt.emit_mlir);
      if (!f) throw std::runtime_error("cannot write " + opt.emit_mlir);
      f << bg.mlir;
      std::cout << "wrote " << opt.emit_mlir << " (" << bg.mlir.size() << " bytes)\n";
      return 0;
    }
    if (opt.bench) {
      return RunBench(opt, kb, bg);
    }
    std::cout << "assembled " << opt.model << " graph (" << bg.mlir.size() << " bytes, "
              << bg.input_types.size() << " inputs)\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "tuda-engine error: " << e.what() << "\n";
    return 1;
  }
}
