#include "tuda/runtime/jit.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace tuda::runtime {
namespace {

// Minimal FIPS 180-4 SHA-256 (zero external dependencies).
class Sha256 {
 public:
  Sha256() {
    h_[0] = 0x6a09e667u;
    h_[1] = 0xbb67ae85u;
    h_[2] = 0x3c6ef372u;
    h_[3] = 0xa54ff53au;
    h_[4] = 0x510e527fu;
    h_[5] = 0x9b05688cu;
    h_[6] = 0x1f83d9abu;
    h_[7] = 0x5be0cd19u;
  }

  void Update(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = p[i];
      if (buf_len_ == 64) {
        Transform(buf_);
        bit_len_ += 512;
        buf_len_ = 0;
      }
    }
  }

  void Update(const std::string& s) { Update(s.data(), s.size()); }

  void UpdateField(const std::string& tag, const std::string& val) {
    Update(tag);
    char sep = ':';
    Update(&sep, 1);
    std::string len_s = std::to_string(val.size());
    Update(len_s);
    sep = '=';
    Update(&sep, 1);
    Update(val);
    sep = '\n';
    Update(&sep, 1);
  }

  std::string FinalHex() {
    uint64_t total_bits = bit_len_ + uint64_t(buf_len_) * 8;
    buf_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0;
      Transform(buf_);
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0;
    for (int i = 7; i >= 0; --i) buf_[buf_len_++] = static_cast<uint8_t>(total_bits >> (i * 8));
    Transform(buf_);

    static const char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 8; ++j) {
        uint8_t nibble = static_cast<uint8_t>((h_[i] >> ((7 - j) * 4)) & 0xFu);
        out[i * 8 + j] = kHex[nibble];
      }
    }
    return out;
  }

 private:
  static uint32_t RotR(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

  void Transform(const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
             (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = RotR(w[i - 15], 7) ^ RotR(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = RotR(w[i - 2], 17) ^ RotR(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = RotR(e, 6) ^ RotR(e, 11) ^ RotR(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      uint32_t S0 = RotR(a, 2) ^ RotR(a, 13) ^ RotR(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += hh;
  }

  uint32_t h_[8]{};
  uint64_t bit_len_ = 0;
  uint8_t buf_[64]{};
  size_t buf_len_ = 0;
};

std::string ReadAll(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("jit: cannot read " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

void WriteAtomic(const std::string& path, const std::string& content) {
  std::string tmp = path + ".tmp." + std::to_string(getpid());
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("jit: cannot write " + tmp);
    f.write(content.data(), std::streamsize(content.size()));
    f.flush();
    if (!f) throw std::runtime_error("jit: write failed for " + tmp);
  }
  std::error_code ec;
  fs::rename(tmp, path, ec);
  if (ec) {
    fs::remove(tmp, ec);
    throw std::runtime_error("jit: rename failed for " + path + ": " + ec.message());
  }
}

std::string GetEnvStr(const char* name) {
  const char* v = std::getenv(name);
  return v ? std::string(v) : std::string();
}

// Resolve bare names the same way as execvp. Include inode and sub-second
// ctime as well as mtime so a rebuild or atomic replacement is not confused
// with another binary of the same size installed in the same second.
std::string ToolStamp(std::string path) {
  if (path.empty()) return "";
  if (path.find('/') == std::string::npos) {
    std::istringstream dirs(GetEnvStr("PATH"));
    for (std::string dir; std::getline(dirs, dir, ':');) {
      auto candidate = (fs::path(dir) / path).string();
      if (access(candidate.c_str(), X_OK) == 0 && fs::is_regular_file(candidate)) {
        path = candidate;
        break;
      }
    }
  }
  struct stat st {};
  if (stat(path.c_str(), &st) != 0) return "missing:" + path;
#ifdef __APPLE__
  auto c = st.st_ctimespec, m = st.st_mtimespec;
#else
  auto c = st.st_ctim, m = st.st_mtim;
#endif
  std::ostringstream stamp;
  stamp << fs::absolute(path).string() << ':' << st.st_dev << ':' << st.st_ino << ':'
        << st.st_size << ':' << m.tv_sec << ':' << m.tv_nsec << ':' << c.tv_sec << ':' << c.tv_nsec;
  return stamp.str();
}

// Run a subprocess directly with execvp (zero shell interpretation).
struct ProcResult {
  int exit_code = -1;
  std::string output;
};

ProcResult RunArgv(const std::vector<std::string>& args) {
  if (args.empty()) throw std::runtime_error("jit: empty argv");
  int pipefd[2];
  if (pipe(pipefd) != 0) throw std::runtime_error("jit: pipe() failed");
  pid_t pid = fork();
  if (pid < 0) {
    close(pipefd[0]);
    close(pipefd[1]);
    throw std::runtime_error("jit: fork() failed");
  }
  if (pid == 0) {
    close(pipefd[0]);
    dup2(pipefd[1], STDOUT_FILENO);
    dup2(pipefd[1], STDERR_FILENO);
    close(pipefd[1]);
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
    argv.push_back(nullptr);
    execvp(argv[0], argv.data());
    _exit(127);
  }
  close(pipefd[1]);
  ProcResult res;
  char buf[4096];
  for (;;) {
    ssize_t n = read(pipefd[0], buf, sizeof(buf));
    if (n > 0) {
      res.output.append(buf, size_t(n));
    } else if (n == 0) {
      break;
    } else if (errno != EINTR) {
      break;
    }
  }
  close(pipefd[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  if (WIFEXITED(status)) res.exit_code = WEXITSTATUS(status);
  else res.exit_code = -1;
  return res;
}

// Tiny JSON parser used for tuda-cc --write-config and tune DB matching.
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
};

class MiniJson {
 public:
  explicit MiniJson(const std::string& s) : s_(s) {}
  JsonVal Parse() {
    JsonVal v = Value();
    SkipWs();
    if (p_ != s_.size()) throw std::runtime_error("jit: trailing JSON text");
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
    if (!Eat('"')) throw std::runtime_error("jit: expected '\"' in JSON");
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
    throw std::runtime_error("jit: unterminated JSON string");
  }
  JsonVal Value() {
    SkipWs();
    if (p_ >= s_.size()) throw std::runtime_error("jit: unexpected end of JSON");
    JsonVal v;
    char c = s_[p_];
    if (c == '{') {
      ++p_;
      v.kind = JsonVal::Obj;
      if (Eat('}')) return v;
      do {
        std::string k = ParseStr();
        if (!Eat(':')) throw std::runtime_error("jit: expected ':' in JSON");
        v.obj.emplace_back(std::move(k), Value());
      } while (Eat(','));
      if (!Eat('}')) throw std::runtime_error("jit: expected '}' in JSON");
    } else if (c == '[') {
      ++p_;
      v.kind = JsonVal::Arr;
      if (Eat(']')) return v;
      do v.arr.push_back(Value());
      while (Eat(','));
      if (!Eat(']')) throw std::runtime_error("jit: expected ']' in JSON");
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
      if (p_ == start) throw std::runtime_error("jit: bad JSON token");
      v.kind = JsonVal::Num;
      v.str = s_.substr(start, p_ - start);
    }
    return v;
  }
  const std::string& s_;
  size_t p_ = 0;
};

bool MatchesEntry(const JsonVal& db, const std::string& kernel, const std::string& device,
                  const std::vector<std::string>& ops, const std::vector<std::string>& res,
                  const std::map<std::string, std::string>& defs) {
  auto to_vec = [](const JsonVal* a) {
    std::vector<std::string> out;
    if (a && a->kind == JsonVal::Arr)
      for (const auto& x : a->arr) out.push_back(x.str);
    return out;
  };
  const JsonVal* entries = db.get("entries");
  if (!entries || entries->kind != JsonVal::Arr) return false;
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
    if (ok) return true;
  }
  return false;
}

bool HasTuneDbMatch(const std::string& db_path, const JitKernelSpec& spec,
                    const std::string& device, const std::string& kname) {
  if (db_path.empty() || device.empty() || !fs::exists(db_path)) return false;
  try {
    JsonVal db = MiniJson(ReadAll(db_path)).Parse();
    std::map<std::string, std::string> defs(spec.defines.begin(), spec.defines.end());
    if (MatchesEntry(db, kname, device, spec.operands, spec.results, defs)) return true;
    if (!spec.operands.empty() && spec.operands[0] == "s32[]") {
      size_t n = 0;
      while (n < spec.operands.size() && (spec.operands[n] == "s32[]" || spec.operands[n] == "s32[1]"))
        ++n;
      if (n < spec.operands.size()) {
        std::vector<std::string> rest(spec.operands.begin() + long(n), spec.operands.end());
        return MatchesEntry(db, kname, device, rest, spec.results, defs);
      }
    }
  } catch (const std::exception&) {
    return false;
  }
  return false;
}

void ParseConfigJson(const std::string& path, JitArtifact& art) {
  if (!fs::exists(path)) return;
  JsonVal root = MiniJson(ReadAll(path)).Parse();
  if (const JsonVal* defs = root.get("defines"); defs && defs->kind == JsonVal::Obj) {
    for (const auto& [k, v] : defs->obj) art.resolved_defines[k] = v.str;
  }
  if (const JsonVal* ks = root.get("kernels"); ks && ks->kind == JsonVal::Arr && !ks->arr.empty()) {
    if (const JsonVal* ts = ks->arr[0].get("tune_source")) art.tune_source = ts->str;
  }
}

}  // namespace

JitCompiler::JitCompiler(JitOptions options) : options_(std::move(options)) {
  if (options_.cache_dir.empty()) {
    std::string env = GetEnvStr("TUDA_CACHE_DIR");
    if (!env.empty()) {
      options_.cache_dir = env;
    } else {
      std::string home = GetEnvStr("HOME");
      options_.cache_dir = (home.empty() ? "/tmp" : home) + "/.cache/tuda/jit";
    }
  }
  if (options_.tuda_cc_path.empty()) {
    std::string env = GetEnvStr("TUDA_CC");
    options_.tuda_cc_path = env.empty() ? "tuda-cc" : env;
  }
  if (options_.python_path.empty()) {
    std::string env = GetEnvStr("TUDA_PYTHON");
    options_.python_path = env.empty() ? "python3" : env;
  }
  if (options_.tuda_tune_path.empty()) {
    std::string env = GetEnvStr("TUDA_TUNE");
    if (!env.empty()) {
      options_.tuda_tune_path = env;
    } else {
      std::string cand;
      size_t slash = options_.tuda_cc_path.rfind('/');
      if (slash != std::string::npos) {
        std::string near = options_.tuda_cc_path.substr(0, slash) + "/tuda-tune";
        if (fs::is_regular_file(near)) cand = near;
      }
      options_.tuda_tune_path = cand.empty() ? "compiler/tuda-tune/tuda_tune.py" : cand;
    }
  }
  if (options_.tune_db_path.empty()) options_.tune_db_path = GetEnvStr("TUDA_TUNE_DB");
  if (options_.tune_device.empty()) options_.tune_device = GetEnvStr("TUDA_TUNE_DEVICE");
  if (options_.tune_policy == TunePolicy::kDbOnly && GetEnvStr("TUDA_JIT_TUNE") == "1") {
    options_.tune_policy = TunePolicy::kAutoTuneOnMiss;
  }
  if (options_.tune_policy == TunePolicy::kAutoTuneOnMiss && options_.tune_db_path.empty())
    options_.tune_db_path = (fs::path(options_.cache_dir) / "jit_tune_db.json").string();
}

namespace {

std::string RequestKey(const JitOptions& opts, const JitKernelSpec& spec) {
  Sha256 h;
  h.UpdateField("ver", "2");
  h.UpdateField("cwd", fs::current_path().string());
  h.UpdateField("kernel", spec.kernel_name);
  h.UpdateField("tune_kernel", spec.tune_kernel);
  if (!spec.inline_source.empty()) {
    h.UpdateField("src_inline", spec.inline_source);
    h.UpdateField("inline_dir", opts.cache_dir);
  } else {
    h.UpdateField("src_path", spec.source_path);
    h.UpdateField("src_body", ReadAll(spec.source_path));
  }
  for (const auto& op : spec.operands) h.UpdateField("op", op);
  for (const auto& r : spec.results) h.UpdateField("res", r);
  for (const auto& [k, v] : spec.defines) h.UpdateField("D", k + "=" + v);
  for (const auto& [k, v] : spec.tune_defaults) h.UpdateField("TD", k + "=" + v);
  for (const auto& inc : spec.include_dirs) h.UpdateField("I", inc);
  for (const auto& pa : spec.pack_args) h.UpdateField("X", pa);
  for (const auto& ca : spec.compile_args) h.UpdateField("cc_arg", ca);
  for (const auto& w : spec.workloads) h.UpdateField("workload", w);
  h.UpdateField("policy", std::to_string(int(opts.tune_policy)));
  h.UpdateField("tune_dev", opts.tune_device);
  h.UpdateField("tuda_cc_stamp", ToolStamp(opts.tuda_cc_path));
  for (auto env : {"TUDA_CLANGIR_CXX", "TUDA_TPU_OPT", "TUDA_PACK"})
    h.UpdateField(env, ToolStamp(GetEnvStr(env)));
  for (auto env : {"CPATH", "CPLUS_INCLUDE_PATH", "SDKROOT", "PATH"})
    h.UpdateField(env, GetEnvStr(env));
  if (opts.tune_policy != TunePolicy::kOff && !opts.tune_db_path.empty()) {
    h.UpdateField("tune_db_path", opts.tune_db_path);
    if (fs::exists(opts.tune_db_path)) h.UpdateField("tune_db", ReadAll(opts.tune_db_path));
  }
  return h.FinalHex().substr(0, 24);
}

// A request indexes the driver's dependency list, never the executable.
// Re-hash the actual transitive includes on both memory and disk lookups.
// This also works for generated headers and macro-expanded #includes.
std::string ArtifactKey(const std::string& request, const std::string& config,
                        const JitKernelSpec& spec, const std::string& source) {
  Sha256 h;
  h.UpdateField("request", request);
  JsonVal root = MiniJson(config).Parse();
  if (const JsonVal* inputs = root.get("cache_inputs")) {
    if (auto headers = inputs->get("headers")) {
      for (const auto& path : headers->arr) {
        h.UpdateField("header", path.str);
        if (fs::is_regular_file(path.str)) h.UpdateField("data", ReadAll(path.str));
      }
    }
    if (auto tools = inputs->get("tools"))
      for (const auto& tool : tools->arr) h.UpdateField("tool", ToolStamp(tool.str));
  } else {
    // Older/custom drivers have no manifest. Don't reuse their output if we
    // cannot check includes, even if the source itself hasn't changed.
    std::string body = spec.inline_source.empty() ? ReadAll(source) : spec.inline_source;
    if (body.find('#') != std::string::npos) {
      std::vector<std::string> cmd = {"c++", "-std=c++17", "-E", "-D__TUDA_DEVICE__=1"};
      for (const auto& d : spec.include_dirs) cmd.push_back("-I" + d);
      for (const auto& [k, v] : spec.defines) cmd.push_back("-D" + k + "=" + v);
      cmd.push_back(source);
      ProcResult pp = RunArgv(cmd);
      if (pp.exit_code != 0) return "";
      h.UpdateField("preprocessed", pp.output);
    }
  }
  return h.FinalHex().substr(0, 24);
}

std::string SourceFile(const JitOptions& opts, const JitKernelSpec& spec) {
  if (spec.inline_source.empty()) return spec.source_path;
  Sha256 sh;
  sh.UpdateField("inline", spec.inline_source);
  return (fs::path(opts.cache_dir) / ("src_" + sh.FinalHex().substr(0, 16) + ".cpp")).string();
}

}  // namespace

std::string JitCompiler::CacheKeyFor(const JitKernelSpec& spec) const {
  std::string request = RequestKey(options_, spec);
  auto manifest = fs::path(options_.cache_dir) / (request + ".inputs.json");
  auto key = ArtifactKey(request, fs::exists(manifest) ? ReadAll(manifest) : "{}",
                         spec, SourceFile(options_, spec));
  return key.empty() ? request : key;
}

JitArtifact JitCompiler::CompileToStableHlo(const JitKernelSpec& spec) {
  if (spec.kernel_name.empty()) throw std::invalid_argument("jit: kernel_name is required");
  if (spec.source_path.empty() && spec.inline_source.empty())
    throw std::invalid_argument("jit: either source_path or inline_source is required");

  std::lock_guard<std::mutex> lock(mu_);
  fs::create_directories(options_.cache_dir);

  std::string src_file = SourceFile(options_, spec);
  if (!spec.inline_source.empty() && !fs::exists(src_file)) WriteAtomic(src_file, spec.inline_source);

  // Offline databases can use a canonical name. The online tuner builds
  // and records the actual (possibly renamed) symbol instead.
  auto tune_kernel = spec.tune_kernel.empty() ? spec.kernel_name : spec.tune_kernel;
  if (options_.tune_policy == TunePolicy::kAutoTuneOnMiss &&
      tune_kernel != spec.kernel_name &&
      !HasTuneDbMatch(options_.tune_db_path, spec, options_.tune_device, tune_kernel))
    tune_kernel = spec.kernel_name;
  if (options_.tune_policy == TunePolicy::kAutoTuneOnMiss && options_.tune_device.empty())
    throw std::invalid_argument("jit: online autotuning needs tune_device or TUDA_TUNE_DEVICE");
  if (options_.tune_policy == TunePolicy::kAutoTuneOnMiss &&
      !HasTuneDbMatch(options_.tune_db_path, spec, options_.tune_device, tune_kernel)) {
    std::string tune_dir =
        (fs::path(options_.cache_dir) / ("autotune_" + RequestKey(options_, spec))).string();

    std::vector<std::string> bcmd = {
        options_.python_path, options_.tuda_tune_path, "build", src_file,
        "-k", spec.kernel_name, "-o", tune_dir, "--tuda-cc", options_.tuda_cc_path,
    };
    for (const auto& op : spec.operands) {
      bcmd.push_back("--operand");
      bcmd.push_back(op);
    }
    for (const auto& r : spec.results) {
      bcmd.push_back("--result");
      bcmd.push_back(r);
    }
    for (const auto& [k, v] : spec.defines) bcmd.push_back("-D" + k + "=" + v);
    for (const auto& inc : spec.include_dirs) {
      bcmd.push_back("-I");
      bcmd.push_back(inc);
    }
    for (const auto& w : spec.workloads) {
      bcmd.push_back("--workload");
      bcmd.push_back(w);
    }
    // tuda-tune splits each -X with shlex, so quote a single argument.
    auto quoted = [](const std::string& s) {
      std::string q = "'";
      for (char c : s) q += c == '\'' ? "'\\''" : std::string(1, c);
      return q + "'";
    };
    for (const auto& pa : spec.pack_args) bcmd.push_back("-X=-Xpack " + quoted(pa));
    for (const auto& ca : spec.compile_args) bcmd.push_back("-X=" + quoted(ca));
    ProcResult br = RunArgv(bcmd);
    if (br.exit_code != 0) {
      throw std::runtime_error("jit: tuda-tune build failed:\n" + br.output);
    }
    std::vector<std::string> rcmd = {
        options_.python_path, options_.tuda_tune_path, "run", tune_dir,
        "--db", options_.tune_db_path,
        "--iters", std::to_string(options_.tune_iters),
        "--finals", std::to_string(options_.tune_finals),
        "--final-rounds", std::to_string(options_.tune_final_rounds),
    };
    ProcResult rr = RunArgv(rcmd);
    if (rr.exit_code != 0) {
      throw std::runtime_error("jit: tuda-tune run failed:\n" + rr.output);
    }
  }

  auto base = fs::path(options_.cache_dir);
  std::string request = RequestKey(options_, spec);
  auto manifest = base / (request + ".inputs.json");
  std::string key;
  if (fs::exists(manifest)) key = ArtifactKey(request, ReadAll(manifest), spec, src_file);
  if (auto it = mem_cache_.find(key); !key.empty() && it != mem_cache_.end()) {
    JitArtifact hit = it->second;
    hit.cache_hit = true;
    return hit;
  }

  std::string hlo_path = (fs::path(options_.cache_dir) / (key + ".stablehlo.mlir")).string();
  std::string cfg_path = (fs::path(options_.cache_dir) / (key + ".cfg.json")).string();
  if (!key.empty() && fs::exists(hlo_path) && fs::exists(cfg_path)) {
    JitArtifact art;
    art.cache_key = key;
    art.stablehlo_path = hlo_path;
    art.config_path = cfg_path;
    art.stablehlo = ReadAll(hlo_path);
    art.cache_hit = true;
    ParseConfigJson(cfg_path, art);
    mem_cache_[key] = art;
    return art;
  }

  std::string tmp = (base / request).string() + ".tmp." + std::to_string(getpid());
  std::string tmp_hlo = tmp + ".mlir";
  std::string tmp_cfg = tmp + ".json";
  std::vector<std::string> cmd = {options_.tuda_cc_path, src_file, "-k", spec.kernel_name};
  for (const auto& op : spec.operands) {
    cmd.push_back("--operand");
    cmd.push_back(op);
  }
  for (const auto& r : spec.results) {
    cmd.push_back("--result");
    cmd.push_back(r);
  }
  for (const auto& inc : spec.include_dirs) {
    cmd.push_back("-I");
    cmd.push_back(inc);
  }
  for (const auto& [k, v] : spec.defines) cmd.push_back("-D" + k + "=" + v);
  for (const auto& [k, v] : spec.tune_defaults) {
    cmd.push_back("--tune-default");
    cmd.push_back(k + "=" + v);
  }
  if (options_.tune_policy != TunePolicy::kOff && !options_.tune_db_path.empty()) {
    cmd.push_back("--tune-db");
    cmd.push_back(options_.tune_db_path);
    if (!options_.tune_device.empty()) {
      cmd.push_back("--tune-device");
      cmd.push_back(options_.tune_device);
    }
    if (tune_kernel != spec.kernel_name) {
      cmd.push_back("--tune-kernel");
      cmd.push_back(tune_kernel);
    }
  }
  for (const auto& pa : spec.pack_args) {
    cmd.push_back("-Xpack");
    cmd.push_back(pa);
  }
  for (const auto& ca : spec.compile_args) cmd.push_back(ca);
  cmd.push_back("--write-config");
  cmd.push_back(tmp_cfg);
  cmd.push_back("-o");
  cmd.push_back(tmp_hlo);

  ProcResult pr = RunArgv(cmd);
  if (pr.exit_code != 0) {
    std::error_code ec;
    fs::remove(tmp_hlo, ec);
    fs::remove(tmp_cfg, ec);
    throw std::runtime_error("jit: tuda-cc failed (exit " + std::to_string(pr.exit_code) +
                             "):\n" + pr.output);
  }
  std::string config = ReadAll(tmp_cfg);
  key = ArtifactKey(request, config, spec, src_file);
  const bool cacheable = !key.empty();
  if (!cacheable) key = request;
  hlo_path = (base / (key + ".stablehlo.mlir")).string();
  cfg_path = (base / (key + ".cfg.json")).string();
  std::error_code ec;
  fs::rename(tmp_hlo, hlo_path, ec);
  if (ec) throw std::runtime_error("jit: rename hlo failed: " + ec.message());
  fs::rename(tmp_cfg, cfg_path, ec);
  if (ec) throw std::runtime_error("jit: rename cfg failed: " + ec.message());

  JitArtifact art;
  art.cache_key = key;
  art.stablehlo_path = hlo_path;
  art.config_path = cfg_path;
  art.stablehlo = ReadAll(hlo_path);
  art.cache_hit = false;
  ParseConfigJson(cfg_path, art);
  if (cacheable) {
    WriteAtomic(manifest, config);
    mem_cache_[key] = art;
  }
  return art;
}

pjrt::Executable JitCompiler::GetExecutable(pjrt::Client& client, const JitKernelSpec& spec) {
  JitArtifact art = CompileToStableHlo(spec);
  return client.CompileCached(art.stablehlo, options_.cache_dir);
}

}  // namespace tuda::runtime
