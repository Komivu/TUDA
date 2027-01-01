// tuda-cc: one command for the whole TUDA chain
//
//   kernel.cpp --clang -fclangir--> CIR --tpu-opt--> Mosaic bytecode
//              --tuda-pack--> StableHLO tpu_custom_call [+ host header]
//
// It only runs the three tools (clang with ClangIR, tpu-opt, tuda-pack) with
// the canonical flags (docs/conventions.md) and reads a few attributes back
// from tpu-opt's output for the host header. Plain C++17, POSIX.
#include <dirent.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include <cctype>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <set>
#include <sstream>
#include <utility>
#include <limits>
#include <string>
#include <vector>

#include "tuda/kernel_spelling.h"
#include "tuda/pack/stablehlo_builder.h"
#include "tune_db.h"

extern char** environ;

namespace {

constexpr const char* kHelp = R"(Usage: tuda-cc app.cpp -o app                     (single-file TPU C++)
       tuda-cc KERNEL.cpp [HOST.cpp] [options]

Compiles TUDA kernels (TUDA_KERNEL / TUDA_GLOBAL functions in KERNEL.cpp) to
StableHLO modules with a `stablehlo.custom_call @tpu_custom_call`, ready for
PJRT_Client_Compile, or directly into a runnable TPU C++ executable (like
nvcc) when the source defines `main()`, when a second C++ file is given, or
when --link / --emit exe / --host is passed.

  -k, --kernel NAME     kernel to compile (needed when the file has several);
                        repeat it to compile several kernels in one run: each
                        -k starts a kernel, and the --operand / --result after
                        it are that kernel's
  --operand TYPE        full-array operand type, repeatable, in call order
  --result TYPE         result type, repeatable (at least one, unless given in
                        source via tuda::operand<...> / tuda::result<...>)
                        TYPE is XLA style: f32[32,128], bf16[8,128], s32[4]
  -o FILE               output (default: NAME.stablehlo.mlir, NAME.<ext> for
                        --emit, or a.out for exe); `-` for stdout. With several
                        -k, a directory (default .) that gets NAME.<ext> per kernel
  --emit KIND           stablehlo (default) | mosaic (MLIR text) |
                        bytecode (serialized Mosaic body) | cir | exe
  --link                compile device kernel(s) and link host C++ executable
                        (same as --emit exe; automatic if KERNEL.cpp has main())
  --host FILE           host C++ source file (repeatable; implies --emit exe)
  --host-cxx PATH       host C++ compiler ($TUDA_HOST_CXX)
  --runtime-lib PATH    path to libtuda_runtime.a ($TUDA_RUNTIME_LIB)
  -Xhost ARG            forwarded to the host C++ compiler only
  -O0/-O1/-O2/-O3/-Os   optimization level for host compile (default -O2)
  -g, -L DIR, -l LIB    passed to the host C++ compiler / linker
  --header FILE         also write a C++ header with an
                        `inline constexpr tuda::runtime::KernelDesc NAME`
                        (tuda/runtime/kernel_desc.h) holding the StableHLO
                        text, operand/result types and the grid; with
                        several -k, one header with all of them
  --namespace NS        namespace of the header's descriptor (tuda_kernels)
  -I DIR, -D X          passed to clang (and host compiler when linking)
  --tune-db FILE        a tuda-tune database (compiler/tuda-tune), or shorthand
                        v5e / v6e for the bundled SDK database: compile each
                        kernel with the defines tuned for its operand and
                        result types, the problem defines given with -D and
                        the device of --tune-device; a kernel with no entry
                        keeps the source defaults (with a note on stderr).
                        A define also given with -D keeps the -D value
  --tune-device KIND    TPU kind as jax names it, e.g. "TPU v5 lite"
                        ($TUDA_TUNE_DEVICE)
  --tune-kernel NAME    canonical kernel name to look up in --tune-db for the
                        current -k group (e.g. w8a8_convrot_gemm when -k
                        renames the C++ symbol via -DGM_NAME=gemm_ff2)
  --tune-default K=V    fallback define passed as -DK=V only when --tune-db is
                        unset or has no matching entry (does not suppress
                        --tune-db lookup like -DK=V does)
  --write-config FILE   write JSON with resolved -D defines, kernel grids,
                        and JIT cache inputs (Clang dependencies and tools)
  -Xpack ARG            passed to tuda-pack (e.g. -Xpack --cost
                        -Xpack 1000,0,4096; see tuda-pack --help)
  --mosaic-version N    Mosaic serde version (default 15, as jax without a
                        TPU backend)
  --kernel-opt N        optimize the device code: 0 (default) keeps the lowering
                        that matches Pallas, 1 and up rewrite it without
                        changing any output bit (docs/optimizer.md)
  --merge-steps N       with --kernel-opt: let one grid step do the work of up
                        to N, on larger blocks, as far as VMEM allows
                        (default 0: as many as pay; 1: keep the grid)
  --fast-math           also allow device rewrites that change rounding
  --i1-as-i32           carry i1 loop flags (break, return, goto) and scf.if
                        results as i32; needed only for libtpu < 0.0.55,
                        which computes nested i1 loop flags wrongly
  --keep-temps DIR      keep the intermediate files (.cir, .mosaic.mlir,
                        .mosaic.bc) in DIR
  --clang PATH          clang++ with ClangIR ($TUDA_CLANGIR_CXX)
  --tpu-opt PATH        tpu-opt ($TUDA_TPU_OPT)
  --tuda-pack PATH      tuda-pack ($TUDA_PACK)
  -v                    print the commands
  --version             print the version
  -h, --help            this text

Tools not given are looked up next to tuda-cc, then at their build-tree paths.

Example:
  tuda-cc examples/hello_tpu/hello_tpu.cpp -o hello_tpu
  tuda-cc examples/vector_add/vector_add_kernel.cpp \
      --operand f32[32,128] --operand f32[32,128] --result f32[32,128] \
      -o vector_add.stablehlo.mlir --header vector_add.tuda.h
  tuda-cc model.cpp -k rms_norm --operand f32[8,128] --result f32[8,128] \
      -k gelu --operand f32[8,128] --result f32[8,128] -o out --header model.tuda.h
)";

#ifndef TUDA_CC_DEFAULT_CLANG
#define TUDA_CC_DEFAULT_CLANG ""
#endif
#ifndef TUDA_CC_DEFAULT_HOST_CXX
#define TUDA_CC_DEFAULT_HOST_CXX ""
#endif
#ifndef TUDA_CC_DEFAULT_TPU_OPT
#define TUDA_CC_DEFAULT_TPU_OPT ""
#endif
#ifndef TUDA_CC_DEFAULT_PACK
#define TUDA_CC_DEFAULT_PACK ""
#endif
#ifndef TUDA_CC_DEFAULT_INCLUDE
#define TUDA_CC_DEFAULT_INCLUDE ""
#endif
#ifndef TUDA_CC_DEFAULT_RUNTIME_INCLUDE
#define TUDA_CC_DEFAULT_RUNTIME_INCLUDE ""
#endif
#ifndef TUDA_CC_DEFAULT_PJRT_INCLUDE
#define TUDA_CC_DEFAULT_PJRT_INCLUDE ""
#endif
#ifndef TUDA_CC_DEFAULT_RUNTIME_LIB
#define TUDA_CC_DEFAULT_RUNTIME_LIB ""
#endif
#ifndef TUDA_CC_DEFAULT_TUNE_DIR
#define TUDA_CC_DEFAULT_TUNE_DIR ""
#endif

bool verbose = false;
std::string tempDir;  // removed at exit unless --keep-temps

void RemoveTempDir() {
  if (tempDir.empty()) return;
  if (DIR* d = opendir(tempDir.c_str())) {
    while (dirent* e = readdir(d))
      if (std::strcmp(e->d_name, ".") && std::strcmp(e->d_name, ".."))
        std::remove((tempDir + "/" + e->d_name).c_str());
    closedir(d);
  }
  rmdir(tempDir.c_str());
}

[[noreturn]] void Die(const std::string& msg) {
  std::cerr << "tuda-cc: error: " << msg << "\n";
  std::exit(1);
}

bool IsFile(const std::string& p) {
  struct stat st;
  return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool IsExec(const std::string& p) {
  return IsFile(p) && access(p.c_str(), X_OK) == 0;
}

std::string FindInPath(const std::string& name) {
  const char* path_env = std::getenv("PATH");
  if (!path_env || !*path_env) return "";
  std::stringstream ss(path_env);
  std::string dir;
  while (std::getline(ss, dir, ':')) {
    if (dir.empty()) dir = ".";
    std::string cand = dir + "/" + name;
    if (IsExec(cand)) return cand;
  }
  return "";
}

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
  return p.substr(0, p.rfind('/'));
#endif
}

// flag > environment > next to tuda-cc > build-tree default > $PATH.
std::string FindTool(const std::string& flag, const char* env, const char* name,
                     const char* builtin) {
  if (!flag.empty()) return flag;
  if (const char* v = std::getenv(env); v && *v) return v;
  if (std::string near = SelfDir() + "/" + name; IsFile(near)) return near;
  if (IsFile(builtin)) return builtin;
  if (std::string in_path = FindInPath(name); !in_path.empty()) return in_path;
  Die(std::string("cannot find ") + name + " (pass --" +
      (std::string(name) == "clang++" ? "clang" : name) + " or set " + env + ")");
}

std::string FindDeviceInclude() {
  std::string sd = SelfDir();
  if (!sd.empty()) {
    std::string rel = sd + "/../include";
    if (IsFile(rel + "/tuda/tuda.h")) return rel;
  }
  if (IsFile(std::string(TUDA_CC_DEFAULT_INCLUDE) + "/tuda/tuda.h"))
    return TUDA_CC_DEFAULT_INCLUDE;
  return "";
}

std::string FindHostCxx(const std::string& flag) {
  if (!flag.empty()) return flag;
  if (const char* v = std::getenv("TUDA_HOST_CXX"); v && *v) return v;
  std::string sd = SelfDir();
  if (!sd.empty() && IsExec(sd + "/clang++")) return sd + "/clang++";
  if (IsExec(TUDA_CC_DEFAULT_HOST_CXX)) return TUDA_CC_DEFAULT_HOST_CXX;
  if (std::string p = FindInPath("clang++"); !p.empty()) return p;
  if (std::string p = FindInPath("c++"); !p.empty()) return p;
  Die("cannot find host C++ compiler (pass --host-cxx or set TUDA_HOST_CXX)");
}

std::string FindRuntimeLib(const std::string& flag) {
  if (!flag.empty()) return flag;
  if (const char* v = std::getenv("TUDA_RUNTIME_LIB"); v && *v) return v;
  std::string sd = SelfDir();
  if (!sd.empty() && IsFile(sd + "/../lib/libtuda_runtime.a"))
    return sd + "/../lib/libtuda_runtime.a";
  if (IsFile(TUDA_CC_DEFAULT_RUNTIME_LIB)) return TUDA_CC_DEFAULT_RUNTIME_LIB;
  Die("cannot find libtuda_runtime.a (pass --runtime-lib or set TUDA_RUNTIME_LIB)");
}

void AppendHostIncludes(std::vector<std::string>& cmd) {
  std::string sd = SelfDir();
  if (!sd.empty() && IsFile(sd + "/../include/tuda/runtime/pjrt.h")) {
    cmd.push_back("-I" + sd + "/../include");
    return;
  }
  if (!std::string(TUDA_CC_DEFAULT_INCLUDE).empty())
    cmd.push_back(std::string("-I") + TUDA_CC_DEFAULT_INCLUDE);
  if (!std::string(TUDA_CC_DEFAULT_RUNTIME_INCLUDE).empty())
    cmd.push_back(std::string("-I") + TUDA_CC_DEFAULT_RUNTIME_INCLUDE);
  if (!std::string(TUDA_CC_DEFAULT_PJRT_INCLUDE).empty())
    cmd.push_back(std::string("-I") + TUDA_CC_DEFAULT_PJRT_INCLUDE);
}

void ResolveTuneDb(std::string& db, std::string& device) {
  if (db.empty()) return;
  auto lookup_in_dirs = [](const std::string& name) -> std::string {
    std::string sd = SelfDir();
    if (!sd.empty()) {
      std::string p = sd + "/../share/tuda/tune/" + name;
      if (IsFile(p)) return p;
    }
    if (!std::string(TUDA_CC_DEFAULT_TUNE_DIR).empty()) {
      std::string p = std::string(TUDA_CC_DEFAULT_TUNE_DIR) + "/" + name;
      if (IsFile(p)) return p;
    }
    return "";
  };
  if (db == "v5e" || db == "v6e") {
    if (device.empty()) {
      if (const char* e = std::getenv("TUDA_TUNE_DEVICE"); e && *e) device = e;
    }
    if (device.empty())
      device = (db == "v6e") ? "TPU v6 lite" : "TPU v5 lite";
    std::string resolved = lookup_in_dirs("tpu_" + db + ".json");
    if (resolved.empty())
      Die("cannot find bundled tuning database tpu_" + db + ".json");
    db = resolved;
    return;
  }
  if (!IsFile(db)) {
    std::string resolved = lookup_in_dirs(db);
    if (!resolved.empty()) db = resolved;
  }
}

std::string Quote(const std::string& s) {
  if (s.find_first_of(" \t'\"\\$") == std::string::npos) return s;
  std::string r = "'";
  for (char c : s) r += c == '\'' ? std::string("'\\''") : std::string(1, c);
  return r + "'";
}

// The exit status, or -1 when the tool was killed by a signal.
int Spawn(const std::vector<std::string>& args, bool quiet = false) {
  std::vector<char*> argv;
  for (const std::string& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  if (quiet) posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  pid_t pid;
  int rc = posix_spawnp(&pid, argv[0], &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  if (rc) Die("cannot run " + args[0] + ": " + std::strerror(rc));
  int status = 0;
  if (waitpid(pid, &status, 0) < 0) Die("waitpid failed");
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

void Run(const std::vector<std::string>& args) {
  if (verbose) {
    for (const std::string& a : args) std::cerr << Quote(a) << ' ';
    std::cerr << "\n";
  }
  if (Spawn(args) != 0) {
    std::cerr << "tuda-cc: command failed:";
    for (const std::string& a : args) std::cerr << ' ' << Quote(a);
    std::cerr << "\n";
    std::exit(1);
  }
}

// A stock clang++ rejects the ClangIR flags with messages that do not say what
// to do about it. The bundled and build-tree compilers need no check.
void RequireClangIR(const std::string& clang) {
  if (clang == TUDA_CC_DEFAULT_CLANG || clang == SelfDir() + "/clang++") return;
  if (Spawn({clang, "-fclangir", "-emit-cir", "-x", "c++", "/dev/null", "-o", "/dev/null"}, true) == 0)
    return;
  Die(clang + " has no ClangIR support, which compiling device code needs.\n"
      "  Use tuda-cc from the TUDA SDK, which includes the compiler, or do a full build\n"
      "  and pass its clang++ with --clang or TUDA_CLANGIR_CXX (README.md, \"Install\").");
}

std::string ReadFile(const std::string& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) Die("cannot read " + p);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

void WriteFile(const std::string& p, const std::string& data) {
  if (p == "-") {
    std::cout << data;
    return;
  }
  std::ofstream out(p, std::ios::binary);
  if (!out || !(out << data)) Die("cannot write " + p);
}

void CopyFile(const std::string& from, const std::string& to) {
  WriteFile(to, ReadFile(from));
}

// `key = <text up to the first of stops>` in tpu-opt's kernel attributes.
std::optional<std::string> AttrText(const std::string& text, const std::string& key,
                                    const char* stops) {
  size_t p = text.find(key + " = ");
  if (p == std::string::npos) return std::nullopt;
  p += key.size() + 3;
  size_t e = text.find_first_of(stops, p);
  return text.substr(p, e == std::string::npos ? std::string::npos : e - p);
}

std::vector<int64_t> ParseInts(const std::string& s) {
  std::vector<int64_t> v;
  const char* c = s.c_str();
  while (*c) {
    if (*c == '-' || (*c >= '0' && *c <= '9')) {
      char* end;
      v.push_back(std::strtoll(c, &end, 10));
      c = end;
    } else {
      ++c;
    }
  }
  return v;
}

struct KernelInfo {
  std::string name;
  std::vector<int64_t> grid;
  std::vector<std::string> semantics;
  int64_t prefetch = 0, scratch = 0;
};

KernelInfo ReadKernelInfo(const std::string& mosaic) {
  KernelInfo k;
  size_t m = mosaic.find("module @");
  if (m == std::string::npos) Die("tpu-opt output has no named module");
  m += 8;
  k.name = mosaic.substr(m, mosaic.find_first_of(" {", m) - m);
  size_t f = mosaic.find("func.func @" + k.name + "(");
  if (f == std::string::npos) Die("tpu-opt output has no kernel function");
  std::string attrs = mosaic.substr(f, mosaic.find('\n', f) - f);
  if (auto ib = AttrText(attrs, "iteration_bounds", ">"))  // array<i64: 4, 2
    k.grid = ParseInts(ib->substr(ib->find_first_of(":") == std::string::npos
                                      ? ib->size()
                                      : ib->find(':')));
  if (auto ds = AttrText(attrs, "dimension_semantics", "]")) {
    for (size_t p = 0; (p = ds->find("dimension_semantics<", p)) != std::string::npos;) {
      p += 20;
      k.semantics.push_back(ds->substr(p, ds->find('>', p) - p));
    }
  }
  if (auto sp = AttrText(attrs, "scalar_prefetch", ":,}")) k.prefetch = std::atoll(sp->c_str());
  if (auto so = AttrText(attrs, "scratch_operands", ":,}")) k.scratch = std::atoll(so->c_str());
  return k;
}

using Tensor = tuda::pack::TensorType;

Tensor ParseTensor(const std::string& s) {
  auto t = Tensor::Parse(s);
  if (!t) Die("bad tensor type '" + s + "' (expected e.g. f32[32,128])");
  if (t->shape.size() > 8) Die("tensor rank above 8: " + s);
  return *t;
}

// tpu-opt knows the blocks and the driver knows the full arrays. Check their
// boundary here, before tuda-pack puts an opaque byte string into StableHLO.
// Dynamic grid extents come before the kernel parameters; scratch is private.
void CheckSignature(const std::string& mosaic, const KernelInfo& k,
                    const std::vector<Tensor>& operands, const std::vector<Tensor>& results,
                    const std::vector<std::string>& params) {
  size_t f = mosaic.find("func.func @" + k.name + "(");
  std::string line = mosaic.substr(f, mosaic.find('\n', f) - f);
  size_t args_end = line.find(") attributes");
  std::vector<std::string> refs;
  for (size_t p = 0; (p = line.find("memref<", p)) < args_end;) {
    size_t e = std::min(line.find(": ", p), args_end);
    refs.push_back(line.substr(p + 7, e - p - 7));
    p = e;
  }
  if (args_end == std::string::npos || k.scratch < 0 || k.prefetch < 0 ||
      size_t(k.scratch + k.prefetch) > refs.size())
    Die(k.name + ": cannot read the Mosaic kernel signature");
  size_t dyn = 0;
  for (int64_t extent : k.grid) {
    if (extent != std::numeric_limits<int64_t>::min()) continue;
    if (dyn >= operands.size() || operands[dyn].dtype != tuda::pack::DType::kS32 ||
        !operands[dyn].shape.empty())
      Die(k.name + ": dynamic grid operand " + std::to_string(dyn) + " must be s32[]");
    ++dyn;
  }
  size_t count = refs.size() - k.scratch;
  if (operands.size() < dyn + k.prefetch || operands.size() + results.size() != dyn + count)
    Die(k.name + ": expected " + std::to_string(dyn + count) +
        " tensors including " + std::to_string(dyn) + " dynamic grid and " +
        std::to_string(k.prefetch) + " prefetch operands, got " + std::to_string(operands.size()) +
        " operands and " + std::to_string(results.size()) + " results");
  for (size_t p = 0; p < count; ++p) {
    size_t i = dyn + p;
    const Tensor& a = i < operands.size() ? operands[i] : results[i - operands.size()];
    const std::string& ref = refs[p];
    std::string param = p < params.size() && !params[p].empty()
                            ? "'" + params[p] + "'" : "parameter " + std::to_string(p + 1);
    std::vector<int64_t> dims;
    const char* c = ref.c_str();
    while (std::isdigit(static_cast<unsigned char>(*c))) {
      char* end;
      dims.push_back(std::strtoll(c, &end, 10));
      if (*end != 'x' || dims.back() <= 0) Die(k.name + ": invalid block of " + param);
      c = end + 1;
    }
    std::string elem(c, std::strcspn(c, ",>"));
    // Mosaic integers are signless; signedness is in the operations.
    auto dtype = tuda::pack::DTypeToMlir(a.dtype);
    if (dtype.substr(0, 2) == "ui") dtype.remove_prefix(1);
    if (dtype != elem)
      Die(k.name + ": " + param + " has Mosaic element type " + elem + ", got " + a.ToMlir());
    if (a.shape.size() != dims.size())
      Die(k.name + ": " + param + " has rank " + std::to_string(dims.size()) + ", got " + a.ToMlir());
    bool whole = p < size_t(k.prefetch) || ref.find("memory_space<any>") != std::string::npos ||
                 ref.find("memory_space<hbm>") != std::string::npos;
    if (whole && a.shape != dims)
      Die(k.name + ": " + param + " requires the full shape " + Tensor{a.dtype, dims}.ToMlir() +
          ", got " + a.ToMlir());
    size_t r = dims.size();
    if (r < 2 || ref.find("memory_space<vmem>") == std::string::npos) continue;
    // Partial VMEM tiles: allow a whole array dimension, or a fraction
    // of the sublanes that divides a tile and fills whole 32-bit words.
    std::string bits;
    for (const char* t = c; *t && *t != ',' && *t != '>'; ++t)
      if (std::isdigit(static_cast<unsigned char>(*t))) bits += *t;
      else if (!bits.empty()) break;
    int64_t width = std::max(4, std::atoi(bits.c_str()));
    int64_t rows = 256 / width, word = std::max<int64_t>(1, 32 / width);
    bool lanes = dims[r - 1] < 128 && dims[r - 1] < a.shape[r - 1];
    bool few = dims[r - 2] < rows && dims[r - 2] < a.shape[r - 2] &&
               (rows % dims[r - 2] || dims[r - 2] % word);
    if (!lanes && !few) continue;
    size_t d = lanes ? r - 1 : r - 2;
    std::string rule = "a multiple of 128";
    if (!lanes) {
      rule = "a multiple of " + std::to_string(rows);
      for (int64_t n = rows / 2; n >= word; n /= 2) rule += ", " + std::to_string(n);
    }
    Die(k.name + ": the " + (lanes ? "last" : "second-to-last") + " dimension of the block of " +
        param + " is " + std::to_string(dims[d]) + " and that of its array " +
        std::to_string(a.shape[d]) +
        ": for this type a VMEM block has " + rule + ", or all of the array's");
  }
}

bool ValidIdentifier(const std::string& s) {
  if (s.empty() || std::isdigit(static_cast<unsigned char>(s[0]))) return false;
  for (char c : s)
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != ':') return false;
  return true;
}

std::vector<std::string> SplitChar(const std::string& s, char sep) {
  std::vector<std::string> out;
  if (s.empty()) return out;
  std::stringstream ss(s);
  std::string part;
  while (std::getline(ss, part, sep)) {
    if (!part.empty()) out.push_back(part);
  }
  return out;
}

std::vector<std::string> ExtractCirAnnotAttrs(const std::string& line,
                                              const std::string& name) {
  std::vector<std::string> attrs;
  size_t a = line.find("#cir.annotation<\"tpu_global\", [");
  if (a == std::string::npos) return attrs;
  size_t end = line.find("]>", a);
  for (size_t q = line.find('"', a + 30); q != std::string::npos && q < end;) {
    size_t q2 = line.find('"', q + 1);
    if (q2 == std::string::npos) break;
    std::string arg = line.substr(q + 1, q2 - q - 1);
    if (arg.rfind(tuda::detail::kTemplateSpellingPrefix.data(), 0) == 0) {
      tuda::detail::KernelAttrs spelled = tuda::detail::to_kernel_attrs(arg);
      if (spelled.error != tuda::detail::SpellingError::None)
        Die("cannot read the TUDA_GLOBAL attributes of " + name);
      for (int n = 0; n < spelled.count; ++n)
        attrs.emplace_back(spelled.attr(n));
    } else {
      attrs.push_back(std::move(arg));
    }
    q = line.find('"', q2 + 1);
  }
  return attrs;
}

std::vector<std::string> AllCirKernelNames(const std::string& cir) {
  std::vector<std::string> names;
  size_t pos = 0;
  while ((pos = cir.find("cir.func", pos)) != std::string::npos) {
    size_t eol = cir.find('\n', pos);
    std::string line = cir.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
    pos = eol == std::string::npos ? cir.size() : eol + 1;
    if (line.find("#cir.annotation<\"tpu_global\", [") == std::string::npos) continue;
    size_t at = line.find('@');
    if (at == std::string::npos) continue;
    size_t lp = line.find('(', at + 1);
    if (lp == std::string::npos) continue;
    names.push_back(line.substr(at + 1, lp - at - 1));
  }
  return names;
}

std::vector<std::string> KernelCirAnnotationAttrs(const std::string& cir,
                                                  const std::string& name) {
  for (size_t f = cir.find("@" + name + "("); f != std::string::npos;
       f = cir.find("@" + name + "(", f + 1)) {
    size_t bol = cir.rfind('\n', f);
    bol = bol == std::string::npos ? 0 : bol + 1;
    size_t eol = cir.find('\n', f);
    std::string line = cir.substr(bol, eol == std::string::npos ? std::string::npos : eol - bol);
    if (line.find("cir.func") == std::string::npos) continue;
    if (line.find("#cir.annotation<\"tpu_global\", [") == std::string::npos) continue;
    return ExtractCirAnnotAttrs(line, name);
  }
  return {};
}

std::pair<int, int> ParseAlias(const std::string& pair) {
  auto index = [&](std::string_view s) {
    int n;
    auto end = s.data() + s.size();
    auto parsed = std::from_chars(s.data(), end, n);
    if (parsed.ec != std::errc() || parsed.ptr != end || n < 0)
      Die("bad alias '" + pair + "' (expected IN:OUT)");
    return n;
  };
  size_t c = pair.find(':');
  if (c == std::string::npos) Die("bad alias '" + pair + "' (expected IN:OUT)");
  return {index(pair.substr(0, c)), index(pair.substr(c + 1))};
}

// alias= pairs ("I:O") of kernel NAME's tpu_global annotation in the CIR text
// (TUDA_KERNEL("...", "alias=0:0,2:1")). tpu-opt only checks them: they
// belong to the custom call, so tuda-pack writes them.
std::vector<std::pair<int, int>> KernelAliases(const std::string& cir, const std::string& name) {
  std::vector<std::pair<int, int>> out;
  for (const std::string& arg : KernelCirAnnotationAttrs(cir, name)) {
    if (arg.rfind("alias=", 0) == 0) {
      for (const std::string& pair : SplitChar(arg.substr(6), ','))
        out.push_back(ParseAlias(pair));
    }
  }
  return out;
}

void FillTensorSpecsFromAttrs(const std::vector<std::string>& attrs,
                              std::vector<std::string>& operands,
                              std::vector<std::string>& results) {
  for (const std::string& a : attrs) {
    if (operands.empty() && a.rfind("operands=", 0) == 0)
      operands = SplitChar(a.substr(9), ';');
    if (results.empty() && a.rfind("results=", 0) == 0)
      results = SplitChar(a.substr(8), ';');
  }
}

std::string StripComments(const std::string& source) {
  std::string s;
  s.reserve(source.size());
  for (size_t i = 0; i < source.size(); ++i) {
    if (source.compare(i, 2, "//") == 0) {
      while (i < source.size() && source[i] != '\n') ++i;
      s += '\n';
    } else if (source.compare(i, 2, "/*") == 0) {
      size_t e = source.find("*/", i + 2);
      i = e == std::string::npos ? source.size() : e + 1;
      s += ' ';
    } else {
      s += source[i];
    }
  }
  return s;
}

bool IsIdentChar(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

// Same length as src; replaces comments and string/char literals with spaces
// while preserving every newline so line numbers match 1:1.
std::string MaskCommentsAndStrings(const std::string& src) {
  std::string m = src;
  const size_t n = src.size();
  auto blank = [&](size_t i) {
    if (m[i] != '\n') m[i] = ' ';
  };
  for (size_t i = 0; i < n; ++i) {
    if (i + 1 < n && src[i] == '/' && src[i + 1] == '/') {
      while (i < n && src[i] != '\n') blank(i++);
    } else if (i + 1 < n && src[i] == '/' && src[i + 1] == '*') {
      blank(i);
      blank(i + 1);
      i += 2;
      while (i < n && !(i + 1 < n && src[i] == '*' && src[i + 1] == '/')) blank(i++);
      if (i + 1 < n) {
        blank(i);
        blank(i + 1);
        ++i;
      }
    } else if (src[i] == 'R' && i + 1 < n && src[i + 1] == '"' &&
               (i == 0 || !IsIdentChar(src[i - 1]) ||
                src[i - 1] == 'L' || src[i - 1] == 'u' || src[i - 1] == 'U' ||
                src[i - 1] == '8')) {
      size_t lp = src.find('(', i + 2);
      if (lp != std::string::npos) {
        std::string end_tok = ")" + src.substr(i + 2, lp - (i + 2)) + "\"";
        size_t end = src.find(end_tok, lp + 1);
        size_t stop = (end == std::string::npos) ? n : end + end_tok.size();
        for (size_t j = i; j < stop; ++j) blank(j);
        i = stop - 1;
      }
    } else if (src[i] == '"' || src[i] == '\'') {
      char q = src[i];
      blank(i++);
      while (i < n) {
        char c = src[i];
        blank(i);
        if (c == '\\' && i + 1 < n) {
          blank(++i);
        } else if (c == q) {
          break;
        }
        ++i;
      }
    }
  }
  return m;
}

void BlankSpan(std::string& out, size_t b, size_t e) {
  e = std::min(e, out.size());
  for (size_t i = b; i < e; ++i)
    if (out[i] != '\n') out[i] = ' ';
}

size_t FindMatching(const std::string& masked, size_t open_pos, char open_c, char close_c) {
  if (open_pos >= masked.size() || masked[open_pos] != open_c) return std::string::npos;
  int depth = 0;
  for (size_t i = open_pos; i < masked.size(); ++i) {
    if (masked[i] == open_c) ++depth;
    else if (masked[i] == close_c) {
      if (--depth == 0) return i;
    }
  }
  return std::string::npos;
}

bool IsPreprocessorLine(const std::string& masked, size_t pos) {
  size_t bol = masked.rfind('\n', pos);
  bol = (bol == std::string::npos) ? 0 : bol + 1;
  while (bol < pos && (masked[bol] == ' ' || masked[bol] == '\t')) ++bol;
  return bol < pos && masked[bol] == '#';
}

size_t SkipWs(const std::string& s, size_t i) {
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  return i;
}

size_t FindFunctionDefEnd(const std::string& masked, size_t after_rp) {
  size_t i = SkipWs(masked, after_rp);
  // Skip optional qualifiers / noexcept(...) / trailing return type -> T.
  int angle = 0, paren = 0;
  while (i < masked.size()) {
    char c = masked[i];
    if (paren == 0 && angle == 0 && c == '{') {
      size_t cb = FindMatching(masked, i, '{', '}');
      return cb == std::string::npos ? masked.size() : cb + 1;
    }
    if (paren == 0 && angle == 0 && c == ';') return i + 1;
    if (c == '(') ++paren;
    else if (c == ')' && paren > 0) --paren;
    else if (c == '<') ++angle;
    else if (c == '>' && angle > 0) --angle;
    ++i;
  }
  return std::string::npos;
}

std::string DirOf(const std::string& p) {
  size_t s = p.rfind('/');
  return s == std::string::npos ? "." : p.substr(0, s);
}

std::string EscapeCString(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c == '\\' || c == '"') out += '\\';
    out += c;
  }
  return out;
}

bool EndsWith(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::vector<std::pair<size_t, size_t>> FindMainDefs(const std::string& masked) {
  std::vector<std::pair<size_t, size_t>> spans;
  size_t pos = 0;
  while ((pos = masked.find("main", pos)) != std::string::npos) {
    size_t next = pos + 4;
    bool left_ok = (pos == 0) || (!IsIdentChar(masked[pos - 1]) &&
                                  masked[pos - 1] != '.' &&
                                  masked[pos - 1] != '>' &&
                                  masked[pos - 1] != ':');
    bool right_ok = (next >= masked.size()) || !IsIdentChar(masked[next]);
    if (left_ok && right_ok && !IsPreprocessorLine(masked, pos)) {
      size_t lp = SkipWs(masked, next);
      if (lp < masked.size() && masked[lp] == '(') {
        size_t rp = FindMatching(masked, lp, '(', ')');
        if (rp != std::string::npos) {
          size_t scan = SkipWs(masked, rp + 1);
          int angle = 0, paren = 0;
          bool is_def = false;
          while (scan < masked.size()) {
            char c = masked[scan];
            if (paren == 0 && angle == 0 && c == '{') { is_def = true; break; }
            if (paren == 0 && angle == 0 && c == ';') break;
            if (c == '(') ++paren;
            else if (c == ')' && paren > 0) --paren;
            else if (c == '<') ++angle;
            else if (c == '>' && angle > 0) --angle;
            ++scan;
          }
          if (is_def) {
            size_t cb = FindMatching(masked, scan, '{', '}');
            size_t end = (cb == std::string::npos) ? masked.size() : cb + 1;
            size_t b = pos;
            while (b > 0) {
              char c = masked[b - 1];
              if (c == ';' || c == '}' || c == '{') break;
              if (c == '\n') {
                // Stop right after a preprocessor directive line (#include / #if ...).
                size_t prev_end = b - 1;
                size_t prev_bol = (prev_end == 0) ? 0 : masked.rfind('\n', prev_end - 1);
                prev_bol = (prev_bol == std::string::npos) ? 0 : prev_bol + 1;
                size_t k = prev_bol;
                while (k < prev_end && (masked[k] == ' ' || masked[k] == '\t')) ++k;
                if (k < prev_end && masked[k] == '#') break;
              }
              --b;
            }
            b = SkipWs(masked, b);
            spans.emplace_back(b, end);
            pos = end;
            continue;
          }
        }
      }
    }
    pos = next;
  }
  return spans;
}

bool SourceDefinesMain(const std::string& srcText) {
  return !FindMainDefs(MaskCommentsAndStrings(srcText)).empty();
}

bool IsHostOnlyHeader(const std::string& hdr) {
  static const std::set<std::string> kStdHost = {
      "iostream", "istream", "ostream", "fstream", "sstream", "iomanip",
      "streambuf", "filesystem", "stdexcept", "exception", "system_error",
      "thread", "mutex", "shared_mutex", "condition_variable", "future",
      "chrono", "regex", "random", "vector", "string", "map", "set",
      "unordered_map", "unordered_set", "deque", "list", "memory", "functional",
  };
  if (kStdHost.count(hdr)) return true;
  if (hdr.rfind("tuda/runtime/", 0) == 0 || hdr.rfind("tuda/pack/", 0) == 0 ||
      hdr.rfind("xla/pjrt/", 0) == 0 || EndsWith(hdr, ".tuda.h"))
    return true;
  return false;
}

std::string MakeDeviceSource(const std::string& srcPath, const std::string& srcText) {
  std::string masked = MaskCommentsAndStrings(srcText);
  std::string out = srcText;

  // 1. Blank host-only #include lines.
  size_t line_start = 0;
  while (line_start < srcText.size()) {
    size_t line_end = srcText.find('\n', line_start);
    if (line_end == std::string::npos) line_end = srcText.size();
    size_t i = line_start;
    while (i < line_end && (srcText[i] == ' ' || srcText[i] == '\t')) ++i;
    if (i < line_end && srcText[i] == '#') {
      size_t j = i + 1;
      while (j < line_end && (srcText[j] == ' ' || srcText[j] == '\t')) ++j;
      if (srcText.compare(j, 7, "include") == 0) {
        size_t k = j + 7;
        while (k < line_end && (srcText[k] == ' ' || srcText[k] == '\t')) ++k;
        if (k < line_end && (srcText[k] == '<' || srcText[k] == '"')) {
          char close_c = (srcText[k] == '<') ? '>' : '"';
          size_t end_q = srcText.find(close_c, k + 1);
          if (end_q != std::string::npos && end_q < line_end) {
            std::string hdr = srcText.substr(k + 1, end_q - (k + 1));
            if (IsHostOnlyHeader(hdr)) BlankSpan(out, line_start, line_end);
          }
        }
      }
    }
    line_start = (line_end < srcText.size()) ? line_end + 1 : line_end;
  }

  // 2. Blank TUDA_HOST function definitions/declarations.
  size_t pos = 0;
  while ((pos = masked.find("TUDA_HOST", pos)) != std::string::npos) {
    size_t next = pos + 9;
    bool ok = (pos == 0 || !IsIdentChar(masked[pos - 1])) &&
              (next >= masked.size() || !IsIdentChar(masked[next])) &&
              !IsPreprocessorLine(masked, pos);
    if (ok) {
      size_t lp = masked.find('(', next);
      if (lp != std::string::npos) {
        size_t rp = FindMatching(masked, lp, '(', ')');
        if (rp != std::string::npos) {
          size_t end = FindFunctionDefEnd(masked, rp + 1);
          if (end != std::string::npos) {
            BlankSpan(out, pos, end);
            pos = end;
            continue;
          }
        }
      }
    }
    pos = next;
  }

  // 3. Blank main(...) { ... }.
  for (auto [b, e] : FindMainDefs(masked)) BlankSpan(out, b, e);

  return "#line 1 \"" + EscapeCString(srcPath) + "\"\n" + out;
}

std::string MakeHostSource(const std::string& srcPath, const std::string& srcText) {
  std::string masked = MaskCommentsAndStrings(srcText);
  std::string out = srcText;
  const std::string markers[] = {"TUDA_GLOBAL", "TUDA_KERNEL", "TUDA_DEVICE"};
  for (const std::string& kw : markers) {
    size_t pos = 0;
    while ((pos = masked.find(kw, pos)) != std::string::npos) {
      size_t next = pos + kw.size();
      bool ok = (pos == 0 || !IsIdentChar(masked[pos - 1])) &&
                (next >= masked.size() || !IsIdentChar(masked[next])) &&
                !IsPreprocessorLine(masked, pos);
      if (ok) {
        size_t scan = next;
        if (kw != "TUDA_DEVICE") {
          size_t attr_lp = SkipWs(masked, scan);
          if (attr_lp >= masked.size() || masked[attr_lp] != '(') {
            pos = next;
            continue;
          }
          size_t attr_rp = FindMatching(masked, attr_lp, '(', ')');
          if (attr_rp == std::string::npos) {
            pos = next;
            continue;
          }
          scan = attr_rp + 1;
        }
        size_t lp = masked.find('(', scan);
        if (lp != std::string::npos) {
          size_t rp = FindMatching(masked, lp, '(', ')');
          if (rp != std::string::npos) {
            size_t end = FindFunctionDefEnd(masked, rp + 1);
            if (end != std::string::npos) {
              BlankSpan(out, pos, end);
              pos = end;
              continue;
            }
          }
        }
      }
      pos = next;
    }
  }
  return "#line 1 \"" + EscapeCString(srcPath) + "\"\n" + out;
}

bool SourceHasInSourceResults(const std::string& source) {
  std::string s = StripComments(source);
  return s.find("result<") != std::string::npos ||
         s.find("results=") != std::string::npos;
}

std::vector<std::string> ExtractSourceKernelAttrs(const std::string& source,
                                                  const std::string& name) {
  std::string s = StripComments(source);
  auto ident = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
  auto marker = [&](size_t from) {
    size_t k = s.find("TUDA_KERNEL", from), g = s.find("TUDA_GLOBAL", from);
    return k < g ? k : g;
  };
  for (size_t at = marker(0); at != std::string::npos; at = marker(at + 1)) {
    bool is_global = s.compare(at, 11, "TUDA_GLOBAL") == 0;
    size_t lp = s.find('(', at + 11);
    if (lp == std::string::npos) break;
    int depth = 0;
    size_t rp = lp;
    for (; rp < s.size(); ++rp) {
      if (s[rp] == '(') ++depth;
      else if (s[rp] == ')') {
        if (--depth == 0) break;
      }
    }
    if (rp >= s.size()) break;
    size_t next = marker(rp + 1);
    size_t fn_pos = s.find(name, rp + 1);
    bool match = false;
    while (fn_pos != std::string::npos && (next == std::string::npos || fn_pos < next)) {
      bool left_ok = fn_pos == 0 || !ident(s[fn_pos - 1]);
      bool right_ok = fn_pos + name.size() >= s.size() || !ident(s[fn_pos + name.size()]);
      size_t paren = s.find_first_not_of(" \t\r\n", fn_pos + name.size());
      if (left_ok && right_ok && paren != std::string::npos && s[paren] == '(') {
        match = true;
        break;
      }
      fn_pos = s.find(name, fn_pos + 1);
    }
    if (!match) continue;
    std::string body = s.substr(lp + 1, rp - lp - 1);
    if (is_global) {
      tuda::detail::KernelAttrs spelled = tuda::detail::to_kernel_attrs(body);
      if (spelled.error == tuda::detail::SpellingError::None) {
        std::vector<std::string> out;
        for (int n = 0; n < spelled.count; ++n) out.emplace_back(spelled.attr(n));
        return out;
      }
    } else {
      std::vector<std::string> out;
      for (size_t q = body.find('"'); q != std::string::npos;) {
        size_t q2 = body.find('"', q + 1);
        if (q2 == std::string::npos) break;
        out.push_back(body.substr(q + 1, q2 - q - 1));
        q = body.find('"', q2 + 1);
      }
      return out;
    }
  }
  return {};
}

// Parameter names of kernel NAME in the C++ source, for the header's call
// functions: the TUDA_KERNEL / TUDA_GLOBAL function `NAME(...)`, comments dropped, split at
// top-level commas, each name the parameter's last identifier when a type
// comes before it. An unnamed parameter gives "". Empty if not found.
std::vector<std::string> KernelParamNames(const std::string& source, const std::string& name) {
  std::string s;  // source without comments and string literals' contents
  for (size_t i = 0; i < source.size(); ++i) {
    if (source.compare(i, 2, "//") == 0) {
      while (i < source.size() && source[i] != '\n') ++i;
      s += '\n';
    } else if (source.compare(i, 2, "/*") == 0) {
      size_t e = source.find("*/", i + 2);
      i = e == std::string::npos ? source.size() : e + 1;
      s += ' ';
    } else if (source[i] == '"') {
      s += '"';
      for (++i; i < source.size() && source[i] != '"'; ++i)
        if (source[i] == '\\') ++i;
      s += '"';
    } else {
      s += source[i];
    }
  }
  auto ident = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
  // A kernel is marked TUDA_KERNEL("...") or TUDA_GLOBAL(tuda::grid<...>).
  auto marker = [&](size_t from) {
    size_t k = s.find("TUDA_KERNEL", from), g = s.find("TUDA_GLOBAL", from);
    return k < g ? k : g;
  };
  for (size_t at = marker(0); at != std::string::npos; at = marker(at + 1)) {
    size_t f = s.find(name, at);
    while (f != std::string::npos && ((f > 0 && ident(s[f - 1])) ||
                                      (f + name.size() < s.size() && ident(s[f + name.size()]))))
      f = s.find(name, f + 1);
    if (f == std::string::npos) break;
    size_t lp = s.find_first_not_of(" \t\r\n", f + name.size());
    if (lp == std::string::npos || s[lp] != '(') continue;
    size_t next = marker(at + 1);
    if (next != std::string::npos && next < f) continue;  // NAME is a later kernel's
    std::vector<std::string> params;
    std::string cur;
    int depth = 0;
    size_t i = lp + 1;
    for (; i < s.size(); ++i) {
      char c = s[i];
      if (c == '(' || c == '<' || c == '[' || c == '{') ++depth;
      if (c == ')' || c == '>' || c == ']' || c == '}') {
        if (depth == 0 && c == ')') break;
        --depth;
      }
      if (c == ',' && depth == 0) {
        params.push_back(cur);
        cur.clear();
      } else {
        cur += c;
      }
    }
    if (i == s.size()) return {};
    if (cur.find_first_not_of(" \t\r\n") != std::string::npos) params.push_back(cur);
    std::vector<std::string> names;
    for (std::string p : params) {
      if (size_t eq = p.find('='); eq != std::string::npos) p.resize(eq);
      size_t e = p.find_last_not_of(" \t\r\n");
      size_t b = e;
      while (b != std::string::npos && b > 0 && ident(p[b - 1])) --b;
      std::string id = e == std::string::npos || !ident(p[e]) ? "" : p.substr(b, e - b + 1);
      size_t before = b == 0 ? std::string::npos : p.find_last_not_of(" \t\r\n", b - 1);
      bool named = !id.empty() && !std::isdigit(static_cast<unsigned char>(id[0])) &&
                   before != std::string::npos && p[before] != ':' &&
                   (p[before] != p[b - 1] || p[before] == '>' || p[before] == '&' ||
                    p[before] == '*');
      names.push_back(named ? id : "");
    }
    return names;
  }
  return {};
}

struct KernelOut {
  KernelInfo info;
  std::vector<Tensor> operands, results;
  std::string stablehlo;
  std::vector<std::string> params;
  std::vector<std::pair<int, int>> aliases;
};

// One kernel's part of the header, inside namespace NS: its descriptor and
// its call function.
std::string HeaderKernel(const std::string& ns, const KernelOut& ko) {
  const KernelInfo& k = ko.info;
  const std::vector<Tensor>& operands = ko.operands;
  const std::vector<Tensor>& results = ko.results;
  const std::vector<std::string>& params = ko.params;
  const std::vector<std::pair<int, int>>& aliases = ko.aliases;
  const std::string delim = "tuda_stablehlo";
  if (ko.stablehlo.find(")" + delim + "\"") != std::string::npos)
    Die("StableHLO text contains the raw-string delimiter");
  auto tensors = [](const std::vector<Tensor>& ts) {
    std::ostringstream o;
    for (const Tensor& t : ts) {
      o << "    {\"" << tuda::pack::DTypeToXla(t.dtype) << "\", " << t.shape.size() << ", {";
      for (size_t i = 0; i < t.shape.size(); ++i) o << (i ? ", " : "") << t.shape[i];
      o << "}},\n";
    }
    return o.str();
  };
  const std::string& n = k.name;
  std::ostringstream h;
  h << "namespace " << n << "_detail {\n"
    << "inline constexpr tuda::runtime::TensorDesc operands[] = {\n"
    << tensors(operands) << "};\n"
    << "inline constexpr tuda::runtime::TensorDesc results[] = {\n"
    << tensors(results) << "};\n";
  h << "inline constexpr int64_t grid[] = {";
  // A run-time extent ("?", INT64_MIN) is spelled so that the literal is valid
  // C++ (-9223372036854775808 is not: the positive literal overflows).
  for (size_t i = 0; i < k.grid.size(); ++i) {
    h << (i ? ", " : "");
    if (k.grid[i] == std::numeric_limits<int64_t>::min())
      h << "tuda::runtime::kDynamicExtent";
    else
      h << k.grid[i];
  }
  h << (k.grid.empty() ? "1" : "") << "};\n";
  h << "inline constexpr const char* dimension_semantics[] = {";
  for (size_t i = 0; i < k.semantics.size(); ++i)
    h << (i ? ", " : "") << '"' << k.semantics[i] << '"';
  h << (k.semantics.empty() ? "nullptr" : "") << "};\n";
  if (!aliases.empty()) {
    h << "inline constexpr int aliases[] = {";
    for (size_t i = 0; i < aliases.size(); ++i)
      h << (i ? ", " : "") << aliases[i].first << ", " << aliases[i].second;
    h << "};\n";
  }
  h << "inline constexpr char stablehlo[] = R\"" << delim << "(" << ko.stablehlo << ")" << delim
    << "\";\n"
    << "}  // namespace " << n << "_detail\n\n"
    << "inline constexpr tuda::runtime::KernelDesc " << n << "{\n"
    << "    \"" << n << "\", " << n << "_detail::stablehlo,\n"
    << "    " << n << "_detail::operands, " << operands.size() << ", " << n
    << "_detail::results, " << results.size() << ",\n"
    << "    " << n << "_detail::grid, " << k.grid.size() << ", " << n
    << "_detail::dimension_semantics, " << k.prefetch << ", " << k.scratch;
  if (!aliases.empty()) h << ",\n    " << n << "_detail::aliases, " << aliases.size();
  h << "};\n";

  // The kernel as a call in a tuda::runtime::Graph, one argument per operand,
  // named as in the kernel's C++ signature (whose first parameters are the
  // operands: scalar prefetch, then inputs; outputs and scratch follow). A
  // run-time grid extent ("?") comes first as an s32[] operand that is not a
  // kernel parameter: it is named grid<D>, D its grid dimension.
  std::vector<std::string> dyn_names;
  for (size_t d = 0; d < k.grid.size(); ++d)
    if (k.grid[d] == std::numeric_limits<int64_t>::min()) dyn_names.push_back("grid" + std::to_string(d));
  std::vector<std::string> names;
  for (size_t i = 0; i < operands.size(); ++i) {
    size_t p = i - std::min(i, dyn_names.size());
    std::string a = i < dyn_names.size() ? dyn_names[i] : p < params.size() ? params[p] : "";
    if (a.empty() || a == "graph") a = "arg" + std::to_string(i);
    for (const std::string& b : names)
      if (b == a) a = "arg" + std::to_string(i);
    names.push_back(a);
  }
  const std::string value = "tuda::runtime::Value";
  std::string ret = results.size() == 1
                        ? value
                        : "std::array<" + value + ", " + std::to_string(results.size()) + ">";
  h << "\nnamespace call {\n"
    << "// " << n << " as one tpu_custom_call in a tuda::runtime::Graph; the arguments\n"
    << "// are graph values of the operand types above (checked by Graph::Call).\n"
    << "inline " << ret << " " << n << "(tuda::runtime::Graph& graph";
  for (const std::string& a : names) h << ", const " << value << "& " << a;
  h << ") {\n  ";
  h << (results.size() == 1 ? "return " : "auto r = ") << "graph.Call(::" << ns << "::" << n
    << ", {";
  for (size_t i = 0; i < names.size(); ++i) h << (i ? ", " : "") << names[i];
  h << "})" << (results.size() == 1 ? "[0]" : "") << ";\n";
  if (results.size() > 1) {
    h << "  return {";
    for (size_t i = 0; i < results.size(); ++i) h << (i ? ", " : "") << "r[" << i << "]";
    h << "};\n";
  }
  h << "}\n}  // namespace call\n";
  return h.str();
}

// The header for all compiled kernels, in the order given.
std::string Header(const std::string& src, const std::string& ns,
                   const std::vector<KernelOut>& kernels) {
  bool array = false;
  std::string names;
  for (const KernelOut& k : kernels) {
    array |= k.results.size() > 1;
    names += (names.empty() ? "" : ", ") + k.info.name;
  }
  std::ostringstream h;
  h << "// Generated by tuda-cc from " << src.substr(src.rfind('/') + 1)
    << (kernels.size() == 1 ? " (kernel " : " (kernels ") << names << "). Do not edit.\n"
    << "#pragma once\n\n"
    << (array ? "#include <array>\n\n" : "")
    << "#include \"tuda/runtime/graph.h\"\n#include \"tuda/runtime/kernel_desc.h\"\n\n"
    << "namespace " << ns << " {\n";
  for (size_t i = 0; i < kernels.size(); ++i)
    h << (i ? "\n" : "") << HeaderKernel(ns, kernels[i]);
  h << "}  // namespace " << ns << "\n";
  return h.str();
}

// The text of nested module @NAME in tpu-opt's output for several kernels,
// dedented so that it reads as a module of its own.
std::string NestedModule(const std::string& text, const std::string& name) {
  size_t b = text.find("\n  module @" + name + " ");
  if (b == std::string::npos) Die("tpu-opt output has no module @" + name);
  size_t e = text.find("\n  module @", b + 1);
  if (e == std::string::npos) e = text.rfind("\n}");
  std::string out;
  std::istringstream in(text.substr(b + 1, e - b - 1));
  for (std::string line; std::getline(in, line);)
    out += (line.rfind("  ", 0) == 0 ? line.substr(2) : line) + "\n";
  return out;
}

bool HasCliDefine(const std::vector<std::string>& defines, const std::string& name) {
  for (const std::string& d : defines)
    if (d == "-D" + name || d.rfind("-D" + name + "=", 0) == 0) return true;
  return false;
}

void AppendTuneDefaults(const std::vector<std::pair<std::string, std::string>>& defaults,
                        const std::vector<std::string>& given,
                        std::vector<std::pair<std::string, std::string>>& added,
                        std::vector<std::string>& clang_extra) {
  for (const auto& [name, val] : defaults) {
    if (HasCliDefine(given, name)) continue;
    bool dup = false;
    for (const auto& [n2, _] : added)
      if (n2 == name) dup = true;
    if (dup) continue;
    added.emplace_back(name, val);
    clang_extra.push_back("-D" + name + "=" + val);
  }
}

// --tune-db: append the tuned defines of every kernel of this run to the
// clang flags. Defines also given with -D keep their -D value.
template <class Groups>
void ApplyTuning(const std::string& db_path, std::string device, Groups& groups,
                 const std::vector<std::pair<std::string, std::string>>& defaults,
                 std::vector<std::string>& clang_extra) {
  if (device.empty())
    if (const char* e = std::getenv("TUDA_TUNE_DEVICE")) device = e;
  if (device.empty()) Die("--tune-db needs --tune-device (or $TUDA_TUNE_DEVICE), e.g. \"TPU v5 lite\"");
  tuda_cc::Json db;
  try {
    db = tuda_cc::JsonReader(ReadFile(db_path)).Parse();
  } catch (const std::exception& e) {
    Die(db_path + ": " + e.what());
  }
  const std::vector<std::string> given = clang_extra;
  std::vector<std::pair<std::string, std::string>> added;
  for (auto& g : groups) {
    if (g.kernel.empty()) Die("--tune-db needs the kernel named with -k");
    const std::string& lookup_name = g.tune_kernel.empty() ? g.kernel : g.tune_kernel;
    tuda_cc::TuneMatch m;
    try {
      m = tuda_cc::LookupTuning(db, lookup_name, device, g.operands, g.results, given);
    } catch (const std::exception& e) {
      Die(db_path + ": " + e.what());
    }
    if (!m.found) {
      AppendTuneDefaults(defaults, given, added, clang_extra);
      g.tune_source = defaults.empty() ? "source_default" : "tune_default";
      std::cerr << "tuda-cc: note: " << db_path << " has no tuning of " << lookup_name
                << " for these types on " << device << "; using "
                << (defaults.empty() ? "the source defaults" : "--tune-default") << "\n";
      continue;
    }
    // All or nothing: the tuned values are one point of the search space, and
    // mixing them with a value given on the command line can break the
    // kernel's TUDA_TUNE_SET / TUDA_TUNE_REQUIRE checks.
    std::string on_cli;
    for (const auto& [name, val] : m.defines)
      if (on_cli.empty() && HasCliDefine(given, name)) on_cli = name;
    if (!on_cli.empty()) {
      g.tune_source = "cli";
      std::cerr << "tuda-cc: note: -D" << on_cli << " given; not using the tuning of " << g.kernel
                << " from " << db_path << "\n";
      continue;
    }
    g.tune_source = "tune_db";
    std::string note;
    for (const auto& [name, val] : m.defines) {
      bool dup = false;
      for (const auto& [n2, v2] : added)
        if (n2 == name) {
          if (v2 != val)
            Die("kernels of one run are tuned to different " + name + " (" + v2 + ", " + val +
                "); compile them separately");
          dup = true;
        }
      if (dup) continue;
      added.emplace_back(name, val);
      clang_extra.push_back("-D" + name + "=" + val);
      note += " " + name + "=" + val;
    }
    std::cerr << "tuda-cc: " << g.kernel << " tuned for " << device << ":" << note
              << (m.ms.empty() ? "" : " (" + m.ms + " ms)")
              << (m.skipped ? " from the entry without its " + std::to_string(m.skipped) +
                                  " leading run-time operand(s)"
                            : "")
              << "\n";
  }
}

std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += char(c);
        }
    }
  }
  return out;
}

// Clang -MD -MT tuda: a single make rule with escaped spaces, continuation
// lines and doubled '$'. Do not persist names from the driver's temporary dir.
std::vector<std::string> DeviceHeaders(const std::string& depfile, const std::string& src) {
  std::string rule = ReadFile(depfile);
  size_t colon = rule.find(':');
  if (colon == std::string::npos) Die("invalid Clang dependency file " + depfile);
  std::vector<std::string> headers;
  std::string name;
  rule += '\n';
  for (size_t i = colon + 1; i < rule.size(); ++i) {
    char c = rule[i];
    if (c == '\\' && i + 1 < rule.size()) {
      char next = rule[i + 1];
      if (next == '\n') { ++i; continue; }
      if (next == ' ' || next == '\t' || next == '#') c = rule[++i];
    } else if (c == '$' && rule[i + 1] == '$') {
      ++i;
    } else if (std::isspace(static_cast<unsigned char>(c))) {
      if (!name.empty() && name != src) headers.push_back(name);
      name.clear();
      continue;
    }
    name += c;
  }
  return headers;
}

template <class Groups>
void WriteConfigJson(const std::string& path, const std::vector<std::string>& clang_extra,
                     const Groups& groups, const std::vector<KernelOut>& compiled,
                     const std::vector<std::string>& headers, const std::vector<std::string>& tools) {
  std::map<std::string, std::string> defines;
  for (const std::string& d : clang_extra) {
    if (d.rfind("-D", 0) != 0) continue;
    std::string kv = d.substr(2);
    size_t eq = kv.find('=');
    if (eq == std::string::npos) defines[kv] = "1";
    else defines[kv.substr(0, eq)] = kv.substr(eq + 1);
  }
  std::ostringstream o;
  o << "{\n  \"defines\": {";
  size_t di = 0;
  for (const auto& [k, v] : defines) {
    o << (di++ ? ", " : "") << "\"" << JsonEscape(k) << "\": \"" << JsonEscape(v) << "\"";
  }
  o << "},\n  \"kernels\": [\n";
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto& g = groups[i];
    std::string kname = i < compiled.size() ? compiled[i].info.name : g.kernel;
    o << "    {\"name\": \"" << JsonEscape(kname) << "\", \"tune_kernel\": \""
      << JsonEscape(g.tune_kernel.empty() ? g.kernel : g.tune_kernel) << "\", \"tune_source\": \""
      << JsonEscape(g.tune_source) << "\", \"grid\": [";
    if (i < compiled.size()) {
      for (size_t j = 0; j < compiled[i].info.grid.size(); ++j) {
        if (j) o << ", ";
        int64_t gv = compiled[i].info.grid[j];
        if (gv == std::numeric_limits<int64_t>::min()) o << "\"dynamic\"";
        else o << gv;
      }
    }
    o << "]}" << (i + 1 < groups.size() ? "," : "") << "\n";
  }
  o << "  ],\n  \"cache_inputs\": {\"headers\": [";
  for (size_t i = 0; i < headers.size(); ++i)
    o << (i ? ", " : "") << "\"" << JsonEscape(headers[i]) << "\"";
  o << "], \"tools\": [";
  for (size_t i = 0; i < tools.size(); ++i)
    o << (i ? ", " : "") << "\"" << JsonEscape(tools[i]) << "\"";
  o << "]}\n}\n";
  WriteFile(path, o.str());
}

}  // namespace

int main(int argc, char** argv) {
  // One group per kernel: -k NAME starts a group, and the --operand / --result
  // after it are that kernel's. Those before the first -k belong to it too.
  struct Group {
    std::string kernel, tune_kernel, tune_source = "cli";
    std::vector<std::string> operands, results;
  };
  std::vector<Group> groups(1);
  std::string src, out, emit = "stablehlo", header, ns = "tuda_kernels", keep;
  std::string clang_flag, opt_flag, pack_flag, host_cxx_flag, runtime_lib_flag;
  std::string mosaic_version = "15";
  std::string tune_db, tune_device, write_config;
  std::vector<std::pair<std::string, std::string>> tune_defaults;
  bool i1_as_i32 = false, emit_set = false, fast_math = false;
  int kernel_opt = 0, merge_steps = 0;
  std::vector<std::string> clang_extra, pack_extra, host_srcs, host_extra, host_link_extra;
  std::string host_opt;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value after " + a);
      return argv[++i];
    };
    if (a == "-h" || a == "--help") {
      std::cout << kHelp;
      return 0;
    } else if (a == "--version") {
      std::cout << "tuda-cc " << TUDA_VERSION_STRING << "\n";
      return 0;
    } else if (a == "-k" || a == "--kernel") {
      std::string k = next();
      if (!groups.back().kernel.empty()) groups.emplace_back();
      groups.back().kernel = k;
    }
    else if (a == "--operand") groups.back().operands.push_back(next());
    else if (a == "--result") groups.back().results.push_back(next());
    else if (a == "-o") out = next();
    else if (a == "--emit") { emit = next(); emit_set = true; }
    else if (a == "--link") { emit = "exe"; emit_set = true; }
    else if (a == "--host") { host_srcs.push_back(next()); emit = "exe"; emit_set = true; }
    else if (a == "--host-cxx") host_cxx_flag = next();
    else if (a == "--runtime-lib") runtime_lib_flag = next();
    else if (a == "-Xhost") host_extra.push_back(next());
    else if (a == "-O0" || a == "-O1" || a == "-O2" || a == "-O3" || a == "-Os") host_opt = a;
    else if (a == "-g") host_extra.push_back(a);
    else if (a == "-L" || a == "-l") host_link_extra.push_back(a + next());
    else if (a.rfind("-L", 0) == 0 || a.rfind("-l", 0) == 0) host_link_extra.push_back(a);
    else if (a == "--header") header = next();
    else if (a == "--namespace") ns = next();
    else if (a == "-Xpack") pack_extra.push_back(next());
    else if (a == "--tune-db") tune_db = next();
    else if (a == "--tune-device") tune_device = next();
    else if (a == "--write-config") write_config = next();
    else if (a == "--tune-kernel") groups.back().tune_kernel = next();
    else if (a == "--tune-default") {
      std::string kv = next();
      size_t eq = kv.find('=');
      if (eq == std::string::npos || eq == 0) Die("--tune-default expects KEY=VAL, got " + kv);
      tune_defaults.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
    }
    else if (a == "--mosaic-version") mosaic_version = next();
    else if (a == "--i1-as-i32") i1_as_i32 = true;
    else if (a == "--fast-math") fast_math = true;
    else if (a == "--kernel-opt") {
      std::string v = next();
      if (v.size() != 1 || v[0] < '0' || v[0] > '3') Die("--kernel-opt expects 0 to 3, got " + v);
      kernel_opt = v[0] - '0';
    }
    else if (a == "--merge-steps") {
      std::string v = next();
      if (v.empty() || v.size() > 9 || v.find_first_not_of("0123456789") != std::string::npos)
        Die("--merge-steps expects a number, got " + v);
      merge_steps = std::stoi(v);
    }
    else if (a == "--keep-temps") keep = next();
    else if (a == "--clang") clang_flag = next();
    else if (a == "--tpu-opt") opt_flag = next();
    else if (a == "--tuda-pack") pack_flag = next();
    else if (a == "-v") verbose = true;
    else if (a == "-I" || a == "-D") clang_extra.push_back(a + next());
    else if (a.rfind("-I", 0) == 0 || a.rfind("-D", 0) == 0) clang_extra.push_back(a);
    else if (!a.empty() && a[0] == '-') Die("unknown option " + a + " (see --help)");
    else if (src.empty()) src = a;
    else {
      host_srcs.push_back(a);
      if (!emit_set) emit = "exe";
    }
  }
  if (src.empty()) Die("no input file (see --help)");
  if (emit != "stablehlo" && emit != "mosaic" && emit != "bytecode" && emit != "cir" &&
      emit != "exe")
    Die("--emit must be stablehlo, mosaic, bytecode, cir or exe");
  std::string srcText = ReadFile(src);
  const bool hasMain = SourceDefinesMain(srcText);
  if (host_srcs.empty() && !emit_set && header.empty() && hasMain &&
      !EndsWith(out, ".mlir") && !EndsWith(out, ".bc") && !EndsWith(out, ".cir")) {
    emit = "exe";
  }
  bool multi = groups.size() > 1;
  for (size_t i = 0; i < groups.size(); ++i) {
    if (!ValidIdentifier(groups[i].kernel) && !groups[i].kernel.empty())
      Die("bad kernel name " + groups[i].kernel);
    for (size_t j = 0; j < i; ++j)
      if (groups[j].kernel == groups[i].kernel) Die("kernel " + groups[i].kernel + " named twice");
  }
  const bool needPack = emit == "stablehlo" || emit == "exe" || !header.empty();
  const bool hasInSourceRes = SourceHasInSourceResults(srcText);
  if (needPack && !hasInSourceRes) {
    for (const Group& g : groups)
      if (g.results.empty())
        Die("give the full-array types of the custom call with --operand / --result "
            "(e.g. --operand f32[32,128] --result f32[32,128])" +
            (multi ? " after -k " + g.kernel : std::string()));
  }
  if (!ValidIdentifier(ns)) Die("bad --namespace " + ns);
  if (multi && out == "-") Die("-o - takes one kernel; with several, -o names a directory");
  if (!tune_db.empty()) {
    ResolveTuneDb(tune_db, tune_device);
    if (hasInSourceRes) {
      for (Group& g : groups)
        if (g.results.empty() && !g.kernel.empty())
          FillTensorSpecsFromAttrs(ExtractSourceKernelAttrs(srcText, g.kernel),
                                   g.operands, g.results);
    }
    ApplyTuning(tune_db, tune_device, groups, tune_defaults, clang_extra);
  } else if (!tune_defaults.empty()) {
    std::vector<std::string> given = clang_extra;
    std::vector<std::pair<std::string, std::string>> added;
    AppendTuneDefaults(tune_defaults, given, added, clang_extra);
    for (auto& g : groups) g.tune_source = "tune_default";
  }

  std::string tmp = keep;
  if (tmp.empty()) {
    char tmpl[] = "/tmp/tuda-cc.XXXXXX";
    if (!mkdtemp(tmpl)) Die("cannot create a temporary directory");
    tmp = tmpl;
    tempDir = tmp;
    std::atexit(RemoveTempDir);
  } else {
    mkdir(tmp.c_str(), 0755);
  }
  std::string base = src.substr(src.rfind('/') + 1);
  base = base.substr(0, base.rfind('.'));
  std::string cir = tmp + "/" + base + ".cir";
  std::string mosaic = tmp + "/" + base + ".mosaic.mlir";

  std::string dev_src = src;
  std::string src_masked = MaskCommentsAndStrings(srcText);
  if (hasMain || src_masked.find("TUDA_HOST") != std::string::npos) {
    dev_src = tmp + "/" + base + ".device.cpp";
    WriteFile(dev_src, MakeDeviceSource(src, srcText));
  }

  // 1. C++ -> CIR (docs/conventions.md, "Device compile command").
  std::string clang = FindTool(clang_flag, "TUDA_CLANGIR_CXX", "clang++", TUDA_CC_DEFAULT_CLANG);
  RequireClangIR(clang);
  std::vector<std::string> cc = {clang, "-std=c++17", "-O0", "-target", "x86_64-unknown-linux-gnu",
                                 "-fclangir", "-emit-cir", "-Xclang",
                                 "-fno-clangir-call-conv-lowering", "-ffp-contract=off", "-fno-math-errno",
                                 "-D__TUDA_DEVICE__=1", "-I" + DirOf(src)};
  if (std::string dev_inc = FindDeviceInclude(); !dev_inc.empty())
    cc.push_back("-I" + dev_inc);
  cc.insert(cc.end(), clang_extra.begin(), clang_extra.end());
  std::string depfile = tmp + "/" + base + ".d";
  if (!write_config.empty())
    cc.insert(cc.end(), {"-MD", "-MF", depfile, "-MT", "tuda"});
  cc.insert(cc.end(), {dev_src, "-o", cir});
  Run(cc);
  auto write_resolved = [&](const std::vector<KernelOut>& compiled,
                            std::vector<std::string> tools) {
    if (write_config.empty()) return;
    auto headers = DeviceHeaders(depfile, dev_src);
    if (!tune_db.empty()) headers.push_back(tune_db);
    WriteConfigJson(write_config, clang_extra, groups, compiled, headers, tools);
  };
  if (emit == "cir") {
    std::string o = out.empty() ? base + ".cir" : out;
    if (multi) o = (out.empty() ? "." : out) + "/" + base + ".cir";
    if (multi) mkdir(o.substr(0, o.rfind('/')).c_str(), 0755);
    CopyFile(cir, o);
    write_resolved({}, {clang});
    return 0;
  }

  std::string cirText = needPack ? ReadFile(cir) : "";
  if (needPack && groups.size() == 1 && groups[0].kernel.empty()) {
    std::vector<std::string> all_names = AllCirKernelNames(cirText);
    if (all_names.size() > 1 && (emit == "exe" || !header.empty())) {
      bool all_have_res = true;
      std::vector<Group> auto_groups;
      for (const std::string& kn : all_names) {
        Group g;
        g.kernel = kn;
        FillTensorSpecsFromAttrs(KernelCirAnnotationAttrs(cirText, kn), g.operands, g.results);
        if (g.results.empty()) all_have_res = false;
        auto_groups.push_back(std::move(g));
      }
      if (all_have_res) {
        groups = std::move(auto_groups);
        multi = groups.size() > 1;
      }
    } else if (all_names.size() == 1) {
      FillTensorSpecsFromAttrs(KernelCirAnnotationAttrs(cirText, all_names[0]),
                               groups[0].operands, groups[0].results);
    }
  }
  if (needPack) {
    for (Group& g : groups) {
      if (!g.kernel.empty() && g.results.empty())
        FillTensorSpecsFromAttrs(KernelCirAnnotationAttrs(cirText, g.kernel),
                                 g.operands, g.results);
      if (g.results.empty())
        Die("give the full-array types of the custom call with --operand / --result "
            "(e.g. --operand f32[32,128] --result f32[32,128])" +
            (multi ? " after -k " + g.kernel : std::string()));
    }
  }

  // 2. CIR -> Mosaic (text and serialized bytecode), all kernels in one run.
  std::string opt = FindTool(opt_flag, "TUDA_TPU_OPT", "tpu-opt", TUDA_CC_DEFAULT_TPU_OPT);
  std::string kernelList;
  for (const Group& g : groups) kernelList += (kernelList.empty() ? "" : ",") + g.kernel;
  std::string bodyPattern = tmp + "/" + (multi ? "%k" : base) + ".mosaic.bc";
  std::string pipeline = kernelList.empty() ? "" : "kernel=" + kernelList;
  auto addOption = [&](const std::string& o) { pipeline += (pipeline.empty() ? "" : " ") + o; };
  if (i1_as_i32) addOption("i1-as-i32=true");
  if (kernel_opt) addOption("opt-level=" + std::to_string(kernel_opt));
  if (fast_math) addOption("fast-math=true");
  // An alias forwarded to tuda-pack is just as real as one in the source:
  // both the optimizer (DMA hazards) and generated header need to know.
  std::vector<std::pair<int, int>> extra_aliases;
  for (size_t i = 0; i < pack_extra.size(); ++i) {
    const auto& flag = pack_extra[i];
    if (flag == "--alias") {
      if (++i == pack_extra.size()) Die("-Xpack --alias requires -Xpack IN:OUT");
      extra_aliases.push_back(ParseAlias(pack_extra[i]));
    } else if (flag == "--operand" || flag == "--result" || flag == "--body" ||
               flag == "--kernel-name" || flag == "--print-backend-config" || flag == "-o") {
      Die("-Xpack " + flag + " would override the kernel ABI or output; use tuda-pack directly");
    } else if (flag == "--kernel-metadata" || flag == "--module-name") {
      ++i;  // a string value can itself look like an option
    }
  }
  if (!extra_aliases.empty()) addOption("may-alias=true");
  if (kernel_opt && merge_steps) addOption("merge-steps=" + std::to_string(merge_steps));
  if (kernel_opt)
    for (size_t i = 0; i + 1 < pack_extra.size(); ++i)
      if (pack_extra[i] == "--vmem-limit-bytes")
        addOption("vmem-limit-bytes=" + pack_extra[i + 1]);
  Run({opt, cir, pipeline.empty() ? "--tuda-to-mosaic" : "--tuda-to-mosaic=" + pipeline,
       "--mlir-print-op-on-diagnostic=false", "-o", mosaic,
       "--emit-mosaic-bytecode=" + bodyPattern, "--mosaic-version=" + mosaic_version});
  std::string mosaicText = ReadFile(mosaic);

  // Several kernels: outputs go to the directory -o (default .), each named
  // after its kernel.
  std::string outDir = out.empty() ? "." : out;
  if (multi && emit != "exe") mkdir(outDir.c_str(), 0755);
  std::string pack;
  if (needPack) pack = FindTool(pack_flag, "TUDA_PACK", "tuda-pack", TUDA_CC_DEFAULT_PACK);
  std::vector<KernelOut> compiled;
  for (const Group& g : groups) {
    std::string text = multi ? NestedModule(mosaicText, g.kernel) : mosaicText;
    KernelOut ko;
    ko.info = ReadKernelInfo(text);
    const std::string& name = ko.info.name;
    if (!ValidIdentifier(name)) Die("unexpected kernel name " + name);
    std::string body = multi ? tmp + "/" + name + ".mosaic.bc" : bodyPattern;
    auto dest = [&](const std::string& ext) {
      return multi ? outDir + "/" + name + ext : out.empty() ? name + ext : out;
    };
    if (emit == "mosaic") WriteFile(dest(".mosaic.mlir"), text);
    if (emit == "bytecode") CopyFile(body, dest(".mosaic.bc"));
    if (!needPack) continue;
    // 3. Mosaic bytecode -> StableHLO tpu_custom_call.
    for (const std::string& o : g.operands) ko.operands.push_back(ParseTensor(o));
    for (const std::string& r : g.results) ko.results.push_back(ParseTensor(r));
    ko.params = KernelParamNames(srcText, name);
    CheckSignature(text, ko.info, ko.operands, ko.results, ko.params);
    std::string hlo = tmp + "/" + name + ".stablehlo.mlir";
    std::vector<std::string> pk = {pack, "--kernel-name", name, "--body", body,
                                   "--mosaic-version", mosaic_version};
    for (const std::string& o : g.operands) pk.insert(pk.end(), {"--operand", o});
    for (const std::string& r : g.results) pk.insert(pk.end(), {"--result", r});
    ko.aliases = KernelAliases(cirText, name);
    for (auto [i, o] : ko.aliases)
      pk.insert(pk.end(), {"--alias", std::to_string(i) + ":" + std::to_string(o)});
    ko.aliases.insert(ko.aliases.end(), extra_aliases.begin(), extra_aliases.end());
    pk.insert(pk.end(), pack_extra.begin(), pack_extra.end());
    pk.insert(pk.end(), {"-o", hlo});
    Run(pk);
    ko.stablehlo = ReadFile(hlo);
    if (emit == "stablehlo") WriteFile(dest(".stablehlo.mlir"), ko.stablehlo);
    compiled.push_back(std::move(ko));
  }
  if (!header.empty()) WriteFile(header, Header(src, ns, compiled));
  if (needPack) write_resolved(compiled, {clang, opt, pack});
  else write_resolved(compiled, {clang, opt});
  if (emit == "exe") {
    std::string hdr_name = (compiled.size() == 1 ? compiled[0].info.name : "tuda_kernels") +
                           std::string(".tuda.h");
    std::string hdr_path = tmp + "/" + hdr_name;
    if (header.empty()) WriteFile(hdr_path, Header(src, ns, compiled));
    else hdr_path = header;
    std::string host_cxx = FindHostCxx(host_cxx_flag);
    std::string runtime_lib = FindRuntimeLib(runtime_lib_flag);
    std::vector<std::string> hcmd = {host_cxx, "-std=c++17", "-D__TUDA_HOST__=1"};
    if (!host_srcs.empty()) hcmd.push_back("-DTUDA_HOST_COMPILE");
    hcmd.push_back(host_opt.empty() ? "-O2" : host_opt);
    AppendHostIncludes(hcmd);
    hcmd.push_back("-I" + DirOf(src));
    hcmd.push_back("-I" + tmp);
    if (!header.empty()) {
      size_t sl = header.rfind('/');
      if (sl != std::string::npos) hcmd.push_back("-I" + header.substr(0, sl));
    }
    hcmd.insert(hcmd.end(), clang_extra.begin(), clang_extra.end());
    hcmd.insert(hcmd.end(), host_extra.begin(), host_extra.end());
    hcmd.insert(hcmd.end(), {"-include", hdr_path});
    if (host_srcs.empty()) {
      std::string host_src = tmp + "/" + base + ".host.cpp";
      WriteFile(host_src, MakeHostSource(src, srcText));
      hcmd.push_back(host_src);
    } else {
      hcmd.insert(hcmd.end(), host_srcs.begin(), host_srcs.end());
    }
    hcmd.push_back(runtime_lib);
    hcmd.insert(hcmd.end(), host_link_extra.begin(), host_link_extra.end());
    hcmd.push_back("-ldl");
#ifndef __APPLE__
    hcmd.push_back("-pthread");
#endif
    hcmd.insert(hcmd.end(), {"-o", out.empty() ? "a.out" : out});
    Run(hcmd);
  }
  return 0;
}
