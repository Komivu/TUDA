#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "tuda/pack/stablehlo_builder.h"
#include "tuda/runtime/jit.h"
#include "tuda/runtime/pjrt.h"

namespace fs = std::filesystem;

namespace {

void Check(bool ok, const std::string& msg) {
  if (!ok) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

void WriteFile(const fs::path& p, const std::string& content, bool exec = false) {
  std::ofstream f(p, std::ios::trunc);
  f << content;
  f.close();
  if (exec) chmod(p.c_str(), 0755);
}

std::string ReadFile(const fs::path& p) {
  std::ifstream f(p);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int CountLines(const fs::path& p) {
  if (!fs::exists(p)) return 0;
  std::ifstream f(p);
  std::string line;
  int n = 0;
  while (std::getline(f, line))
    if (!line.empty()) ++n;
  return n;
}

}  // namespace

int main() {
  fs::path tmp = fs::temp_directory_path() / ("tuda_jit_test_" + std::to_string(getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  fs::path cc_log = tmp / "cc.log";
  fs::path tune_log = tmp / "tune.log";
  fs::path mock_cc = tmp / "mock_tuda_cc.py";
  fs::path mock_tune = tmp / "mock_tuda_tune.py";
  fs::path db_path = tmp / "tune_db.json";
  fs::path cache_dir = tmp / "cache";
  fs::path header = tmp / "coeff #1.h";
  fs::path nested = tmp / "nested.h";
  fs::path backend = tmp / "tpu-opt";
  WriteFile(header, "#include \"nested.h\"\n");
  WriteFile(nested, "#define COEFF 1\n");
  WriteFile(backend, "tool-v1");

  tuda::pack::BackendConfig bcfg;
  bcfg.body = "TUDA-PLACEHOLDER";
  std::string valid_hlo = tuda::pack::StableHloCustomCallBuilder("vadd")
                              .AddOperand(*tuda::pack::TensorType::Parse("f32[4]"))
                              .AddOperand(*tuda::pack::TensorType::Parse("f32[4]"))
                              .AddResult(*tuda::pack::TensorType::Parse("f32[4]"))
                              .SetBackendConfig(bcfg)
                              .Build();
  fs::path valid_hlo_path = tmp / "valid.mlir";
  WriteFile(valid_hlo_path, valid_hlo);

  WriteFile(mock_cc,
            "#!/usr/bin/env python3\n"
            "import json, shutil, sys\n"
            "args = sys.argv[1:]\n"
            "open(" + std::string("\"") + cc_log.string() + "\", \"a\").write(json.dumps(args) + \"\\n\")\n"
            "out = cfg = None\n"
            "defs = {}\n"
            "kname = ''\n"
            "i = 0\n"
            "while i < len(args):\n"
            "  a = args[i]\n"
            "  if a == '-o': i += 1; out = args[i]\n"
            "  elif a == '--write-config': i += 1; cfg = args[i]\n"
            "  elif a == '-k': i += 1; kname = args[i]\n"
            "  elif a.startswith('-D'):\n"
            "    k, sep, v = a[2:].partition('=')\n"
            "    defs[k] = v if sep else '1'\n"
            "  i += 1\n"
            "if out:\n"
            "  shutil.copyfile(\"" + valid_hlo_path.string() + "\", out)\n"
            "if cfg:\n"
            "  inputs = {'headers':['" + header.string() + "','" + nested.string() +
            "'], 'tools':['" + backend.string() + "']}\n"
            "  json.dump({'cache_inputs':inputs, 'defines': defs, 'kernels': [{'name': kname, 'tune_kernel': kname, 'tune_source': 'tune_db', 'grid': [4]}]}, open(cfg, 'w'))\n",
            true);

  WriteFile(mock_tune,
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "args = sys.argv[1:]\n"
            "open(" + std::string("\"") + tune_log.string() + "\", \"a\").write(json.dumps(args) + \"\\n\")\n"
            "if args[0] == 'run':\n"
            "  dbp = args[args.index('--db') + 1]\n"
            "  db = {'tuda_tune_db': 1, 'entries': [{\n"
            "    'kernel': 'vadd', 'device': 'TPU v6 lite',\n"
            "    'problem': {'defines': {'N': '4'}, 'operands': ['f32[4]', 'f32[4]'], 'results': ['f32[4]']},\n"
            "    'defines': {'BM': '4'}, 'ms': 0.12\n"
            "  }]}\n"
            "  open(dbp, 'w').write(json.dumps(db))\n",
            true);

  tuda::runtime::JitOptions opts;
  opts.cache_dir = cache_dir.string();
  opts.tuda_cc_path = mock_cc.string();
  opts.python_path = "python3";
  opts.tuda_tune_path = mock_tune.string();
  opts.tune_db_path = db_path.string();
  opts.tune_device = "TPU v6 lite";
  opts.tune_policy = tuda::runtime::TunePolicy::kAutoTuneOnMiss;

  tuda::runtime::JitKernelSpec spec;
  spec.inline_source = "#include \"coeff #1.h\"\n// inline mock kernel\n";
  spec.include_dirs = {tmp.string()};
  spec.kernel_name = "vadd";
  spec.tune_kernel = "vadd_canonical";  // Mock tuner writes the compiled symbol.
  spec.operands = {"f32[4]", "f32[4]"};
  spec.results = {"f32[4]"};
  spec.defines = {{"N", "4"}};
  spec.pack_args = {"--vmem-limit-bytes", "104857600"};
  spec.workloads = {"four:4,0=1"};

  // 1. Cold miss: triggers autotune on DB miss and invokes mock tuda-cc once.
  tuda::runtime::JitCompiler j1(opts);
  auto a1 = j1.CompileToStableHlo(spec);
  Check(!a1.cache_hit, "first compile should be a cache miss");
  Check(a1.tune_source == "tune_db", "expected tune_source=tune_db");
  Check(a1.resolved_defines.count("N") && a1.resolved_defines["N"] == "4", "expected define N=4");
  Check(CountLines(tune_log) == 2, "expected tuda_tune build + run on DB miss");
  Check(ReadFile(tune_log).find("\"--workload\", \"four:4,0=1\"") != std::string::npos,
        "workload missing from autotuner invocation");
  Check(ReadFile(tune_log).find("-X=-Xpack '--vmem-limit-bytes'") != std::string::npos,
        "pack arguments missing from autotuner invocation");
  Check(CountLines(cc_log) == 1, "expected 1 tuda-cc invocation");
  // Confirm "TPU v6 lite" was passed as ONE argv element (not word-split).
  std::string cc_args = ReadFile(cc_log);
  Check(cc_args.find("--tune-kernel") == std::string::npos,
        "a fresh online winner must use the actual kernel name");
  Check(cc_args.find("\"TPU v6 lite\"") != std::string::npos,
        "expected '--tune-device \"TPU v6 lite\"' intact without word splitting");

  // 2. Warm disk cache hit in a brand-new JitCompiler instance: 0 autotune, 0 tuda-cc.
  tuda::runtime::JitCompiler j2(opts);
  auto a2 = j2.CompileToStableHlo(spec);
  Check(a2.cache_hit, "second compiler instance should hit disk cache");
  Check(a2.cache_key == a1.cache_key, "cache keys must match");
  Check(CountLines(tune_log) == 2, "DB hit must skip autotune");
  Check(CountLines(cc_log) == 1, "disk cache hit must skip tuda-cc");

  // An in-memory hit must recheck transitive includes, even with identical
  // size and mtime. A changed backend invalidates a fresh disk lookup too.
  auto mtime = fs::last_write_time(nested);
  WriteFile(nested, "#define COEFF 2\n");
  fs::last_write_time(nested, mtime);
  auto a3 = j2.CompileToStableHlo(spec);
  Check(!a3.cache_hit && a3.cache_key != a2.cache_key, "transitive header changed");
  Check(a3.cache_key == j2.CacheKeyFor(spec), "cache key reflects resolved dependencies");
  Check(j2.CompileToStableHlo(spec).cache_hit, "unchanged inputs must hit memory cache");
  WriteFile(backend, "tool-rebuilt");
  auto a4 = tuda::runtime::JitCompiler(opts).CompileToStableHlo(spec);
  Check(!a4.cache_hit && a4.cache_key != a3.cache_key, "backend changed");
  Check(CountLines(cc_log) == 3, "expected two recompiles");
  auto optimized = spec;
  optimized.compile_args = {"--kernel-opt", "2"};
  auto a5 = j2.CompileToStableHlo(optimized);
  Check(!a5.cache_hit && a5.cache_key != a4.cache_key, "compile_args must be part of the key");
  Check(ReadFile(cc_log).find("\"--kernel-opt\", \"2\"") != std::string::npos,
        "compile_args missing from the tuda-cc invocation");

  // 3. Execute through mock PJRT plugin.
#ifdef TUDA_MOCK_PJRT_PLUGIN
  auto plugin = tuda::pjrt::Plugin::Load(TUDA_MOCK_PJRT_PLUGIN);
  auto client = tuda::pjrt::Client::Create(plugin);
  auto exe = j2.GetExecutable(client, spec);
  float ha[4] = {1, 2, 3, 4}, hb[4] = {10, 20, 30, 40};
  auto ba = client.FromHost(ha, PJRT_Buffer_Type_F32, {4});
  auto bb = client.FromHost(hb, PJRT_Buffer_Type_F32, {4});
  auto outs = exe.Execute({&ba, &bb});
  auto got = outs[0].ToHostAs<float>();
  Check(got.size() == 4 && got[0] == 11.f && got[3] == 44.f, "mock PJRT output mismatch");
#endif

  fs::remove_all(tmp);
  std::cout << "PASS: runtime.jit\n";
  return 0;
}
