// Shape buckets: one compiled program per bucket, every length up to it.
//
// XLA on TPU compiles each program for static array shapes, so a new input
// length is a new program. TUDA keeps the number of programs small instead:
// a program is built for a bucket size S (its arrays have S rows) and also
// takes the length n <= S actually used as an s32 scalar. Its kernels run a
// grid of ceil(n / block) row blocks (a run-time grid extent "?") and the
// attention masks keys >= n, so the rows past n cost at most one partial
// block per kernel and never touch the first n rows. See
// docs/dynamic_shapes.md.
//
//   tuda::runtime::Buckets b({1024, 4096, 16384});
//   tuda::runtime::BucketedProgram prog(client, b, [](int64_t s) {
//     return BuildBlock(s);              // the Graph's StableHLO at S = s
//   }, "/tmp/tuda-cache");
//   auto e = prog.Get(3000);             // bucket 4096: compiled (or loaded
//   e.exe->Execute(...);                 //   from the cache) once, then reused
//
// Inputs are padded to e.bucket rows (PadRows) and results read back for
// the first n rows.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "tuda/runtime/compile_options.h"
#include "tuda/runtime/pjrt.h"

namespace tuda::runtime {

class Buckets {
 public:
  // Sizes >= 1, any order, no duplicates (std::invalid_argument otherwise).
  explicit Buckets(std::vector<int64_t> sizes);
  // The smallest bucket >= n; std::out_of_range for n < 1 or n > max().
  int64_t For(int64_t n) const;
  int64_t max() const { return sizes_.back(); }
  const std::vector<int64_t>& sizes() const { return sizes_; }

 private:
  std::vector<int64_t> sizes_;  // ascending
};

class BucketedProgram {
 public:
  using Builder = std::function<std::string(int64_t bucket)>;
  // `build(s)` returns the StableHLO of the program at bucket size s. With a
  // `cache_dir`, programs go through Client::CompileCached (a second process
  // loads them instead of compiling).
  BucketedProgram(pjrt::Client client, Buckets buckets, Builder build, std::string cache_dir = "",
                  std::string compile_options = pjrt::CompileOptions{}.Serialize());

  struct Entry {
    int64_t bucket;
    const pjrt::Executable* exe;
  };
  // The program for length n: built and compiled (or loaded) on the first
  // use of its bucket, the same executable afterwards.
  Entry Get(int64_t n);

  struct Stats {
    int compiles = 0;     // programs compiled
    int cache_loads = 0;  // programs loaded from cache_dir
    int reuses = 0;       // Get() calls served by a program already loaded
  };
  const Stats& stats() const { return stats_; }
  const Buckets& buckets() const { return buckets_; }

 private:
  pjrt::Client client_;
  Buckets buckets_;
  Builder build_;
  std::string cache_dir_, options_;
  std::map<int64_t, pjrt::Executable> exes_;
  Stats stats_;
};

// Row-major array of `rows` rows of `row_bytes` bytes each, zero-padded to
// `bucket_rows` rows (the leading dimension); std::invalid_argument if
// rows > bucket_rows.
std::vector<char> PadRows(const void* data, int64_t rows, int64_t row_bytes, int64_t bucket_rows);

}  // namespace tuda::runtime
