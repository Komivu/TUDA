#include "tuda/runtime/buckets.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace tuda::runtime {

Buckets::Buckets(std::vector<int64_t> sizes) : sizes_(std::move(sizes)) {
  if (sizes_.empty()) throw std::invalid_argument("tuda buckets: no sizes");
  std::sort(sizes_.begin(), sizes_.end());
  if (sizes_.front() < 1) throw std::invalid_argument("tuda buckets: sizes must be >= 1");
  if (std::adjacent_find(sizes_.begin(), sizes_.end()) != sizes_.end())
    throw std::invalid_argument("tuda buckets: duplicate size");
}

int64_t Buckets::For(int64_t n) const {
  if (n < 1) throw std::out_of_range("tuda buckets: length " + std::to_string(n) + " < 1");
  auto it = std::lower_bound(sizes_.begin(), sizes_.end(), n);
  if (it == sizes_.end())
    throw std::out_of_range("tuda buckets: length " + std::to_string(n) + " > largest bucket " +
                            std::to_string(sizes_.back()));
  return *it;
}

BucketedProgram::BucketedProgram(pjrt::Client client, Buckets buckets, Builder build,
                                 std::string cache_dir, std::string compile_options)
    : client_(std::move(client)),
      buckets_(std::move(buckets)),
      build_(std::move(build)),
      cache_dir_(std::move(cache_dir)),
      options_(std::move(compile_options)) {
  if (!build_) throw std::invalid_argument("tuda buckets: no program builder");
}

BucketedProgram::Entry BucketedProgram::Get(int64_t n) {
  int64_t b = buckets_.For(n);
  auto it = exes_.find(b);
  if (it != exes_.end()) {
    ++stats_.reuses;
    return {b, &it->second};
  }
  std::string code = build_(b);
  pjrt::Executable exe;
  if (cache_dir_.empty()) {
    exe = client_.Compile(code, options_);
    ++stats_.compiles;
  } else {
    bool hit = false;
    exe = client_.CompileCached(code, cache_dir_, options_, "mlir", &hit);
    ++(hit ? stats_.cache_loads : stats_.compiles);
  }
  it = exes_.emplace(b, std::move(exe)).first;
  return {b, &it->second};
}

std::vector<char> PadRows(const void* data, int64_t rows, int64_t row_bytes, int64_t bucket_rows) {
  if (rows < 0 || row_bytes < 0 || rows > bucket_rows)
    throw std::invalid_argument("tuda PadRows: " + std::to_string(rows) + " rows do not fit in " +
                                std::to_string(bucket_rows));
  std::vector<char> out(size_t(bucket_rows * row_bytes), 0);
  if (rows) std::memcpy(out.data(), data, size_t(rows * row_bytes));
  return out;
}

}  // namespace tuda::runtime
