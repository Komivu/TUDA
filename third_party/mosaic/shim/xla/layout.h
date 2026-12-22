// Based on xla/layout.h (openxla/xla f762b64), rewritten for TUDA.
// Copyright 2018 The OpenXLA Authors. Licensed under the Apache License, Version 2.0.
//
// Minimal stand-in for openxla/xla's xla/layout.h, providing only xla::Tile.
//
// The Mosaic TPU dialect (xla/mosaic/dialect/tpu) uses xla::Tile for
// #tpu.tiled layouts and nothing else from XLA's layout library. Pulling in the
// real header would drag in XLA's shape/proto libraries, so TUDA builds the
// dialect against this shim. Keep the subset in sync with what the dialect uses:
// default ctor, initializer-list ctor, dimensions(), dimension(i),
// add_dimensions(), ToString(), ==, and AbslHashValue.
#ifndef TUDA_THIRD_PARTY_MOSAIC_SHIM_XLA_LAYOUT_H_
#define TUDA_THIRD_PARTY_MOSAIC_SHIM_XLA_LAYOUT_H_

#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>

#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

namespace xla {

class Tile {
 public:
  Tile() = default;
  explicit Tile(absl::Span<const int64_t> dims)
      : dimensions_(dims.begin(), dims.end()) {}
  Tile(std::initializer_list<int64_t> dims) : dimensions_(dims) {}

  llvm::ArrayRef<int64_t> dimensions() const { return dimensions_; }
  int64_t dimension(int64_t i) const { return dimensions_[i]; }
  Tile& add_dimensions(int64_t value) {
    dimensions_.push_back(value);
    return *this;
  }

  // Same format as XLA: "(8,128)".
  std::string ToString() const {
    return "(" + absl::StrJoin(dimensions_, ",") + ")";
  }

  bool operator==(const Tile& other) const {
    return dimensions() == other.dimensions();
  }
  bool operator!=(const Tile& other) const { return !(*this == other); }

  template <typename H>
  friend H AbslHashValue(H h, const Tile& t) {
    return H::combine(std::move(h), absl::MakeConstSpan(t.dimensions_.data(),
                                                        t.dimensions_.size()));
  }

 private:
  llvm::SmallVector<int64_t, 4> dimensions_;
};

}  // namespace xla

#endif  // TUDA_THIRD_PARTY_MOSAIC_SHIM_XLA_LAYOUT_H_
