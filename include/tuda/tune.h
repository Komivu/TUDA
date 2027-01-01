// TUDA frontend: tunable kernel parameters for tuda-tune (compiler/tuda-tune).
//
// A kernel whose block sizes (or buffer depth, or K chunk, ...) are
// preprocessor macros declares which of them may be searched, and how they
// relate to the problem shape, next to the kernel:
//
//   #ifndef FA_BQ
//   #define FA_BQ 512                  // the default, used without tuning
//   #endif
//   ...
//   TUDA_TUNABLE(FA_BQ, 256, 512, 1024, 2048);  // values tuda-tune tries
//   TUDA_TUNABLE(FA_BK, 256, 512, 1024, 2048);
//   TUDA_TUNE_SET(FA_NQ, FA_S / FA_BQ);         // derived, set by tuda-tune
//   TUDA_TUNE_REQUIRE(FA_S % FA_BQ == 0);       // skip configs that break it
//
//   TUDA_TUNE_INDEX(my_kernel, 2, ROWS);        // operand 2 holds row indices < ROWS
//
// Each is a declaration at namespace scope and takes a semicolon. Measuring uses
// random operands; TUDA_TUNE_INDEX keeps those that index a table inside it.
//
// In a normal compile the declarations are checks only: TUDA_TUNE_SET is
// static_assert(NAME == expr) and TUDA_TUNE_REQUIRE is static_assert(cond),
// so a hand-picked -D set that breaks them does not compile. TUDA_TUNABLE
// does not restrict hand-picked values.
//
// tuda-tune preprocesses the file with -DTUDA_TUNE_LIST, where the macros
// turn into marker lines with their arguments as written (stringified, not
// expanded), and evaluates them itself:
//   * a TUDA_TUNABLE value list and a TUDA_TUNE_SET / TUDA_TUNE_REQUIRE
//     expression may use integers, + - * / % (C integer division),
//     comparisons, && || !, ?:, parentheses and the names of other
//     parameters: problem defines given with -D, tunables, derived values;
//   * every combination of tunable values that passes all TUDA_TUNE_REQUIRE
//     is a candidate, compiled with the tunables and derived values as -D.
// The kernel's own static_asserts (block alignment, TUDA_MAX_BLOCK_BYTES)
// still apply; a candidate that does not compile is recorded as rejected.
#ifndef TUDA_TUNE_H
#define TUDA_TUNE_H

#ifdef TUDA_TUNE_LIST

#define TUDA_TUNABLE(NAME, ...) tuda_tune_marker("tunable", #NAME, #__VA_ARGS__)
#define TUDA_TUNE_SET(NAME, ...) tuda_tune_marker("set", #NAME, #__VA_ARGS__)
#define TUDA_TUNE_REQUIRE(...) tuda_tune_marker("require", "", #__VA_ARGS__)
#define TUDA_TUNE_INDEX(KERNEL, ...) tuda_tune_marker("index", #KERNEL, #__VA_ARGS__)

#else

#include <type_traits>

namespace tuda {
namespace detail {
template <class... V> constexpr bool tune_values_ok(V...) {
  return sizeof...(V) > 0 && (std::is_integral_v<V> && ...);
}
} // namespace detail
} // namespace tuda

#define TUDA_TUNABLE(NAME, ...)                                                \
  static_assert(::tuda::detail::tune_values_ok(__VA_ARGS__),                   \
                "TUDA_TUNABLE: " #NAME " needs one or more integer values")
#define TUDA_TUNE_SET(NAME, ...)                                               \
  static_assert((NAME) == (__VA_ARGS__),                                       \
                "TUDA_TUNE_SET: " #NAME " must equal " #__VA_ARGS__)
#define TUDA_TUNE_REQUIRE(...)                                                 \
  static_assert(__VA_ARGS__, "TUDA_TUNE_REQUIRE: " #__VA_ARGS__)
#define TUDA_TUNE_INDEX(KERNEL, OPERAND, ROWS)                                 \
  static_assert((OPERAND) >= 0 && (ROWS) > 0,                                  \
                "TUDA_TUNE_INDEX: " #KERNEL " needs an operand number and a row count")

#endif

#endif // TUDA_TUNE_H
