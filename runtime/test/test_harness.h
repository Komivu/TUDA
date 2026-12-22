// Minimal self-contained test harness (no gtest).
#pragma once

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace tuda::test {

struct Case { const char* name; std::function<void()> fn; };
inline std::vector<Case>& Cases() { static std::vector<Case> c; return c; }
inline int& Failures() { static int f = 0; return f; }
struct Register { Register(const char* n, std::function<void()> f) { Cases().push_back({n, std::move(f)}); } };

inline int RunAll() {
  for (auto& c : Cases()) {
    int before = Failures();
    try { c.fn(); } catch (const std::exception& e) {
      std::fprintf(stderr, "  exception: %s\n", e.what());
      ++Failures();
    }
    std::printf("[%s] %s\n", Failures() == before ? " OK " : "FAIL", c.name);
  }
  std::printf("%zu tests, %d failure(s)\n", Cases().size(), Failures());
  return Failures() ? 1 : 0;
}

inline std::string Printable(const std::string& s) {
  std::string o;
  for (unsigned char ch : s) {
    if (ch == '\n') o += "\\n";
    else if (ch < 32 || ch >= 127) { char b[8]; std::snprintf(b, sizeof b, "\\x%02x", ch); o += b; }
    else o += char(ch);
  }
  return o;
}

}  // namespace tuda::test

#define TUDA_CAT2(a, b) a##b
#define TUDA_CAT(a, b) TUDA_CAT2(a, b)
#define TEST(name)                                                              \
  static void TUDA_CAT(test_, name)();                                          \
  static ::tuda::test::Register TUDA_CAT(reg_, name)(#name, TUDA_CAT(test_, name)); \
  static void TUDA_CAT(test_, name)()

#define EXPECT_TRUE(c)                                                          \
  do { if (!(c)) { std::fprintf(stderr, "  %s:%d: EXPECT_TRUE(%s)\n", __FILE__, __LINE__, #c); \
                   ++::tuda::test::Failures(); } } while (0)

#define EXPECT_EQ(a, b)                                                         \
  do { const auto& va_ = (a); const auto& vb_ = (b);                            \
       if (!(va_ == vb_)) {                                                     \
         std::fprintf(stderr, "  %s:%d: EXPECT_EQ(%s, %s)\n", __FILE__, __LINE__, #a, #b); \
         ++::tuda::test::Failures(); } } while (0)

// String equality with both values printed (escaped).
#define EXPECT_STREQ(a, b)                                                      \
  do { const std::string va_ = (a), vb_ = (b);                                  \
       if (va_ != vb_) {                                                        \
         std::fprintf(stderr, "  %s:%d: EXPECT_STREQ(%s, %s)\n    got:  %s\n    want: %s\n", \
                      __FILE__, __LINE__, #a, #b, ::tuda::test::Printable(va_).c_str(), \
                      ::tuda::test::Printable(vb_).c_str());                    \
         ++::tuda::test::Failures(); } } while (0)

#define TUDA_TEST_MAIN() int main() { return ::tuda::test::RunAll(); }
