// TUDA frontend: the template spelling of kernel attributes.
//
//   TUDA_GLOBAL(tuda::grid<2, 2>, tuda::semantics<tuda::parallel,
//               tuda::parallel>, tuda::alias<0, 0>)
//
// is the same kernel as
//
//   TUDA_KERNEL("grid=2x2", "semantics=parallel,parallel", "alias=0:0")
//
// The arguments are real C++ types (tuda/kernel.h), so the compiler checks
// their names and arity. ClangIR only copies string and integer literals into
// an annotation, so the types cannot reach tpu-opt themselves; TUDA_GLOBAL
// stringifies its arguments into one annotation string
// "template:tuda::grid<2, 2>, ...". to_kernel_attrs() turns that text back
// into the "key=value" strings of the string form. The kernel header calls it
// at compile time (and then runs the same checks as TUDA_KERNEL); tpu-opt and
// tuda-cc call it when they read the annotation, so both spellings lower
// identically.
//
// Template arguments must be written as literals: integers, and
// tuda::parallel, tuda::arbitrary, tuda::dyn. A constant like `N / 128`
// compiles as C++ but its text says nothing to tpu-opt, so it is rejected.
//
// Self-contained C++17 (no other TUDA header), so the compiler tools can
// include it.
#ifndef TUDA_KERNEL_SPELLING_H
#define TUDA_KERNEL_SPELLING_H

#include <string_view>

namespace tuda {
namespace detail {

// Prefix of the one annotation string that TUDA_GLOBAL emits.
inline constexpr std::string_view kTemplateSpellingPrefix = "template:";

enum class SpellingError {
  None,
  UnknownItem,   // not one of the tuda:: kernel attribute templates
  NotLiteral,    // a template argument is not a literal tpu-opt can read
  BadArity,      // wrong number of template arguments
  TooLong,       // more text or attributes than the fixed buffers hold
  Syntax,        // unbalanced <>, stray tokens
  AliasApart,    // tuda::alias<> entries not written next to each other
  OperandsApart, // tuda::operand<> entries not written next to each other
  ResultsApart,  // tuda::result<> entries not written next to each other
};

struct KernelAttrs {
  static constexpr int kMaxChars = 2048;
  static constexpr int kMaxAttrs = 24;
  char text[kMaxChars] = {};
  int begin[kMaxAttrs] = {};
  int end[kMaxAttrs] = {};
  int count = 0;
  int length = 0;
  SpellingError error = SpellingError::None;

  constexpr std::string_view attr(int n) const {
    return std::string_view(text + begin[n], end[n] - begin[n]);
  }
};

namespace spelling {

constexpr bool is_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}
constexpr bool is_ident(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
         (c >= '0' && c <= '9') || c == '_' || c == ':';
}
constexpr bool all_digits(std::string_view s) {
  if (s.empty())
    return false;
  for (char c : s)
    if (c < '0' || c > '9')
      return false;
  return true;
}

// Drops a leading "::", "tuda::", or "std::".
constexpr std::string_view unqualified(std::string_view s) {
  if (s.substr(0, 2) == "::")
    s = s.substr(2);
  if (s.substr(0, 6) == "tuda::")
    s = s.substr(6);
  else if (s.substr(0, 5) == "std::")
    s = s.substr(5);
  return s;
}

constexpr std::string_view canonical_dtype(std::string_view s) {
  s = unqualified(s);
  if (s == "float" || s == "f32")
    return "f32";
  if (s == "bf16" || s == "__bf16")
    return "bf16";
  if (s == "int" || s == "int32_t" || s == "s32")
    return "s32";
  if (s == "unsigned" || s == "uint32_t" || s == "u32")
    return "u32";
  if (s == "short" || s == "int16_t" || s == "s16")
    return "s16";
  if (s == "uint16_t" || s == "u16")
    return "u16";
  if (s == "int8_t" || s == "s8")
    return "s8";
  if (s == "uint8_t" || s == "u8")
    return "u8";
  if (s == "float8_e4m3fn" || s == "f8E4M3FN")
    return "f8E4M3FN";
  if (s == "float8_e5m2" || s == "f8E5M2")
    return "f8E5M2";
  if (s == "bool" || s == "i1")
    return "i1";
  return "";
}

struct Item {
  std::string_view name;
  std::string_view args[10];
  int nargs = 0;
  bool has_args = false;
};

class Writer {
public:
  constexpr explicit Writer(KernelAttrs &out) : out_(out) {}
  constexpr void put(std::string_view s) {
    for (char c : s) {
      if (out_.length >= KernelAttrs::kMaxChars)
        out_.error = SpellingError::TooLong;
      else
        out_.text[out_.length++] = c;
    }
  }
  constexpr void begin_attr() {
    if (out_.count >= KernelAttrs::kMaxAttrs) {
      out_.error = SpellingError::TooLong;
      return;
    }
    out_.begin[out_.count] = out_.length;
  }
  constexpr void end_attr() {
    if (out_.error == SpellingError::None)
      out_.end[out_.count++] = out_.length;
  }
  // Appends to an attribute that was already closed (alias pairs).
  constexpr void reopen(int n) {
    // Only the last attribute can grow in place.
    out_.length = out_.end[n];
  }

private:
  KernelAttrs &out_;
};

} // namespace spelling

// Parses the template spelling (with or without kTemplateSpellingPrefix)
// into "key=value" attributes in the order written; several tuda::alias<>
// merge into one "alias=I:O,I:O" entry.
constexpr KernelAttrs to_kernel_attrs(std::string_view s) {
  using namespace spelling;
  KernelAttrs out;
  if (s.substr(0, kTemplateSpellingPrefix.size()) == kTemplateSpellingPrefix)
    s = s.substr(kTemplateSpellingPrefix.size());
  Writer w(out);
  int alias_attr = -1;
  int operands_attr = -1;
  int results_attr = -1;
  std::size_t i = 0;
  auto skip = [&] {
    while (i < s.size() && is_space(s[i]))
      ++i;
  };
  auto ident = [&]() {
    std::size_t b = i;
    while (i < s.size() && is_ident(s[i]))
      ++i;
    return s.substr(b, i - b);
  };
  bool first = true;
  while (true) {
    skip();
    if (i == s.size())
      break;
    if (!first) {
      if (s[i] != ',') {
        out.error = SpellingError::Syntax;
        return out;
      }
      ++i;
      skip();
    }
    first = false;
    Item item;
    item.name = unqualified(ident());
    if (item.name.empty()) {
      out.error = SpellingError::Syntax;
      return out;
    }
    skip();
    if (i < s.size() && s[i] == '<') {
      item.has_args = true;
      ++i;
      skip();
      if (i < s.size() && s[i] == '>') {
        ++i;
      } else {
        while (true) {
          skip();
          std::string_view a = ident();
          skip();
          if (a.empty() || i == s.size()) {
            // Not a literal or a name: an expression such as N / 128.
            out.error = i == s.size() ? SpellingError::Syntax
                                      : SpellingError::NotLiteral;
            return out;
          }
          if (item.nargs == 10) {
            out.error = SpellingError::BadArity;
            return out;
          }
          item.args[item.nargs++] = a;
          if (s[i] == '>') {
            ++i;
            break;
          }
          if (s[i] != ',') {
            out.error = SpellingError::NotLiteral;
            return out;
          }
          ++i;
        }
      }
    }
    // An argument is an integer literal or one of the tuda:: names below.
    auto int_arg = [&](int n) { return all_digits(item.args[n]); };
    const std::string_view name = item.name;
    if (name == "grid" && item.has_args) {
      if (item.nargs < 1 || item.nargs > 4) {
        out.error = SpellingError::BadArity;
        return out;
      }
      w.begin_attr();
      w.put("grid=");
      for (int n = 0; n < item.nargs; ++n) {
        std::string_view a = unqualified(item.args[n]);
        if (n)
          w.put("x");
        if (a == "dyn")
          w.put("?");
        else if (int_arg(n))
          w.put(a);
        else {
          out.error = SpellingError::NotLiteral;
          return out;
        }
      }
      w.end_attr();
    } else if (name == "no_grid" && !item.has_args) {
      w.begin_attr();
      w.put("grid=none");
      w.end_attr();
    } else if (name == "semantics" && item.has_args) {
      if (item.nargs < 1 || item.nargs > 4) {
        out.error = SpellingError::BadArity;
        return out;
      }
      w.begin_attr();
      w.put("semantics=");
      for (int n = 0; n < item.nargs; ++n) {
        std::string_view a = unqualified(item.args[n]);
        if (a != "parallel" && a != "arbitrary" && a != "core_parallel" &&
            a != "subcore_parallel") {
          out.error = SpellingError::NotLiteral;
          return out;
        }
        if (n)
          w.put(",");
        w.put(a);
      }
      w.end_attr();
    } else if ((name == "scratch" || name == "prefetch") && item.has_args) {
      if (item.nargs != 1) {
        out.error = SpellingError::BadArity;
        return out;
      }
      if (!int_arg(0)) {
        out.error = SpellingError::NotLiteral;
        return out;
      }
      w.begin_attr();
      w.put(name);
      w.put("=");
      w.put(item.args[0]);
      w.end_attr();
    } else if (name == "synchronous" && item.has_args) {
      if (item.nargs < 1) {
        out.error = SpellingError::BadArity;
        return out;
      }
      w.begin_attr();
      w.put("synchronous=");
      for (int n = 0; n < item.nargs; ++n) {
        if (!int_arg(n)) {
          out.error = SpellingError::NotLiteral;
          return out;
        }
        if (n)
          w.put(",");
        w.put(item.args[n]);
      }
      w.end_attr();
    } else if (name == "alias" && item.has_args) {
      if (item.nargs != 2) {
        out.error = SpellingError::BadArity;
        return out;
      }
      if (!int_arg(0) || !int_arg(1)) {
        out.error = SpellingError::NotLiteral;
        return out;
      }
      if (alias_attr >= 0 && alias_attr != out.count - 1) {
        // An earlier alias<> is not the last attribute: the pairs form one
        // "alias=" entry, so they are written next to each other.
        out.error = SpellingError::AliasApart;
        return out;
      }
      if (alias_attr < 0) {
        w.begin_attr();
        w.put("alias=");
      } else {
        --out.count;
        w.reopen(out.count);
        w.put(",");
      }
      w.put(item.args[0]);
      w.put(":");
      w.put(item.args[1]);
      w.end_attr();
      alias_attr = out.count - 1;
    } else if ((name == "operand" || name == "result") && item.has_args) {
      if (item.nargs < 1 || item.nargs > 9) {
        out.error = SpellingError::BadArity;
        return out;
      }
      std::string_view dt = canonical_dtype(item.args[0]);
      if (dt.empty()) {
        out.error = SpellingError::NotLiteral;
        return out;
      }
      for (int n = 1; n < item.nargs; ++n) {
        if (!int_arg(n)) {
          out.error = SpellingError::NotLiteral;
          return out;
        }
      }
      bool is_op = (name == "operand");
      int &slot = is_op ? operands_attr : results_attr;
      if (slot >= 0 && slot != out.count - 1) {
        out.error = is_op ? SpellingError::OperandsApart
                          : SpellingError::ResultsApart;
        return out;
      }
      if (slot < 0) {
        w.begin_attr();
        w.put(is_op ? "operands=" : "results=");
      } else {
        --out.count;
        w.reopen(out.count);
        w.put(";");
      }
      w.put(dt);
      w.put("[");
      for (int n = 1; n < item.nargs; ++n) {
        if (n > 1)
          w.put(",");
        w.put(item.args[n]);
      }
      w.put("]");
      w.end_attr();
      slot = out.count - 1;
    } else if (name == "core_tc" && !item.has_args) {
      w.begin_attr();
      w.put("core=tc");
      w.end_attr();
    } else {
      out.error = SpellingError::UnknownItem;
      return out;
    }
    if (out.error != SpellingError::None)
      return out;
  }
  return out;
}

} // namespace detail
} // namespace tuda

#endif // TUDA_KERNEL_SPELLING_H
