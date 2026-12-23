// tuda-cc --tune-db: look a kernel up in a tuda-tune database
// (compiler/tuda-tune/tuda_tune.py) and return the tuned defines.
//
// The database is JSON:
//   {"tuda_tune_db": 1, "entries": [
//     {"kernel": "...", "device": "TPU v5 lite",
//      "problem": {"defines": {"FA_S": "4096", ...},
//                  "operands": ["bf16[1,24,4096,128]", ...], "results": [...]},
//      "defines": {"FA_BQ": "2048", "FA_BK": "1024", "FA_NQ": "2", ...},
//      "ms": 1.31, ...}, ...]}
// An entry matches a kernel of this run when the kernel name, the device and
// the operand and result types are equal and every problem define of the
// entry is given on the command line with the same value.
//
// A kernel with run-time grid extents (docs/dynamic_shapes.md) has extra
// leading s32[] / s32[1] operands (the extents, a token count) in front of
// the operands of the same kernel built static at the bucket size. With no
// entry for its own types, it takes the static kernel's entry: the same
// blocks, tuned on the full bucket.
//
// Plain C++17 with its own small JSON reader (tuda-cc links no libraries).
#ifndef TUDA_CC_TUNE_DB_H
#define TUDA_CC_TUNE_DB_H

#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tuda_cc {

struct Json {
  enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
  bool b = false;
  double num = 0;
  std::string str;  // String; for Number the text as written
  std::vector<Json> arr;
  std::vector<std::pair<std::string, Json>> obj;

  const Json* get(const std::string& key) const {
    for (const auto& [k, v] : obj)
      if (k == key) return &v;
    return nullptr;
  }
  // A string, or a number as written ("4096").
  std::string text() const { return str; }
};

class JsonReader {
 public:
  explicit JsonReader(const std::string& s) : s_(s) {}

  Json Parse() {
    Json v = Value();
    Space();
    if (p_ != s_.size()) Fail("trailing text");
    return v;
  }

 private:
  [[noreturn]] void Fail(const std::string& what) {
    throw std::runtime_error("JSON: " + what + " at offset " + std::to_string(p_));
  }
  void Space() {
    while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\t' || s_[p_] == '\r'))
      ++p_;
  }
  bool Eat(char c) {
    Space();
    if (p_ < s_.size() && s_[p_] == c) {
      ++p_;
      return true;
    }
    return false;
  }
  void Expect(char c) {
    if (!Eat(c)) Fail(std::string("expected '") + c + "'");
  }
  bool Word(const char* w) {
    size_t n = std::char_traits<char>::length(w);
    if (s_.compare(p_, n, w) == 0) {
      p_ += n;
      return true;
    }
    return false;
  }
  std::string Str() {
    Expect('"');
    std::string out;
    while (true) {
      if (p_ >= s_.size()) Fail("unterminated string");
      char c = s_[p_++];
      if (c == '"') return out;
      if (c != '\\') {
        out += c;
        continue;
      }
      if (p_ >= s_.size()) Fail("unterminated escape");
      char e = s_[p_++];
      switch (e) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'u': {
          if (p_ + 4 > s_.size()) Fail("bad \\u escape");
          unsigned cp = std::strtoul(s_.substr(p_, 4).c_str(), nullptr, 16);
          p_ += 4;
          // Enough for the ASCII this file holds; others become UTF-8.
          if (cp < 0x80) {
            out += char(cp);
          } else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
          } else {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
          }
          break;
        }
        default: out += e;
      }
    }
  }
  Json Value() {
    Space();
    if (p_ >= s_.size()) Fail("unexpected end");
    Json v;
    char c = s_[p_];
    if (c == '{') {
      ++p_;
      v.kind = Json::Object;
      if (Eat('}')) return v;
      do {
        Space();
        std::string k = Str();
        Expect(':');
        v.obj.emplace_back(std::move(k), Value());
      } while (Eat(','));
      Expect('}');
    } else if (c == '[') {
      ++p_;
      v.kind = Json::Array;
      if (Eat(']')) return v;
      do v.arr.push_back(Value());
      while (Eat(','));
      Expect(']');
    } else if (c == '"') {
      v.kind = Json::String;
      v.str = Str();
    } else if (Word("true")) {
      v.kind = Json::Bool;
      v.b = true;
    } else if (Word("false")) {
      v.kind = Json::Bool;
    } else if (Word("null")) {
    } else {
      size_t start = p_;
      while (p_ < s_.size() && std::string("+-0123456789.eE").find(s_[p_]) != std::string::npos) ++p_;
      if (p_ == start) Fail("unexpected character");
      v.kind = Json::Number;
      v.str = s_.substr(start, p_ - start);
      v.num = std::strtod(v.str.c_str(), nullptr);
    }
    return v;
  }

  const std::string& s_;
  size_t p_ = 0;
};

struct TuneMatch {
  bool found = false;
  std::vector<std::pair<std::string, std::string>> defines;  // in file order
  std::string ms;
  size_t skipped = 0;  // leading run-time operands left out of the match
};

// `cli_defines`: the -D values of the command line ("-DNAME=VALUE" or
// "-DNAME", which means 1).
inline TuneMatch LookupExact(const Json& db, const std::string& kernel, const std::string& device,
                             const std::vector<std::string>& operands,
                             const std::vector<std::string>& results,
                             const std::vector<std::string>& cli_defines) {
  std::map<std::string, std::string> given;
  for (const std::string& d : cli_defines) {
    if (d.rfind("-D", 0) != 0) continue;
    std::string kv = d.substr(2);
    size_t eq = kv.find('=');
    if (eq == std::string::npos) given[kv] = "1";
    else given[kv.substr(0, eq)] = kv.substr(eq + 1);
  }
  auto strings = [](const Json* a) {
    std::vector<std::string> out;
    if (a && a->kind == Json::Array)
      for (const Json& x : a->arr) out.push_back(x.text());
    return out;
  };
  const Json* entries = db.get("entries");
  if (!db.get("tuda_tune_db") || !entries || entries->kind != Json::Array)
    throw std::runtime_error("not a tuda-tune database");
  for (const Json& e : entries->arr) {
    const Json* k = e.get("kernel");
    const Json* dev = e.get("device");
    const Json* prob = e.get("problem");
    const Json* defs = e.get("defines");
    if (!k || k->text() != kernel || !dev || dev->text() != device || !prob || !defs) continue;
    if (strings(prob->get("operands")) != operands || strings(prob->get("results")) != results)
      continue;
    bool ok = true;
    if (const Json* pd = prob->get("defines"))
      for (const auto& [name, val] : pd->obj) {
        auto it = given.find(name);
        if (it == given.end() || it->second != val.text()) ok = false;
      }
    if (!ok) continue;
    TuneMatch m;
    m.found = true;
    for (const auto& [name, val] : defs->obj) m.defines.emplace_back(name, val.text());
    if (const Json* ms = e.get("ms")) m.ms = (e.get("estimated") ? "estimated " : "") + ms->text();
    return m;
  }
  return {};
}

inline TuneMatch LookupTuning(const Json& db, const std::string& kernel, const std::string& device,
                              const std::vector<std::string>& operands,
                              const std::vector<std::string>& results,
                              const std::vector<std::string>& cli_defines) {
  TuneMatch m = LookupExact(db, kernel, device, operands, results, cli_defines);
  if (m.found || operands.empty() || operands[0] != "s32[]") return m;
  size_t n = 0;
  while (n < operands.size() && (operands[n] == "s32[]" || operands[n] == "s32[1]")) ++n;
  if (n == operands.size()) return m;
  std::vector<std::string> rest(operands.begin() + n, operands.end());
  m = LookupExact(db, kernel, device, rest, results, cli_defines);
  if (m.found) m.skipped = n;
  return m;
}

}  // namespace tuda_cc

#endif  // TUDA_CC_TUNE_DB_H
