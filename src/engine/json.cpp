#include <engine/json.h>

#include <cctype>
#include <charconv>
#include <cstdlib>
#include <stdexcept>

namespace moteur {
namespace {

[[noreturn]] void fail(std::string_view msg, std::size_t off) {
  throw std::runtime_error(std::string(msg) + " (offset=" + std::to_string(off) + ")");
}

struct Parser {
  std::string_view s;
  std::size_t i = 0;

  char peek() const { return i < s.size() ? s[i] : '\0'; }
  bool eof() const { return i >= s.size(); }

  void skip_ws() {
    while (!eof() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
  }

  void expect(char c) {
    if (peek() != c) fail(std::string("Expected '") + c + "'", i);
    ++i;
  }

  static void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7F) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }

  static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (!eof()) {
      char c = peek();
      if (c == '"') {
        ++i;
        return out;
      }
      if (static_cast<unsigned char>(c) < 0x20) fail("Invalid control char in string", i);
      if (c != '\\') {
        out.push_back(c);
        ++i;
        continue;
      }
      ++i;
      if (eof()) fail("Unterminated escape", i);
      char e = peek();
      ++i;
      switch (e) {
        case '"':
        case '\\':
        case '/':
          out.push_back(e);
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        case 'u': {
          if (i + 4 > s.size()) fail("Invalid \\u escape", i);
          std::uint32_t cp = 0;
          for (int k = 0; k < 4; ++k) {
            int hv = hexval(s[i + k]);
            if (hv < 0) fail("Invalid hex in \\u escape", i + k);
            cp = (cp << 4) | static_cast<std::uint32_t>(hv);
          }
          i += 4;
          // Surrogates (paired) – minimal support.
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (i + 6 > s.size() || s[i] != '\\' || s[i + 1] != 'u') fail("Invalid surrogate", i);
            i += 2;
            std::uint32_t lo = 0;
            for (int k = 0; k < 4; ++k) {
              int hv = hexval(s[i + k]);
              if (hv < 0) fail("Invalid hex in \\u escape", i + k);
              lo = (lo << 4) | static_cast<std::uint32_t>(hv);
            }
            i += 4;
            if (lo < 0xDC00 || lo > 0xDFFF) fail("Invalid low surrogate", i);
            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
          }
          append_utf8(out, cp);
          break;
        }
        default:
          fail("Invalid escape char", i);
      }
    }
    fail("Unterminated string", i);
  }

  double parse_number() {
    std::size_t start = i;
    if (peek() == '-') ++i;
    if (peek() == '0') {
      ++i;
    } else if (std::isdigit(static_cast<unsigned char>(peek()))) {
      while (std::isdigit(static_cast<unsigned char>(peek()))) ++i;
    } else {
      fail("Invalid number", i);
    }
    if (peek() == '.') {
      ++i;
      if (!std::isdigit(static_cast<unsigned char>(peek()))) fail("Invalid number fraction", i);
      while (std::isdigit(static_cast<unsigned char>(peek()))) ++i;
    }
    if (peek() == 'e' || peek() == 'E') {
      ++i;
      if (peek() == '+' || peek() == '-') ++i;
      if (!std::isdigit(static_cast<unsigned char>(peek()))) fail("Invalid number exponent", i);
      while (std::isdigit(static_cast<unsigned char>(peek()))) ++i;
    }

    double v = 0;
    auto str = s.substr(start, i - start);
    // from_chars(double) pas toujours dispo; fallback via strtod sans locale.
    std::string tmp(str);
    char* endp = nullptr;
    v = std::strtod(tmp.c_str(), &endp);
    if (endp != tmp.c_str() + tmp.size()) fail("Invalid number parse", start);
    return v;
  }

  Json parse_value() {
    skip_ws();
    char c = peek();
    if (c == '"') return Json(parse_string());
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return Json(parse_number());
    if (s.substr(i, 4) == "true") {
      i += 4;
      return Json(true);
    }
    if (s.substr(i, 5) == "false") {
      i += 5;
      return Json(false);
    }
    if (s.substr(i, 4) == "null") {
      i += 4;
      return Json(nullptr);
    }
    fail("Unexpected token", i);
  }

  Json parse_array() {
    expect('[');
    Json::Array arr;
    skip_ws();
    if (peek() == ']') {
      ++i;
      return Json(std::move(arr));
    }
    while (true) {
      arr.push_back(parse_value());
      skip_ws();
      if (peek() == ',') {
        ++i;
        continue;
      }
      if (peek() == ']') {
        ++i;
        return Json(std::move(arr));
      }
      fail("Expected ',' or ']'", i);
    }
  }

  Json parse_object() {
    expect('{');
    Json::Object obj;
    skip_ws();
    if (peek() == '}') {
      ++i;
      return Json(std::move(obj));
    }
    while (true) {
      skip_ws();
      if (peek() != '"') fail("Expected string key", i);
      std::string key = parse_string();
      skip_ws();
      expect(':');
      Json v = parse_value();
      obj.emplace(std::move(key), std::move(v));
      skip_ws();
      if (peek() == ',') {
        ++i;
        continue;
      }
      if (peek() == '}') {
        ++i;
        return Json(std::move(obj));
      }
      fail("Expected ',' or '}'", i);
    }
  }
};

}  // namespace

bool Json::is_null() const { return std::holds_alternative<std::nullptr_t>(value_); }
bool Json::is_bool() const { return std::holds_alternative<bool>(value_); }
bool Json::is_number() const { return std::holds_alternative<double>(value_); }
bool Json::is_string() const { return std::holds_alternative<std::string>(value_); }
bool Json::is_array() const { return std::holds_alternative<Array>(value_); }
bool Json::is_object() const { return std::holds_alternative<Object>(value_); }

const bool& Json::as_bool() const { return std::get<bool>(value_); }
double Json::as_number() const { return std::get<double>(value_); }
const std::string& Json::as_string() const { return std::get<std::string>(value_); }
const Json::Array& Json::as_array() const { return std::get<Array>(value_); }
const Json::Object& Json::as_object() const { return std::get<Object>(value_); }

const Json* Json::find(const std::string& key) const {
  if (!is_object()) return nullptr;
  const auto& o = as_object();
  auto it = o.find(key);
  if (it == o.end()) return nullptr;
  return &it->second;
}

Json parse_json(std::string_view input) {
  Parser p{input};
  Json v = p.parse_value();
  p.skip_ws();
  if (!p.eof()) fail("Trailing JSON", p.i);
  return v;
}

}  // namespace moteur
