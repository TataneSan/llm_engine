#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace moteur {

inline void utf8_append(std::string& out, std::uint32_t cp) {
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

inline std::vector<std::uint32_t> utf8_decode_to_codepoints(std::string_view s) {
  std::vector<std::uint32_t> cps;
  std::size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      cps.push_back(c);
      ++i;
      continue;
    }
    auto need = [&](int n) {
      if (i + n > s.size()) throw std::runtime_error("Invalid UTF-8");
    };
    if ((c & 0xE0) == 0xC0) {
      need(2);
      std::uint32_t cp = (c & 0x1F);
      unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
      if ((c1 & 0xC0) != 0x80) throw std::runtime_error("Invalid UTF-8");
      cp = (cp << 6) | (c1 & 0x3F);
      cps.push_back(cp);
      i += 2;
    } else if ((c & 0xF0) == 0xE0) {
      need(3);
      std::uint32_t cp = (c & 0x0F);
      for (int k = 1; k <= 2; ++k) {
        unsigned char ck = static_cast<unsigned char>(s[i + k]);
        if ((ck & 0xC0) != 0x80) throw std::runtime_error("Invalid UTF-8");
        cp = (cp << 6) | (ck & 0x3F);
      }
      cps.push_back(cp);
      i += 3;
    } else if ((c & 0xF8) == 0xF0) {
      need(4);
      std::uint32_t cp = (c & 0x07);
      for (int k = 1; k <= 3; ++k) {
        unsigned char ck = static_cast<unsigned char>(s[i + k]);
        if ((ck & 0xC0) != 0x80) throw std::runtime_error("Invalid UTF-8");
        cp = (cp << 6) | (ck & 0x3F);
      }
      cps.push_back(cp);
      i += 4;
    } else {
      throw std::runtime_error("Invalid UTF-8");
    }
  }
  return cps;
}

inline std::vector<std::string> utf8_split_chars(std::string_view s) {
  std::vector<std::string> out;
  auto cps = utf8_decode_to_codepoints(s);
  out.reserve(cps.size());
  for (auto cp : cps) {
    std::string ch;
    utf8_append(ch, cp);
    out.push_back(std::move(ch));
  }
  return out;
}

}  // namespace moteur

