#include <engine/tokenizer_gpt2_bpe.h>

#include <engine/json.h>
#include <engine/utf8.h>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace moteur {
namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<std::uint32_t> build_byte_encoder_codepoints() {
  std::vector<std::uint32_t> bs;
  for (int i = 33; i <= 126; ++i) bs.push_back(static_cast<std::uint32_t>(i));
  for (int i = 161; i <= 172; ++i) bs.push_back(static_cast<std::uint32_t>(i));
  for (int i = 174; i <= 255; ++i) bs.push_back(static_cast<std::uint32_t>(i));
  std::vector<std::uint32_t> cs = bs;

  std::unordered_set<std::uint32_t> present(bs.begin(), bs.end());
  std::uint32_t n = 0;
  for (std::uint32_t b = 0; b < 256; ++b) {
    if (present.count(b)) continue;
    bs.push_back(b);
    cs.push_back(256 + n);
    ++n;
  }

  std::vector<std::uint32_t> bytemap(256);
  for (std::size_t i = 0; i < bs.size(); ++i) bytemap[bs[i]] = cs[i];
  return bytemap;
}

std::string trim_right(std::string s) {
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
  return s;
}

}  // namespace

Gpt2BpeTokenizer::Gpt2BpeTokenizer(const std::string& vocab_json_path, const std::string& merges_txt_path) {
  // vocab.json: {"token": id, ...}
  {
    Json j = parse_json(read_file(vocab_json_path));
    if (!j.is_object()) throw std::runtime_error("vocab.json must be a JSON object");
    token_to_id_.reserve(j.as_object().size());
    int max_id = -1;
    for (const auto& [tok, jid] : j.as_object()) {
      if (!jid.is_number()) continue;
      int id = static_cast<int>(jid.as_number());
      token_to_id_.emplace(tok, id);
      max_id = std::max(max_id, id);
    }
    id_to_token_.assign(max_id + 1, "");
    for (const auto& [tok, id] : token_to_id_) {
      if (id >= 0 && id < static_cast<int>(id_to_token_.size())) id_to_token_[id] = tok;
    }
    auto it = token_to_id_.find("");
    if (it != token_to_id_.end()) eot_id_ = it->second;
  }

  // merges.txt: first line is version, then "a b"
  {
    std::ifstream f(merges_txt_path);
    if (!f) throw std::runtime_error("Cannot open merges: " + merges_txt_path);
    std::string line;
    int rank = 0;
    while (std::getline(f, line)) {
      line = trim_right(std::move(line));
      if (line.empty()) continue;
      if (line.rfind("#", 0) == 0) continue;
      auto sp = line.find(' ');
      if (sp == std::string::npos) continue;
      std::string a = line.substr(0, sp);
      std::string b = line.substr(sp + 1);
      merge_ranks_.emplace(a + " " + b, rank++);
    }
  }

  // byte encoder/decoder
  {
    auto cps = build_byte_encoder_codepoints();
    byte_encoder_.resize(256);
    for (int b = 0; b < 256; ++b) {
      std::string u;
      utf8_append(u, cps[static_cast<std::size_t>(b)]);
      byte_encoder_[static_cast<std::size_t>(b)] = std::move(u);
      byte_decoder_.emplace(cps[static_cast<std::size_t>(b)], static_cast<std::uint8_t>(b));
    }
  }
}

std::string Gpt2BpeTokenizer::bytes_to_unicode(std::string_view bytes) const {
  std::string out;
  out.reserve(bytes.size() * 2);
  for (unsigned char c : bytes) out += byte_encoder_[static_cast<std::size_t>(c)];
  return out;
}

std::string Gpt2BpeTokenizer::bpe(const std::string& token) const {
  // token est une suite de "chars" UTF-8 (1 codepoint par byte original).
  std::vector<std::string> word = utf8_split_chars(token);
  if (word.size() <= 1) return token;

  while (true) {
    int best_rank = INT32_MAX;
    std::size_t best_i = 0;
    bool found = false;
    for (std::size_t i = 0; i + 1 < word.size(); ++i) {
      auto it = merge_ranks_.find(word[i] + " " + word[i + 1]);
      if (it == merge_ranks_.end()) continue;
      int r = it->second;
      if (r < best_rank) {
        best_rank = r;
        best_i = i;
        found = true;
      }
    }
    if (!found) break;

    std::vector<std::string> merged;
    merged.reserve(word.size());
    for (std::size_t i = 0; i < word.size(); ++i) {
      if (i == best_i) {
        merged.push_back(word[i] + word[i + 1]);
        ++i;
      } else {
        merged.push_back(word[i]);
      }
    }
    word.swap(merged);
    if (word.size() <= 1) break;
  }

  std::string out;
  for (std::size_t i = 0; i < word.size(); ++i) {
    if (i) out.push_back(' ');
    out += word[i];
  }
  return out;
}

std::vector<int> Gpt2BpeTokenizer::encode(std::string_view text) const {
  // Pattern GPT-2 (approx ASCII, sans classes Unicode).
  static const std::regex re(
      R"('s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+)",
      std::regex::optimize);

  std::vector<int> out;
  std::string s(text);
  for (std::sregex_iterator it(s.begin(), s.end(), re), end; it != end; ++it) {
    std::string piece = it->str();
    std::string encoded = bytes_to_unicode(piece);
    std::string bpe_tokens = bpe(encoded);

    std::size_t start = 0;
    while (start < bpe_tokens.size()) {
      std::size_t sp = bpe_tokens.find(' ', start);
      std::string tok = bpe_tokens.substr(start, sp == std::string::npos ? std::string::npos : (sp - start));
      auto vid = token_to_id_.find(tok);
      if (vid == token_to_id_.end()) {
        // fallback: skip inconnus
      } else {
        out.push_back(vid->second);
      }
      if (sp == std::string::npos) break;
      start = sp + 1;
    }
  }
  return out;
}

std::string Gpt2BpeTokenizer::decode(const std::vector<int>& ids) const {
  std::string text;
  for (int id : ids) {
    if (id < 0 || id >= static_cast<int>(id_to_token_.size())) continue;
    text += id_to_token_[static_cast<std::size_t>(id)];
  }

  std::string bytes;
  auto cps = utf8_decode_to_codepoints(text);
  bytes.reserve(cps.size());
  for (auto cp : cps) {
    auto it = byte_decoder_.find(cp);
    if (it == byte_decoder_.end()) continue;
    bytes.push_back(static_cast<char>(it->second));
  }
  return bytes;
}

}  // namespace moteur

