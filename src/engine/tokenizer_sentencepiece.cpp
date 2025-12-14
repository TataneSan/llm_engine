#include <engine/tokenizer_sentencepiece.h>

#include <engine/proto_lite.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace moteur {
namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

float fixed32_to_float(std::uint32_t u) {
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

struct SpPiece {
  std::string piece;
  float score = 0.0f;
  int type = 0;
};

std::vector<SpPiece> parse_sentencepiece_model(std::string_view bytes) {
  // SentencePiece ModelProto: repeated SentencePiece pieces = 1;
  std::vector<SpPiece> out;
  ProtoCursor c = proto_cursor(bytes);
  std::uint32_t fn = 0, wt = 0;
  while (proto_read_tag(c, fn, wt)) {
    if (fn == 1 && wt == 2) {
      std::string_view msg = proto_read_bytes(c);
      ProtoCursor pc = proto_cursor(msg);
      SpPiece p;
      std::uint32_t fn2 = 0, wt2 = 0;
      while (proto_read_tag(pc, fn2, wt2)) {
        if (fn2 == 1 && wt2 == 2) {
          p.piece = std::string(proto_read_bytes(pc));
        } else if (fn2 == 2 && wt2 == 5) {
          p.score = fixed32_to_float(proto_read_fixed32(pc));
        } else if (fn2 == 3 && wt2 == 0) {
          p.type = static_cast<int>(proto_read_varint(pc));
        } else {
          proto_skip_field(pc, wt2);
        }
      }
      out.push_back(std::move(p));
    } else {
      proto_skip_field(c, wt);
    }
  }
  if (out.empty()) throw std::runtime_error("Invalid sentencepiece model: no pieces");
  return out;
}

}  // namespace

SentencePieceTokenizer::SentencePieceTokenizer(const std::string& model_path) {
  auto bytes = read_file(model_path);
  auto parsed = parse_sentencepiece_model(bytes);
  pieces_.reserve(parsed.size());
  for (auto& p : parsed) pieces_.push_back(Piece{std::move(p.piece), p.score, p.type});

  for (int i = 0; i < static_cast<int>(pieces_.size()); ++i) {
    const auto& s = pieces_[static_cast<std::size_t>(i)].text;
    if (!s.empty()) by_first_[static_cast<unsigned char>(s[0])].push_back(i);
  }

  // Find common special tokens by string.
  for (int i = 0; i < static_cast<int>(pieces_.size()); ++i) {
    const auto& s = pieces_[static_cast<std::size_t>(i)].text;
    if (s == "<s>") bos_id_ = i;
    if (s == "</s>") eos_id_ = i;
    if (s == "<unk>") unk_id_ = i;
  }
}

std::vector<std::size_t> SentencePieceTokenizer::utf8_offsets(std::string_view s) const {
  std::vector<std::size_t> off;
  off.reserve(s.size() + 1);
  std::size_t i = 0;
  off.push_back(0);
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    std::size_t n = 0;
    if (c < 0x80) {
      n = 1;
    } else if ((c & 0xE0) == 0xC0) {
      n = 2;
    } else if ((c & 0xF0) == 0xE0) {
      n = 3;
    } else if ((c & 0xF8) == 0xF0) {
      n = 4;
    } else {
      throw std::runtime_error("Invalid UTF-8");
    }
    if (i + n > s.size()) throw std::runtime_error("Invalid UTF-8");
    for (std::size_t k = 1; k < n; ++k) {
      unsigned char ck = static_cast<unsigned char>(s[i + k]);
      if ((ck & 0xC0) != 0x80) throw std::runtime_error("Invalid UTF-8");
    }
    i += n;
    off.push_back(i);
  }
  return off;
}

std::string SentencePieceTokenizer::preprocess(std::string_view text) const {
  // Approx: replace ASCII space by U+2581 "▁" and prepend it.
  // Cela couvre correctement les tokenizers LLaMA/Mistral usuels.
  constexpr const char* sp = "\xE2\x96\x81";  // ▁
  std::string out;
  out.reserve(text.size() + 8);
  if (!text.empty()) out += sp;
  for (char ch : text) {
    if (ch == ' ') {
      out += sp;
    } else {
      out.push_back(ch);
    }
  }
  return out;
}

std::vector<int> SentencePieceTokenizer::encode(std::string_view text, bool add_bos) const {
  std::string s = preprocess(text);
  auto offs = utf8_offsets(s);
  std::size_t npos = offs.size() - 1;

  std::vector<float> best(npos + 1, -std::numeric_limits<float>::infinity());
  std::vector<int> best_id(npos + 1, -1);
  std::vector<std::size_t> best_next(npos + 1, 0);
  best[npos] = 0.0f;

  for (std::size_t pi = npos; pi-- > 0;) {
    std::size_t byte_i = offs[pi];
    if (byte_i >= s.size()) continue;
    unsigned char fb = static_cast<unsigned char>(s[byte_i]);
    auto it = by_first_.find(fb);
    if (it != by_first_.end()) {
      for (int id : it->second) {
        const auto& p = pieces_[static_cast<std::size_t>(id)];
        const std::string& tok = p.text;
        std::size_t len = tok.size();
        if (byte_i + len > s.size()) continue;
        if (std::memcmp(s.data() + byte_i, tok.data(), len) != 0) continue;

        // Find next codepoint boundary
        std::size_t byte_j = byte_i + len;
        auto it2 = std::lower_bound(offs.begin(), offs.end(), byte_j);
        if (it2 == offs.end() || *it2 != byte_j) continue;
        std::size_t pj = static_cast<std::size_t>(it2 - offs.begin());
        float score = p.score + best[pj];
        if (score > best[pi]) {
          best[pi] = score;
          best_id[pi] = id;
          best_next[pi] = pj;
        }
      }
    }

    if (best_id[pi] < 0) {
      // Fallback: consume one codepoint as <unk>.
      float score = -100.0f + best[pi + 1];
      best[pi] = score;
      best_id[pi] = unk_id_;
      best_next[pi] = pi + 1;
    }
  }

  std::vector<int> ids;
  if (add_bos && bos_id_ >= 0) ids.push_back(bos_id_);
  for (std::size_t pi = 0; pi < npos;) {
    ids.push_back(best_id[pi]);
    pi = best_next[pi];
  }
  return ids;
}

std::string SentencePieceTokenizer::decode(const std::vector<int>& ids) const {
  std::string s;
  for (int id : ids) {
    if (id < 0 || id >= static_cast<int>(pieces_.size())) continue;
    const auto& p = pieces_[static_cast<std::size_t>(id)].text;
    // Drop special tokens by heuristic.
    if (p == "<s>" || p == "</s>" || p == "<unk>") continue;
    s += p;
  }
  // Replace ▁ with space
  const std::string sp = "\xE2\x96\x81";
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    if (i + sp.size() <= s.size() && std::memcmp(s.data() + i, sp.data(), sp.size()) == 0) {
      out.push_back(' ');
      i += sp.size();
    } else {
      out.push_back(s[i++]);
    }
  }
  // Strip leading space.
  if (!out.empty() && out[0] == ' ') out.erase(out.begin());
  return out;
}

}  // namespace moteur
