#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace moteur {

class SentencePieceTokenizer {
 public:
  SentencePieceTokenizer() = default;
  explicit SentencePieceTokenizer(const std::string& model_path);

  std::vector<int> encode(std::string_view text, bool add_bos) const;
  std::string decode(const std::vector<int>& ids) const;

  int vocab_size() const { return static_cast<int>(pieces_.size()); }
  int bos_id() const { return bos_id_; }
  int eos_id() const { return eos_id_; }
  int unk_id() const { return unk_id_; }

 private:
  struct Piece {
    std::string text;
    float score = 0.0f;
    int type = 0;
  };

  std::vector<Piece> pieces_;

  // Matching acceleration: first byte -> piece ids.
  std::unordered_map<unsigned char, std::vector<int>> by_first_;

  int bos_id_ = -1;
  int eos_id_ = -1;
  int unk_id_ = 0;

  std::vector<std::size_t> utf8_offsets(std::string_view s) const;
  std::string preprocess(std::string_view text) const;
};

}  // namespace moteur

