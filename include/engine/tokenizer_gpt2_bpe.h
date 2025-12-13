#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace moteur {

class Gpt2BpeTokenizer {
 public:
  Gpt2BpeTokenizer() = default;
  Gpt2BpeTokenizer(const std::string& vocab_json_path, const std::string& merges_txt_path);

  std::vector<int> encode(std::string_view text) const;
  std::string decode(const std::vector<int>& ids) const;

  int vocab_size() const { return static_cast<int>(id_to_token_.size()); }
  int eot_id() const { return eot_id_; }

 private:
  std::unordered_map<std::string, int> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int> merge_ranks_;

  std::unordered_map<std::uint32_t, std::uint8_t> byte_decoder_;
  std::vector<std::string> byte_encoder_;  // [256] bytes -> UTF-8 string

  int eot_id_ = -1;

  std::string bytes_to_unicode(std::string_view bytes) const;
  std::string bpe(const std::string& token) const;
};

}  // namespace moteur

