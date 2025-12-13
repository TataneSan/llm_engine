#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <engine/mapped_file.h>

namespace moteur {

enum class DType {
  F16,
  BF16,
  F32,
  I64,
  U8,
  UNKNOWN,
};

struct TensorDesc {
  DType dtype = DType::UNKNOWN;
  std::vector<std::int64_t> shape;
  std::size_t data_begin = 0;  // offset depuis le début du fichier
  std::size_t data_end = 0;
};

class SafeTensorsFile {
 public:
  explicit SafeTensorsFile(const std::string& path);

  const std::unordered_map<std::string, TensorDesc>& tensors() const { return tensors_; }
  const TensorDesc& desc(const std::string& name) const;
  std::string_view raw_bytes(const std::string& name) const;

 private:
  MappedFile file_;
  std::unordered_map<std::string, TensorDesc> tensors_;
};

std::vector<std::string> list_safetensors_in_dir(const std::string& dir);

}  // namespace moteur
