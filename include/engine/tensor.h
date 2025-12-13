#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <engine/safetensors.h>

namespace moteur {

class Tensor {
 public:
  Tensor() = default;
  Tensor(DType dtype, std::vector<std::int64_t> shape);

  Tensor(const Tensor&) = delete;
  Tensor& operator=(const Tensor&) = delete;
  Tensor(Tensor&& other) noexcept;
  Tensor& operator=(Tensor&& other) noexcept;
  ~Tensor();

  DType dtype() const { return dtype_; }
  const std::vector<std::int64_t>& shape() const { return shape_; }
  std::size_t numel() const;
  std::size_t nbytes() const;

  void* data() { return data_; }
  const void* data() const { return data_; }

  template <typename T>
  T* data_as() {
    return static_cast<T*>(data_);
  }

  template <typename T>
  const T* data_as() const {
    return static_cast<const T*>(data_);
  }

 private:
  void allocate();
  void reset();

  DType dtype_ = DType::UNKNOWN;
  std::vector<std::int64_t> shape_;
  void* data_ = nullptr;
};

Tensor tensor_from_safetensors(const SafeTensorsFile& f, const std::string& name, DType target_dtype);
Tensor tensor_from_safetensors_transposed_2d(const SafeTensorsFile& f, const std::string& name, DType target_dtype);

}  // namespace moteur
