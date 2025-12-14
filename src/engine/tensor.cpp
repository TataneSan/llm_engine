#include <engine/tensor.h>

#include <engine/fp16.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace moteur {
namespace {

std::size_t dtype_nbytes(DType t) {
  switch (t) {
    case DType::F16:
      return 2;
    case DType::BF16:
      return 2;
    case DType::F32:
      return 4;
    case DType::I64:
      return 8;
    case DType::U8:
      return 1;
    default:
      return 0;
  }
}

}  // namespace

static float bf16_to_float(std::uint16_t b) {
  std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  union {
    std::uint32_t u;
    float f;
  } v{u};
  return v.f;
}

static std::uint16_t float_to_bf16(float f) {
  union {
    float f;
    std::uint32_t u;
  } v{f};
  std::uint32_t lsb = (v.u >> 16) & 1u;
  std::uint32_t rounding_bias = 0x7FFFu + lsb;
  return static_cast<std::uint16_t>((v.u + rounding_bias) >> 16);
}

Tensor::Tensor(DType dtype, std::vector<std::int64_t> shape) : dtype_(dtype), shape_(std::move(shape)) {
  if (dtype_ == DType::UNKNOWN) throw std::runtime_error("Tensor dtype UNKNOWN");
  allocate();
}

Tensor::Tensor(Tensor&& other) noexcept {
  dtype_ = other.dtype_;
  shape_ = std::move(other.shape_);
  data_ = other.data_;
  other.data_ = nullptr;
  other.dtype_ = DType::UNKNOWN;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
  if (this == &other) return *this;
  reset();
  dtype_ = other.dtype_;
  shape_ = std::move(other.shape_);
  data_ = other.data_;
  other.data_ = nullptr;
  other.dtype_ = DType::UNKNOWN;
  return *this;
}

Tensor::~Tensor() { reset(); }

std::size_t Tensor::numel() const {
  std::size_t n = 1;
  for (auto d : shape_) n *= static_cast<std::size_t>(d);
  return n;
}

std::size_t Tensor::nbytes() const { return numel() * dtype_nbytes(dtype_); }

void Tensor::allocate() {
  std::size_t bytes = nbytes();
  if (bytes == 0) throw std::runtime_error("Tensor has 0 bytes");
  constexpr std::size_t align = 64;
  std::size_t padded = (bytes + align - 1) / align * align;
  data_ = std::aligned_alloc(align, padded);
  if (!data_) throw std::bad_alloc();
  std::memset(data_, 0, padded);
}

void Tensor::reset() {
  if (data_) std::free(data_);
  data_ = nullptr;
  shape_.clear();
  dtype_ = DType::UNKNOWN;
}

static void convert_copy(DType src, const char* src_bytes, DType dst, void* dst_ptr, std::size_t numel) {
  if (src == dst) {
    std::memcpy(dst_ptr, src_bytes, numel * dtype_nbytes(src));
    return;
  }
  if (src == DType::F32 && dst == DType::F16) {
    auto* out = static_cast<std::uint16_t*>(dst_ptr);
    const auto* in = reinterpret_cast<const float*>(src_bytes);
    for (std::size_t i = 0; i < numel; ++i) out[i] = float_to_fp16(in[i]);
    return;
  }
  if (src == DType::F16 && dst == DType::F32) {
    auto* out = static_cast<float*>(dst_ptr);
    const auto* in = reinterpret_cast<const std::uint16_t*>(src_bytes);
    for (std::size_t i = 0; i < numel; ++i) out[i] = fp16_to_float(in[i]);
    return;
  }
  if (src == DType::BF16 && dst == DType::F32) {
    auto* out = static_cast<float*>(dst_ptr);
    const auto* in = reinterpret_cast<const std::uint16_t*>(src_bytes);
    for (std::size_t i = 0; i < numel; ++i) out[i] = bf16_to_float(in[i]);
    return;
  }
  if (src == DType::F32 && dst == DType::BF16) {
    auto* out = static_cast<std::uint16_t*>(dst_ptr);
    const auto* in = reinterpret_cast<const float*>(src_bytes);
    for (std::size_t i = 0; i < numel; ++i) out[i] = float_to_bf16(in[i]);
    return;
  }
  if (src == DType::BF16 && dst == DType::F16) {
    auto* out = static_cast<std::uint16_t*>(dst_ptr);
    const auto* in = reinterpret_cast<const std::uint16_t*>(src_bytes);
    for (std::size_t i = 0; i < numel; ++i) out[i] = float_to_fp16(bf16_to_float(in[i]));
    return;
  }
  if (src == DType::F16 && dst == DType::BF16) {
    auto* out = static_cast<std::uint16_t*>(dst_ptr);
    const auto* in = reinterpret_cast<const std::uint16_t*>(src_bytes);
    for (std::size_t i = 0; i < numel; ++i) out[i] = float_to_bf16(fp16_to_float(in[i]));
    return;
  }
  throw std::runtime_error("Unsupported dtype conversion");
}

Tensor tensor_from_safetensors(const SafeTensorsFile& f, const std::string& name, DType target_dtype) {
  const TensorDesc& d = f.desc(name);
  Tensor t(target_dtype, d.shape);
  std::string_view raw = f.raw_bytes(name);
  convert_copy(d.dtype, raw.data(), target_dtype, t.data(), t.numel());
  return t;
}

Tensor tensor_from_safetensors_transposed_2d(const SafeTensorsFile& f, const std::string& name, DType target_dtype) {
  const TensorDesc& d = f.desc(name);
  if (d.shape.size() != 2) throw std::runtime_error("Expected 2D tensor: " + name);
  std::int64_t in = d.shape[0];
  std::int64_t out = d.shape[1];
  Tensor t(target_dtype, {out, in});
  std::string_view raw = f.raw_bytes(name);

  // Read src as f32 (for simplicity), transpose, then convert to target.
  std::vector<float> tmp(static_cast<std::size_t>(in * out));
  if (d.dtype == DType::F32) {
    std::memcpy(tmp.data(), raw.data(), tmp.size() * sizeof(float));
  } else if (d.dtype == DType::F16) {
    const auto* in_h = reinterpret_cast<const std::uint16_t*>(raw.data());
    for (std::size_t i = 0; i < tmp.size(); ++i) tmp[i] = fp16_to_float(in_h[i]);
  } else if (d.dtype == DType::BF16) {
    const auto* in_b = reinterpret_cast<const std::uint16_t*>(raw.data());
    for (std::size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_float(in_b[i]);
  } else {
    throw std::runtime_error("Unsupported dtype for matrix: " + name);
  }

  if (target_dtype == DType::F16) {
    auto* out_h = t.data_as<std::uint16_t>();
    for (std::int64_t i = 0; i < in; ++i) {
      for (std::int64_t j = 0; j < out; ++j) {
        out_h[static_cast<std::size_t>(j * in + i)] = float_to_fp16(tmp[static_cast<std::size_t>(i * out + j)]);
      }
    }
  } else if (target_dtype == DType::F32) {
    auto* out_f = t.data_as<float>();
    for (std::int64_t i = 0; i < in; ++i) {
      for (std::int64_t j = 0; j < out; ++j) {
        out_f[static_cast<std::size_t>(j * in + i)] = tmp[static_cast<std::size_t>(i * out + j)];
      }
    }
  } else {
    throw std::runtime_error("Unsupported target dtype for matrix transpose");
  }
  return t;
}

}  // namespace moteur
