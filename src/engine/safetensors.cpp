#include <engine/safetensors.h>

#include <engine/json.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <stdexcept>

namespace moteur {
namespace {

std::uint64_t read_u64_le(const std::uint8_t* p) {
  std::uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
  return v;
}

DType parse_dtype(const std::string& s) {
  if (s == "F16") return DType::F16;
  if (s == "BF16") return DType::BF16;
  if (s == "F32") return DType::F32;
  if (s == "I64") return DType::I64;
  if (s == "U8") return DType::U8;
  return DType::UNKNOWN;
}

std::size_t dtype_nbytes(DType t) {
  switch (t) {
    case DType::F16:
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

SafeTensorsFile::SafeTensorsFile(const std::string& path) : file_(path) {
  if (file_.size() < 16) throw std::runtime_error("Invalid safetensors file (too small): " + path);

  const auto* base = file_.data();
  std::uint64_t header_len = read_u64_le(base);
  std::size_t header_off = 8;
  if (header_off + header_len > file_.size()) {
    throw std::runtime_error("Invalid safetensors header length: " + path);
  }

  std::string_view header(reinterpret_cast<const char*>(base + header_off), static_cast<std::size_t>(header_len));
  Json root = parse_json(header);
  if (!root.is_object()) throw std::runtime_error("safetensors header must be an object: " + path);

  const auto& obj = root.as_object();
  for (const auto& [name, jdesc] : obj) {
    if (name == "__metadata__") continue;
    if (!jdesc.is_object()) throw std::runtime_error("Invalid tensor desc for: " + name);
    const Json* jdtype = jdesc.find("dtype");
    const Json* jshape = jdesc.find("shape");
    const Json* joff = jdesc.find("data_offsets");
    if (!jdtype || !jdtype->is_string() || !jshape || !jshape->is_array() || !joff || !joff->is_array()) {
      throw std::runtime_error("Missing fields in tensor desc: " + name);
    }
    TensorDesc td;
    td.dtype = parse_dtype(jdtype->as_string());
    if (td.dtype == DType::UNKNOWN) throw std::runtime_error("Unsupported dtype for " + name + ": " + jdtype->as_string());
    for (const auto& dim : jshape->as_array()) {
      if (!dim.is_number()) throw std::runtime_error("Non-numeric shape for: " + name);
      td.shape.push_back(static_cast<std::int64_t>(dim.as_number()));
    }
    const auto& offs = joff->as_array();
    if (offs.size() != 2 || !offs[0].is_number() || !offs[1].is_number())
      throw std::runtime_error("Invalid data_offsets for: " + name);

    std::size_t data_section = header_off + static_cast<std::size_t>(header_len);
    td.data_begin = data_section + static_cast<std::size_t>(offs[0].as_number());
    td.data_end = data_section + static_cast<std::size_t>(offs[1].as_number());
    if (td.data_end < td.data_begin || td.data_end > file_.size()) {
      throw std::runtime_error("Invalid offsets for: " + name);
    }

    // Sanity: size matches shape * dtype bytes (best-effort).
    std::size_t count = 1;
    for (auto d : td.shape) {
      if (d <= 0) throw std::runtime_error("Invalid dim for: " + name);
      count *= static_cast<std::size_t>(d);
    }
    std::size_t expected = count * dtype_nbytes(td.dtype);
    std::size_t actual = td.data_end - td.data_begin;
    if (expected != actual) {
      // Certains fichiers peuvent inclure padding; on tolère si >= attendu.
      if (actual < expected) throw std::runtime_error("Tensor size mismatch for: " + name);
    }

    tensors_.emplace(name, std::move(td));
  }

  if (tensors_.empty()) throw std::runtime_error("No tensors found in: " + path);
}

const TensorDesc& SafeTensorsFile::desc(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("Tensor not found: " + name);
  return it->second;
}

std::string_view SafeTensorsFile::raw_bytes(const std::string& name) const {
  const TensorDesc& d = desc(name);
  return std::string_view(reinterpret_cast<const char*>(file_.data() + d.data_begin), d.data_end - d.data_begin);
}

std::vector<std::string> list_safetensors_in_dir(const std::string& dir) {
  namespace fs = std::filesystem;
  std::vector<std::string> out;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    auto p = e.path();
    if (p.extension() == ".safetensors") out.push_back(p.string());
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace moteur
