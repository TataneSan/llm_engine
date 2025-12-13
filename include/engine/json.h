#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace moteur {

class Json {
 public:
  using Array = std::vector<Json>;
  using Object = std::unordered_map<std::string, Json>;
  using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

  Json() : value_(nullptr) {}
  Json(std::nullptr_t) : value_(nullptr) {}
  Json(bool v) : value_(v) {}
  Json(double v) : value_(v) {}
  Json(std::string v) : value_(std::move(v)) {}
  Json(Array v) : value_(std::move(v)) {}
  Json(Object v) : value_(std::move(v)) {}

  bool is_null() const;
  bool is_bool() const;
  bool is_number() const;
  bool is_string() const;
  bool is_array() const;
  bool is_object() const;

  const bool& as_bool() const;
  double as_number() const;
  const std::string& as_string() const;
  const Array& as_array() const;
  const Object& as_object() const;

  const Json* find(const std::string& key) const;

 private:
  Storage value_;
};

struct JsonParseError {
  std::string message;
  std::size_t offset = 0;
};

// Parse une chaîne JSON (subset complet: objets/arrays/nombres/strings/true/false/null).
// Lève std::runtime_error en cas d'erreur (message inclut l'offset).
Json parse_json(std::string_view input);

}  // namespace moteur
