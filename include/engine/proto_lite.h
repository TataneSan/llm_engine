#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace moteur {

struct ProtoCursor {
  const std::uint8_t* p = nullptr;
  const std::uint8_t* end = nullptr;
};

ProtoCursor proto_cursor(std::string_view bytes);

bool proto_read_tag(ProtoCursor& c, std::uint32_t& field_number, std::uint32_t& wire_type);
std::uint64_t proto_read_varint(ProtoCursor& c);
std::string_view proto_read_bytes(ProtoCursor& c);
std::uint32_t proto_read_fixed32(ProtoCursor& c);

void proto_skip_field(ProtoCursor& c, std::uint32_t wire_type);

}  // namespace moteur

