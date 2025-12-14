#include <engine/proto_lite.h>

#include <cstring>
#include <stdexcept>

namespace moteur {
namespace {

[[noreturn]] void fail(const char* msg) { throw std::runtime_error(msg); }

}  // namespace

ProtoCursor proto_cursor(std::string_view bytes) {
  ProtoCursor c;
  c.p = reinterpret_cast<const std::uint8_t*>(bytes.data());
  c.end = c.p + bytes.size();
  return c;
}

std::uint64_t proto_read_varint(ProtoCursor& c) {
  std::uint64_t out = 0;
  int shift = 0;
  while (true) {
    if (c.p >= c.end) fail("proto varint overflow");
    std::uint8_t b = *c.p++;
    out |= static_cast<std::uint64_t>(b & 0x7Fu) << shift;
    if ((b & 0x80u) == 0) return out;
    shift += 7;
    if (shift > 63) fail("proto varint too large");
  }
}

std::uint32_t proto_read_fixed32(ProtoCursor& c) {
  if (c.end - c.p < 4) fail("proto fixed32 OOB");
  std::uint32_t v = 0;
  std::memcpy(&v, c.p, 4);
  c.p += 4;
  return v;
}

std::string_view proto_read_bytes(ProtoCursor& c) {
  std::uint64_t n = proto_read_varint(c);
  if (n > static_cast<std::uint64_t>(c.end - c.p)) fail("proto bytes OOB");
  const char* s = reinterpret_cast<const char*>(c.p);
  c.p += static_cast<std::size_t>(n);
  return std::string_view(s, static_cast<std::size_t>(n));
}

bool proto_read_tag(ProtoCursor& c, std::uint32_t& field_number, std::uint32_t& wire_type) {
  if (c.p >= c.end) return false;
  std::uint64_t tag = proto_read_varint(c);
  wire_type = static_cast<std::uint32_t>(tag & 0x7u);
  field_number = static_cast<std::uint32_t>(tag >> 3);
  if (field_number == 0) fail("proto invalid field number");
  return true;
}

void proto_skip_field(ProtoCursor& c, std::uint32_t wire_type) {
  switch (wire_type) {
    case 0:  // varint
      (void)proto_read_varint(c);
      return;
    case 1:  // 64-bit
      if (c.end - c.p < 8) fail("proto fixed64 OOB");
      c.p += 8;
      return;
    case 2: {  // len
      (void)proto_read_bytes(c);
      return;
    }
    case 5:  // 32-bit
      (void)proto_read_fixed32(c);
      return;
    default:
      fail("proto unsupported wire type");
  }
}

}  // namespace moteur

