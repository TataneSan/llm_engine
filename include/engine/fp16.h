#pragma once

#include <cstdint>

#if defined(__F16C__)
#include <immintrin.h>
#endif

namespace moteur {

inline std::uint16_t float_to_fp16(float f) {
#if defined(__F16C__)
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  return static_cast<std::uint16_t>(_cvtss_sh(f, 0));
#else
  // IEEE754 float -> half (round to nearest even)
  union {
    float f;
    std::uint32_t u;
  } v{f};
  std::uint32_t sign = (v.u >> 16) & 0x8000u;
  std::int32_t exp = static_cast<std::int32_t>((v.u >> 23) & 0xFFu) - 127;
  std::uint32_t mant = v.u & 0x7FFFFFu;
  if (exp == 128) {  // Inf/NaN
    if (mant == 0) return static_cast<std::uint16_t>(sign | 0x7C00u);
    return static_cast<std::uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
  }
  if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7C00u);  // overflow -> Inf
  if (exp >= -14) {
    std::uint32_t hexp = static_cast<std::uint32_t>(exp + 15);
    std::uint32_t hmant = mant >> 13;
    std::uint32_t round = mant & 0x1FFFu;
    // round to nearest even
    if (round > 0x1000u || (round == 0x1000u && (hmant & 1u))) {
      ++hmant;
      if (hmant == 0x400u) {
        hmant = 0;
        ++hexp;
        if (hexp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
      }
    }
    return static_cast<std::uint16_t>(sign | (hexp << 10) | (hmant & 0x3FFu));
  }
  // subnormal/zero
  if (exp < -24) return static_cast<std::uint16_t>(sign);
  mant |= 0x800000u;
  std::uint32_t shift = static_cast<std::uint32_t>(-exp - 14);
  std::uint32_t hmant = mant >> (13 + shift);
  std::uint32_t round = mant >> (shift) & 0x1FFFu;
  if (round > 0x1000u || (round == 0x1000u && (hmant & 1u))) ++hmant;
  return static_cast<std::uint16_t>(sign | (hmant & 0x3FFu));
#endif
}

inline float fp16_to_float(std::uint16_t h) {
#if defined(__F16C__)
  return _cvtsh_ss(h);
#else
  std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  std::uint32_t exp = (h >> 10) & 0x1Fu;
  std::uint32_t mant = h & 0x3FFu;
  std::uint32_t out = 0;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      // subnormal
      exp = 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      exp = exp + (127 - 15);
      out = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    exp = exp + (127 - 15);
    out = sign | (exp << 23) | (mant << 13);
  }
  union {
    std::uint32_t u;
    float f;
  } v{out};
  return v.f;
#endif
}

}  // namespace moteur
