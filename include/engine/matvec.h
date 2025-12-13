#pragma once

#include <cstddef>
#include <cstdint>

namespace moteur {

class ThreadPool;

// W: [out,in] fp16 row-major, x: [in] f32 -> y: [out] f32
void matvec_f16_f32(const std::uint16_t* w, const float* x, float* y, int out, int in, const float* bias,
                    ThreadPool* tp);

float dot_f32_f16(const float* a, const std::uint16_t* b, int n);
void axpy_f16_to_f32(float a, const std::uint16_t* x, float* y, int n);

void layernorm_f32(float* y, const float* x, const float* w, const float* b, int n, float eps);
void gelu_f32_inplace(float* x, int n);

}  // namespace moteur

