#include <engine/matvec.h>

#include <engine/fp16.h>
#include <engine/thread_pool.h>

#include <algorithm>
#include <cmath>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace moteur {
namespace {

#if defined(__AVX2__) && defined(__F16C__)
inline float dot_f32_f16_avx2(const float* a, const std::uint16_t* b, int n) {
  __m256 acc = _mm256_setzero_ps();
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    __m128i hb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
    __m256 vb = _mm256_cvtph_ps(hb);
    acc = _mm256_fmadd_ps(va, vb, acc);
  }
  __m128 sum128 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  sum128 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
  sum128 = _mm_add_ss(sum128, _mm_shuffle_ps(sum128, sum128, 0x55));
  float sum = _mm_cvtss_f32(sum128);
  for (; i < n; ++i) sum += a[i] * fp16_to_float(b[i]);
  return sum;
}
#endif

}  // namespace

float dot_f32_f16(const float* a, const std::uint16_t* b, int n) {
#if defined(__AVX2__) && defined(__F16C__)
  return dot_f32_f16_avx2(a, b, n);
#else
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) sum += a[i] * fp16_to_float(b[i]);
  return sum;
#endif
}

void axpy_f16_to_f32(float a, const std::uint16_t* x, float* y, int n) {
  for (int i = 0; i < n; ++i) y[i] += a * fp16_to_float(x[i]);
}

void matvec_f16_f32(const std::uint16_t* w, const float* x, float* y, int out, int in, const float* bias,
                    ThreadPool* tp) {
  auto work = [&](std::size_t s, std::size_t e) {
    for (std::size_t r = s; r < e; ++r) {
      const std::uint16_t* row = w + r * static_cast<std::size_t>(in);
      float sum = dot_f32_f16(x, row, in);
      if (bias) sum += bias[r];
      y[r] = sum;
    }
  };
  if (tp) {
    tp->parallel_for(static_cast<std::size_t>(out), 16, work);
  } else {
    work(0, static_cast<std::size_t>(out));
  }
}

void layernorm_f32(float* y, const float* x, const float* w, const float* b, int n, float eps) {
  float mean = 0.0f;
  for (int i = 0; i < n; ++i) mean += x[i];
  mean /= static_cast<float>(n);
  float var = 0.0f;
  for (int i = 0; i < n; ++i) {
    float d = x[i] - mean;
    var += d * d;
  }
  var /= static_cast<float>(n);
  float inv = 1.0f / std::sqrt(var + eps);
  for (int i = 0; i < n; ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

void gelu_f32_inplace(float* x, int n) {
  // tanh approximation (Hendrycks/Gimpel).
  constexpr float k0 = 0.7978845608f;   // sqrt(2/pi)
  constexpr float k1 = 0.044715f;
  for (int i = 0; i < n; ++i) {
    float v = x[i];
    float u = k0 * (v + k1 * v * v * v);
    x[i] = 0.5f * v * (1.0f + std::tanh(u));
  }
}

}  // namespace moteur
