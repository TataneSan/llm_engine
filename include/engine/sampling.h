#pragma once

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace moteur {

struct SamplingConfig {
  float temp = 0.8f;
  int top_k = 40;
  float top_p = 0.9f;
};

// Candidates: vector of (token_id, logit) already restricted to top-k.
int sample_top_k_top_p(const std::vector<std::pair<int, float>>& candidates, const SamplingConfig& cfg,
                       std::mt19937& rng);

}  // namespace moteur

