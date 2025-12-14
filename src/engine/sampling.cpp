#include <engine/sampling.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace moteur {

int sample_top_k_top_p(const std::vector<std::pair<int, float>>& candidates, const SamplingConfig& cfg,
                       std::mt19937& rng) {
  if (candidates.empty()) throw std::runtime_error("No candidates to sample from");

  // Greedy if temp<=0
  if (cfg.temp <= 0.0f || cfg.top_k <= 1) {
    auto best = std::max_element(candidates.begin(), candidates.end(),
                                 [](const auto& a, const auto& b) { return a.second < b.second; });
    return best->first;
  }

  std::vector<std::pair<int, float>> c = candidates;
  for (auto& it : c) it.second /= cfg.temp;

  float max_logit = c[0].second;
  for (const auto& it : c) max_logit = std::max(max_logit, it.second);
  std::vector<std::pair<int, float>> probs;
  probs.reserve(c.size());
  float sum = 0.0f;
  for (const auto& it : c) {
    float p = std::exp(it.second - max_logit);
    probs.emplace_back(it.first, p);
    sum += p;
  }
  if (sum <= 0.0f) {
    auto best = std::max_element(candidates.begin(), candidates.end(),
                                 [](const auto& a, const auto& b) { return a.second < b.second; });
    return best->first;
  }
  for (auto& it : probs) it.second /= sum;

  // Top-p filtering on already top-k set.
  if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
    std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    float cum = 0.0f;
    std::size_t cut = probs.size();
    for (std::size_t i = 0; i < probs.size(); ++i) {
      cum += probs[i].second;
      if (cum >= cfg.top_p) {
        cut = i + 1;
        break;
      }
    }
    probs.resize(std::max<std::size_t>(1, cut));
    float renorm = 0.0f;
    for (const auto& it : probs) renorm += it.second;
    for (auto& it : probs) it.second /= renorm;
  }

  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  float r = dist(rng);
  float cum = 0.0f;
  for (const auto& it : probs) {
    cum += it.second;
    if (r <= cum) return it.first;
  }
  return probs.back().first;
}

}  // namespace moteur

