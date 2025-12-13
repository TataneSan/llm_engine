#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <engine/api.h>

namespace moteur {

struct Gpt2Config {
  int vocab_size = 0;
  int n_positions = 0;
  int n_ctx = 0;
  int n_embd = 0;
  int n_layer = 0;
  int n_head = 0;
};

Gpt2Config load_gpt2_config_json(const std::string& path);

std::string generate_text_gpt2(const ModelPaths& paths, const std::string& prompt, const GenerationConfig& cfg);

}  // namespace moteur
