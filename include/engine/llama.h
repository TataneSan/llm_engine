#pragma once

#include <string>

#include <engine/api.h>

namespace moteur {

std::string generate_text_llama(const ModelPaths& paths, const std::string& prompt, const GenerationConfig& cfg);

}  // namespace moteur

