#include <engine/api.h>

#include <engine/gpt2.h>
#include <engine/llama.h>
#include <engine/json.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace moteur {
namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string detect_arch_from_config_json(const ModelPaths& paths) {
  namespace fs = std::filesystem;
  std::string cfg_path;
  if (!paths.model_dir.empty()) {
    cfg_path = (fs::path(paths.model_dir) / "config.json").string();
  } else if (!paths.model_path.empty()) {
    cfg_path = (fs::path(paths.model_path).parent_path() / "config.json").string();
  }
  if (cfg_path.empty() || !fs::exists(cfg_path)) return "auto";
  Json j = parse_json(read_file(cfg_path));
  if (!j.is_object()) return "auto";
  const Json* mt = j.find("model_type");
  if (mt && mt->is_string()) return mt->as_string();
  return "auto";
}

}  // namespace

std::string generate_text(const ModelPaths& paths, const std::string& prompt, const GenerationConfig& cfg) {
  std::string arch = paths.arch;
  if (arch == "auto") arch = detect_arch_from_config_json(paths);
  if (arch == "auto") {
    if (!paths.tokenizer_model_path.empty()) arch = "llama";
    else arch = "gpt2";
  }

  if (arch == "gpt2") {
    if (paths.vocab_path.empty() || paths.merges_path.empty())
      throw std::runtime_error("GPT-2 requires --vocab and --merges");
    return generate_text_gpt2(paths, prompt, cfg);
  }

  if (arch == "llama" || arch == "mistral") {
    if (paths.tokenizer_model_path.empty()) throw std::runtime_error("LLaMA/Mistral requires --tokenizer-model");
    return generate_text_llama(paths, prompt, cfg);
  }

  throw std::runtime_error("Unknown --arch: " + paths.arch);
}

}  // namespace moteur

