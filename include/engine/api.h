#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace moteur {

struct GenerationConfig {
  int n_predict = 64;
  int n_ctx = 1024;
  int n_threads = 0;
  float temp = 0.8f;
  int top_k = 40;
  float top_p = 0.9f;
  unsigned seed = 0;
};

struct ModelPaths {
  std::string model_path;
  std::string model_dir;
  std::string vocab_path;
  std::string merges_path;
  std::string tokenizer_model_path;  // SentencePiece: tokenizer.model (LLaMA/Mistral)
  std::string arch = "auto";         // auto|gpt2|llama|mistral
};

// Utilitaire haut niveau: charge modèle+tokenizer et génère du texte.
// Retourne le texte généré (sans le prompt initial).
std::string generate_text(const ModelPaths& paths, const std::string& prompt, const GenerationConfig& cfg);

}  // namespace moteur
