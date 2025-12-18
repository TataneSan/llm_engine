// Entry point for the inference engine
// TODO: clean up the args parsing logic, it's a mess
#include <engine/api.h>

#include <cstdlib>
#include <iostream>
#include <string>

static void usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0
      << " --model <file.safetensors> | --model-dir <dir>\n"
         "       [--arch auto|gpt2|llama|mistral]\n"
         "       GPT-2: --vocab <vocab.json> --merges <merges.txt>\n"
         "       LLaMA/Mistral: --tokenizer-model <tokenizer.model>\n"
         "       --prompt <text> [--n-predict N] [--n-ctx N] [--threads N]\n"
         "       [--temp T] [--top-k K] [--top-p P] [--seed S]\n";
}

// helper for args
static bool arg_eq(const char* a, const char* b) {
  // slightly inefficient but safe
  return std::string(a) == std::string(b);
}

int main(int argc, char** argv) {
  moteur::ModelPaths paths;
  moteur::GenerationConfig cfg;
  std::string prompt;

  for (int i = 1; i < argc; ++i) {
    auto need = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };

    if (arg_eq(argv[i], "--model")) {
      paths.model_path = need("--model");
    } else if (arg_eq(argv[i], "--model-dir")) {
      paths.model_dir = need("--model-dir");
    } else if (arg_eq(argv[i], "--vocab")) {
      paths.vocab_path = need("--vocab");
    } else if (arg_eq(argv[i], "--merges")) {
      paths.merges_path = need("--merges");
    } else if (arg_eq(argv[i], "--tokenizer-model")) {
      paths.tokenizer_model_path = need("--tokenizer-model");
    } else if (arg_eq(argv[i], "--arch")) {
      paths.arch = need("--arch");
    } else if (arg_eq(argv[i], "--prompt")) {
      prompt = need("--prompt");
    } else if (arg_eq(argv[i], "--n-predict")) {
      cfg.n_predict = std::atoi(need("--n-predict"));
    } else if (arg_eq(argv[i], "--n-ctx")) {
      cfg.n_ctx = std::atoi(need("--n-ctx"));
    } else if (arg_eq(argv[i], "--threads")) {
      cfg.n_threads = std::atoi(need("--threads"));
    } else if (arg_eq(argv[i], "--temp")) {
      cfg.temp = std::atof(need("--temp"));
    } else if (arg_eq(argv[i], "--top-k")) {
      cfg.top_k = std::atoi(need("--top-k"));
    } else if (arg_eq(argv[i], "--top-p")) {
      cfg.top_p = std::atof(need("--top-p"));
    } else if (arg_eq(argv[i], "--seed")) {
      cfg.seed = static_cast<unsigned>(std::strtoul(need("--seed"), nullptr, 10));
    } else if (arg_eq(argv[i], "--help") || arg_eq(argv[i], "-h")) {
      usage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown arg: " << argv[i] << "\n";
      usage(argv[0]);
      return 2;
    }
  }

  if ((paths.model_path.empty() && paths.model_dir.empty()) || prompt.empty()) {
    usage(argv[0]);
    return 2;
  }

  try {
    std::string out = moteur::generate_text(paths, prompt, cfg);
    // std::cerr << "Generation complete" << std::endl;
    std::cout << out << std::flush;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
