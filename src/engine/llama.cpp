#include <engine/llama.h>

#include <engine/fp16.h>
#include <engine/json.h>
#include <engine/matvec.h>
#include <engine/safetensors.h>
#include <engine/sampling.h>
#include <engine/tensor.h>
#include <engine/thread_pool.h>
#include <engine/tokenizer_sentencepiece.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace moteur {
namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct LlamaConfig {
  std::string model_type;  // "llama" / "mistral"
  int vocab_size = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int max_position_embeddings = 0;
  int sliding_window = 0;  // mistral
  float rms_norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
};

int as_int(const Json& j, const char* key, int def = 0) {
  const Json* v = j.find(key);
  if (!v || !v->is_number()) return def;
  return static_cast<int>(v->as_number());
}

float as_float(const Json& j, const char* key, float def = 0.0f) {
  const Json* v = j.find(key);
  if (!v || !v->is_number()) return def;
  return static_cast<float>(v->as_number());
}

std::string as_str(const Json& j, const char* key, std::string def = {}) {
  const Json* v = j.find(key);
  if (!v || !v->is_string()) return def;
  return v->as_string();
}

LlamaConfig load_llama_config_json(const std::string& path) {
  Json j = parse_json(read_file(path));
  if (!j.is_object()) throw std::runtime_error("config.json must be an object");

  LlamaConfig c;
  c.model_type = as_str(j, "model_type", "");
  c.vocab_size = as_int(j, "vocab_size", 0);
  c.hidden_size = as_int(j, "hidden_size", 0);
  c.intermediate_size = as_int(j, "intermediate_size", 0);
  c.num_hidden_layers = as_int(j, "num_hidden_layers", 0);
  c.num_attention_heads = as_int(j, "num_attention_heads", 0);
  c.num_key_value_heads = as_int(j, "num_key_value_heads", 0);
  c.max_position_embeddings = as_int(j, "max_position_embeddings", 0);
  c.rms_norm_eps = as_float(j, "rms_norm_eps", 1e-5f);
  c.rope_theta = as_float(j, "rope_theta", 10000.0f);
  c.sliding_window = as_int(j, "sliding_window", 0);

  if (c.num_key_value_heads == 0) c.num_key_value_heads = c.num_attention_heads;
  return c;
}

Tensor load_tensor_any(const std::vector<SafeTensorsFile>& shards, const std::string& name, DType dtype) {
  for (const auto& s : shards) {
    if (s.tensors().find(name) == s.tensors().end()) continue;
    return tensor_from_safetensors(s, name, dtype);
  }
  throw std::runtime_error("Missing tensor: " + name);
}

struct LayerWeights {
  Tensor rms_att;      // [hidden] f32
  Tensor wq;           // [hidden, hidden] f16
  Tensor wk;           // [kv*hd, hidden] f16
  Tensor wv;           // [kv*hd, hidden] f16
  Tensor wo;           // [hidden, hidden] f16
  Tensor rms_ffn;      // [hidden] f32
  Tensor w_gate;       // [intermediate, hidden] f16
  Tensor w_up;         // [intermediate, hidden] f16
  Tensor w_down;       // [hidden, intermediate] f16
};

struct LlamaWeights {
  LlamaConfig cfg;
  Tensor embed;        // [vocab, hidden] f16
  Tensor norm;         // [hidden] f32
  Tensor lm_head;      // [vocab, hidden] f16 (optional)
  std::vector<LayerWeights> layers;
};

struct KVCache {
  int n_layer = 0;
  int n_ctx = 0;
  int n_kv_heads = 0;
  int head_dim = 0;
  std::vector<std::uint16_t> k;  // [layer, t, kv, hd]
  std::vector<std::uint16_t> v;

  KVCache() = default;
  KVCache(int nl, int nc, int nkv, int hd) : n_layer(nl), n_ctx(nc), n_kv_heads(nkv), head_dim(hd) {
    std::size_t n = static_cast<std::size_t>(nl) * nc * nkv * hd;
    k.resize(n);
    v.resize(n);
  }

  std::uint16_t* k_ptr(int layer, int t, int kv) {
    return k.data() + (((static_cast<std::size_t>(layer) * n_ctx + t) * n_kv_heads + kv) * head_dim);
  }
  std::uint16_t* v_ptr(int layer, int t, int kv) {
    return v.data() + (((static_cast<std::size_t>(layer) * n_ctx + t) * n_kv_heads + kv) * head_dim);
  }
  const std::uint16_t* k_ptr(int layer, int t, int kv) const {
    return k.data() + (((static_cast<std::size_t>(layer) * n_ctx + t) * n_kv_heads + kv) * head_dim);
  }
  const std::uint16_t* v_ptr(int layer, int t, int kv) const {
    return v.data() + (((static_cast<std::size_t>(layer) * n_ctx + t) * n_kv_heads + kv) * head_dim);
  }
};

void rmsnorm(float* y, const float* x, const float* w, int n, float eps) {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x * sigmoid(x); }

struct RopeCache {
  int n_ctx = 0;
  int head_dim = 0;
  float theta = 10000.0f;
  std::vector<float> cos;
  std::vector<float> sin;

  RopeCache() = default;
  RopeCache(int nc, int hd, float th) : n_ctx(nc), head_dim(hd), theta(th) {
    int half = hd / 2;
    cos.resize(static_cast<std::size_t>(nc) * half);
    sin.resize(static_cast<std::size_t>(nc) * half);

    for (int pos = 0; pos < nc; ++pos) {
      for (int i = 0; i < half; ++i) {
        float inv_freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(hd));
        float ang = static_cast<float>(pos) * inv_freq;
        cos[static_cast<std::size_t>(pos) * half + i] = std::cos(ang);
        sin[static_cast<std::size_t>(pos) * half + i] = std::sin(ang);
      }
    }
  }

  void apply(float* x, int pos) const {
    int half = head_dim / 2;
    const float* c = cos.data() + static_cast<std::size_t>(pos) * half;
    const float* s = sin.data() + static_cast<std::size_t>(pos) * half;
    for (int i = 0; i < half; ++i) {
      float x0 = x[2 * i];
      float x1 = x[2 * i + 1];
      x[2 * i] = x0 * c[i] - x1 * s[i];
      x[2 * i + 1] = x0 * s[i] + x1 * c[i];
    }
  }
};

class LlamaModel {
 public:
  LlamaModel(LlamaWeights w, int n_ctx_runtime, int n_threads)
      : w_(std::move(w)),
        n_ctx_(std::min(n_ctx_runtime, w_.cfg.max_position_embeddings)),
        tp_(n_threads <= 1 ? 0 : n_threads),
        head_dim_(w_.cfg.hidden_size / w_.cfg.num_attention_heads),
        cache_(w_.cfg.num_hidden_layers, n_ctx_, w_.cfg.num_key_value_heads, head_dim_),
        rope_(n_ctx_, head_dim_, w_.cfg.rope_theta) {
    if (w_.cfg.hidden_size % w_.cfg.num_attention_heads != 0) throw std::runtime_error("hidden_size % n_heads != 0");
    if (w_.cfg.num_key_value_heads <= 0) throw std::runtime_error("num_key_value_heads must be > 0");

    int h = w_.cfg.hidden_size;
    int nh = w_.cfg.num_attention_heads;
    int nkv = w_.cfg.num_key_value_heads;
    int qdim = nh * head_dim_;
    int kvdim = nkv * head_dim_;
    x_.resize(static_cast<std::size_t>(h));
    x_norm_.resize(static_cast<std::size_t>(h));
    q_.resize(static_cast<std::size_t>(qdim));
    k_.resize(static_cast<std::size_t>(kvdim));
    v_.resize(static_cast<std::size_t>(kvdim));
    attn_out_.resize(static_cast<std::size_t>(h));
    proj_.resize(static_cast<std::size_t>(h));
    ffn_in_.resize(static_cast<std::size_t>(h));
    ffn_gate_.resize(static_cast<std::size_t>(w_.cfg.intermediate_size));
    ffn_up_.resize(static_cast<std::size_t>(w_.cfg.intermediate_size));
    ffn_act_.resize(static_cast<std::size_t>(w_.cfg.intermediate_size));
    scores_.resize(static_cast<std::size_t>(n_ctx_));
    probs_.resize(static_cast<std::size_t>(n_ctx_));
  }

  int n_ctx() const { return n_ctx_; }
  void reset() { pos_ = 0; }

  const float* forward_token(int token_id) {
    if (pos_ >= n_ctx_) throw std::runtime_error("Context window exceeded (n_ctx)");
    embed(token_id, x_.data());

    int h = w_.cfg.hidden_size;
    int nh = w_.cfg.num_attention_heads;
    int nkv = w_.cfg.num_key_value_heads;

    for (int l = 0; l < w_.cfg.num_hidden_layers; ++l) {
      const auto& L = w_.layers[static_cast<std::size_t>(l)];

      rmsnorm(x_norm_.data(), x_.data(), L.rms_att.data_as<float>(), h, w_.cfg.rms_norm_eps);
      // q/k/v projections
      matvec_f16_f32(L.wq.data_as<std::uint16_t>(), x_norm_.data(), q_.data(), nh * head_dim_, h, nullptr, tp_ptr());
      matvec_f16_f32(L.wk.data_as<std::uint16_t>(), x_norm_.data(), k_.data(), nkv * head_dim_, h, nullptr, tp_ptr());
      matvec_f16_f32(L.wv.data_as<std::uint16_t>(), x_norm_.data(), v_.data(), nkv * head_dim_, h, nullptr, tp_ptr());

      // RoPE on q,k
      for (int head = 0; head < nh; ++head) rope_.apply(q_.data() + head * head_dim_, pos_);
      for (int kv = 0; kv < nkv; ++kv) rope_.apply(k_.data() + kv * head_dim_, pos_);

      // Store KV (fp16)
      for (int kv = 0; kv < nkv; ++kv) {
        auto* kout = cache_.k_ptr(l, pos_, kv);
        auto* vout = cache_.v_ptr(l, pos_, kv);
        const float* kin = k_.data() + kv * head_dim_;
        const float* vin = v_.data() + kv * head_dim_;
        for (int i = 0; i < head_dim_; ++i) {
          kout[i] = float_to_fp16(kin[i]);
          vout[i] = float_to_fp16(vin[i]);
        }
      }

      attention(l, attn_out_.data());
      matvec_f16_f32(L.wo.data_as<std::uint16_t>(), attn_out_.data(), proj_.data(), h, h, nullptr, tp_ptr());
      for (int i = 0; i < h; ++i) x_[static_cast<std::size_t>(i)] += proj_[static_cast<std::size_t>(i)];

      rmsnorm(ffn_in_.data(), x_.data(), L.rms_ffn.data_as<float>(), h, w_.cfg.rms_norm_eps);
      matvec_f16_f32(L.w_gate.data_as<std::uint16_t>(), ffn_in_.data(), ffn_gate_.data(), w_.cfg.intermediate_size, h, nullptr,
                     tp_ptr());
      matvec_f16_f32(L.w_up.data_as<std::uint16_t>(), ffn_in_.data(), ffn_up_.data(), w_.cfg.intermediate_size, h, nullptr, tp_ptr());
      for (int i = 0; i < w_.cfg.intermediate_size; ++i) {
        ffn_act_[static_cast<std::size_t>(i)] = silu(ffn_gate_[static_cast<std::size_t>(i)]) * ffn_up_[static_cast<std::size_t>(i)];
      }
      matvec_f16_f32(L.w_down.data_as<std::uint16_t>(), ffn_act_.data(), proj_.data(), h, w_.cfg.intermediate_size, nullptr, tp_ptr());
      for (int i = 0; i < h; ++i) x_[static_cast<std::size_t>(i)] += proj_[static_cast<std::size_t>(i)];
    }

    // final norm (in-place)
    rmsnorm(x_.data(), x_.data(), w_.norm.data_as<float>(), w_.cfg.hidden_size, w_.cfg.rms_norm_eps);
    ++pos_;
    return x_.data();
  }

  std::vector<std::pair<int, float>> topk_logits(const float* hidden, int k) {
    int vocab = w_.cfg.vocab_size;
    int h = w_.cfg.hidden_size;
    const std::uint16_t* wv = (w_.lm_head.data() ? w_.lm_head.data_as<std::uint16_t>() : w_.embed.data_as<std::uint16_t>());
    k = std::max(1, k);

    struct Cand {
      int id;
      float logit;
    };

    if (tp_.size() <= 0) {
      std::vector<Cand> heap;
      heap.reserve(static_cast<std::size_t>(k));
      for (int id = 0; id < vocab; ++id) {
        const std::uint16_t* row = wv + static_cast<std::size_t>(id) * h;
        float logit = dot_f32_f16(hidden, row, h);
        if (static_cast<int>(heap.size()) < k) {
          heap.push_back({id, logit});
          std::push_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
        } else if (logit > heap.front().logit) {
          std::pop_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
          heap.back() = {id, logit};
          std::push_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
        }
      }
      std::sort(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
      std::vector<std::pair<int, float>> out;
      out.reserve(heap.size());
      for (const auto& c : heap) out.emplace_back(c.id, c.logit);
      return out;
    }

    constexpr std::size_t grain = 128;
    std::size_t n_chunks = (static_cast<std::size_t>(vocab) + grain - 1) / grain;
    std::vector<std::vector<Cand>> locals(n_chunks);
    auto parallel_body = [&](std::size_t s, std::size_t e) {
      std::size_t chunk_id = s / grain;
      std::vector<Cand> heap;
      heap.reserve(static_cast<std::size_t>(k));
      for (std::size_t id = s; id < e; ++id) {
        const std::uint16_t* row = wv + id * static_cast<std::size_t>(h);
        float logit = dot_f32_f16(hidden, row, h);
        if (static_cast<int>(heap.size()) < k) {
          heap.push_back({static_cast<int>(id), logit});
          std::push_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
        } else if (logit > heap.front().logit) {
          std::pop_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
          heap.back() = {static_cast<int>(id), logit};
          std::push_heap(heap.begin(), heap.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
        }
      }
      locals[chunk_id] = std::move(heap);
    };
    tp_.parallel_for(static_cast<std::size_t>(vocab), grain, parallel_body);

    std::vector<Cand> merged;
    for (auto& v : locals) merged.insert(merged.end(), v.begin(), v.end());
    if (static_cast<int>(merged.size()) > k) {
      std::nth_element(merged.begin(), merged.begin() + k, merged.end(),
                       [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
      merged.resize(static_cast<std::size_t>(k));
    }
    std::sort(merged.begin(), merged.end(), [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
    std::vector<std::pair<int, float>> out;
    out.reserve(merged.size());
    for (const auto& c : merged) out.emplace_back(c.id, c.logit);
    return out;
  }

 private:
  ThreadPool* tp_ptr() { return tp_.size() > 0 ? &tp_ : nullptr; }

  void embed(int token_id, float* out) const {
    int h = w_.cfg.hidden_size;
    if (token_id < 0 || token_id >= w_.cfg.vocab_size) throw std::runtime_error("token_id out of range");
    const auto* row = w_.embed.data_as<std::uint16_t>() + static_cast<std::size_t>(token_id) * h;
    for (int i = 0; i < h; ++i) out[i] = fp16_to_float(row[i]);
  }

  void attention(int layer, float* out) const {
    int h = w_.cfg.hidden_size;
    int nh = w_.cfg.num_attention_heads;
    int nkv = w_.cfg.num_key_value_heads;
    int tmax = pos_;
    int start = 0;
    if (w_.cfg.sliding_window > 0) start = std::max(0, tmax - w_.cfg.sliding_window + 1);
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    std::fill(out, out + h, 0.0f);
    for (int head = 0; head < nh; ++head) {
      int kv = head % nkv;
      const float* qh = q_.data() + head * head_dim_;
      float* oh = out + head * head_dim_;

      float max_s = -std::numeric_limits<float>::infinity();
      for (int t = start; t <= tmax; ++t) {
        const std::uint16_t* kh = cache_.k_ptr(layer, t, kv);
        float s = dot_f32_f16(qh, kh, head_dim_) * scale;
        scores_[static_cast<std::size_t>(t)] = s;
        max_s = std::max(max_s, s);
      }
      float sum = 0.0f;
      for (int t = start; t <= tmax; ++t) {
        float p = std::exp(scores_[static_cast<std::size_t>(t)] - max_s);
        probs_[static_cast<std::size_t>(t)] = p;
        sum += p;
      }
      float inv = 1.0f / sum;
      for (int t = start; t <= tmax; ++t) probs_[static_cast<std::size_t>(t)] *= inv;
      for (int t = start; t <= tmax; ++t) {
        const std::uint16_t* vh = cache_.v_ptr(layer, t, kv);
        axpy_f16_to_f32(probs_[static_cast<std::size_t>(t)], vh, oh, head_dim_);
      }
    }
  }

  LlamaWeights w_;
  int n_ctx_ = 0;
  ThreadPool tp_;
  int head_dim_ = 0;
  KVCache cache_;
  RopeCache rope_;
  int pos_ = 0;

  std::vector<float> x_;
  std::vector<float> x_norm_;
  std::vector<float> q_;
  std::vector<float> k_;
  std::vector<float> v_;
  std::vector<float> attn_out_;
  std::vector<float> proj_;
  std::vector<float> ffn_in_;
  std::vector<float> ffn_gate_;
  std::vector<float> ffn_up_;
  std::vector<float> ffn_act_;
  mutable std::vector<float> scores_;
  mutable std::vector<float> probs_;
};

LlamaWeights load_llama_weights(const ModelPaths& paths) {
  namespace fs = std::filesystem;
  std::vector<std::string> safetensor_paths;
  if (!paths.model_dir.empty()) {
    safetensor_paths = list_safetensors_in_dir(paths.model_dir);
    if (safetensor_paths.empty()) throw std::runtime_error("No .safetensors in model-dir");
  } else {
    safetensor_paths = {paths.model_path};
  }

  std::vector<SafeTensorsFile> shards;
  shards.reserve(safetensor_paths.size());
  for (const auto& p : safetensor_paths) shards.emplace_back(p);

  std::string cfg_path;
  if (!paths.model_dir.empty()) {
    cfg_path = (fs::path(paths.model_dir) / "config.json").string();
  } else {
    cfg_path = (fs::path(paths.model_path).parent_path() / "config.json").string();
  }
  if (!fs::exists(cfg_path)) throw std::runtime_error("Missing config.json next to model (required for LLaMA/Mistral)");

  LlamaWeights w;
  w.cfg = load_llama_config_json(cfg_path);
  if (w.cfg.hidden_size == 0 || w.cfg.num_hidden_layers == 0 || w.cfg.num_attention_heads == 0 ||
      w.cfg.max_position_embeddings == 0 || w.cfg.vocab_size == 0 || w.cfg.intermediate_size == 0) {
    throw std::runtime_error("config.json missing required LLaMA fields");
  }

  w.embed = load_tensor_any(shards, "model.embed_tokens.weight", DType::F16);
  w.norm = load_tensor_any(shards, "model.norm.weight", DType::F32);
  try {
    w.lm_head = load_tensor_any(shards, "lm_head.weight", DType::F16);
  } catch (...) {
    // tied
  }

  w.layers.resize(static_cast<std::size_t>(w.cfg.num_hidden_layers));
  for (int i = 0; i < w.cfg.num_hidden_layers; ++i) {
    auto& L = w.layers[static_cast<std::size_t>(i)];
    std::string p = "model.layers." + std::to_string(i) + ".";
    L.rms_att = load_tensor_any(shards, p + "input_layernorm.weight", DType::F32);
    L.wq = load_tensor_any(shards, p + "self_attn.q_proj.weight", DType::F16);
    L.wk = load_tensor_any(shards, p + "self_attn.k_proj.weight", DType::F16);
    L.wv = load_tensor_any(shards, p + "self_attn.v_proj.weight", DType::F16);
    L.wo = load_tensor_any(shards, p + "self_attn.o_proj.weight", DType::F16);
    L.rms_ffn = load_tensor_any(shards, p + "post_attention_layernorm.weight", DType::F32);
    L.w_gate = load_tensor_any(shards, p + "mlp.gate_proj.weight", DType::F16);
    L.w_up = load_tensor_any(shards, p + "mlp.up_proj.weight", DType::F16);
    L.w_down = load_tensor_any(shards, p + "mlp.down_proj.weight", DType::F16);
  }

  return w;
}

}  // namespace

std::string generate_text_llama(const ModelPaths& paths, const std::string& prompt, const GenerationConfig& cfg) {
  if (paths.tokenizer_model_path.empty()) throw std::runtime_error("Missing --tokenizer-model for LLaMA/Mistral");

  SentencePieceTokenizer tok(paths.tokenizer_model_path);
  LlamaWeights w = load_llama_weights(paths);

  int n_threads = cfg.n_threads > 0 ? cfg.n_threads : static_cast<int>(std::thread::hardware_concurrency());
  if (n_threads <= 0) n_threads = 1;
  LlamaModel model(std::move(w), cfg.n_ctx, n_threads);

  std::vector<int> ids = tok.encode(prompt, /*add_bos=*/true);
  if (ids.empty()) ids.push_back(tok.unk_id());
  if (static_cast<int>(ids.size()) >= model.n_ctx()) {
    ids.erase(ids.begin(), ids.begin() + (static_cast<int>(ids.size()) - model.n_ctx() + 1));
  }

  model.reset();
  const float* hidden = nullptr;
  for (int id : ids) hidden = model.forward_token(id);

  std::mt19937 rng(cfg.seed ? cfg.seed : std::random_device{}());
  SamplingConfig scfg{cfg.temp, cfg.top_k, cfg.top_p};

  std::vector<int> generated;
  generated.reserve(static_cast<std::size_t>(cfg.n_predict));
  for (int step = 0; step < cfg.n_predict; ++step) {
    auto topk = model.topk_logits(hidden, cfg.top_k);
    int next = sample_top_k_top_p(topk, scfg, rng);
    if (tok.eos_id() >= 0 && next == tok.eos_id()) break;
    generated.push_back(next);
    hidden = model.forward_token(next);
  }

  return tok.decode(generated);
}

}  // namespace moteur
