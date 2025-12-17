#include <engine/gpt2.h>
#include <engine/json.h>
#include <engine/matvec.h>
#include <engine/safetensors.h>
#include <engine/fp16.h>
#include <engine/sampling.h>
#include <engine/tensor.h>
#include <engine/thread_pool.h>
#include <engine/tokenizer_gpt2_bpe.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace moteur {
namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int as_int_or(const Json* j, const char* key, int def) {
  if (!j || !j->is_object()) return def;
  const Json* v = j->find(key);
  if (!v || !v->is_number()) return def;
  return static_cast<int>(v->as_number());
}

struct LayerWeights {
  Tensor ln1_w, ln1_b;
  Tensor attn_w_qkv;  // [3*h, h] fp16
  Tensor attn_b_qkv;  // [3*h] f32
  Tensor attn_w_proj; // [h, h] fp16
  Tensor attn_b_proj; // [h] f32
  Tensor ln2_w, ln2_b;
  Tensor mlp_w_fc;    // [4*h, h] fp16
  Tensor mlp_b_fc;    // [4*h] f32
  Tensor mlp_w_proj;  // [h, 4*h] fp16
  Tensor mlp_b_proj;  // [h] f32
};

struct Gpt2Weights {
  Gpt2Config cfg;
  Tensor wte;  // [vocab, h] fp16
  Tensor wpe;  // [pos, h] fp16
  Tensor ln_f_w, ln_f_b;
  Tensor lm_head;  // optional; if empty => tied wte
  std::vector<LayerWeights> layers;
};

// Load tensor from a set of shards; first shard containing it wins.
Tensor load_tensor_any(const std::vector<SafeTensorsFile>& shards, const std::string& name, DType dtype,
                       bool transpose_2d = false) {
  for (const auto& s : shards) {
    if (s.tensors().find(name) == s.tensors().end()) continue;
    return transpose_2d ? tensor_from_safetensors_transposed_2d(s, name, dtype)
                        : tensor_from_safetensors(s, name, dtype);
  }
  throw std::runtime_error("Missing tensor: " + name);
}

int infer_n_layer_from_shards(const std::vector<SafeTensorsFile>& shards) {
  int max_layer = -1;
  for (const auto& s : shards) {
    for (const auto& [k, _] : s.tensors()) {
      constexpr std::string_view pfx = "transformer.h.";
      if (k.rfind(pfx, 0) != 0) continue;
      std::size_t dot = k.find('.', pfx.size());
      if (dot == std::string::npos) continue;
      int idx = std::atoi(k.substr(pfx.size(), dot - pfx.size()).c_str());
      max_layer = std::max(max_layer, idx);
    }
  }
  return max_layer + 1;
}

struct KVCache {
  int n_layer = 0;
  int n_ctx = 0;
  int hidden = 0;
  std::vector<std::uint16_t> k;  // [n_layer, n_ctx, hidden]
  std::vector<std::uint16_t> v;

  KVCache() = default;
  KVCache(int nl, int nc, int h) : n_layer(nl), n_ctx(nc), hidden(h) {
    k.resize(static_cast<std::size_t>(nl) * nc * h);
    v.resize(static_cast<std::size_t>(nl) * nc * h);
  }

  std::uint16_t* k_ptr(int layer, int t) {
    return k.data() + (static_cast<std::size_t>(layer) * n_ctx + t) * hidden;
  }
  std::uint16_t* v_ptr(int layer, int t) {
    return v.data() + (static_cast<std::size_t>(layer) * n_ctx + t) * hidden;
  }
  const std::uint16_t* k_ptr(int layer, int t) const {
    return k.data() + (static_cast<std::size_t>(layer) * n_ctx + t) * hidden;
  }
  const std::uint16_t* v_ptr(int layer, int t) const {
    return v.data() + (static_cast<std::size_t>(layer) * n_ctx + t) * hidden;
  }
};

class Gpt2Model {
 public:
  explicit Gpt2Model(Gpt2Weights w, int n_ctx_runtime, int n_threads)
      : w_(std::move(w)),
        n_ctx_(std::min(n_ctx_runtime, w_.cfg.n_ctx)),
        tp_(n_threads <= 1 ? 0 : n_threads),
        cache_(w_.cfg.n_layer, n_ctx_, w_.cfg.n_embd) {
    if (w_.cfg.n_embd % w_.cfg.n_head != 0) throw std::runtime_error("n_embd must be divisible by n_head");
    head_dim_ = w_.cfg.n_embd / w_.cfg.n_head;

    int h = w_.cfg.n_embd;
    x_.resize(static_cast<std::size_t>(h));
    ln_.resize(static_cast<std::size_t>(h));
    attn_out_.resize(static_cast<std::size_t>(h));
    proj_.resize(static_cast<std::size_t>(h));
    qkv_.resize(static_cast<std::size_t>(3 * h));
    mlp_fc_.resize(static_cast<std::size_t>(4 * h));
    mlp_out_.resize(static_cast<std::size_t>(h));
    scores_.resize(static_cast<std::size_t>(n_ctx_));
    probs_.resize(static_cast<std::size_t>(n_ctx_));
  }

  int n_ctx() const { return n_ctx_; }

  void reset() { pos_ = 0; }

  // Run one token forward, update KV cache, retourne un pointeur stable vers le hidden final.
  const float* forward_token(int token_id) {
    if (pos_ >= n_ctx_) throw std::runtime_error("Context window exceeded (n_ctx)");
    int h = w_.cfg.n_embd;

    embed(token_id, pos_, x_.data());

    for (int l = 0; l < w_.cfg.n_layer; ++l) {
      const auto& L = w_.layers[static_cast<std::size_t>(l)];

      layernorm_f32(ln_.data(), x_.data(), L.ln1_w.data_as<float>(), L.ln1_b.data_as<float>(), h, 1e-5f);

      // FIXME: check if we can fuse this ln with matvec for better perf
      matvec_f16_f32(L.attn_w_qkv.data_as<std::uint16_t>(), ln_.data(), qkv_.data(), 3 * h, h,
                     L.attn_b_qkv.data_as<float>(), tp_ptr());

      store_kv(l, qkv_.data() + h, qkv_.data() + 2 * h);
      attention(l, qkv_.data(), attn_out_.data());

      matvec_f16_f32(L.attn_w_proj.data_as<std::uint16_t>(), attn_out_.data(), proj_.data(), h, h,
                     L.attn_b_proj.data_as<float>(), tp_ptr());
      for (int i = 0; i < h; ++i) x_[static_cast<std::size_t>(i)] += proj_[static_cast<std::size_t>(i)];

      layernorm_f32(ln_.data(), x_.data(), L.ln2_w.data_as<float>(), L.ln2_b.data_as<float>(), h, 1e-5f);
      matvec_f16_f32(L.mlp_w_fc.data_as<std::uint16_t>(), ln_.data(), mlp_fc_.data(), 4 * h, h, L.mlp_b_fc.data_as<float>(),
                     tp_ptr());
      gelu_f32_inplace(mlp_fc_.data(), 4 * h);
      matvec_f16_f32(L.mlp_w_proj.data_as<std::uint16_t>(), mlp_fc_.data(), mlp_out_.data(), h, 4 * h,
                     L.mlp_b_proj.data_as<float>(), tp_ptr());
      for (int i = 0; i < h; ++i) x_[static_cast<std::size_t>(i)] += mlp_out_[static_cast<std::size_t>(i)];
    }

    layernorm_f32(x_.data(), x_.data(), w_.ln_f_w.data_as<float>(), w_.ln_f_b.data_as<float>(), h, 1e-5f);
    ++pos_;
    return x_.data();
  }

  std::vector<std::pair<int, float>> topk_logits(const float* hidden, int k) {
    int vocab = w_.cfg.vocab_size;
    int h = w_.cfg.n_embd;
    const std::uint16_t* wv = (w_.lm_head.data() ? w_.lm_head.data_as<std::uint16_t>() : w_.wte.data_as<std::uint16_t>());
    k = std::max(1, k);

    struct Cand {
      int id;
      float logit;
    };

    // std::cout << "Calculating topk..." << std::endl;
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

    // Parallel: each thread gets a chunk and computes local top-k.
    constexpr std::size_t grain = 256;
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

  void embed(int token_id, int pos, float* out) const {
    int h = w_.cfg.n_embd;
    if (token_id < 0 || token_id >= w_.cfg.vocab_size) throw std::runtime_error("token_id out of range");
    if (pos < 0 || pos >= w_.cfg.n_positions) throw std::runtime_error("pos out of range");
    const auto* wte = w_.wte.data_as<std::uint16_t>() + static_cast<std::size_t>(token_id) * h;
    const auto* wpe = w_.wpe.data_as<std::uint16_t>() + static_cast<std::size_t>(pos) * h;
    for (int i = 0; i < h; ++i) out[i] = fp16_to_float(wte[i]) + fp16_to_float(wpe[i]);
  }

  void store_kv(int layer, const float* k, const float* v) {
    int h = w_.cfg.n_embd;
    auto* kout = cache_.k_ptr(layer, pos_);
    auto* vout = cache_.v_ptr(layer, pos_);
    for (int i = 0; i < h; ++i) {
      kout[i] = float_to_fp16(k[i]);
      vout[i] = float_to_fp16(v[i]);
    }
  }

  void attention(int layer, const float* q, float* out) const {
    int h = w_.cfg.n_embd;
    int nh = w_.cfg.n_head;
    int hd = head_dim_;
    int tmax = pos_;
    float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    std::fill(out, out + h, 0.0f);

    for (int head = 0; head < nh; ++head) {
      const float* qh = q + head * hd;

      float max_s = -INFINITY;
      for (int t = 0; t <= tmax; ++t) {
        const std::uint16_t* kh = cache_.k_ptr(layer, t) + head * hd;
        float s = dot_f32_f16(qh, kh, hd) * scale;
        scores_[static_cast<std::size_t>(t)] = s;
        max_s = std::max(max_s, s);
      }

      float sum = 0.0f;
      for (int t = 0; t <= tmax; ++t) {
        float p = std::exp(scores_[static_cast<std::size_t>(t)] - max_s);
        probs_[static_cast<std::size_t>(t)] = p;
        sum += p;
      }
      float inv = 1.0f / sum;
      for (int t = 0; t <= tmax; ++t) probs_[static_cast<std::size_t>(t)] *= inv;

      float* oh = out + head * hd;
      for (int t = 0; t <= tmax; ++t) {
        const std::uint16_t* vh = cache_.v_ptr(layer, t) + head * hd;
        axpy_f16_to_f32(probs_[static_cast<std::size_t>(t)], vh, oh, hd);
      }
    }
  }

  Gpt2Weights w_;
  int n_ctx_ = 0;
  ThreadPool tp_;
  KVCache cache_;
  int head_dim_ = 0;
  int pos_ = 0;

  std::vector<float> x_;
  std::vector<float> ln_;
  std::vector<float> attn_out_;
  std::vector<float> proj_;
  std::vector<float> qkv_;
  std::vector<float> mlp_fc_;
  std::vector<float> mlp_out_;
  mutable std::vector<float> scores_;
  mutable std::vector<float> probs_;
};

Gpt2Weights load_gpt2_weights(const ModelPaths& paths) {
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

  Gpt2Weights w;
  // Derive config
  w.wte = load_tensor_any(shards, "transformer.wte.weight", DType::F16, false);
  w.wpe = load_tensor_any(shards, "transformer.wpe.weight", DType::F16, false);
  w.cfg.vocab_size = static_cast<int>(w.wte.shape()[0]);
  w.cfg.n_embd = static_cast<int>(w.wte.shape()[1]);
  w.cfg.n_positions = static_cast<int>(w.wpe.shape()[0]);
  w.cfg.n_ctx = w.cfg.n_positions;
  w.cfg.n_layer = infer_n_layer_from_shards(shards);
  w.cfg.n_head = w.cfg.n_embd / 64;  // GPT-2 uses head_dim=64

  // Optional config.json override
  std::string cfg_path;
  if (!paths.model_dir.empty()) {
    cfg_path = (fs::path(paths.model_dir) / "config.json").string();
  } else if (!paths.model_path.empty()) {
    cfg_path = (fs::path(paths.model_path).parent_path() / "config.json").string();
  }
  if (!cfg_path.empty() && fs::exists(cfg_path)) {
    Gpt2Config c = load_gpt2_config_json(cfg_path);
    if (c.n_embd) w.cfg.n_embd = c.n_embd;
    if (c.n_layer) w.cfg.n_layer = c.n_layer;
    if (c.n_head) w.cfg.n_head = c.n_head;
    if (c.vocab_size) w.cfg.vocab_size = c.vocab_size;
    if (c.n_positions) w.cfg.n_positions = c.n_positions;
    if (c.n_ctx) w.cfg.n_ctx = c.n_ctx;
  }

  w.ln_f_w = load_tensor_any(shards, "transformer.ln_f.weight", DType::F32);
  w.ln_f_b = load_tensor_any(shards, "transformer.ln_f.bias", DType::F32);

  // Optional lm_head (not always present)
  try {
    w.lm_head = load_tensor_any(shards, "lm_head.weight", DType::F16, false);
  } catch (...) {
    // tied weights
  }

  w.layers.resize(static_cast<std::size_t>(w.cfg.n_layer));
  for (int i = 0; i < w.cfg.n_layer; ++i) {
    auto& L = w.layers[static_cast<std::size_t>(i)];
    std::string pfx = "transformer.h." + std::to_string(i) + ".";
    L.ln1_w = load_tensor_any(shards, pfx + "ln_1.weight", DType::F32);
    L.ln1_b = load_tensor_any(shards, pfx + "ln_1.bias", DType::F32);
    L.attn_w_qkv = load_tensor_any(shards, pfx + "attn.c_attn.weight", DType::F16, true);
    L.attn_b_qkv = load_tensor_any(shards, pfx + "attn.c_attn.bias", DType::F32);
    L.attn_w_proj = load_tensor_any(shards, pfx + "attn.c_proj.weight", DType::F16, true);
    L.attn_b_proj = load_tensor_any(shards, pfx + "attn.c_proj.bias", DType::F32);

    L.ln2_w = load_tensor_any(shards, pfx + "ln_2.weight", DType::F32);
    L.ln2_b = load_tensor_any(shards, pfx + "ln_2.bias", DType::F32);

    L.mlp_w_fc = load_tensor_any(shards, pfx + "mlp.c_fc.weight", DType::F16, true);
    L.mlp_b_fc = load_tensor_any(shards, pfx + "mlp.c_fc.bias", DType::F32);
    L.mlp_w_proj = load_tensor_any(shards, pfx + "mlp.c_proj.weight", DType::F16, true);
    L.mlp_b_proj = load_tensor_any(shards, pfx + "mlp.c_proj.bias", DType::F32);
  }

  return w;
}

}  // namespace

Gpt2Config load_gpt2_config_json(const std::string& path) {
  Json j = parse_json(read_file(path));
  if (!j.is_object()) throw std::runtime_error("config.json must be an object");
  Gpt2Config c;
  c.n_layer = as_int_or(&j, "n_layer", 0);
  c.n_head = as_int_or(&j, "n_head", 0);
  c.n_embd = as_int_or(&j, "n_embd", 0);
  c.n_ctx = as_int_or(&j, "n_ctx", 0);
  c.n_positions = as_int_or(&j, "n_positions", 0);
  c.vocab_size = as_int_or(&j, "vocab_size", 0);
  if (!c.n_positions) c.n_positions = as_int_or(&j, "max_position_embeddings", 0);
  if (!c.n_embd) c.n_embd = as_int_or(&j, "hidden_size", 0);
  if (!c.n_layer) c.n_layer = as_int_or(&j, "num_hidden_layers", 0);
  if (!c.n_head) c.n_head = as_int_or(&j, "num_attention_heads", 0);
  return c;
}

std::string generate_text_gpt2(const ModelPaths& paths, const std::string& prompt, const GenerationConfig& cfg) {
  Gpt2BpeTokenizer tok(paths.vocab_path, paths.merges_path);
  Gpt2Weights w = load_gpt2_weights(paths);
  int n_threads = cfg.n_threads > 0 ? cfg.n_threads : static_cast<int>(std::thread::hardware_concurrency());
  if (n_threads <= 0) n_threads = 1;
  Gpt2Model model(std::move(w), cfg.n_ctx, n_threads);

  std::vector<int> ids = tok.encode(prompt);
  if (ids.empty()) ids.push_back(tok.eot_id() >= 0 ? tok.eot_id() : 0);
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
  int last = ids.back();
  for (int step = 0; step < cfg.n_predict; ++step) {
    auto topk = model.topk_logits(hidden, cfg.top_k);
    int next = sample_top_k_top_p(topk, scfg, rng);
    generated.push_back(next);
    hidden = model.forward_token(next);
    last = next;
    (void)last;
  }

  return tok.decode(generated);
}

}  // namespace moteur
