#include "dspark.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "cpu.hpp"
#include "dequant.hpp"

namespace ih {
namespace {

CpuMatrixType matrix_type(const std::string & name) {
    if (name == "Q3_K") return CpuMatrixType::q3_k;
    if (name == "Q4_K") return CpuMatrixType::q4_k;
    if (name == "Q6_K") return CpuMatrixType::q6_k;
    if (name == "Q8_0") return CpuMatrixType::q8_0;
    if (name == "Q5_0") return CpuMatrixType::q5_0;
    if (name == "Q5_1") return CpuMatrixType::q5_1;
    if (name == "Q4_0") return CpuMatrixType::q4_0;
    if (name == "Q4_1") return CpuMatrixType::q4_1;
    return CpuMatrixType::f32;
}

CpuMatrix load_matrix(const GgufModel & model, const std::string & name,
                      int64_t rows, int64_t cols) {
    const TensorInfo & info = model.tensor(name);
    if (info.shape.size() != 2 ||
        static_cast<int64_t>(info.shape[0]) != cols ||
        static_cast<int64_t>(info.shape[1]) != rows) {
        throw std::runtime_error(name + " has an unexpected shape");
    }
    CpuMatrix matrix;
    matrix.rows = rows;
    matrix.cols = cols;
    const CpuMatrixType type = matrix_type(info.type_name);
    if (type != CpuMatrixType::f32) {
        matrix.type = type;
        const TensorView view = model.tensor_view(name);
        if (view.valid()) {
            matrix.mapped = view.data;
            matrix.mapped_size = view.size;
            matrix.mapped_owner = view.owner;
        } else {
            matrix.bytes = model.tensor_bytes(name);
        }
        if (rows <= 0 ||
            matrix.quantized_size() % static_cast<uint64_t>(rows) != 0) {
            throw std::runtime_error(name + " has an unaligned quantized layout");
        }
        matrix.row_bytes = matrix.quantized_size() / static_cast<uint64_t>(rows);
    } else {
        matrix.f32 = dequantize_tensor(model.tensor_bytes(name), info.type_name,
                                       info.shape);
        if (matrix.f32.size() != static_cast<size_t>(rows * cols)) {
            throw std::runtime_error(name + " has an unexpected element count");
        }
    }
    return matrix;
}

std::vector<float> load_vector(const GgufModel & model, const std::string & name,
                               int64_t size, bool optional = false) {
    if (!model.has_tensor(name)) {
        if (optional) return {};
        throw std::runtime_error("missing tensor " + name);
    }
    const TensorInfo & info = model.tensor(name);
    const auto values = dequantize_tensor(model.tensor_bytes(name), info.type_name,
                                          info.shape);
    if (static_cast<int64_t>(values.size()) != size) {
        if (optional) return {};
        throw std::runtime_error(name + " has an unexpected shape");
    }
    return values;
}

void rope_rows(std::vector<float> & values, int64_t tokens, int64_t heads,
               int64_t head_dim, int64_t n_rot, int64_t start, double base) {
    const int64_t pairs = n_rot / 2;
    for (int64_t token = 0; token < tokens; ++token) {
        for (int64_t pair = 0; pair < pairs; ++pair) {
            const double exponent = -2.0 * double(pair) / double(n_rot);
            const double theta =
                double(start + token) * std::pow(base, exponent);
            const float cosine = static_cast<float>(std::cos(theta));
            const float sine = static_cast<float>(std::sin(theta));
            for (int64_t head = 0; head < heads; ++head) {
                float * head_values =
                    values.data() + (token * heads + head) * head_dim;
                float * first = head_values + pair;
                float * second = head_values + pair + head_dim / 2;
                const float a = *first;
                const float b = *second;
                *first = a * cosine - b * sine;
                *second = a * sine + b * cosine;
            }
        }
    }
}

int32_t argmax(const float * values, int64_t count) {
    int32_t best = 0;
    float best_value = values[0];
    for (int64_t index = 1; index < count; ++index) {
        if (values[index] > best_value) {
            best_value = values[index];
            best = static_cast<int32_t>(index);
        }
    }
    return best;
}

}  // namespace

struct DSparkDraft::Layer {
    CpuMatrix wq;
    CpuMatrix wk;
    CpuMatrix wv;
    CpuMatrix wo;
    CpuMatrix gate;
    CpuMatrix up;
    CpuMatrix down;
    std::vector<float> attn_norm;
    std::vector<float> ffn_norm;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> keys;
    std::vector<float> values;
};

struct DSparkDraft::Impl {
    ArchitectureSpec spec;
    const LlamaWeights * target = nullptr;
    int64_t n_embd = 0;
    int64_t n_heads = 0;
    int64_t n_kv = 0;
    int64_t head_dim = 0;
    int64_t q_dim = 0;
    int64_t kv_dim = 0;
    int64_t n_in = 0;
    int64_t vocab = 0;
    int64_t rank = 0;
    int64_t mask_token = -1;
    std::vector<int64_t> target_layers;
    std::vector<Layer> layers;
    CpuMatrix fc;
    std::vector<float> enc_norm;
    std::vector<float> out_norm;
    CpuMatrix markov_w1;
    CpuMatrix markov_w2;
    std::vector<float> conf_proj;
    std::vector<float> conf_bias;
};

DSparkDraft::DSparkDraft(const GgufModel & model, const ArchitectureSpec & spec,
                         const LlamaWeights & target, int64_t context_length)
    : impl_(std::make_unique<Impl>()), context_(context_length),
      block_size_(spec.dflash_block_size), target_layers_(spec.dflash_target_layers) {
    if (spec.architecture != "dflash") {
        throw std::runtime_error("DSparkDraft requires a dflash model");
    }
    if (block_size_ <= 0 || target_layers_.empty()) {
        throw std::runtime_error("DSpark draft metadata is incomplete");
    }
    Impl & p = *impl_;
    p.spec = spec;
    p.target = &target;
    p.n_embd = spec.embedding_length;
    p.n_heads = spec.q_heads_for(0);
    p.n_kv = spec.kv_heads_for(0);
    p.head_dim = spec.key_length;
    p.q_dim = p.n_heads * p.head_dim;
    p.kv_dim = p.n_kv * p.head_dim;
    p.n_in = static_cast<int64_t>(target_layers_.size()) * p.n_embd;
    p.vocab = spec.vocab_size;
    p.target_layers = target_layers_;
    p.mask_token = spec.mask_token_id;
    if (p.mask_token < 0) {
        const auto & metadata = model.metadata();
        const auto found = metadata.find("tokenizer.ggml.mask_token_id");
        if (found != metadata.end() && found->second.is_integer())
            p.mask_token = found->second.as_int("tokenizer.ggml.mask_token_id");
    }
    if (p.mask_token < 0 || p.mask_token >= p.vocab) {
        throw std::runtime_error("DSpark draft has no valid mask token");
    }
    p.fc = load_matrix(model, "fc.weight", p.n_embd, p.n_in);
    p.enc_norm = load_vector(model, "enc.output_norm.weight", p.n_embd);
    p.out_norm = load_vector(model, "output_norm.weight", p.n_embd);
    p.markov_w1 = load_matrix(model, "markov_w1.weight", p.vocab, spec.markov_rank);
    p.markov_w2 = load_matrix(model, "markov_w2.weight", p.vocab, spec.markov_rank);
    p.rank = spec.markov_rank;
    p.conf_proj = load_vector(model, "conf_proj.weight", p.n_embd + p.rank, true);
    p.conf_bias = load_vector(model, "conf_proj.bias", 1, true);

    for (int64_t index = 0; index < spec.block_count; ++index) {
        const std::string prefix = "blk." + std::to_string(index) + ".";
        Layer layer;
        layer.attn_norm = load_vector(model, prefix + "attn_norm.weight", p.n_embd);
        layer.ffn_norm = load_vector(model, prefix + "ffn_norm.weight", p.n_embd);
        layer.q_norm = load_vector(model, prefix + "attn_q_norm.weight", p.head_dim);
        layer.k_norm = load_vector(model, prefix + "attn_k_norm.weight", p.head_dim);
        layer.wq = load_matrix(model, prefix + "attn_q.weight", p.q_dim, p.n_embd);
        layer.wk = load_matrix(model, prefix + "attn_k.weight", p.kv_dim, p.n_embd);
        layer.wv = load_matrix(model, prefix + "attn_v.weight", p.kv_dim, p.n_embd);
        layer.wo = load_matrix(model, prefix + "attn_output.weight", p.n_embd, p.q_dim);
        layer.gate = load_matrix(model, prefix + "ffn_gate.weight",
                                 spec.feed_forward_length, p.n_embd);
        layer.up = load_matrix(model, prefix + "ffn_up.weight",
                               spec.feed_forward_length, p.n_embd);
        layer.down = load_matrix(model, prefix + "ffn_down.weight", p.n_embd,
                                 spec.feed_forward_length);
        layer.keys.assign(static_cast<size_t>(context_ * p.kv_dim), 0.0f);
        layer.values.assign(static_cast<size_t>(context_ * p.kv_dim), 0.0f);
        p.layers.push_back(std::move(layer));
    }
}

DSparkDraft::~DSparkDraft() = default;

void DSparkDraft::reset() { cached_ = 0; }

uint64_t DSparkDraft::nbytes() const {
    uint64_t total = 0;
    total += impl_->fc.nbytes() + impl_->markov_w1.nbytes() +
             impl_->markov_w2.nbytes();
    total += (impl_->enc_norm.size() + impl_->out_norm.size()) * sizeof(float);
    for (const auto & layer : impl_->layers) {
        total += layer.wq.nbytes() + layer.wk.nbytes() + layer.wv.nbytes() +
                 layer.wo.nbytes() + layer.gate.nbytes() + layer.up.nbytes() +
                 layer.down.nbytes();
        total += (layer.attn_norm.size() + layer.ffn_norm.size() +
                  layer.q_norm.size() + layer.k_norm.size()) * sizeof(float);
        total += (layer.keys.size() + layer.values.size()) * sizeof(float);
    }
    return total;
}

void DSparkDraft::truncate(int64_t length) {
    cached_ = std::max<int64_t>(0, std::min(length, context_));
}

void DSparkDraft::inject(const std::vector<float> & features, int64_t count) {
    const Impl & p = *impl_;
    if (count <= 0) return;
    if (static_cast<int64_t>(features.size()) != count * p.n_in) {
        throw std::runtime_error("DSparkDraft::inject received the wrong feature count");
    }
    if (cached_ + count > context_) {
        throw std::runtime_error("DSpark draft context overflow");
    }
    std::vector<float> g;
    matmul(p.fc, features, count, g);
    rms_norm_rows(g.data(), p.enc_norm.data(), g.data(), count, p.n_embd,
                  static_cast<float>(p.spec.rms_epsilon));
    const int64_t start = cached_;
    for (auto & layer : impl_->layers) {
        std::vector<float> k;
        std::vector<float> v;
        matmul(layer.wk, g, count, k);
        matmul(layer.wv, g, count, v);
        rms_norm_rows(k.data(), layer.k_norm.data(), k.data(), count * p.n_kv,
                      p.head_dim, static_cast<float>(p.spec.rms_epsilon));
        rope_rows(k, count, p.n_kv, p.head_dim, p.spec.rope_dimension_count, start,
                  p.spec.rope_freq_base);
        std::copy(k.begin(), k.end(),
                  layer.keys.begin() + static_cast<std::ptrdiff_t>(start * p.kv_dim));
        std::copy(v.begin(), v.end(),
                  layer.values.begin() + static_cast<std::ptrdiff_t>(start * p.kv_dim));
    }
    cached_ += count;
}

std::vector<int32_t> DSparkDraft::draft(int32_t anchor, int64_t max_tokens) {
    Impl & p = *impl_;
    const int64_t available = context_ - cached_;
    const int64_t count =
        std::max<int64_t>(1, std::min({max_tokens, block_size_, available}));
    if (count <= 0) return {};
    const int64_t n_embd = p.n_embd;
    const int64_t n_heads = p.n_heads;
    const int64_t n_kv = p.n_kv;
    const int64_t head_dim = p.head_dim;
    const int64_t q_dim = p.q_dim;
    const int64_t kv_dim = p.kv_dim;
    const int64_t n_ff = p.spec.feed_forward_length;
    const int64_t ff = n_ff;
    const int64_t vocab = p.vocab;
    const int64_t start = cached_;

    std::vector<int32_t> tokens(static_cast<size_t>(count), p.mask_token);
    tokens[0] = anchor;
    std::vector<float> x(static_cast<size_t>(count * n_embd));
    std::vector<float> row(static_cast<size_t>(n_embd));
    for (int64_t token = 0; token < count; ++token) {
        p.target->token_embd.row_to_float(tokens[static_cast<size_t>(token)],
                                          row.data());
        std::memcpy(x.data() + token * n_embd, row.data(),
                    static_cast<size_t>(n_embd) * sizeof(float));
    }

    std::vector<float> norm(static_cast<size_t>(count * n_embd));
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> attention(static_cast<size_t>(count * q_dim));
    std::vector<float> projected;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> activated;
    std::vector<float> scores;

    const int64_t group = std::max<int64_t>(1, n_heads / std::max<int64_t>(1, n_kv));
    for (auto & layer : p.layers) {
        rms_norm_rows(x.data(), layer.attn_norm.data(), norm.data(), count, n_embd,
                      static_cast<float>(p.spec.rms_epsilon));
        matmul(layer.wq, norm, count, q);
        matmul(layer.wk, norm, count, k);
        matmul(layer.wv, norm, count, v);
        rms_norm_rows(q.data(), layer.q_norm.data(), q.data(), count * n_heads,
                      head_dim, static_cast<float>(p.spec.rms_epsilon));
        rms_norm_rows(k.data(), layer.k_norm.data(), k.data(), count * n_kv,
                      head_dim, static_cast<float>(p.spec.rms_epsilon));
        rope_rows(q, count, n_heads, head_dim, p.spec.rope_dimension_count, start,
                  p.spec.rope_freq_base);
        rope_rows(k, count, n_kv, head_dim, p.spec.rope_dimension_count, start,
                  p.spec.rope_freq_base);

        std::fill(attention.begin(), attention.end(), 0.0f);
        const int64_t total_positions = start + count;
        scores.resize(static_cast<size_t>(total_positions));
        for (int64_t token = 0; token < count; ++token) {
            for (int64_t head = 0; head < n_heads; ++head) {
                const float * qv = q.data() + (token * n_heads + head) * head_dim;
                const int64_t kv_head = head / group;
                float max_score = -std::numeric_limits<float>::infinity();
                for (int64_t position = 0; position < total_positions; ++position) {
                    const float * kv =
                        position < start
                            ? layer.keys.data() + position * kv_dim + kv_head * head_dim
                            : k.data() + (position - start) * kv_dim +
                                  kv_head * head_dim;
                    float dot = 0.0f;
                    for (int64_t dim = 0; dim < head_dim; ++dim) dot += qv[dim] * kv[dim];
                    scores[static_cast<size_t>(position)] = dot;
                    max_score = std::max(max_score, dot);
                }
                float sum = 0.0f;
                for (int64_t position = 0; position < total_positions; ++position) {
                    const float value =
                        std::exp(scores[static_cast<size_t>(position)] - max_score);
                    scores[static_cast<size_t>(position)] = value;
                    sum += value;
                }
                const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
                float * out = attention.data() + (token * n_heads + head) * head_dim;
                for (int64_t position = 0; position < total_positions; ++position) {
                    const float weight = scores[static_cast<size_t>(position)] * inverse;
                    const float * vv =
                        position < start
                            ? layer.values.data() + position * kv_dim + kv_head * head_dim
                            : v.data() + (position - start) * kv_dim +
                                  kv_head * head_dim;
                    for (int64_t dim = 0; dim < head_dim; ++dim)
                        out[dim] += weight * vv[dim];
                }
            }
        }
        matmul(layer.wo, attention, count, projected);
        for (size_t index = 0; index < x.size(); ++index) x[index] += projected[index];

        rms_norm_rows(x.data(), layer.ffn_norm.data(), norm.data(), count, n_embd,
                      static_cast<float>(p.spec.rms_epsilon));
        matmul(layer.gate, norm, count, gate);
        matmul(layer.up, norm, count, up);
        activated.resize(gate.size());
        for (size_t index = 0; index < gate.size(); ++index) {
            const float value = gate[index];
            activated[index] = (value / (1.0f + std::exp(-value))) * up[index];
        }
        matmul(layer.down, activated, count, projected);
        for (size_t index = 0; index < x.size(); ++index) x[index] += projected[index];
    }
    (void)ff;

    rms_norm_rows(x.data(), p.out_norm.data(), norm.data(), count, n_embd,
                  static_cast<float>(p.spec.rms_epsilon));
    std::vector<float> logits;
    matmul(p.target->output_weights(), norm, count, logits);
    if (static_cast<int64_t>(logits.size()) != count * vocab) {
        throw std::runtime_error("DSpark draft logits have an unexpected size");
    }

    std::vector<float> markov(static_cast<size_t>(p.rank));
    std::vector<float> bias(static_cast<size_t>(vocab));
    std::vector<int32_t> result;
    result.reserve(static_cast<size_t>(count));
    int32_t previous = anchor;
    for (int64_t index = 0; index < count; ++index) {
        p.markov_w1.row_to_float(previous, markov.data());
        matmul(p.markov_w2, markov, 1, bias);
        float * column = logits.data() + index * vocab;
        for (int64_t token = 0; token < vocab; ++token)
            column[token] += bias[static_cast<size_t>(token)];
        const int32_t next = argmax(column, vocab);
        result.push_back(next);
        previous = next;
    }
    return result;
}

}  // namespace ih
