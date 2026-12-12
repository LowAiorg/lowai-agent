#include "batch_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

#include "errors.hpp"

namespace ih {
namespace {

float gelu_tanh(float value) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    const float cube = value * value * value;
    return 0.5f * value * (1.0f + std::tanh(kSqrtTwoOverPi * (value + 0.044715f * cube)));
}

void add_bias_rows(std::vector<float> & values, const std::vector<float> & bias,
                   int64_t rows) {
    if (bias.empty()) return;
    const int64_t width = static_cast<int64_t>(bias.size());
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t index = 0; index < width; ++index) {
            values[static_cast<size_t>(row * width + index)] +=
                bias[static_cast<size_t>(index)];
        }
    }
}

}  // namespace

BatchCpuModel::BatchCpuModel(const LlamaWeights & weights,
                             const ArchitectureSpec & spec, int64_t context_length,
                             int64_t max_sequences)
    : weights_(weights),
      spec_(spec),
      context_length_(context_length),
      vocab_(spec.vocab_size),
      embedding_length_(spec.embedding_length) {
    if (context_length_ <= 0) {
        throw PlanError("batch context must be positive");
    }
    if (max_sequences <= 0) {
        throw PlanError("batch requires at least one sequence");
    }
    if (spec_.expert_count > 0 || spec_.architecture == "lfm2" || spec_.architecture == "lfm2moe" || spec_.architecture == "smallthinker" ||
        spec_.architecture == "mamba3") {
        throw UnsupportedOperationError(
            "BatchCpuModel currently supports dense Llama/Qwen/Gemma attention only");
    }
    KVCacheSpec kspec;
    kspec.layer_count = spec_.block_count;
    kspec.kv_heads_per_layer = spec_.head_count_kv;
    kspec.head_dim = spec_.key_length;
    kspec.capacity = context_length_;
    kspec.capacity_per_layer.resize(static_cast<size_t>(spec_.block_count));
    for (int64_t layer = 0; layer < spec_.block_count; ++layer) {
        int64_t capacity = context_length_;
        if (spec_.sliding_window > 0 && spec_.is_swa(layer)) {
            capacity = std::min<int64_t>(context_length_, spec_.sliding_window);
        }
        kspec.capacity_per_layer[static_cast<size_t>(layer)] = capacity;
    }
    kspec.element_bytes = 4;
    kspec.dtype = "f32";
    kspec.validate();
    kvs_.reserve(static_cast<size_t>(max_sequences));
    for (int64_t index = 0; index < max_sequences; ++index) {
        kvs_.emplace_back(kspec);
    }
    sequence_positions_.assign(static_cast<size_t>(max_sequences), 0);
}

int64_t BatchCpuModel::position(int64_t sequence) const {
    if (sequence < 0 || sequence >= static_cast<int64_t>(sequence_positions_.size())) {
        throw UsageError("batch sequence out of range");
    }
    return sequence_positions_[static_cast<size_t>(sequence)];
}

void BatchCpuModel::reset() {
    for (ReferenceKVCache & kv : kvs_) kv.reset();
    std::fill(sequence_positions_.begin(), sequence_positions_.end(), 0);
}

void BatchCpuModel::reset_sequence(int64_t sequence) {
    if (sequence < 0 || sequence >= static_cast<int64_t>(kvs_.size())) {
        throw UsageError("batch sequence out of range");
    }
    kvs_[static_cast<size_t>(sequence)].reset();
    sequence_positions_[static_cast<size_t>(sequence)] = 0;
}

std::vector<float> BatchCpuModel::forward_batch(
    const std::vector<int32_t> & tokens, const std::vector<int64_t> & sequences,
    const std::vector<int64_t> & positions, LogitRows rows, int64_t * output_rows) {
    const int64_t count = static_cast<int64_t>(tokens.size());
    if (count <= 0) throw UnsupportedOperationError("batch forward requires tokens");
    if (static_cast<int64_t>(sequences.size()) != count ||
        static_cast<int64_t>(positions.size()) != count) {
        throw UsageError("batch forward requires one sequence and position per token");
    }
    const int64_t n_embd = embedding_length_;
    const int64_t vocab = vocab_;
    for (int64_t token = 0; token < count; ++token) {
        const int64_t sequence = sequences[static_cast<size_t>(token)];
        if (sequence < 0 || sequence >= static_cast<int64_t>(kvs_.size())) {
            throw UsageError("batch sequence out of range");
        }
        if (positions[static_cast<size_t>(token)] < 0 ||
            positions[static_cast<size_t>(token)] >= context_length_) {
            throw UnsupportedOperationError("batch position exceeds context");
        }
    }

    std::vector<float> x(static_cast<size_t>(count * n_embd));
    std::vector<float> embedding_row(static_cast<size_t>(n_embd));
    for (int64_t token = 0; token < count; ++token) {
        weights_.token_embd.row_to_float(tokens[static_cast<size_t>(token)],
                                         embedding_row.data());
        std::copy(embedding_row.begin(), embedding_row.end(), x.begin() + token * n_embd);
    }
    if (spec_.embedding_scale != 0.0 && spec_.embedding_scale != 1.0) {
        const float factor = static_cast<float>(spec_.embedding_scale);
        for (float & value : x) value *= factor;
    }

    std::vector<float> norm(static_cast<size_t>(count * n_embd));
    std::vector<float> q;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> attention;
    std::vector<float> projected;
    std::vector<float> gate;
    std::vector<float> up;
    std::vector<float> activated;
    std::vector<float> key_row;
    std::vector<float> value_row;
    std::vector<float> keys;
    std::vector<float> values;
    std::vector<float> scores;

    for (int64_t layer = 0; layer < spec_.block_count; ++layer) {
        const LayerWeights & layer_weights = weights_.layers[static_cast<size_t>(layer)];
        const int64_t n_heads = spec_.head_count[static_cast<size_t>(layer)];
        const int64_t n_kv = spec_.head_count_kv[static_cast<size_t>(layer)];
        const int64_t head_dim = spec_.key_length;
        const int64_t q_dim = n_heads * head_dim;
        const int64_t kv_dim = n_kv * head_dim;
        if (n_kv <= 0 || n_heads % n_kv != 0) {
            throw UnsupportedOperationError("batch attention requires valid GQA heads");
        }
        const int64_t group = n_heads / n_kv;
        attention.assign(static_cast<size_t>(count * q_dim), 0.0f);
        const float scale = spec_.attention_scale > 0.0
                                ? static_cast<float>(spec_.attention_scale)
                                : 1.0f / std::sqrt(static_cast<float>(head_dim));

        rms_norm_rows(x.data(), layer_weights.attn_norm.data(), norm.data(), count, n_embd,
                      static_cast<float>(spec_.rms_epsilon));
        matmul(layer_weights.wq, norm, count, q);
        matmul(layer_weights.wk, norm, count, k);
        matmul(layer_weights.wv, norm, count, v);
        add_bias_rows(q, layer_weights.bq, count);
        add_bias_rows(k, layer_weights.bk, count);
        add_bias_rows(v, layer_weights.bv, count);
        if (!layer_weights.q_norm.empty()) {
            const bool full = layer_weights.q_norm.size() == static_cast<size_t>(q_dim);
            rms_norm_rows(q.data(), layer_weights.q_norm.data(), q.data(),
                          full ? count : count * n_heads, full ? q_dim : head_dim,
                          static_cast<float>(spec_.rms_epsilon));
        }
        if (!layer_weights.k_norm.empty()) {
            const bool full = layer_weights.k_norm.size() == static_cast<size_t>(kv_dim);
            rms_norm_rows(k.data(), layer_weights.k_norm.data(), k.data(),
                          full ? count : count * n_kv, full ? kv_dim : head_dim,
                          static_cast<float>(spec_.rms_epsilon));
        }

        const bool neox_rope = spec_.architecture == "qwen2" ||
                               spec_.architecture == "qwen3" ||
                               spec_.architecture == "qwen3moe" ||
                               spec_.architecture == "olmoe" ||
                               spec_.architecture == "gemma3";
        const bool swa_layer = spec_.is_swa(layer);
        const double rope_base =
            swa_layer ? spec_.rope_freq_base_swa : spec_.rope_freq_base;
        const double rope_scale = swa_layer ? 1.0 : spec_.rope_scale;
        const int64_t n_rot = spec_.rope_dimension_count;
        const int64_t pairs = n_rot / 2;
        auto apply_rope = [&](std::vector<float> & values, int64_t heads) {
            for (int64_t token = 0; token < count; ++token) {
                const double position =
                    static_cast<double>(positions[static_cast<size_t>(token)]) * rope_scale;
                for (int64_t head = 0; head < heads; ++head) {
                    float * head_values =
                        values.data() + (token * heads + head) * head_dim;
                    for (int64_t pair = 0; pair < pairs; ++pair) {
                        const double exponent =
                            -2.0 * static_cast<double>(pair) / static_cast<double>(n_rot);
                        double theta = position * std::pow(rope_base, exponent);
                        if (weights_.rope_freqs_present) {
                            theta /= static_cast<double>(
                                weights_.rope_freqs[static_cast<size_t>(pair)]);
                        }
                        const float cosine = static_cast<float>(std::cos(theta));
                        const float sine = static_cast<float>(std::sin(theta));
                        const int64_t first_index = neox_rope ? pair : pair * 2;
                        const int64_t second_index =
                            neox_rope ? pair + head_dim / 2 : pair * 2 + 1;
                        const float first = head_values[first_index];
                        const float second = head_values[second_index];
                        head_values[first_index] = first * cosine - second * sine;
                        head_values[second_index] = first * sine + second * cosine;
                    }
                }
            }
        };
        if (spec_.layer_has_rope(layer)) {
            apply_rope(q, n_heads);
            apply_rope(k, n_kv);
        }

        for (int64_t token = 0; token < count; ++token) {
            const int64_t sequence = sequences[static_cast<size_t>(token)];
            const int64_t position = positions[static_cast<size_t>(token)];
            ReferenceKVCache & kv = kvs_[static_cast<size_t>(sequence)];
            key_row.assign(k.begin() + token * kv_dim, k.begin() + (token + 1) * kv_dim);
            value_row.assign(v.begin() + token * kv_dim, v.begin() + (token + 1) * kv_dim);
            kv.write(layer, position, key_row, value_row);

            const int64_t first =
                swa_layer && spec_.sliding_window > 0
                    ? std::max<int64_t>(0, position - spec_.sliding_window + 1)
                    : 0;
            kv.read_window(layer, first, position, keys, values);
            const int64_t retained = position - first + 1;
            for (int64_t head = 0; head < n_heads; ++head) {
                const int64_t kv_head = head / group;
                const float * query = q.data() + (token * n_heads + head) * head_dim;
                scores.assign(static_cast<size_t>(retained), -std::numeric_limits<float>::infinity());
                for (int64_t index = 0; index < retained; ++index) {
                    const float * key =
                        keys.data() + (index * n_kv + kv_head) * head_dim;
                    float dot = 0.0f;
                    for (int64_t dim = 0; dim < head_dim; ++dim) {
                        dot += query[dim] * key[dim];
                    }
                    scores[static_cast<size_t>(index)] = dot * scale;
                }
                float maximum = -std::numeric_limits<float>::infinity();
                for (float value : scores) maximum = std::max(maximum, value);
                float total = 0.0f;
                for (float & value : scores) {
                    value = std::exp(value - maximum);
                    total += value;
                }
                const float inverse = total > 0.0f ? 1.0f / total : 0.0f;
                float * output =
                    attention.data() + (token * n_heads + head) * head_dim;
                for (int64_t index = 0; index < retained; ++index) {
                    const float probability = scores[static_cast<size_t>(index)] * inverse;
                    const float * value =
                        values.data() + (index * n_kv + kv_head) * head_dim;
                    for (int64_t dim = 0; dim < head_dim; ++dim) {
                        output[dim] += probability * value[dim];
                    }
                }
            }
        }

        matmul(layer_weights.wo, attention, count, projected);
        if (spec_.residual_scale != 1.0) {
            const float factor = static_cast<float>(spec_.residual_scale);
            for (float & value : projected) value *= factor;
        }
        if (spec_.architecture == "gemma3" && !layer_weights.post_attention_norm.empty()) {
            rms_norm_rows(projected.data(), layer_weights.post_attention_norm.data(),
                          projected.data(), count, n_embd,
                          static_cast<float>(spec_.rms_epsilon));
        }
        for (int64_t index = 0; index < count * n_embd; ++index) {
            x[static_cast<size_t>(index)] += projected[static_cast<size_t>(index)];
        }
        rms_norm_rows(x.data(), layer_weights.ffn_norm.data(), norm.data(), count, n_embd,
                      static_cast<float>(spec_.rms_epsilon));
        matmul(layer_weights.w_gate, norm, count, gate);
        matmul(layer_weights.w_up, norm, count, up);
        const int64_t ffn = static_cast<int64_t>(gate.size()) / count;
        activated.resize(static_cast<size_t>(count * ffn));
        const bool gemma = spec_.architecture == "gemma3";
        for (int64_t index = 0; index < count * ffn; ++index) {
            const float value = gate[static_cast<size_t>(index)];
            activated[static_cast<size_t>(index)] =
                (gemma ? gelu_tanh(value) : silu(value)) * up[static_cast<size_t>(index)];
        }
        matmul(layer_weights.w_down, activated, count, projected);
        if (spec_.architecture == "gemma3" && !layer_weights.post_ffw_norm.empty()) {
            rms_norm_rows(projected.data(), layer_weights.post_ffw_norm.data(),
                          projected.data(), count, n_embd,
                          static_cast<float>(spec_.rms_epsilon));
        }
        for (int64_t index = 0; index < count * n_embd; ++index) {
            x[static_cast<size_t>(index)] += projected[static_cast<size_t>(index)];
        }
    }

    for (int64_t token = 0; token < count; ++token) {
        sequence_positions_[static_cast<size_t>(sequences[static_cast<size_t>(token)])] =
            std::max(sequence_positions_[static_cast<size_t>(sequences[static_cast<size_t>(token)])],
                     positions[static_cast<size_t>(token)] + 1);
    }

    rms_norm_rows(x.data(), weights_.output_norm.data(), norm.data(), count, n_embd,
                  static_cast<float>(spec_.rms_epsilon));

    std::vector<int64_t> selected;
    if (rows == LogitRows::all) {
        selected.resize(static_cast<size_t>(count));
        for (int64_t index = 0; index < count; ++index) selected[static_cast<size_t>(index)] = index;
    } else {
        std::map<int64_t, int64_t> last;
        std::vector<int64_t> order;
        for (int64_t index = 0; index < count; ++index) {
            const int64_t sequence = sequences[static_cast<size_t>(index)];
            if (last.find(sequence) == last.end()) order.push_back(sequence);
            last[sequence] = index;
        }
        for (int64_t sequence : order) {
            selected.push_back(last[sequence]);
        }
    }

    const int64_t output_count = static_cast<int64_t>(selected.size());
    std::vector<float> output_input(static_cast<size_t>(output_count * n_embd));
    for (int64_t row = 0; row < output_count; ++row) {
        const int64_t source = selected[static_cast<size_t>(row)];
        std::copy(norm.begin() + source * n_embd, norm.begin() + (source + 1) * n_embd,
                  output_input.begin() + row * n_embd);
    }
    std::vector<float> logits(static_cast<size_t>(output_count * vocab));
    weights_.output_weights().matmul(output_input.data(), output_count, logits.data());
    if (spec_.final_logit_softcapping > 0.0) {
        const float cap = static_cast<float>(spec_.final_logit_softcapping);
        for (float & value : logits) value = cap * std::tanh(value / cap);
    }
    if (output_rows != nullptr) *output_rows = output_count;
    return logits;
}

}  // namespace ih
