#include "cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#include "errors.hpp"
#include "generation.hpp"
#include "util.hpp"

namespace ih {
namespace {

constexpr float kNegInf = -1.0e30f;

double now_seconds() { return static_cast<double>(monotonic_ns()) / 1e9; }

} // namespace

void rms_norm_rows(const float * input, const float * weight, float * output, int64_t rows,
                   int64_t cols, float epsilon) {
    for (int64_t row = 0; row < rows; ++row) {
        const float * source = input + row * cols;
        float sum = 0.0f;
        for (int64_t col = 0; col < cols; ++col) {
            sum += source[col] * source[col];
        }
        const float scale = 1.0f / std::sqrt(sum / static_cast<float>(cols) + epsilon);
        float * destination = output + row * cols;
        for (int64_t col = 0; col < cols; ++col) {
            destination[col] = source[col] * scale * weight[col];
        }
    }
}

float silu(float value) { return value / (1.0f + std::exp(-value)); }

float gelu_tanh(float value) {
    constexpr float kSqrtTwoOverPi = 0.7978845608028654f;
    const float cube = value * value * value;
    return 0.5f * value * (1.0f + std::tanh(kSqrtTwoOverPi * (value + 0.044715f * cube)));
}

Json StepResult::describe(bool include_logits) const {
    Json out = Json::object();
    out["token"] = token;
    out["position"] = position;
    Json top = Json::array();
    for (const auto & entry : top_k) {
        Json item = Json::object();
        item["token"] = entry.first;
        item["logit"] = entry.second;
        top.push_back(item);
    }
    out["top_k"] = top;
    out["seconds"] = seconds;
    if (has_logprob) {
        out["logprob"] = logprob;
        Json alternatives = Json::array();
        for (const auto & entry : top_logprobs) {
            Json item = Json::object();
            item["token"] = entry.first;
            item["logprob"] = entry.second;
            alternatives.push_back(item);
        }
        out["top_logprobs"] = alternatives;
    }
    if (include_logits) {
        out["logits"] = json_double_array(logits);
    }
    return out;
}

Json GenerationResult::describe(bool include_logits) const {
    Json out = Json::object();
    out["prompt_tokens"] = json_int_array(
        std::vector<int64_t>(prompt_tokens.begin(), prompt_tokens.end()));
    out["generated_tokens"] = json_int_array(
        std::vector<int64_t>(generated_tokens.begin(), generated_tokens.end()));
    out["prefill_seconds"] = prefill_seconds;
    out["total_seconds"] = total_seconds;
    out["decode_tokens_s"] =
        (total_seconds > prefill_seconds && !generated_tokens.empty())
            ? Json(static_cast<double>(generated_tokens.size()) /
                   (total_seconds - prefill_seconds))
            : Json(nullptr);
    out["stop_reason"] = stop_reason;
    out["finish_reason"] = finish_reason;
    out["kv_bytes"] = kv_bytes;
    out["weights"] = weights;
    Json steps_json = Json::array();
    for (const auto & step : steps) {
        steps_json.push_back(step.describe(include_logits));
    }
    out["steps"] = steps_json;
    return out;
}

LlamaCpu::LlamaCpu(const LlamaWeights & weights, int64_t context_length, TraceSink * trace,
                   int64_t top_k, const std::string & kv_dtype, bool swa_kv, bool paged,
                   int64_t block_size, int64_t sinks, int64_t recent)
    : weights_(weights),
      spec_(weights.architecture),
      context_length_(context_length),
      top_k_(top_k),
      kv_([&]() {
          const KvType type = kv_type_from_string(kv_dtype);
          KVCacheSpec spec;
          spec.layer_count = spec_.block_count;
          spec.kv_heads_per_layer = spec_.head_count_kv;
          spec.head_dim = spec_.key_length;
          spec.capacity = context_length_;
          spec.paged = paged;
          spec.block_size = std::max<int64_t>(1, block_size);
          spec.sinks = std::max<int64_t>(0, sinks);
          spec.recent = std::max<int64_t>(0, recent);
          spec.capacity_per_layer.resize(static_cast<size_t>(spec_.block_count));
          spec.paged_per_layer.assign(static_cast<size_t>(spec_.block_count), 0);
          for (int64_t layer = 0; layer < spec_.block_count; ++layer) {
              int64_t capacity = context_length_;
              const bool swa = swa_kv && spec_.sliding_window > 0 && spec_.is_swa(layer);
              if (swa) {
                  capacity = std::min<int64_t>(context_length_, spec_.sliding_window);
              } else if (paged) {
                  spec.paged_per_layer[static_cast<size_t>(layer)] = 1;
                  if (recent > 0) {
                      capacity = (((sinks + recent + spec.block_size - 1) /
                                   spec.block_size) + 1) *
                                 spec.block_size;
                  } else {
                      capacity = ((context_length_ + spec.block_size - 1) /
                                  spec.block_size) *
                                 spec.block_size;
                  }
              }
              spec.capacity_per_layer[static_cast<size_t>(layer)] = capacity;
          }
          spec.element_bytes = type == KvType::f16 ? 2 : (type == KvType::f32 ? 4 : 1);
          spec.dtype = kv_dtype;
          return spec;
      }()),
      trace_(trace != nullptr ? trace : &null_trace_) {
    if (context_length_ <= 0 || context_length_ > spec_.context_length) {
        throw PlanError("context_length must be in [1, " +
                        std::to_string(spec_.context_length) + "]");
    }
    conv_state_.resize(static_cast<size_t>(spec_.block_count));
    for (int64_t layer = 0; layer < spec_.block_count; ++layer) {
        if (spec_.is_shortconv(layer)) {
            conv_state_[static_cast<size_t>(layer)].assign(
                static_cast<size_t>((spec_.shortconv_l_cache - 1) * spec_.embedding_length),
                0.0f);
        }
    }
    if (spec_.architecture == "mamba3") {
        mamba_state_.resize(static_cast<size_t>(spec_.block_count));
        for (auto & state : mamba_state_) {
            state.angle.assign(static_cast<size_t>(spec_.mamba_nheads *
                                                   spec_.mamba_num_angles()),
                               0.0f);
            state.ssm.assign(static_cast<size_t>(spec_.mamba_nheads *
                                                 spec_.mamba_headdim *
                                                 spec_.mamba_d_state),
                             0.0f);
            state.k.assign(static_cast<size_t>(spec_.mamba_nheads *
                                               spec_.mamba_mimo_rank *
                                               spec_.mamba_d_state),
                           0.0f);
            state.v.assign(static_cast<size_t>(spec_.mamba_nheads *
                                               spec_.mamba_mimo_rank *
                                               spec_.mamba_headdim),
                           0.0f);
        }
    }
}

bool LlamaCpu::rewind_dense(int64_t length) {
    if (spec_.architecture != "qwen2" && spec_.architecture != "smollm3") return false;
    if (spec_.shortconv_l_cache || !mamba_state_.empty() || !kv_.truncate_dense(length))
        return false;
    position_ = length;
    return true;
}

void LlamaCpu::reset() {
    kv_.reset();
    for (auto & state : conv_state_) {
        std::fill(state.begin(), state.end(), 0.0f);
    }
    for (auto & state : mamba_state_) {
        std::fill(state.angle.begin(), state.angle.end(), 0.0f);
        std::fill(state.ssm.begin(), state.ssm.end(), 0.0f);
        std::fill(state.k.begin(), state.k.end(), 0.0f);
        std::fill(state.v.begin(), state.v.end(), 0.0f);
    }
    position_ = 0;
    TraceEvent event;
    event.event = "kv_reset";
    event.phase = "reset";
    trace_->emit(event);
}

std::vector<float> LlamaCpu::forward_mamba3(const std::vector<int32_t> & tokens,
                                            int64_t start, LogitRows rows) {
    const int64_t count = static_cast<int64_t>(tokens.size());
    const int64_t n_embd = spec_.embedding_length;
    const int64_t vocab = spec_.vocab_size;
    const int64_t d_inner = spec_.mamba_d_inner;
    const int64_t d_state = spec_.mamba_d_state;
    const int64_t headdim = spec_.mamba_headdim;
    const int64_t nheads = spec_.mamba_nheads;
    const int64_t rank = spec_.mamba_mimo_rank;
    const int64_t ngroups = spec_.mamba_ngroups;
    const int64_t num_angles = spec_.mamba_num_angles();
    const int64_t ffn_inner = spec_.mamba_ffn_inner;
    const int64_t d_in_proj = spec_.mamba_d_in_proj();
    const int64_t bc_width = rank * ngroups * d_state;
    const int64_t mimo_width = rank * headdim;
    const float eps = static_cast<float>(spec_.rms_epsilon);
    const float pi = 3.14159265358979323846f;

    auto softplus = [](float value) {
        return value > 20.0f ? value : std::log1p(std::exp(value));
    };
    auto sigmoid = [](float value) {
        return 1.0f / (1.0f + std::exp(-value));
    };
    auto heavy_tail = [](float value) {
        const float neg = std::min(value, 0.0f);
        const float pos = std::max(value, 0.0f);
        return pos + 1.0f / (1.0f - neg);
    };

    std::vector<float> x(static_cast<size_t>(count * n_embd));
    if (pending_hidden_ != nullptr) {
        if (pending_hidden_->size() != x.size()) {
            throw UnsupportedOperationError(
                "forward_hidden expects " + std::to_string(x.size()) + " values, got " +
                std::to_string(pending_hidden_->size()));
        }
        std::copy(pending_hidden_->begin(), pending_hidden_->end(), x.begin());
    } else {
        std::vector<float> embedding_row(static_cast<size_t>(n_embd));
        for (int64_t token = 0; token < count; ++token) {
            weights_.token_embd.row_to_float(tokens[static_cast<size_t>(token)],
                                             embedding_row.data());
            std::copy(embedding_row.begin(), embedding_row.end(),
                      x.begin() + token * n_embd);
        }
    }

    std::vector<float> residual;
    std::vector<float> norm(static_cast<size_t>(count * n_embd));
    std::vector<float> norm2(static_cast<size_t>(count * n_embd));
    std::vector<float> bcx(static_cast<size_t>(count * d_in_proj));
    std::vector<float> mixer_out(static_cast<size_t>(count * d_inner));
    std::vector<float> mixer_projected(static_cast<size_t>(count * n_embd));
    std::vector<float> fc1(static_cast<size_t>(count * 2 * ffn_inner));
    std::vector<float> activated(static_cast<size_t>(count * ffn_inner));
    std::vector<float> mlp_out(static_cast<size_t>(count * n_embd));
    std::vector<float> bnorm(static_cast<size_t>(bc_width));
    std::vector<float> cnorm(static_cast<size_t>(bc_width));
    std::vector<float> q(static_cast<size_t>(nheads * rank * d_state));
    std::vector<float> k(static_cast<size_t>(nheads * rank * d_state));
    std::vector<float> vproj(static_cast<size_t>(nheads * mimo_width));
    std::vector<float> zproj(static_cast<size_t>(nheads * mimo_width));
    std::vector<float> out(static_cast<size_t>(nheads * mimo_width));
    std::vector<float> alpha(static_cast<size_t>(nheads));
    std::vector<float> beta(static_cast<size_t>(nheads));
    std::vector<float> gamma(static_cast<size_t>(nheads));
    std::vector<float> dt(static_cast<size_t>(nheads));

    for (int64_t layer_index = 0; layer_index < spec_.block_count; ++layer_index) {
        const int64_t layer_started = monotonic_ns();
        const LayerWeights & layer = weights_.layers[static_cast<size_t>(layer_index)];
        Mamba3LayerState & state = mamba_state_[static_cast<size_t>(layer_index)];

        if (residual.empty()) {
            residual = x;
        } else {
            for (size_t index = 0; index < x.size(); ++index) {
                residual[index] += x[index];
            }
        }
        rms_norm_rows(residual.data(), layer.mamba_norm.data(), norm.data(), count,
                      n_embd, eps);
        matmul(layer.mamba_in, norm, count, bcx);

        for (int64_t token = 0; token < count; ++token) {
            const float * row = bcx.data() + token * d_in_proj;
            const float * zptr = row;
            const float * xptr = row + d_inner;
            const float * Bptr = row + 2 * d_inner;
            const float * Cptr = Bptr + bc_width;
            const float * dtptr = Cptr + bc_width;
            const float * dAptr = dtptr + nheads;
            const float * trapptr = dAptr + nheads;
            const float * angptr = trapptr + nheads;

            for (int64_t head = 0; head < nheads; ++head) {
                dt[static_cast<size_t>(head)] =
                    softplus(dtptr[head] + layer.mamba_dt_bias[static_cast<size_t>(head)]);
                float a = -heavy_tail(dAptr[head]);
                a = std::min(a, -static_cast<float>(spec_.mamba_A_floor));
                const float decay = std::exp(a * dt[static_cast<size_t>(head)]);
                const float trap = sigmoid(trapptr[head]);
                alpha[static_cast<size_t>(head)] = decay;
                beta[static_cast<size_t>(head)] =
                    (1.0f - trap) * dt[static_cast<size_t>(head)] * decay;
                gamma[static_cast<size_t>(head)] = trap * dt[static_cast<size_t>(head)];
            }
            for (int64_t head = 0; head < nheads; ++head) {
                for (int64_t angle = 0; angle < num_angles; ++angle) {
                    state.angle[static_cast<size_t>(head * num_angles + angle)] +=
                        std::tanh(angptr[angle]) * dt[static_cast<size_t>(head)] * pi;
                }
            }

            std::copy(Bptr, Bptr + bc_width, bnorm.begin());
            std::copy(Cptr, Cptr + bc_width, cnorm.begin());
            rms_norm_rows(bnorm.data(), layer.mamba_B_norm.data(), bnorm.data(),
                          rank * ngroups, d_state, eps);
            rms_norm_rows(cnorm.data(), layer.mamba_C_norm.data(), cnorm.data(),
                          rank * ngroups, d_state, eps);

            const int64_t heads_per_group = nheads / ngroups;
            for (int64_t head = 0; head < nheads; ++head) {
                const int64_t group = head / heads_per_group;
                for (int64_t r = 0; r < rank; ++r) {
                    const int64_t bc_offset = (r * ngroups + group) * d_state;
                    const int64_t head_offset = (head * rank + r) * d_state;
                    for (int64_t n = 0; n < d_state; ++n) {
                        k[static_cast<size_t>(head_offset + n)] =
                            bnorm[static_cast<size_t>(bc_offset + n)] +
                            layer.mamba_B_bias[static_cast<size_t>(head_offset + n)];
                        q[static_cast<size_t>(head_offset + n)] =
                            cnorm[static_cast<size_t>(bc_offset + n)] +
                            layer.mamba_C_bias[static_cast<size_t>(head_offset + n)];
                    }
                }
                for (int64_t r = 0; r < rank; ++r) {
                    const int64_t mimo_offset = (head * rank + r) * headdim;
                    for (int64_t p = 0; p < headdim; ++p) {
                        const float value = xptr[head * headdim + p];
                        vproj[static_cast<size_t>(mimo_offset + p)] =
                            value * layer.mamba_mimo_x[static_cast<size_t>(mimo_offset + p)];
                        zproj[static_cast<size_t>(mimo_offset + p)] =
                            zptr[head * headdim + p] *
                            layer.mamba_mimo_z[static_cast<size_t>(mimo_offset + p)];
                    }
                }
            }

            for (int64_t head = 0; head < nheads; ++head) {
                for (int64_t angle = 0; angle < num_angles; ++angle) {
                    const float theta = state.angle[static_cast<size_t>(head * num_angles + angle)];
                    const float cosine = std::cos(theta);
                    const float sine = std::sin(theta);
                    const int64_t first = 2 * angle;
                    const int64_t second = first + 1;
                    for (int64_t r = 0; r < rank; ++r) {
                        const int64_t base = (head * rank + r) * d_state;
                        const float q0 = q[static_cast<size_t>(base + first)];
                        const float q1 = q[static_cast<size_t>(base + second)];
                        q[static_cast<size_t>(base + first)] = q0 * cosine - q1 * sine;
                        q[static_cast<size_t>(base + second)] = q0 * sine + q1 * cosine;
                        const float k0 = k[static_cast<size_t>(base + first)];
                        const float k1 = k[static_cast<size_t>(base + second)];
                        k[static_cast<size_t>(base + first)] = k0 * cosine - k1 * sine;
                        k[static_cast<size_t>(base + second)] = k0 * sine + k1 * cosine;
                    }
                }
            }

            for (int64_t head = 0; head < nheads; ++head) {
                const float a = alpha[static_cast<size_t>(head)];
                const float b = beta[static_cast<size_t>(head)];
                const float g = gamma[static_cast<size_t>(head)];
                for (int64_t p = 0; p < headdim; ++p) {
                    const int64_t ssm_offset = (head * headdim + p) * d_state;
                    for (int64_t n = 0; n < d_state; ++n) {
                        float prev = 0.0f;
                        float curr = 0.0f;
                        for (int64_t r = 0; r < rank; ++r) {
                            const int64_t kv_offset = (head * rank + r);
                            prev += state.k[static_cast<size_t>(kv_offset * d_state + n)] *
                                    state.v[static_cast<size_t>(kv_offset * headdim + p)];
                            curr += k[static_cast<size_t>(kv_offset * d_state + n)] *
                                    vproj[static_cast<size_t>(kv_offset * headdim + p)];
                        }
                        state.ssm[static_cast<size_t>(ssm_offset + n)] =
                            a * state.ssm[static_cast<size_t>(ssm_offset + n)] +
                            b * prev + g * curr;
                    }
                }
                for (int64_t r = 0; r < rank; ++r) {
                    const int64_t kv_offset = (head * rank + r);
                    for (int64_t p = 0; p < headdim; ++p) {
                        float sum = 0.0f;
                        const int64_t ssm_offset = (head * headdim + p) * d_state;
                        for (int64_t n = 0; n < d_state; ++n) {
                            sum += state.ssm[static_cast<size_t>(ssm_offset + n)] *
                                   q[static_cast<size_t>(kv_offset * d_state + n)];
                        }
                        sum += layer.mamba_D[static_cast<size_t>(head)] *
                               vproj[static_cast<size_t>(kv_offset * headdim + p)];
                        const float zval = zproj[static_cast<size_t>(kv_offset * headdim + p)];
                        sum *= zval * sigmoid(zval);
                        out[static_cast<size_t>(kv_offset * headdim + p)] = sum;
                    }
                }
                for (int64_t p = 0; p < headdim; ++p) {
                    float sum = 0.0f;
                    for (int64_t r = 0; r < rank; ++r) {
                        const int64_t offset = (head * rank + r) * headdim + p;
                        sum += out[static_cast<size_t>(offset)] *
                               layer.mamba_mimo_o[static_cast<size_t>(offset)];
                    }
                    mixer_out[static_cast<size_t>(token * d_inner + head * headdim + p)] = sum;
                }
                for (int64_t r = 0; r < rank; ++r) {
                    const int64_t kv_offset = (head * rank + r);
                    for (int64_t n = 0; n < d_state; ++n) {
                        state.k[static_cast<size_t>(kv_offset * d_state + n)] =
                            k[static_cast<size_t>(kv_offset * d_state + n)];
                    }
                    for (int64_t p = 0; p < headdim; ++p) {
                        state.v[static_cast<size_t>(kv_offset * headdim + p)] =
                            vproj[static_cast<size_t>(kv_offset * headdim + p)];
                    }
                }
            }
        }

        matmul(layer.mamba_out, mixer_out, count, mixer_projected);
        for (size_t index = 0; index < residual.size(); ++index) {
            residual[index] += mixer_projected[index];
        }
        rms_norm_rows(residual.data(), layer.mamba_norm2.data(), norm2.data(), count,
                      n_embd, eps);
        matmul(layer.mamba_fc1, norm2, count, fc1);
        for (int64_t token = 0; token < count; ++token) {
            const float * source = fc1.data() + token * 2 * ffn_inner;
            float * target = activated.data() + token * ffn_inner;
            for (int64_t i = 0; i < ffn_inner; ++i) {
                target[i] = source[i] * silu(source[ffn_inner + i]);
            }
        }
        matmul(layer.mamba_fc2, activated, count, mlp_out);
        x = mlp_out;

        TraceEvent event;
        event.event = "layer";
        event.phase = count > 1 ? "prefill" : "decode";
        event.layer = spec_.layer_offset + layer_index;
        event.duration_ns = monotonic_ns() - layer_started;
        trace_->emit(event);
    }

    for (size_t index = 0; index < residual.size(); ++index) {
        residual[index] += x[index];
    }
    rms_norm_rows(residual.data(), weights_.output_norm.data(), norm.data(), count, n_embd,
                  eps);
    const int64_t output_rows =
        rows == LogitRows::all ? count : (rows == LogitRows::none ? 0 : 1);
    std::vector<float> logits;
    if (output_rows == 0) return logits;
    const float * output_input =
        rows == LogitRows::all ? norm.data() : norm.data() + (count - 1) * n_embd;
    logits.resize(static_cast<size_t>(output_rows * vocab));
    weights_.output_weights().matmul(output_input, output_rows, logits.data());
    return logits;
}

std::vector<float> LlamaCpu::forward(const std::vector<int32_t> & tokens,
                                     std::optional<int64_t> start_pos, LogitRows rows) {
    if (tokens.empty()) {
        throw UnsupportedOperationError("forward requires at least one token");
    }
    const int64_t start = start_pos.value_or(position_);
    if (start < 0) {
        throw UnsupportedOperationError("start_pos must be non-negative");
    }
    const int64_t count = static_cast<int64_t>(tokens.size());
    const int64_t end = start + count;
    if (end > context_length_) {
        throw UnsupportedOperationError("token positions [" + std::to_string(start) + ", " +
                                        std::to_string(end) + ") exceed context " +
                                        std::to_string(context_length_));
    }
    for (int32_t token : tokens) {
        if (token < 0 || token >= spec_.vocab_size) {
            throw UnsupportedOperationError("token id outside the vocabulary");
        }
    }
    if (spec_.architecture == "mamba3") {
        std::vector<float> logits = forward_mamba3(tokens, start, rows);
        position_ = end;
        return logits;
    }
    const int64_t n_embd = spec_.embedding_length;
    const int64_t n_rot = spec_.rope_dimension_count;
    const int64_t pairs = n_rot / 2;
    const int64_t vocab = spec_.vocab_size;
    const float scale = spec_.attention_scale > 0.0
                            ? static_cast<float>(spec_.attention_scale)
                            : 1.0f / std::sqrt(static_cast<float>(spec_.key_length));
    const int64_t forward_started = monotonic_ns();

    std::vector<float> x(static_cast<size_t>(count * n_embd));
    if (pending_hidden_ != nullptr) {
        if (pending_hidden_->size() != x.size()) {
            throw UnsupportedOperationError(
                "forward_hidden expects " + std::to_string(x.size()) + " values, got " +
                std::to_string(pending_hidden_->size()));
        }
        std::copy(pending_hidden_->begin(), pending_hidden_->end(), x.begin());
    } else {
        // Embedding gather. The row is dequantized on demand so the quantized
        // CPU path never materializes the whole token_embd table as float32.
        std::vector<float> embedding_row(static_cast<size_t>(n_embd));
        for (int64_t token = 0; token < count; ++token) {
            weights_.token_embd.row_to_float(tokens[static_cast<size_t>(token)],
                                             embedding_row.data());
            std::copy(embedding_row.begin(), embedding_row.end(), x.begin() + token * n_embd);
        }
        if (spec_.embedding_scale != 0.0 && spec_.embedding_scale != 1.0) {
            const float factor = static_cast<float>(spec_.embedding_scale);
            for (float & value : x) {
                value *= factor;
            }
        }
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
    std::vector<float> shortconv;
    std::vector<float> shortconv_out;
    std::vector<float> conv_sequence;
    std::vector<float> scores;
    std::vector<std::vector<float>> k_row;
    std::vector<std::vector<float>> v_row;
    std::vector<float> router_logits;
    std::vector<float> pre_router_logits;
    std::vector<float> moe_selection;
    std::vector<float> moe_gate;
    std::vector<float> moe_up;
    std::vector<float> moe_act;
    std::vector<float> moe_down;
    std::vector<int32_t> moe_order;

    for (int64_t layer = 0; layer < spec_.block_count; ++layer) {
        const int64_t layer_started = monotonic_ns();
        if (!capture_layers_.empty()) {
            const int64_t absolute = spec_.layer_offset + layer;
            if (std::find(capture_layers_.begin(), capture_layers_.end(), absolute) !=
                capture_layers_.end()) {
                captured_layers_.emplace_back(absolute, x);
            }
        }
        const LayerWeights & layer_weights = weights_.layers[static_cast<size_t>(layer)];
        const int64_t n_heads = spec_.head_count[static_cast<size_t>(layer)];
        const int64_t n_kv = spec_.head_count_kv[static_cast<size_t>(layer)];
        const int64_t head_dim = spec_.key_length;
        const int64_t q_dim = n_heads * head_dim;
        const int64_t kv_dim = n_kv * spec_.value_length;
        if (kv_dim != n_kv * head_dim) {
            throw UnsupportedOperationError(
                "CPU reference assumes key_length == value_length for attention");
        }
        if (n_kv > 0 && n_heads % n_kv != 0) {
            throw UnsupportedOperationError("head_count is not divisible by head_count_kv");
        }

        if (spec_.pre_attention_router && layer_weights.expert_count > 0) {
            pre_router_logits.resize(
                static_cast<size_t>(count * layer_weights.expert_count));
            layer_weights.router.matmul(x.data(), count, pre_router_logits.data());
        }
        rms_norm_rows(x.data(), layer_weights.attn_norm.data(), norm.data(), count, n_embd,
                      static_cast<float>(spec_.rms_epsilon));
        if (n_kv == 0) {
            // LFM2 causal depthwise short convolution:
            // y[t] = tap0*s[t-2] + tap1*s[t-1] + tap2*s[t], s = b*x.
            const int64_t l_cache = spec_.shortconv_l_cache;
            const int64_t dconv = l_cache - 1;
            const int64_t conv_stride = 3 * n_embd;
            matmul(layer_weights.shortconv_in, norm, count, shortconv);
            shortconv_out.assign(static_cast<size_t>(count * n_embd), 0.0f);
            conv_sequence.assign(static_cast<size_t>((dconv + count) * n_embd), 0.0f);
            std::vector<float> & state = conv_state_[static_cast<size_t>(layer)];
            std::copy(state.begin(), state.end(), conv_sequence.begin());
            for (int64_t token = 0; token < count; ++token) {
                for (int64_t channel = 0; channel < n_embd; ++channel) {
                    const float b = shortconv[static_cast<size_t>(token * conv_stride + channel)];
                    const float x =
                        shortconv[static_cast<size_t>(token * conv_stride + 2 * n_embd + channel)];
                    conv_sequence[static_cast<size_t>((dconv + token) * n_embd + channel)] = b * x;
                }
            }
            for (int64_t token = 0; token < count; ++token) {
                for (int64_t channel = 0; channel < n_embd; ++channel) {
                    float value = 0.0f;
                    for (int64_t tap = 0; tap < l_cache; ++tap) {
                        value += layer_weights.shortconv_taps[static_cast<size_t>(channel * l_cache + tap)] *
                                 conv_sequence[static_cast<size_t>((token + tap) * n_embd + channel)];
                    }
                    shortconv_out[static_cast<size_t>(token * n_embd + channel)] =
                        shortconv[static_cast<size_t>(token * conv_stride + n_embd + channel)] * value;
                }
            }
            std::copy(conv_sequence.end() - dconv * n_embd, conv_sequence.end(),
                      state.begin());
            matmul(layer_weights.shortconv_out, shortconv_out, count, projected);
        } else {
        matmul(layer_weights.wq, norm, count, q);
        matmul(layer_weights.wk, norm, count, k);
        matmul(layer_weights.wv, norm, count, v);
        auto add_bias = [&](std::vector<float> & values, const std::vector<float> & bias) {
            if (bias.empty()) {
                return;
            }
            for (int64_t token = 0; token < count; ++token) {
                for (int64_t index = 0; index < static_cast<int64_t>(bias.size()); ++index) {
                    values[static_cast<size_t>(token * bias.size() + index)] +=
                        bias[static_cast<size_t>(index)];
                }
            }
        };
        add_bias(q, layer_weights.bq);
        add_bias(k, layer_weights.bk);
        add_bias(v, layer_weights.bv);
        if (!layer_weights.q_norm.empty()) {
            const bool full_q_norm =
                layer_weights.q_norm.size() == static_cast<size_t>(q_dim);
            rms_norm_rows(q.data(), layer_weights.q_norm.data(), q.data(),
                          full_q_norm ? count : count * n_heads,
                          full_q_norm ? q_dim : head_dim,
                          static_cast<float>(spec_.rms_epsilon));
        }
        if (!layer_weights.k_norm.empty()) {
            const bool full_k_norm =
                layer_weights.k_norm.size() == static_cast<size_t>(kv_dim);
            rms_norm_rows(k.data(), layer_weights.k_norm.data(), k.data(),
                          full_k_norm ? count : count * n_kv,
                          full_k_norm ? kv_dim : head_dim,
                          static_cast<float>(spec_.rms_epsilon));
        }

        // RoPE on Q and K (adjacent pairs, or NeoX for Qwen/Gemma 3). Gemma 3
        // alternates a local base (sliding-window layers) with a global base;
        // the 4B variant also applies linear RoPE scaling to the global layers.
        const bool neox_rope = spec_.architecture == "qwen2" ||
                               spec_.architecture == "qwen3" ||
                               spec_.architecture == "qwen3moe" ||
                               spec_.architecture == "olmoe" ||
                               spec_.architecture == "gemma3" ||
                               (spec_.architecture == "lfm2" || spec_.architecture == "lfm2moe" || spec_.architecture == "smallthinker");
        const bool swa_layer = spec_.is_swa(layer);
        const double rope_base = swa_layer ? spec_.rope_freq_base_swa : spec_.rope_freq_base;
        const double rope_scale = swa_layer ? 1.0 : spec_.rope_scale;
        std::vector<float> angles(static_cast<size_t>(count * pairs));
        for (int64_t token = 0; token < count; ++token) {
            const double position = static_cast<double>(start + token) * rope_scale;
            for (int64_t pair = 0; pair < pairs; ++pair) {
                const double exponent =
                    -2.0 * static_cast<double>(pair) / static_cast<double>(n_rot);
                double theta = position * std::pow(rope_base, exponent);
                if (weights_.rope_freqs_present) {
                    theta /= static_cast<double>(weights_.rope_freqs[static_cast<size_t>(pair)]);
                }
                angles[static_cast<size_t>(token * pairs + pair)] = static_cast<float>(theta);
            }
        }
        auto apply_rope = [&](std::vector<float> & values, int64_t heads) {
            for (int64_t token = 0; token < count; ++token) {
                for (int64_t head = 0; head < heads; ++head) {
                    float * head_values = values.data() + (token * heads + head) * head_dim;
                    for (int64_t pair = 0; pair < pairs; ++pair) {
                        const float angle =
                            angles[static_cast<size_t>(token * pairs + pair)];
                        const float cosine = std::cos(angle);
                        const float sine = std::sin(angle);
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

        attention.assign(static_cast<size_t>(count * q_dim), 0.0f);
        const int64_t group = n_heads / n_kv;
        const bool paged_layer = kv_.spec().layer_paged(layer);
        const bool evict_layer = paged_layer && kv_.spec().recent > 0;
        auto compute_head = [&](int64_t token, int64_t head, const std::vector<float> & keys,
                                const std::vector<float> & values, int64_t first_position,
                                std::vector<float> & scores) {
            const int64_t absolute = start + token;
            const int64_t kv_head = head / group;
            const float * query = q.data() + (token * n_heads + head) * head_dim;
            scores.assign(static_cast<size_t>(absolute + 1), kNegInf);
            for (int64_t position = first_position; position <= absolute; ++position) {
                const float * key =
                    keys.data() + ((position - first_position) * n_kv + kv_head) * head_dim;
                float dot = 0.0f;
                for (int64_t dim = 0; dim < head_dim; ++dim) {
                    dot += query[dim] * key[dim];
                }
                scores[static_cast<size_t>(position)] = dot * scale;
            }
            float maximum = kNegInf;
            for (float score : scores) {
                maximum = std::max(maximum, score);
            }
            float total = 0.0f;
            for (float & score : scores) {
                score = std::exp(score - maximum);
                total += score;
            }
            const float inverse = 1.0f / total;
            float * output = attention.data() + (token * n_heads + head) * head_dim;
            for (int64_t position = first_position; position <= absolute; ++position) {
                const float probability = scores[static_cast<size_t>(position)] * inverse;
                const float * value =
                    values.data() + ((position - first_position) * n_kv + kv_head) * head_dim;
                for (int64_t dim = 0; dim < head_dim; ++dim) {
                    output[dim] += probability * value[dim];
                }
            }
        };

        auto compute_token_positions = [&](int64_t token,
                                           const std::vector<float> & keys,
                                           const std::vector<float> & values,
                                           int64_t limit) {
            const size_t retained =
                std::min(keys.size() / static_cast<size_t>(kv_dim),
                         static_cast<size_t>(std::max<int64_t>(0, limit)));
            for (int64_t head = 0; head < n_heads; ++head) {
                const int64_t kv_head = head / group;
                const float * query = q.data() + (token * n_heads + head) * head_dim;
                scores.assign(retained, kNegInf);
                for (size_t index = 0; index < retained; ++index) {
                    const float * key =
                        keys.data() + index * static_cast<size_t>(kv_dim) +
                        kv_head * head_dim;
                    float dot = 0.0f;
                    for (int64_t dim = 0; dim < head_dim; ++dim) {
                        dot += query[dim] * key[dim];
                    }
                    scores[index] = dot * scale;
                }
                float maximum = kNegInf;
                for (float score : scores) maximum = std::max(maximum, score);
                float total = 0.0f;
                for (float & score : scores) {
                    score = std::exp(score - maximum);
                    total += score;
                }
                const float inverse = total > 0.0f ? 1.0f / total : 0.0f;
                float * output = attention.data() + (token * n_heads + head) * head_dim;
                for (size_t index = 0; index < retained; ++index) {
                    const float probability = scores[index] * inverse;
                    const float * value =
                        values.data() + index * static_cast<size_t>(kv_dim) +
                        kv_head * head_dim;
                    for (int64_t dim = 0; dim < head_dim; ++dim) {
                        output[dim] += probability * value[dim];
                    }
                }
            }
        };

        if (swa_layer) {
            // A sliding-window layer uses a ring buffer. Write each token and
            // attend immediately so positions inside the current token's
            // window are still resident.
            const int64_t window = std::max<int64_t>(1, spec_.sliding_window);
            std::vector<float> key_row;
            std::vector<float> value_row;
            std::vector<float> window_keys;
            std::vector<float> window_values;
            for (int64_t token = 0; token < count; ++token) {
                key_row.assign(k.begin() + token * kv_dim,
                               k.begin() + (token + 1) * kv_dim);
                value_row.assign(v.begin() + token * kv_dim,
                                 v.begin() + (token + 1) * kv_dim);
                const int64_t absolute = start + token;
                kv_.write(layer, absolute, key_row, value_row);
                const int64_t first = std::max<int64_t>(0, absolute - window + 1);
                kv_.read_window(layer, first, absolute, window_keys, window_values);
                for (int64_t head = 0; head < n_heads; ++head)
                    compute_head(token, head, window_keys, window_values, first, scores);
            }
        } else if (paged_layer) {
            const int64_t block_size = kv_.spec().block_size;
            const int64_t sink_blocks =
                (kv_.spec().sinks + block_size - 1) / block_size;
            const int64_t physical_blocks =
                kv_.spec().layer_capacity(layer) / block_size;
            const int64_t recent_blocks = physical_blocks - sink_blocks;
            const size_t dim = static_cast<size_t>(kv_dim);
            std::vector<float> key_row;
            std::vector<float> value_row;
            std::vector<float> block_keys;
            std::vector<float> block_values;
            std::vector<float> gathered_keys;
            std::vector<float> gathered_values;
            auto append_block = [&](int64_t block, int64_t absolute) {
                if (!kv_.read_block(layer, block, block_keys, block_values)) return;
                for (int64_t offset = 0; offset < block_size; ++offset) {
                    const int64_t position = block * block_size + offset;
                    if (position > absolute) break;
                    gathered_keys.insert(
                        gathered_keys.end(),
                        block_keys.begin() + static_cast<std::ptrdiff_t>(offset * dim),
                        block_keys.begin() + static_cast<std::ptrdiff_t>((offset + 1) * dim));
                    gathered_values.insert(
                        gathered_values.end(),
                        block_values.begin() + static_cast<std::ptrdiff_t>(offset * dim),
                        block_values.begin() +
                            static_cast<std::ptrdiff_t>((offset + 1) * dim));
                }
            };

            if (evict_layer) {
                for (int64_t token = 0; token < count; ++token) {
                    key_row.assign(k.begin() + token * kv_dim,
                                   k.begin() + (token + 1) * kv_dim);
                    value_row.assign(v.begin() + token * kv_dim,
                                     v.begin() + (token + 1) * kv_dim);
                    const int64_t absolute = start + token;
                    kv_.write(layer, absolute, key_row, value_row);
                    gathered_keys.clear();
                    gathered_values.clear();
                    const int64_t current_block = absolute / block_size;
                    const int64_t first_recent =
                        std::max<int64_t>(sink_blocks, current_block - recent_blocks + 1);
                    for (int64_t block = 0; block < sink_blocks; ++block) {
                        append_block(block, absolute);
                    }
                    for (int64_t block = first_recent; block <= current_block; ++block) {
                        append_block(block, absolute);
                    }
                    compute_token_positions(token, gathered_keys, gathered_values, absolute + 1);
                }
            } else {
                k_row.resize(static_cast<size_t>(count));
                v_row.resize(static_cast<size_t>(count));
                for (int64_t token = 0; token < count; ++token) {
                    k_row[static_cast<size_t>(token)].assign(
                        k.begin() + token * kv_dim, k.begin() + (token + 1) * kv_dim);
                    v_row[static_cast<size_t>(token)].assign(
                        v.begin() + token * kv_dim, v.begin() + (token + 1) * kv_dim);
                    kv_.write(layer, start + token, k_row[static_cast<size_t>(token)],
                              v_row[static_cast<size_t>(token)]);
                }
                kv_.read_range(layer, start + count, gathered_keys, gathered_values);
                for (int64_t token = 0; token < count; ++token) {
                    compute_token_positions(token, gathered_keys, gathered_values,
                                            start + token + 1);
                }
            }
        } else {
            k_row.resize(static_cast<size_t>(count));
            v_row.resize(static_cast<size_t>(count));
            for (int64_t token = 0; token < count; ++token) {
                k_row[static_cast<size_t>(token)].assign(
                    k.begin() + token * kv_dim, k.begin() + (token + 1) * kv_dim);
                v_row[static_cast<size_t>(token)].assign(
                    v.begin() + token * kv_dim, v.begin() + (token + 1) * kv_dim);
                kv_.write(layer, start + token, k_row[static_cast<size_t>(token)],
                          v_row[static_cast<size_t>(token)]);
            }
            std::vector<float> compact_keys;
            std::vector<float> compact_values;
            const std::vector<float> * keys_ptr = nullptr;
            const std::vector<float> * values_ptr = nullptr;
            if (kv_.spec().dtype == "f32") {
                keys_ptr = &kv_.layer_keys(layer);
                values_ptr = &kv_.layer_values(layer);
            } else {
                kv_.read_range(layer, start + count, compact_keys, compact_values);
                keys_ptr = &compact_keys;
                values_ptr = &compact_values;
            }
            // K/V are immutable here. Parallelize independent heads without
            // changing the reduction order within a head or sharing scratch.
#ifdef _OPENMP
#pragma omp parallel for num_threads(cpu_threads()) schedule(static) private(scores) \
    if(count * n_heads * end >= 4096)
#endif
            for (int64_t head = 0; head < n_heads; ++head) {
                for (int64_t token = 0; token < count; ++token)
                    compute_head(token, head, *keys_ptr, *values_ptr, 0, scores);
            }
        }

        matmul(layer_weights.wo, attention, count, projected);
        }
        if (spec_.residual_scale != 1.0) {
            const float factor = static_cast<float>(spec_.residual_scale);
            for (float & value : projected) value *= factor;
        }
        if (!layer_weights.post_attention_norm.empty()) {
            rms_norm_rows(projected.data(), layer_weights.post_attention_norm.data(),
                          projected.data(), count, n_embd,
                          static_cast<float>(spec_.rms_epsilon));
        }
        for (size_t index = 0; index < x.size(); ++index) {
            x[index] += projected[index];
        }

        rms_norm_rows(x.data(), layer_weights.ffn_norm.data(), norm.data(), count, n_embd,
                      static_cast<float>(spec_.rms_epsilon));
        const bool gemma3 = spec_.architecture == "gemma3";
        if (layer_weights.expert_count > 0) {
            const int64_t experts = layer_weights.expert_count;
            const int64_t used = std::max<int64_t>(
                1, std::min<int64_t>(layer_weights.expert_used, experts));
            if (static_cast<int64_t>(layer_weights.gate_exps.size()) != experts ||
                static_cast<int64_t>(layer_weights.up_exps.size()) != experts ||
                static_cast<int64_t>(layer_weights.down_exps.size()) != experts) {
                throw UnsupportedModelError("MoE layer " + std::to_string(layer) +
                                            " has incomplete expert matrices");
            }
            router_logits.resize(static_cast<size_t>(count * experts));
            if (spec_.pre_attention_router) {
                router_logits = pre_router_logits;
            } else {
                layer_weights.router.matmul(norm.data(), count, router_logits.data());
            }
            projected.assign(static_cast<size_t>(count * n_embd), 0.0f);
            moe_order.resize(static_cast<size_t>(experts));
            moe_selection.resize(static_cast<size_t>(count * experts));
            for (int64_t token = 0; token < count; ++token) {
                float * row = router_logits.data() + token * experts;
                float * selection = moe_selection.data() + token * experts;
                if (spec_.expert_gating_func == 2) {
                    for (int64_t expert = 0; expert < experts; ++expert) {
                        row[expert] = 1.0f / (1.0f + std::exp(-row[expert]));
                    }
                } else {
                    float max_logit = row[0];
                    for (int64_t expert = 1; expert < experts; ++expert) {
                        max_logit = std::max(max_logit, row[expert]);
                    }
                    float total = 0.0f;
                    for (int64_t expert = 0; expert < experts; ++expert) {
                        row[expert] = std::exp(row[expert] - max_logit);
                        total += row[expert];
                    }
                    for (int64_t expert = 0; expert < experts; ++expert) {
                        row[expert] /= total;
                    }
                }
                for (int64_t expert = 0; expert < experts; ++expert) {
                    selection[expert] = row[expert];
                    if (!layer_weights.router_bias.empty()) {
                        selection[expert] +=
                            layer_weights.router_bias[static_cast<size_t>(expert)];
                    }
                }
                std::iota(moe_order.begin(), moe_order.end(), 0);
                std::partial_sort(moe_order.begin(), moe_order.begin() + used,
                                  moe_order.end(),
                                  [selection](int32_t left, int32_t right) {
                                      if (selection[left] != selection[right]) {
                                          return selection[left] > selection[right];
                                      }
                                      return left < right;
                                  });
                float weight_sum = 1.0f;
                if (layer_weights.moe_norm_weights) {
                    weight_sum = 0.0f;
                    for (int64_t index = 0; index < used; ++index) {
                        weight_sum += row[moe_order[static_cast<size_t>(index)]];
                    }
                    if (weight_sum <= 0.0f) weight_sum = 1.0f;
                }
                const float * norm_row = norm.data() + token * n_embd;
                for (int64_t index = 0; index < used; ++index) {
                    const int64_t expert = moe_order[static_cast<size_t>(index)];
                    const float expert_weight = row[expert] / weight_sum;
                    const CpuMatrix & gate_expert =
                        layer_weights.gate_exps[static_cast<size_t>(expert)];
                    const int64_t expert_ff = gate_expert.rows;
                    moe_gate.assign(static_cast<size_t>(expert_ff), 0.0f);
                    moe_up.assign(static_cast<size_t>(expert_ff), 0.0f);
                    gate_expert.matmul(norm_row, 1, moe_gate.data());
                    layer_weights.up_exps[static_cast<size_t>(expert)].matmul(
                        norm_row, 1, moe_up.data());
                    moe_act.resize(static_cast<size_t>(expert_ff));
                    for (int64_t dim = 0; dim < expert_ff; ++dim) {
                        const float gate_value = moe_gate[static_cast<size_t>(dim)];
                        const float activated_gate =
                            gemma3 ? gelu_tanh(gate_value)
                                   : (spec_.moe_relu ? std::max(0.0f, gate_value)
                                                     : silu(gate_value));
                        moe_act[static_cast<size_t>(dim)] =
                            activated_gate * moe_up[static_cast<size_t>(dim)];
                    }
                    moe_down.assign(static_cast<size_t>(n_embd), 0.0f);
                    layer_weights.down_exps[static_cast<size_t>(expert)].matmul(
                        moe_act.data(), 1, moe_down.data());
                    for (int64_t dim = 0; dim < n_embd; ++dim) {
                        projected[static_cast<size_t>(token * n_embd + dim)] +=
                            expert_weight * moe_down[static_cast<size_t>(dim)];
                    }
                }
            }
            if (spec_.residual_scale != 1.0) {
                const float factor = static_cast<float>(spec_.residual_scale);
                for (float & value : projected) value *= factor;
            }
        } else {
            gate.resize(static_cast<size_t>(count * layer_weights.w_gate.rows));
            up.resize(static_cast<size_t>(count * layer_weights.w_up.rows));
            if (!layer_weights.w_gate.matmul_pair(layer_weights.w_up, norm.data(),
                                                  count, gate.data(), up.data())) {
                matmul(layer_weights.w_gate, norm, count, gate);
                matmul(layer_weights.w_up, norm, count, up);
            }
            activated.resize(gate.size());
            for (size_t index = 0; index < gate.size(); ++index) {
                const float activated_gate =
                    gemma3 ? gelu_tanh(gate[index]) : silu(gate[index]);
                activated[index] = activated_gate * up[index];
            }
            matmul(layer_weights.w_down, activated, count, projected);
        }
        if (!layer_weights.post_ffw_norm.empty()) {
            rms_norm_rows(projected.data(), layer_weights.post_ffw_norm.data(),
                          projected.data(), count, n_embd,
                          static_cast<float>(spec_.rms_epsilon));
        }
        for (size_t index = 0; index < x.size(); ++index) {
            x[index] += projected[index];
        }
        float abs_max = 0.0f;
        for (float value : x) {
            abs_max = std::max(abs_max, std::fabs(value));
        }
        TraceEvent event;
        event.event = "layer";
        event.phase = count > 1 ? "prefill" : "decode";
        event.layer = spec_.layer_offset + layer;
        event.duration_ns = monotonic_ns() - layer_started;
        event.fields["x_abs_max"] = abs_max;
        trace_->emit(event);
    }

    if (!capture_layers_.empty()) {
        const int64_t final_layer = spec_.layer_offset + spec_.block_count;
        if (std::find(capture_layers_.begin(), capture_layers_.end(), final_layer) !=
            capture_layers_.end()) {
            captured_layers_.emplace_back(final_layer, x);
        }
    }

    if (output_hidden_) {
        output_hidden_ = false;
        return x;
    }
    rms_norm_rows(x.data(), weights_.output_norm.data(), norm.data(), count, n_embd,
                  static_cast<float>(spec_.rms_epsilon));
    const int64_t output_rows =
        rows == LogitRows::all ? count : (rows == LogitRows::none ? 0 : 1);
    std::vector<float> logits;
    if (output_rows > 0) {
        const float * output_input =
            rows == LogitRows::all ? norm.data() : norm.data() + (count - 1) * n_embd;
        logits.resize(static_cast<size_t>(output_rows * vocab));
        weights_.output_weights().matmul(output_input, output_rows, logits.data());
        if (spec_.logit_scale != 0.0 && spec_.logit_scale != 1.0) {
            const float factor = static_cast<float>(spec_.logit_scale);
            for (float & value : logits) value *= factor;
        }
    }
    if (spec_.final_logit_softcapping > 0.0) {
        const float cap = static_cast<float>(spec_.final_logit_softcapping);
        for (float & value : logits) {
            value = std::tanh(value / cap) * cap;
        }
    }
    position_ = end;

    TraceEvent event;
    event.event = "logits";
    event.phase = count > 1 ? "prefill" : "decode";
    event.duration_ns = monotonic_ns() - forward_started;
    event.fields["tokens"] = count;
    event.fields["vocab"] = vocab;
    trace_->emit(event);
    return logits;
}

std::vector<float> LlamaCpu::forward_hidden(const std::vector<float> & hidden, int64_t tokens,
                                           int64_t start_position, LogitRows rows) {
    if (tokens <= 0) {
        throw UnsupportedOperationError("forward_hidden requires at least one token");
    }
    const int64_t n_embd = spec_.embedding_length;
    if (hidden.size() != static_cast<size_t>(tokens * n_embd)) {
        throw UnsupportedOperationError(
            "forward_hidden expected " + std::to_string(tokens * n_embd) +
            " hidden values, got " + std::to_string(hidden.size()));
    }
    std::vector<int32_t> dummy(static_cast<size_t>(tokens), 0);
    pending_hidden_ = &hidden;
    try {
        std::vector<float> logits = forward(dummy, start_position, rows);
        pending_hidden_ = nullptr;
        return logits;
    } catch (...) {
        pending_hidden_ = nullptr;
        throw;
    }
}

std::vector<float> LlamaCpu::forward_embedding_hidden(
    const std::vector<int32_t> & tokens) {
    output_hidden_ = true;
    try {
        std::vector<float> hidden = forward(tokens, 0, LogitRows::none);
        output_hidden_ = false;
        return hidden;
    } catch (...) {
        output_hidden_ = false;
        throw;
    }
}

std::vector<float> LlamaCpu::forward_layer_hiddens(
    const std::vector<int32_t> & tokens, const std::vector<int64_t> & layers) {
    std::vector<float> hiddens;
    const auto logits = forward_capture(tokens, 0, layers, LogitRows::none, &hiddens);
    (void)logits;
    return hiddens;
}

std::vector<float> LlamaCpu::forward_capture(
    const std::vector<int32_t> & tokens, int64_t start,
    const std::vector<int64_t> & layers, LogitRows rows,
    std::vector<float> * hiddens) {
    hiddens->clear();
    if (layers.empty()) return forward(tokens, start, rows);
    capture_layers_ = layers;
    captured_layers_.clear();
    std::vector<float> logits;
    try {
        logits = forward(tokens, start, rows);
    } catch (...) {
        capture_layers_.clear();
        captured_layers_.clear();
        throw;
    }
    capture_layers_.clear();
    const int64_t n_embd = spec_.embedding_length;
    const int64_t count = static_cast<int64_t>(tokens.size());
    hiddens->reserve(layers.size() * static_cast<size_t>(count * n_embd));
    for (const int64_t layer : layers) {
        auto found = std::find_if(
            captured_layers_.begin(), captured_layers_.end(),
            [layer](const auto &entry) { return entry.first == layer; });
        if (found == captured_layers_.end()) {
            throw UnsupportedOperationError("layer " + std::to_string(layer) +
                                            " was not produced by the forward pass");
        }
        hiddens->insert(hiddens->end(), found->second.begin(), found->second.end());
    }
    captured_layers_.clear();
    return logits;
}

std::vector<uint8_t> LlamaCpu::snapshot_state() const {
    std::vector<uint8_t> out;
    auto append_raw = [&](const void * data, size_t bytes) {
        const uint8_t * ptr = static_cast<const uint8_t *>(data);
        out.insert(out.end(), ptr, ptr + bytes);
    };
    auto append_size = [&](size_t value) { append_raw(&value, sizeof(value)); };
    auto append_floats = [&](const std::vector<float> & values) {
        append_size(values.size());
        if (!values.empty()) append_raw(values.data(), values.size() * sizeof(float));
    };
    append_raw(&position_, sizeof(position_));
    const std::vector<uint8_t> kv = kv_.snapshot();
    append_size(kv.size());
    append_raw(kv.data(), kv.size());
    append_size(conv_state_.size());
    for (const auto & state : conv_state_) append_floats(state);
    append_size(mamba_state_.size());
    for (const auto & state : mamba_state_) {
        append_floats(state.angle);
        append_floats(state.ssm);
        append_floats(state.k);
        append_floats(state.v);
    }
    return out;
}

void LlamaCpu::restore_state(const std::vector<uint8_t> & state) {
    size_t offset = 0;
    auto read_raw = [&](void * data, size_t bytes) {
        if (offset + bytes > state.size()) {
            throw UnsupportedOperationError("truncated CPU session snapshot");
        }
        std::memcpy(data, state.data() + offset, bytes);
        offset += bytes;
    };
    auto read_size = [&]() {
        size_t value = 0;
        read_raw(&value, sizeof(value));
        return value;
    };
    auto read_floats = [&](std::vector<float> & values) {
        values.resize(read_size());
        if (!values.empty()) read_raw(values.data(), values.size() * sizeof(float));
    };
    read_raw(&position_, sizeof(position_));
    const size_t kv_size = read_size();
    std::vector<uint8_t> kv(kv_size);
    if (kv_size > 0) read_raw(kv.data(), kv_size);
    kv_.restore(kv);
    const size_t conv_size = read_size();
    if (conv_size != conv_state_.size()) {
        throw UnsupportedOperationError("CPU snapshot conv state count mismatch");
    }
    for (auto & values : conv_state_) read_floats(values);
    const size_t mamba_size = read_size();
    if (mamba_size != mamba_state_.size()) {
        throw UnsupportedOperationError("CPU snapshot Mamba state count mismatch");
    }
    for (auto & values : mamba_state_) {
        read_floats(values.angle);
        read_floats(values.ssm);
        read_floats(values.k);
        read_floats(values.v);
    }
    if (offset != state.size()) {
        throw UnsupportedOperationError("CPU snapshot has trailing bytes");
    }
    output_hidden_ = false;
    pending_hidden_ = nullptr;
}

GenerationResult LlamaCpu::generate(const std::vector<int32_t> & prompt_tokens,
                                    int64_t max_new_tokens,
                                    const std::vector<int32_t> & stop_ids,
                                    bool keep_prompt_logits, LogitRows prompt_rows,
                                    const SamplerParams & sampler,
                                    const std::vector<std::string> & stop_strings,
                                    const std::function<std::string(int32_t)> & token_text,
                                    bool logprobs, int64_t top_logprobs,
                                    const std::function<void(std::vector<float> &, const std::vector<int32_t> &)> &
                                        logits_filter,
                                    const std::function<std::string(const std::vector<int32_t> &)> &
                                        stop_condition) {
    GenerationConfig config;
    config.context_length = context_length_;
    config.vocab_size = spec_.vocab_size;
    config.max_batch = 0;  // forward() accepts the whole prompt
    config.prompt_logits_over_batch = true;
    config.emit_stop_token = true;
    config.token_text = token_text;
    config.reseed_per_request = true;

    GenerationSession session(
        config,
        [this](const std::vector<int32_t> & tokens, int64_t start, LogitRows rows,
               int32_t *) { return forward(tokens, start, rows); });

    GenerationRequest request;
    request.prompt_tokens = prompt_tokens;
    request.max_new_tokens = max_new_tokens;
    request.stop_ids = stop_ids;
    request.stop_strings = stop_strings;
    request.sampler = sampler;
    request.logprobs = logprobs;
    request.top_logprobs = top_logprobs;
    request.logits_filter = logits_filter;
    request.stop_condition = stop_condition;
    request.keep_prompt_logits = keep_prompt_logits;
    request.prompt_rows = prompt_rows;
    request.include_logits = keep_prompt_logits;
    request.include_top_k = true;
    request.top_k = top_k_;
    request.hooks.prefill_start = [this](int64_t prompt_count) {
        reset();
        TraceEvent event;
        event.event = "prefill_start";
        event.phase = "prefill";
        event.fields["prompt_tokens"] = prompt_count;
        trace_->emit(event);
    };
    request.hooks.prefill_end = [this](double seconds) {
        TraceEvent event;
        event.event = "prefill_end";
        event.phase = "prefill";
        event.duration_ns = static_cast<int64_t>(seconds * 1e9);
        trace_->emit(event);
    };
    request.hooks.decode_forward_end = [this](int32_t token, int64_t position,
                                              double seconds) {
        TraceEvent event;
        event.event = "decode_step";
        event.phase = "decode";
        event.token = token;
        event.duration_ns = static_cast<int64_t>(seconds * 1e9);
        event.fields["position"] = position;
        trace_->emit(event);
    };
    request.hooks.generation_end = [this](double seconds, int64_t generated,
                                          const std::string & stop_reason) {
        TraceEvent event;
        event.event = "generation_end";
        event.duration_ns = static_cast<int64_t>(seconds * 1e9);
        event.fields["generated_tokens"] = generated;
        event.fields["stop_reason"] = stop_reason;
        trace_->emit(event);
    };

    GenerationResult result = session.generate(request);
    result.kv_bytes = kv_bytes();
    result.weights = weights_.describe();
    return result;
}

} // namespace ih
