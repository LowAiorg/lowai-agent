#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.hpp"
#include "sampler.hpp"
#include "kv_cache.hpp"
#include "trace.hpp"
#include "weights.hpp"

namespace ih {

struct StepResult {
    int32_t token = 0;
    int64_t position = 0;
    std::vector<float> logits;
    std::vector<std::pair<int32_t, float>> top_k;
    bool has_logprob = false;
    float logprob = 0.0f;
    std::vector<std::pair<int32_t, float>> top_logprobs;
    double seconds = 0.0;

    Json describe(bool include_logits) const;
};

struct GenerationResult {
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> generated_tokens;
    std::vector<StepResult> steps;
    double prefill_seconds = 0.0;
    double total_seconds = 0.0;
    std::string stop_reason;    // length | stop_token | stop_string | stop_condition
    std::string finish_reason;  // length | stop | tool_calls
    std::string output_text;    // streamed text, excluding stop strings
    uint64_t kv_bytes = 0;
    Json weights;
    std::vector<float> prompt_logits;

    Json describe(bool include_logits) const;
};

// Which logits rows a forward pass must project. `last` still runs the whole
// prompt through the transformer but asks only for the final row, avoiding the
// count × vocab projection that dominates long prompts.
enum class LogitRows { all, last, none };

// Float32 CPU reference for one Llama family configuration. It is a
// correctness path: dense KV, explicit operations and localizable logits.
class LlamaCpu {
public:
    LlamaCpu(const LlamaWeights & weights, int64_t context_length,
             TraceSink * trace = nullptr, int64_t top_k = 8,
             const std::string & kv_dtype = "f32", bool swa_kv = true,
             bool paged = false, int64_t block_size = 256, int64_t sinks = 0,
             int64_t recent = 0);

    struct Mamba3LayerState {
        std::vector<float> angle;
        std::vector<float> ssm;
        std::vector<float> k;
        std::vector<float> v;
    };

    void reset();
    // Keep an exact prefix of a dense KV cache. Returns false if the model
    // needs recurrent state or the cache cannot retain all earlier positions.
    bool rewind_dense(int64_t length);
    std::vector<float> forward(const std::vector<int32_t> & tokens,
                               std::optional<int64_t> start_pos = std::nullopt,
                               LogitRows rows = LogitRows::all);
    // Runs the tail layers starting from a hidden state produced by the GPU
    // prefix. `hidden` is [tokens][embedding_length] in row-major order.
    std::vector<float> forward_hidden(const std::vector<float> & hidden, int64_t tokens,
                                      int64_t start_position,
                                      LogitRows rows = LogitRows::all);
    // Full forward without the output projection; returns [tokens][n_embd].
    std::vector<float> forward_embedding_hidden(const std::vector<int32_t> & tokens);
    // Hidden state after each requested layer (absolute layer ids). The result
    // is [requested_layer][token][n_embd] in the order given. Used by draft
    // models such as DFlash that fuse several target layers.
    std::vector<float> forward_layer_hiddens(
        const std::vector<int32_t> & tokens, const std::vector<int64_t> & layers);
    // Combined projection + layer capture for speculative verification: returns
    // the selected logit rows and fills `hiddens` as [layer][token][n_embd].
    std::vector<float> forward_capture(const std::vector<int32_t> & tokens,
                                       int64_t start,
                                       const std::vector<int64_t> & layers,
                                       LogitRows rows,
                                       std::vector<float> * hiddens);
    GenerationResult generate(
        const std::vector<int32_t> & prompt_tokens, int64_t max_new_tokens,
        const std::vector<int32_t> & stop_ids = {}, bool keep_prompt_logits = false,
        LogitRows prompt_rows = LogitRows::last,
        const SamplerParams & sampler = SamplerParams(),
        const std::vector<std::string> & stop_strings = {},
        const std::function<std::string(int32_t)> & token_text = {},
        bool logprobs = false, int64_t top_logprobs = 0,
        const std::function<void(std::vector<float> &, const std::vector<int32_t> &)> &
            logits_filter = {},
        const std::function<std::string(const std::vector<int32_t> &)> & stop_condition = {});

    uint64_t kv_bytes() const { return kv_.memory_bytes(); }
    int64_t position() const { return kv_.length(); }
    // Session snapshot: KV, shortconv/Mamba state and absolute position.
    std::vector<uint8_t> snapshot_state() const;
    void restore_state(const std::vector<uint8_t> & state);
    const ReferenceKVCache & kv_cache() const { return kv_; }

private:
    bool output_hidden_ = false;
    // Layer capture for draft encoders (DFlash/EAGLE). Absolute ids, matched
    // against spec_.layer_offset + layer before storing the residual stream.
    std::vector<int64_t> capture_layers_;
    std::vector<std::pair<int64_t, std::vector<float>>> captured_layers_;
    std::vector<float> forward_mamba3(const std::vector<int32_t> & tokens, int64_t start,
                                      LogitRows rows);
    const LlamaWeights & weights_;
    ArchitectureSpec spec_;
    const std::vector<float> * pending_hidden_ = nullptr;
    int64_t context_length_ = 0;
    int64_t top_k_ = 8;
    ReferenceKVCache kv_;
    std::vector<std::vector<float>> conv_state_;
    std::vector<Mamba3LayerState> mamba_state_;
    TraceSink * trace_ = nullptr;
    NullTraceSink null_trace_;
    int64_t position_ = 0;
};

void rms_norm_rows(const float * input, const float * weight, float * output, int64_t rows,
                   int64_t cols, float epsilon);
float silu(float value);

} // namespace ih
