#pragma once

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "cpu.hpp"      // GenerationResult, StepResult, LogitRows
#include "sampler.hpp"  // SamplerParams, Sampler

namespace ih {

// Hooks let each backend preserve its own evidence without coupling the
// generation loop to OpenCL markers or TraceEvent.
struct GenerationHooks {
    std::function<void(int64_t prompt_tokens)> prefill_start;
    std::function<void(double seconds)> prefill_end;
    // CPU emits decode_forward_end as `decode_step`; OpenCL wraps the forward
    // with its decode_start/decode_end markers.
    std::function<void(int32_t token, int64_t position)> decode_forward_start;
    std::function<void(int32_t token, int64_t position, double seconds)> decode_forward_end;
    // Emitted after a token is accepted (not a stop token), before the next
    // forward. `token` is the raw token; `text_delta` is the safe UTF-8 text
    // (stop strings and incomplete characters already withheld).
    std::function<void(int32_t token, int64_t position)> token;
    std::function<void(const std::string & text)> text_delta;
    std::function<void(double seconds, int64_t generated, const std::string & stop_reason)>
        generation_end;
};

struct GenerationConfig {
    int64_t context_length = 0;
    int64_t vocab_size = 0;
    // 0 means the caller's forward already chunks the prompt.
    int64_t max_batch = 0;
    // Some MoE paths must prefill one token at a time for small prompts.
    bool tokenwise_prefill = false;
    int64_t tokenwise_prefill_limit = 8;
    // OpenCL cannot return prompt logits for a prompt split across batches.
    bool prompt_logits_over_batch = true;
    // GPU greedy projection returns the winning token through the pointer.
    bool use_greedy_token = false;
    // The current backend generate() records the stop token; chat does not.
    bool emit_stop_token = true;
    // Per-token text for string stops and streaming. Required when the request
    // declares stop strings.
    std::function<std::string(int32_t)> token_text;
    // Single-request backends reseed from request.sampler.seed. Multi-turn
    // consumers (chat/agent) keep the RNG advancing across calls.
    bool reseed_per_request = false;
};

using GenerationForward = std::function<std::vector<float>(
    const std::vector<int32_t> & tokens, int64_t start_pos, LogitRows rows,
    int32_t * greedy_token)>;

struct GenerationRequest {
    std::vector<int32_t> prompt_tokens;
    // Multi-turn chat reuses the KV prefix and starts after it.
    int64_t start_position = 0;
    // Tokens already in the KV prefix. They do not run through the model again
    // but must be visible to repetition/presence/frequency penalties.
    std::vector<int32_t> history_prefix;
    int64_t max_new_tokens = 0;
    std::vector<int32_t> stop_ids;
    std::vector<std::string> stop_strings;
    // Optional grammar/tool mask: called with a mutable copy of the raw logits
    // before sampling. `generated` is the tokens accepted so far.
    std::function<void(std::vector<float> &, const std::vector<int32_t> &)> logits_filter;
    // Called after a token is accepted. Returning a non-empty finish reason
    // stops generation (for example "tool_calls" when a grammar completes).
    std::function<std::string(const std::vector<int32_t> &)> stop_condition;
    bool keep_prompt_logits = false;
    LogitRows prompt_rows = LogitRows::last;
    // Retaining one full logits row per token costs vocab*4 bytes. It is only
    // needed by --logits-output; top-k is cheap and stays available.
    bool include_logits = false;
    bool include_top_k = true;
    int64_t top_k = 8;
    // Log-probability of the chosen token and, optionally, its top-N
    // alternatives. Computed from the adjusted distribution before truncation.
    bool logprobs = false;
    int64_t top_logprobs = 0;
    SamplerParams sampler;
    GenerationHooks hooks;
    // Opt in per request. Sampling transforms and consumers of logits keep the
    // normal host path. A fixed token can still be imposed after projection.
    bool use_greedy_token = false;
    std::function<int32_t(const std::vector<int32_t> &)> forced_token;
};

// One generation loop for CPU, OpenCL and hybrid backends. The session owns
// the RNG, so a caller can reuse it across chat turns and reseed explicitly.
class GenerationSession {
public:
    GenerationSession(GenerationConfig config, GenerationForward forward,
                      uint64_t seed = 0x9e3779b97f4a7c15ULL);

    void reseed(uint64_t seed) { sampler_.reseed(seed); }

    GenerationResult generate(const GenerationRequest & request);

private:
    GenerationConfig config_;
    GenerationForward forward_;
    Sampler sampler_;
};

}  // namespace ih
