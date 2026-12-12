#pragma once

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace ih {

// Token sampling parameters. The order of transformations is fixed and
// documented in sampler.cpp: logit_bias -> penalties -> temperature ->
// min_p -> typical_p -> top_p -> top_k -> softmax -> inverse CDF.
struct SamplerParams {
    double temperature = 0.0;  // <= 0 keeps greedy decoding
    double top_p = 1.0;
    int64_t top_k = 0;  // 0 disables the top-k cut
    double min_p = 0.0;  // 0 disables min-p
    double typical_p = 1.0;  // 1 disables typical sampling
    double repeat_penalty = 1.0;  // 1 disables it
    int64_t repeat_last_n = 64;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    // (token id, bias) pairs. Applied before penalties.
    std::vector<std::pair<int32_t, float>> logit_bias;
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
};

// Applies logit_bias and the repetition/presence/frequency penalties in place.
// `history` is the prompt plus the tokens generated so far. The three penalties
// use the last `repeat_last_n` entries; repeat_penalty is applied once per
// distinct token (llama.cpp convention), presence once, frequency by count.
void apply_sampling_transforms(float * logits, int64_t count, const SamplerParams & params,
                               const std::vector<int32_t> & history);

// Samples one token. `history` can be empty. Uses an explicit inverse-CDF with
// std::mt19937_64 (not std::discrete_distribution) so a fixed seed is
// reproducible for the same standard library.
int32_t sample_token(const float * logits, int64_t count, const SamplerParams & params,
                     const std::vector<int32_t> & history, std::mt19937_64 & rng);

// Backward-compatible overload without penalty history.
int32_t sample_token(const float * logits, int64_t count, const SamplerParams & params,
                     std::mt19937_64 & rng);

struct TokenLogprob {
    int32_t token = 0;
    float logprob = 0.0f;
};

struct SamplingLogprobs {
    float chosen_logprob = 0.0f;
    std::vector<TokenLogprob> top;
};

// Log-probabilities of the sampling distribution after logit_bias, penalties
// and temperature, BEFORE min_p/typical_p/top_p/top_k truncation. When
// temperature <= 0 the untempered distribution (temperature 1) is used so a
// greedy token still has a well-defined logprob. `top_n` <= 0 skips the list.
void compute_logprobs(const float * logits, int64_t count, const SamplerParams & params,
                      const std::vector<int32_t> & history, int32_t chosen,
                      int64_t top_n, SamplingLogprobs & out);

// Stateful sampler used by GenerationSession. `configure` changes parameters
// without resetting the RNG; `reseed` restarts the stream explicitly.
class Sampler {
public:
    explicit Sampler(const SamplerParams & params = SamplerParams(),
                     uint64_t seed = 0x9e3779b97f4a7c15ULL);

    void configure(const SamplerParams & params) { params_ = params; }
    void reseed(uint64_t seed) { rng_.seed(seed); }
    const SamplerParams & params() const { return params_; }

    int32_t sample(const float * logits, int64_t count,
                   const std::vector<int32_t> & history);

private:
    SamplerParams params_;
    std::mt19937_64 rng_;
};

}  // namespace ih
