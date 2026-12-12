#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace ih {
namespace {

bool needs_transform(const SamplerParams & params) {
    return !params.logit_bias.empty() || params.repeat_penalty != 1.0 ||
           params.presence_penalty != 0.0 || params.frequency_penalty != 0.0;
}

double uniform01(std::mt19937_64 & rng) {
    // 53 random bits: the mantissa width of a double.
    return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
}

int32_t argmax_row(const float * row, int64_t count) {
    int32_t best = 0;
    double best_value = -std::numeric_limits<double>::infinity();
    for (int64_t index = 0; index < count; ++index) {
        const double value = row[index];
        if (std::isfinite(value) && value > best_value) {
            best_value = value;
            best = static_cast<int32_t>(index);
        }
    }
    return best;
}

struct Filtered {
    std::vector<int32_t> tokens;
    std::vector<double> weights;
};

Filtered filter_min_p(Filtered input, double min_p) {
    if (!(min_p > 0.0) || input.tokens.empty()) return input;
    Filtered out;
    double maximum = 0.0;
    for (double weight : input.weights) maximum = std::max(maximum, weight);
    if (!(maximum > 0.0)) return input;
    const double threshold = min_p * maximum;
    for (size_t index = 0; index < input.tokens.size(); ++index) {
        if (input.weights[index] >= threshold) {
            out.tokens.push_back(input.tokens[index]);
            out.weights.push_back(input.weights[index]);
        }
    }
    return out.tokens.empty() ? input : std::move(out);
}

Filtered filter_typical_p(Filtered input, double typical_p) {
    if (!(typical_p > 0.0 && typical_p < 1.0) || input.tokens.size() < 2) return input;
    double total = 0.0;
    for (double weight : input.weights) total += weight;
    if (!(total > 0.0)) return input;

    std::vector<double> probabilities(input.weights.size());
    double entropy = 0.0;
    for (size_t index = 0; index < input.weights.size(); ++index) {
        const double probability = input.weights[index] / total;
        probabilities[index] = probability;
        if (probability > 0.0) entropy -= probability * std::log(probability);
    }

    std::vector<size_t> order(input.tokens.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t left, size_t right) {
        const double left_key =
            std::fabs(entropy + std::log(std::max(probabilities[left], 1e-300)));
        const double right_key =
            std::fabs(entropy + std::log(std::max(probabilities[right], 1e-300)));
        return left_key < right_key;
    });

    Filtered out;
    double cumulative = 0.0;
    for (size_t index : order) {
        out.tokens.push_back(input.tokens[index]);
        out.weights.push_back(input.weights[index]);
        cumulative += probabilities[index];
        if (cumulative >= typical_p) break;
    }
    return out.tokens.empty() ? input : std::move(out);
}

Filtered filter_top_p(Filtered input, double top_p) {
    if (!(top_p > 0.0 && top_p < 1.0) || input.tokens.size() < 2) return input;
    std::vector<size_t> order(input.tokens.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t left, size_t right) {
        return input.weights[left] > input.weights[right];
    });
    double total = 0.0;
    for (double weight : input.weights) total += weight;
    if (!(total > 0.0)) return input;

    Filtered out;
    double cumulative = 0.0;
    for (size_t index : order) {
        out.tokens.push_back(input.tokens[index]);
        out.weights.push_back(input.weights[index]);
        cumulative += input.weights[index] / total;
        if (cumulative >= top_p) break;
    }
    return out.tokens.empty() ? input : std::move(out);
}

Filtered filter_top_k(Filtered input, int64_t top_k) {
    if (top_k <= 0 || static_cast<int64_t>(input.tokens.size()) <= top_k) return input;
    std::vector<size_t> order(input.tokens.size());
    std::iota(order.begin(), order.end(), 0);
    const size_t keep = static_cast<size_t>(top_k);
    std::nth_element(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep),
                     order.end(), [&](size_t left, size_t right) {
                         return input.weights[left] > input.weights[right];
                     });
    order.resize(keep);
    Filtered out;
    out.tokens.reserve(keep);
    out.weights.reserve(keep);
    for (size_t index : order) {
        out.tokens.push_back(input.tokens[index]);
        out.weights.push_back(input.weights[index]);
    }
    return out;
}

int32_t sample_core(const float * logits, int64_t count, const SamplerParams & params,
                    const std::vector<int32_t> & history, std::mt19937_64 & rng) {
    if (count <= 0) {
        throw std::runtime_error("cannot sample from an empty logits row");
    }

    std::vector<float> adjusted;
    const float * row = logits;
    if (needs_transform(params)) {
        adjusted.assign(logits, logits + count);
        apply_sampling_transforms(adjusted.data(), count, params, history);
        row = adjusted.data();
    }

    if (!(params.temperature > 0.0)) {
        return argmax_row(row, count);
    }

    const double inv_temperature = 1.0 / params.temperature;
    double maximum = -std::numeric_limits<double>::infinity();
    for (int64_t index = 0; index < count; ++index) {
        const double value = static_cast<double>(row[index]) * inv_temperature;
        if (std::isfinite(value)) maximum = std::max(maximum, value);
    }
    if (!std::isfinite(maximum)) return 0;

    Filtered filtered;
    filtered.tokens.reserve(static_cast<size_t>(count));
    filtered.weights.reserve(static_cast<size_t>(count));
    for (int64_t index = 0; index < count; ++index) {
        const double value = static_cast<double>(row[index]) * inv_temperature;
        if (!std::isfinite(value)) continue;
        filtered.tokens.push_back(static_cast<int32_t>(index));
        filtered.weights.push_back(std::exp(value - maximum));
    }
    if (filtered.tokens.empty()) return 0;

    filtered = filter_min_p(std::move(filtered), params.min_p);
    filtered = filter_typical_p(std::move(filtered), params.typical_p);
    filtered = filter_top_p(std::move(filtered), params.top_p);
    filtered = filter_top_k(std::move(filtered), params.top_k);

    double total = 0.0;
    for (double weight : filtered.weights) total += weight;
    if (!(total > 0.0)) return filtered.tokens.front();

    const double target = uniform01(rng) * total;
    double cumulative = 0.0;
    for (size_t index = 0; index < filtered.tokens.size(); ++index) {
        cumulative += filtered.weights[index];
        if (target < cumulative) return filtered.tokens[index];
    }
    return filtered.tokens.back();
}

}  // namespace

void apply_sampling_transforms(float * logits, int64_t count, const SamplerParams & params,
                               const std::vector<int32_t> & history) {
    if (logits == nullptr || count <= 0) return;

    for (const auto & entry : params.logit_bias) {
        if (entry.first >= 0 && entry.first < count && std::isfinite(entry.second)) {
            logits[entry.first] += entry.second;
        }
    }

    if (params.repeat_last_n <= 0 || history.empty()) return;
    const size_t window = static_cast<size_t>(
        std::min<int64_t>(params.repeat_last_n, static_cast<int64_t>(history.size())));
    std::unordered_map<int32_t, int64_t> counts;
    counts.reserve(window * 2);
    for (size_t index = history.size() - window; index < history.size(); ++index) {
        const int32_t token = history[index];
        if (token >= 0 && token < count) ++counts[token];
    }

    for (const auto & entry : counts) {
        const int32_t token = entry.first;
        const int64_t occurrences = entry.second;
        if (params.repeat_penalty > 0.0 && params.repeat_penalty != 1.0) {
            if (logits[token] > 0.0f) {
                logits[token] /= static_cast<float>(params.repeat_penalty);
            } else {
                logits[token] *= static_cast<float>(params.repeat_penalty);
            }
        }
        if (params.presence_penalty != 0.0) {
            logits[token] -= static_cast<float>(params.presence_penalty);
        }
        if (params.frequency_penalty != 0.0) {
            logits[token] -= static_cast<float>(params.frequency_penalty * occurrences);
        }
    }
}

void compute_logprobs(const float * logits, int64_t count, const SamplerParams & params,
                      const std::vector<int32_t> & history, int32_t chosen,
                      int64_t top_n, SamplingLogprobs & out) {
    out = SamplingLogprobs();
    if (logits == nullptr || count <= 0) return;

    std::vector<float> adjusted;
    const float * row = logits;
    if (needs_transform(params)) {
        adjusted.assign(logits, logits + count);
        apply_sampling_transforms(adjusted.data(), count, params, history);
        row = adjusted.data();
    }

    const double temperature = params.temperature > 0.0 ? params.temperature : 1.0;
    const double inv_temperature = 1.0 / temperature;
    double maximum = -std::numeric_limits<double>::infinity();
    for (int64_t index = 0; index < count; ++index) {
        const double value = static_cast<double>(row[index]) * inv_temperature;
        if (std::isfinite(value)) maximum = std::max(maximum, value);
    }
    if (!std::isfinite(maximum)) return;

    double total = 0.0;
    for (int64_t index = 0; index < count; ++index) {
        const double value = static_cast<double>(row[index]) * inv_temperature;
        if (std::isfinite(value)) total += std::exp(value - maximum);
    }
    if (!(total > 0.0)) return;
    const double logsumexp = maximum + std::log(total);

    auto logprob_of = [&](int32_t token) {
        if (token < 0 || token >= count) return -std::numeric_limits<float>::infinity();
        const double value = static_cast<double>(row[token]) * inv_temperature;
        return std::isfinite(value)
                   ? static_cast<float>(value - logsumexp)
                   : -std::numeric_limits<float>::infinity();
    };
    out.chosen_logprob = logprob_of(chosen);

    if (top_n <= 0) return;
    std::vector<int32_t> indices(static_cast<size_t>(count));
    std::iota(indices.begin(), indices.end(), 0);
    const size_t keep = static_cast<size_t>(std::min<int64_t>(top_n, count));
    std::partial_sort(
        indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(keep),
        indices.end(),
        [&](int32_t left, int32_t right) { return row[left] > row[right]; });
    out.top.reserve(keep);
    for (size_t index = 0; index < keep; ++index) {
        const int32_t token = indices[index];
        out.top.push_back({token, logprob_of(token)});
    }
}

int32_t sample_token(const float * logits, int64_t count, const SamplerParams & params,
                     const std::vector<int32_t> & history, std::mt19937_64 & rng) {
    return sample_core(logits, count, params, history, rng);
}

int32_t sample_token(const float * logits, int64_t count, const SamplerParams & params,
                     std::mt19937_64 & rng) {
    static const std::vector<int32_t> empty;
    return sample_core(logits, count, params, empty, rng);
}

Sampler::Sampler(const SamplerParams & params, uint64_t seed)
    : params_(params), rng_(seed) {}

int32_t Sampler::sample(const float * logits, int64_t count,
                        const std::vector<int32_t> & history) {
    return sample_core(logits, count, params_, history, rng_);
}

}  // namespace ih
