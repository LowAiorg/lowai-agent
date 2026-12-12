#include "perplexity.hpp"

#include <cmath>
#include <vector>

#include "errors.hpp"
#include "gpu_model.hpp"
#include "hybrid_model.hpp"
#include "util.hpp"

namespace ih {

Json PerplexityResult::describe() const {
    Json out = Json::object();
    out["chunks"] = chunks;
    out["context_length"] = context_length;
    out["first_scored"] = first_scored;
    out["scored_tokens"] = scored_tokens;
    out["nll"] = nll;
    out["ppl"] = ppl;
    out["seconds"] = seconds;
    out["token_count"] = token_count;
    out["scored_tokens_s"] = seconds > 0.0 ? Json(static_cast<double>(scored_tokens) / seconds)
                                           : Json(nullptr);
    return out;
}

namespace {

template <typename Model>
PerplexityResult compute_perplexity_impl(Model & cpu, const GgufTokenizer & tokenizer,
                                         const std::string & text, int64_t context_length,
                                         std::optional<int64_t> chunks, bool add_bos) {
    if (context_length < 2) {
        throw UnsupportedOperationError("perplexity context must be >= 2");
    }
    const int64_t started = monotonic_ns();
    std::vector<int32_t> token_ids = tokenizer.encode(text, false, true);
    const auto & metadata = tokenizer.metadata();
    if (add_bos) {
        if (!metadata.bos_id) {
            throw UnsupportedOperationError("add_bos requested but tokenizer has no BOS id");
        }
        token_ids.insert(token_ids.begin(), static_cast<int32_t>(*metadata.bos_id));
    }
    if (static_cast<int64_t>(token_ids.size()) < 2 * context_length) {
        throw UnsupportedOperationError(
            "corpus tokenizes to " + std::to_string(token_ids.size()) +
            " tokens; need at least " + std::to_string(2 * context_length) + " for context " +
            std::to_string(context_length));
    }
    int64_t chunk_count = static_cast<int64_t>(token_ids.size()) / context_length;
    if (chunks) {
        chunk_count = std::min(chunk_count, std::max<int64_t>(0, *chunks));
    }
    if (chunk_count <= 0) {
        throw UnsupportedOperationError("no complete chunk is available");
    }
    const int64_t first = context_length / 2;
    double total_nll = 0.0;
    int64_t scored = 0;

    for (int64_t chunk = 0; chunk < chunk_count; ++chunk) {
        const int64_t start = chunk * context_length;
        std::vector<int32_t> segment(token_ids.begin() + start,
                                     token_ids.begin() + start + context_length);
        if (add_bos && metadata.bos_id) {
            segment[0] = static_cast<int32_t>(*metadata.bos_id);
        }
        cpu.reset();
        const std::vector<float> logits = cpu.forward(segment);
        const int64_t vocab = tokenizer.metadata().vocab_size;
        for (int64_t row = first; row < context_length - 1; ++row) {
            const float * values = logits.data() + row * vocab;
            float maximum = values[0];
            for (int64_t index = 1; index < vocab; ++index) {
                maximum = std::max(maximum, values[index]);
            }
            double sum = 0.0;
            for (int64_t index = 0; index < vocab; ++index) {
                sum += std::exp(static_cast<double>(values[index] - maximum));
            }
            const double log_sum_exp = static_cast<double>(maximum) + std::log(sum);
            const int32_t target = segment[static_cast<size_t>(row + 1)];
            total_nll += log_sum_exp - static_cast<double>(values[target]);
            ++scored;
        }
    }

    PerplexityResult result;
    result.chunks = chunk_count;
    result.context_length = context_length;
    result.first_scored = first;
    result.scored_tokens = scored;
    result.nll = total_nll / static_cast<double>(scored);
    result.ppl = std::exp(result.nll);
    result.seconds = static_cast<double>(monotonic_ns() - started) / 1e9;
    result.token_count = static_cast<int64_t>(token_ids.size());
    return result;
}

} // namespace

PerplexityResult compute_perplexity(LlamaCpu & cpu, const GgufTokenizer & tokenizer,
                                    const std::string & text, int64_t context_length,
                                    std::optional<int64_t> chunks, bool add_bos) {
    return compute_perplexity_impl(cpu, tokenizer, text, context_length, chunks, add_bos);
}

PerplexityResult compute_perplexity_opencl(OpenCLModel & model,
                                           const GgufTokenizer & tokenizer,
                                           const std::string & text, int64_t context_length,
                                           std::optional<int64_t> chunks, bool add_bos) {
    return compute_perplexity_impl(model, tokenizer, text, context_length, chunks, add_bos);
}

PerplexityResult compute_perplexity_hybrid(HybridModel & model,
                                           const GgufTokenizer & tokenizer,
                                           const std::string & text, int64_t context_length,
                                           std::optional<int64_t> chunks, bool add_bos) {
    return compute_perplexity_impl(model, tokenizer, text, context_length, chunks, add_bos);
}

} // namespace ih
