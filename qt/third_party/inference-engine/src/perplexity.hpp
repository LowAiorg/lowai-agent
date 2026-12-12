#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "cpu.hpp"
#include "json.hpp"
#include "tokenizer.hpp"

namespace ih {

class OpenCLModel;
class HybridModel;

struct PerplexityResult {
    int64_t chunks = 0;
    int64_t context_length = 0;
    int64_t first_scored = 0;
    int64_t scored_tokens = 0;
    double nll = 0.0;
    double ppl = 0.0;
    double seconds = 0.0;
    int64_t token_count = 0;

    Json describe() const;
};

// Matches the laboratory / llama-perplexity definition: BOS at the start of
// every chunk and only the second half of each context contributes to NLL.
PerplexityResult compute_perplexity(LlamaCpu & cpu, const GgufTokenizer & tokenizer,
                                    const std::string & text, int64_t context_length,
                                    std::optional<int64_t> chunks, bool add_bos = true);

PerplexityResult compute_perplexity_opencl(OpenCLModel & model,
                                           const GgufTokenizer & tokenizer,
                                           const std::string & text, int64_t context_length,
                                           std::optional<int64_t> chunks, bool add_bos = true);

PerplexityResult compute_perplexity_hybrid(HybridModel & model,
                                           const GgufTokenizer & tokenizer,
                                           const std::string & text, int64_t context_length,
                                           std::optional<int64_t> chunks, bool add_bos = true);

} // namespace ih
