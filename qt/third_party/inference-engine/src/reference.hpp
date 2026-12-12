#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "json.hpp"

namespace ih {

struct ProcessOutput {
    int exit_code = -1;
    std::string standard_output;
    std::string standard_error;
};

// fork/exec with piped stdin/stdout/stderr. Used only to query llm.cpp's
// llama-tokenize in a validation gate; the engine never links llama.cpp.
ProcessOutput run_process(const std::vector<std::string> & argv, const std::string & input);

std::string find_llama_tokenize(const std::optional<std::string> & explicit_path);

std::optional<std::vector<int32_t>> parse_token_ids_line(const std::string & output);

struct ReferenceLogits {
    int32_t vocab_size = 0;
    int32_t row_count = 0;
    std::vector<float> rows; // row_count * vocab_size
    std::optional<std::vector<int32_t>> prompt_token_ids;
    std::optional<std::vector<int32_t>> generated_token_ids;
};

ReferenceLogits read_reference_logits(const std::string & prefix);

struct RowMetrics {
    int64_t row = 0;
    int32_t reference_top1 = 0;
    int32_t engine_top1 = 0;
    bool top1_match = false;
    int64_t topk_overlap = 0;
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rmse = 0.0;
    double kl_reference_engine = 0.0;

    Json describe(int64_t top_k) const;
};

RowMetrics compare_rows(const float * reference, const float * engine, int64_t vocab, int64_t row,
                        int64_t top_k);

Json logits_comparison_json(const std::string & model_path,
                            const std::optional<std::string> & model_sha256,
                            const std::string & backend, const std::string & device,
                            const ReferenceLogits & reference,
                            const std::vector<float> & engine_rows, int64_t engine_row_count,
                            int64_t top_k, double top1_min = 0.95,
                            double max_abs_limit = 1.0, double mean_kl_limit = 0.01);

} // namespace ih
