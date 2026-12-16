#include "generation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "errors.hpp"
#include "repetition.hpp"
#include "stop.hpp"
#include "util.hpp"

namespace ih {
namespace {

std::vector<std::pair<int32_t, float>> top_k_row(const float * row, int64_t count,
                                                 int64_t k) {
    std::vector<int32_t> indices(static_cast<size_t>(count));
    std::iota(indices.begin(), indices.end(), 0);
    const size_t limit = static_cast<size_t>(std::min<int64_t>(k, count));
    std::partial_sort(
        indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(limit),
        indices.end(), [row](int32_t left, int32_t right) { return row[left] > row[right]; });
    std::vector<std::pair<int32_t, float>> result;
    result.reserve(limit);
    for (size_t index = 0; index < limit; ++index) {
        result.emplace_back(indices[index], row[indices[index]]);
    }
    return result;
}

}  // namespace

GenerationSession::GenerationSession(GenerationConfig config, GenerationForward forward,
                                     uint64_t seed)
    : config_(config), forward_(std::move(forward)), sampler_(SamplerParams(), seed) {
    if (!forward_) {
        throw UsageError("generation session requires a forward callback");
    }
}

GenerationResult GenerationSession::generate(const GenerationRequest & request) {
    if (request.prompt_tokens.empty()) {
        throw UnsupportedOperationError("generation requires at least one prompt token");
    }
    if (request.max_new_tokens < 0) {
        throw UnsupportedOperationError("max_new_tokens must be non-negative");
    }
    if (request.start_position < 0) {
        throw UnsupportedOperationError("start_position must be non-negative");
    }
    if (!request.stop_strings.empty() && !config_.token_text) {
        throw UsageError("stop strings require an incremental token decoder");
    }
    const auto & params = request.sampler;
    const bool greedy = config_.use_greedy_token ||
        (request.use_greedy_token && params.temperature == 0.0 &&
         params.repeat_penalty == 1.0 && params.presence_penalty == 0.0 &&
         params.frequency_penalty == 0.0 && params.logit_bias.empty() &&
         !request.logits_filter && !request.keep_prompt_logits && !request.include_logits &&
         !request.include_top_k && !request.logprobs && request.top_logprobs == 0 &&
         request.prompt_rows == LogitRows::last);
    if (greedy && request.logits_filter) {
        throw UsageError("logits_filter is not available with GPU greedy projection");
    }
    if (request.top_logprobs < 0) {
        throw UsageError("top_logprobs must be non-negative");
    }
    const bool want_logprobs = request.logprobs || request.top_logprobs > 0;
    if (want_logprobs && greedy) {
        throw UsageError("logprobs are not available with GPU greedy projection");
    }
    const int64_t prompt_count = static_cast<int64_t>(request.prompt_tokens.size());
    const int64_t end_position =
        request.start_position + prompt_count + request.max_new_tokens;
    if (end_position > config_.context_length) {
        throw UnsupportedOperationError("prompt + max_new_tokens exceeds context");
    }
    const int64_t vocab = config_.vocab_size;
    if (vocab <= 0) {
        throw UnsupportedOperationError("generation requires a positive vocabulary size");
    }

    sampler_.configure(request.sampler);
    if (config_.reseed_per_request) {
        sampler_.reseed(request.sampler.seed);
    }

    const LogitRows effective_rows =
        request.keep_prompt_logits
            ? LogitRows::all
            : (request.prompt_rows == LogitRows::none ? LogitRows::last
                                                      : request.prompt_rows);

    if (request.keep_prompt_logits && !config_.prompt_logits_over_batch &&
        config_.max_batch > 0 && prompt_count > config_.max_batch) {
        throw UnsupportedOperationError(
            "prompt exceeds the OpenCL prefill batch and prompt logits were requested");
    }

    if (request.hooks.prefill_start) {
        request.hooks.prefill_start(prompt_count);
    }

    int32_t selected_token = 0;
    int32_t * selection = greedy ? &selected_token : nullptr;

    const double prefill_started = static_cast<double>(monotonic_ns()) / 1e9;
    std::vector<float> prompt_logits;
    std::vector<float> logits;

    auto run_chunk = [&](const std::vector<int32_t> & chunk, int64_t position,
                         bool last) {
        const LogitRows rows = request.keep_prompt_logits
                                   ? LogitRows::all
                                   : (last ? effective_rows : LogitRows::none);
        std::vector<float> out = forward_(chunk, position, rows, selection);
        if (request.keep_prompt_logits) {
            prompt_logits.insert(prompt_logits.end(), out.begin(), out.end());
        }
        return out;
    };

    const bool tokenwise =
        config_.tokenwise_prefill && prompt_count <= config_.tokenwise_prefill_limit;
    const int64_t batch =
        config_.max_batch > 0 ? config_.max_batch : std::max<int64_t>(1, prompt_count);

    if (tokenwise) {
        for (int64_t index = 0; index < prompt_count; ++index) {
            const std::vector<int32_t> one{request.prompt_tokens[static_cast<size_t>(index)]};
            logits = run_chunk(one, request.start_position + index,
                               index + 1 == prompt_count);
        }
    } else {
        for (int64_t offset = 0; offset < prompt_count; offset += batch) {
            const int64_t count = std::min<int64_t>(batch, prompt_count - offset);
            std::vector<int32_t> chunk(
                request.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                request.prompt_tokens.begin() + static_cast<std::ptrdiff_t>(offset + count));
            logits = run_chunk(chunk, request.start_position + offset,
                               offset + count >= prompt_count);
        }
    }

    const double prefill_seconds = static_cast<double>(monotonic_ns()) / 1e9 - prefill_started;
    if (request.hooks.prefill_end) {
        request.hooks.prefill_end(prefill_seconds);
    }

    GenerationResult result;
    result.prompt_tokens = request.prompt_tokens;
    result.prefill_seconds = prefill_seconds;
    result.finish_reason = "length";
    if (request.keep_prompt_logits) {
        result.prompt_logits = prompt_logits;
    }

    // Decode always consumes one row. Projecting `all` during prefill keeps the
    // last row here so no backend-specific row arithmetic leaks into callers.
    if (!greedy) {
        if (static_cast<int64_t>(logits.size()) < vocab) {
            throw UnsupportedOperationError("prefill did not return a logits row");
        }
        logits.assign(logits.end() - vocab, logits.end());
    }

    std::unique_ptr<StopController> text_controller;
    if (config_.token_text) {
        text_controller = std::make_unique<StopController>(request.stop_strings);
    }
    auto emit_text = [&](const std::string & text) {
        if (text.empty()) return;
        result.output_text += text;
        if (request.hooks.text_delta) request.hooks.text_delta(text);
    };
    auto flush_text = [&]() {
        if (text_controller) emit_text(text_controller->flush());
    };

    std::vector<int32_t> history;
    std::vector<size_t> outputEnds;
    outputEnds.reserve(static_cast<size_t>(request.max_new_tokens));
    history.reserve(static_cast<size_t>(request.history_prefix.size() + prompt_count +
                                        request.max_new_tokens));
    history.insert(history.end(), request.history_prefix.begin(),
                   request.history_prefix.end());
    history.insert(history.end(), request.prompt_tokens.begin(),
                   request.prompt_tokens.end());

    const double decode_started = static_cast<double>(monotonic_ns()) / 1e9;
    double step_seconds = prefill_seconds;
    std::string stop_reason = "length";

    for (int64_t step = 0; step < request.max_new_tokens; ++step) {
        const float * sampling_row = logits.data();
        std::vector<float> filtered;
        if (!greedy && request.logits_filter) {
            filtered = logits;
            request.logits_filter(filtered, result.generated_tokens);
            sampling_row = filtered.data();
        }
        const int32_t forced = request.forced_token ? request.forced_token(result.generated_tokens) : -1;
        if (forced >= vocab) throw UsageError("forced token outside the vocabulary");
        const int32_t token = forced >= 0 ? forced :
            (greedy ? selected_token : sampler_.sample(sampling_row, vocab, history));

        const bool is_stop =
            std::find(request.stop_ids.begin(), request.stop_ids.end(), token) !=
            request.stop_ids.end();
        if (is_stop && !config_.emit_stop_token) {
            stop_reason = "stop_token";
            result.finish_reason = "stop";
            flush_text();
            break;
        }
        if (!is_stop) {
            const RepetitionHit repetition = detect_repetition(result.generated_tokens, token);
            if (repetition.detected) {
                const size_t keep = std::min(repetition.keep, result.generated_tokens.size());
                const size_t prefixBytes =
                    keep == 0 || keep - 1 >= outputEnds.size()
                        ? 0
                        : outputEnds[keep - 1];
                if (result.output_text.size() > prefixBytes)
                    result.output_text.resize(prefixBytes);
                if (result.steps.size() > keep) result.steps.resize(keep);
                result.generated_tokens.resize(keep);
                if (outputEnds.size() > keep) outputEnds.resize(keep);
                stop_reason = "repetition";
                result.finish_reason = "stop";
                break;
            }
        }

        SamplingLogprobs logprob_result;
        if (want_logprobs) {
            compute_logprobs(sampling_row, vocab, request.sampler, history, token,
                             request.top_logprobs, logprob_result);
        }

        const int64_t position = request.start_position + prompt_count + step;
        StepResult step_result;
        step_result.token = token;
        step_result.position = position;
        if (want_logprobs) {
            step_result.has_logprob = true;
            step_result.logprob = logprob_result.chosen_logprob;
            for (const TokenLogprob & entry : logprob_result.top) {
                step_result.top_logprobs.emplace_back(entry.token, entry.logprob);
            }
        }
        if (!greedy && request.include_logits) {
            step_result.logits.assign(logits.begin(), logits.end());
        }
        if (!greedy && request.include_top_k) {
            step_result.top_k = top_k_row(logits.data(), vocab, request.top_k);
        }
        step_result.seconds = step_seconds;
        result.steps.push_back(std::move(step_result));
        result.generated_tokens.push_back(token);
        history.push_back(token);
        if (request.hooks.token) {
            request.hooks.token(token, position);
        }

        if (is_stop) {
            // The backend generate() contract records the stop token, but its
            // text is never emitted.
            stop_reason = "stop_token";
            result.finish_reason = "stop";
            flush_text();
            break;
        }

        if (text_controller) {
            const std::string piece = config_.token_text(token);
            const StopController::Feed feed = text_controller->push(piece);
            emit_text(feed.text);
            outputEnds.push_back(result.output_text.size());
            if (feed.stopped) {
                stop_reason = "stop_string";
                result.finish_reason = "stop";
                break;
            }
        } else {
            outputEnds.push_back(result.output_text.size());
        }

        if (request.stop_condition) {
            const std::string reason = request.stop_condition(result.generated_tokens);
            if (!reason.empty()) {
                stop_reason = "stop_condition";
                result.finish_reason = reason == "tool_calls" ? "tool_calls" : "stop";
                flush_text();
                break;
            }
        }

        if (step + 1 >= request.max_new_tokens) {
            flush_text();
            break;
        }

        if (request.hooks.decode_forward_start) {
            request.hooks.decode_forward_start(token, position);
        }
        const double forward_started = static_cast<double>(monotonic_ns()) / 1e9;
        logits = forward_({token}, position, LogitRows::last, selection);
        step_seconds = static_cast<double>(monotonic_ns()) / 1e9 - forward_started;
        if (request.hooks.decode_forward_end) {
            request.hooks.decode_forward_end(token, position, step_seconds);
        }
    }

    result.stop_reason = stop_reason;
    result.total_seconds =
        prefill_seconds + (static_cast<double>(monotonic_ns()) / 1e9 - decode_started);
    if (request.hooks.generation_end) {
        request.hooks.generation_end(result.total_seconds, result.generated_tokens.size(),
                                     stop_reason);
    }
    return result;
}

}  // namespace ih
