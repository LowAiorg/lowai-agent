#include "hybrid_model.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "errors.hpp"
#include "generation.hpp"
#include "ggml_types.hpp"
#include "util.hpp"

namespace ih {
namespace {

} // namespace

HybridModel::HybridModel(const GgufModel & model, const ArchitectureSpec & full_spec,
                         const HybridOptions & options)
    : full_spec_(full_spec),
      gpu_layers_(options.gpu_layers),
      context_length_(options.context_length),
      top_k_(std::max<int64_t>(1, options.top_k)) {
    if (gpu_layers_ <= 0 || gpu_layers_ >= full_spec_.block_count) {
        throw UsageError("--gpu-layers must be in [1, block_count - 1]");
    }
    const ArchitectureSpec gpu_spec = slice_architecture(full_spec_, 0, gpu_layers_);
    const ArchitectureSpec cpu_spec =
        slice_architecture(full_spec_, gpu_layers_, full_spec_.block_count);
    gpu_ = std::make_unique<OpenCLModel>(
        model, gpu_spec, context_length_, options.device_filter, options.profiling,
        options.tiled_q6k, options.tiled_q4k, options.fuse_ops, options.small_opt,
        options.fuse_kv, options.vec_decode, options.decode_sg, options.q6k_vec,
        options.q4k_vec, options.moe_intel, options.moe_reuse,
        kv_type_from_string(options.kv_dtype), options.swa_kv, options.flash_attn,
        options.paged, options.kv_block_size, options.kv_sinks, options.kv_recent, true);
    const std::string probe_name = model.has_tensor("blk.0.attn_q.weight")
                                       ? "blk.0.attn_q.weight"
                                       : "token_embd.weight";
    const GgmlType * probe_type = ggml_type_by_name(model.tensor(probe_name).type_name);
    const bool cpu_quantized = probe_type != nullptr && probe_type->quantized;
    tail_weights_ = load_llama_weights(model, cpu_spec, cpu_quantized);
    cpu_ = std::make_unique<LlamaCpu>(
        tail_weights_, context_length_, nullptr, top_k_, options.kv_dtype, options.swa_kv,
        options.paged, options.kv_block_size, options.kv_sinks, options.kv_recent);
}

void HybridModel::reset() {
    gpu_->reset();
    cpu_->reset();
}

std::vector<float> HybridModel::forward(const std::vector<int32_t> & tokens,
                                        std::optional<int64_t> start_pos, LogitRows rows) {
    if (tokens.empty()) {
        throw UnsupportedOperationError("forward requires at least one token");
    }
    const int64_t start = start_pos.value_or(gpu_->position());
    const int64_t batch = std::max<int64_t>(1, gpu_->max_batch());
    std::vector<float> logits;
    for (int64_t offset = 0; offset < static_cast<int64_t>(tokens.size());
         offset += batch) {
        const int64_t count =
            std::min<int64_t>(batch, static_cast<int64_t>(tokens.size()) - offset);
        std::vector<int32_t> chunk(tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                                   tokens.begin() + static_cast<std::ptrdiff_t>(offset + count));
        const bool last = offset + count >= static_cast<int64_t>(tokens.size());
        const std::vector<float> hidden = gpu_->forward_hidden(chunk, start + offset);
        logits = cpu_->forward_hidden(hidden, count, start + offset,
                                      last ? rows : LogitRows::none);
    }
    return logits;
}

GenerationResult HybridModel::generate(const std::vector<int32_t> & prompt_tokens,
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
    config.vocab_size = full_spec_.vocab_size;
    config.max_batch = std::max<int64_t>(1, gpu_->max_batch());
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
    request.hooks.prefill_start = [this](int64_t) { reset(); };

    GenerationResult result = session.generate(request);
    result.kv_bytes = kv_bytes();
    result.weights = tail_weights_.describe();
    return result;
}

} // namespace ih
