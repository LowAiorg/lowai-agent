#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "architecture.hpp"
#include "cpu.hpp"
#include "gguf.hpp"
#include "gpu_model.hpp"
#include "kv_cache.hpp"
#include "weights.hpp"

namespace ih {

struct HybridOptions {
    int64_t context_length = 0;
    int64_t gpu_layers = 0; // first N layers on GPU, the rest on the CPU
    std::optional<std::string> device_filter;
    bool profiling = false;
    bool tiled_q6k = true;
    bool tiled_q4k = true;
    bool fuse_ops = true;
    bool small_opt = true;
    bool fuse_kv = false;
    bool vec_decode = true;
    bool decode_sg = false;
    bool q6k_vec = true;
    bool q4k_vec = true;
    bool moe_intel = false;
    int moe_reuse = 4;
    int64_t top_k = 8;
    std::string kv_dtype = "f16";
    bool swa_kv = true;
    bool flash_attn = true;
    bool paged = false;
    int64_t kv_block_size = 256;
    int64_t kv_sinks = 0;
    int64_t kv_recent = 0;
};

// Persistent layer split: the GPU runs the embedding and layers [0, N); the
// CPU runs layers [N, block_count) plus the output head. Only the residual
// hidden state crosses the bus once per layer boundary.
class HybridModel {
public:
    HybridModel(const GgufModel & model, const ArchitectureSpec & full_spec,
                const HybridOptions & options);

    void reset();
    int64_t position() const { return cpu_->position(); }
    std::vector<float> forward(const std::vector<int32_t> & tokens,
                               std::optional<int64_t> start_pos = std::nullopt,
                               LogitRows rows = LogitRows::all);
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

    uint64_t kv_bytes() const { return gpu_->kv_bytes() + cpu_->kv_bytes(); }
    uint64_t weights_bytes() const { return gpu_->weights_bytes() + tail_weights_.nbytes; }
    double load_seconds() const { return tail_weights_.load_seconds; }
    double build_seconds() const { return gpu_->build_seconds(); }
    int64_t gpu_layers() const { return gpu_layers_; }
    int64_t cpu_layers() const { return full_spec_.block_count - gpu_layers_; }
    OpenCLModel & gpu() { return *gpu_; }
    const OpenCLModel & gpu() const { return *gpu_; }
    const ArchitectureSpec & full_spec() const { return full_spec_; }
    const LlamaWeights & tail_weights() const { return tail_weights_; }

private:
    ArchitectureSpec full_spec_;
    int64_t gpu_layers_ = 0;
    int64_t context_length_ = 0;
    int64_t top_k_ = 8;
    LlamaWeights tail_weights_;
    std::unique_ptr<OpenCLModel> gpu_;
    std::unique_ptr<LlamaCpu> cpu_;
};

} // namespace ih
