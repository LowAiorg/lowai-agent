#pragma once

#include <cstdint>
#include <vector>

#include "architecture.hpp"
#include "cpu.hpp"
#include "kv_cache.hpp"
#include "weights.hpp"

namespace ih {

// G2.1 reference: several sequences share the same LlamaWeights but keep an
// independent ReferenceKVCache. Matmuls are executed once for all tokens of a
// batch; attention is per token using its own sequence KV.
//
// Supported: dense Llama/Qwen2/Qwen3/Gemma3-style attention (including GQA,
// QK-norm, SWA and RoPE NeoX). MoE, LFM2 shortconv and Mamba3 are rejected:
// they need their own per-sequence state.
class BatchCpuModel {
public:
    BatchCpuModel(const LlamaWeights & weights, const ArchitectureSpec & spec,
                  int64_t context_length, int64_t max_sequences);

    int64_t max_sequences() const { return static_cast<int64_t>(kvs_.size()); }
    int64_t context_length() const { return context_length_; }
    int64_t position(int64_t sequence) const;
    void reset();
    void reset_sequence(int64_t sequence);

    // tokens[i] belongs to sequences[i] at absolute positions[i].
    // `rows == all` returns one row per token; `rows == last` returns one row
    // per distinct sequence (its last token in the input order).
    std::vector<float> forward_batch(const std::vector<int32_t> & tokens,
                                     const std::vector<int64_t> & sequences,
                                     const std::vector<int64_t> & positions,
                                     LogitRows rows = LogitRows::last,
                                     int64_t * output_rows = nullptr);

private:
    const LlamaWeights & weights_;
    ArchitectureSpec spec_;
    int64_t context_length_ = 0;
    std::vector<ReferenceKVCache> kvs_;
    std::vector<int64_t> sequence_positions_;
    int64_t vocab_ = 0;
    int64_t embedding_length_ = 0;
};

}  // namespace ih
