#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "gguf.hpp"
#include "json.hpp"

namespace ih {

struct ArchitectureSpec {
    std::string architecture;
    std::string name;
    int64_t block_count = 0;
    // Global index of the first layer in `head_count`/`head_count_kv`. It is 0
    // for a full model and N for a tail slice produced by slice_architecture().
    int64_t layer_offset = 0;
    int64_t embedding_length = 0;
    int64_t feed_forward_length = 0;
    int64_t expert_feed_forward_length = 0;
    std::vector<int64_t> head_count;
    std::vector<int64_t> head_count_kv;
    int64_t key_length = 0;
    int64_t value_length = 0;
    double rms_epsilon = 1e-5;
    double attention_scale = 0.0;
    int64_t rope_dimension_count = 0;
    double rope_freq_base = 10000.0;
    double rope_freq_base_swa = 10000.0;
    double rope_scale = 1.0;
    int64_t no_rope_layer_step = 0;
    int64_t sliding_window = 0;
    int64_t sliding_window_pattern = 0;
    double final_logit_softcapping = 0.0;
    bool post_norms = false;
    int64_t context_length = 0;
    int64_t vocab_size = 0;
    int64_t expert_count = 0;
    int64_t expert_used_count = 0;
    int64_t leading_dense_block_count = 0;
    // 1 = softmax over all experts, 2 = sigmoid (LFM2.5).
    int64_t expert_gating_func = 1;
    int64_t shortconv_l_cache = 0;
    int64_t mamba_d_state = 0;
    int64_t mamba_d_inner = 0;
    int64_t mamba_headdim = 0;
    int64_t mamba_nheads = 0;
    int64_t mamba_ngroups = 0;
    int64_t mamba_mimo_rank = 0;
    int64_t mamba_chunk_size = 0;
    int64_t mamba_ffn_inner = 0;
    double mamba_rope_fraction = 0.0;
    double mamba_A_floor = 0.0;
    bool mamba_tied_embeddings = true;
    double embedding_scale = 0.0;
    double residual_scale = 1.0;
    double logit_scale = 1.0;
    bool moe_norm_weights = true;
    bool moe_relu = false;
    bool pre_attention_router = false;
    bool swa_dense_first = false;
    bool no_rope_dense_first = false;
    std::optional<int64_t> file_type;
    std::optional<int64_t> quantization_version;
    // DFlash / DSpark draft model. These fields are metadata-only until the
    // block-parallel draft forward and target hidden capture are wired in.
    int64_t dflash_block_size = 0;
    int64_t markov_rank = 0;
    int64_t mask_token_id = -1;
    bool dflash_confidence_head = false;
    std::vector<int64_t> dflash_target_layers;
    int64_t dflash_num_target_layers = 0;

    int64_t head_dim() const { return key_length; }
    bool layer_has_rope(int64_t layer) const {
        if (no_rope_layer_step <= 0) return true;
        const int64_t global = layer_offset + layer;
        if (no_rope_dense_first) return global % no_rope_layer_step != 0;
        return (global + 1) % no_rope_layer_step != 0;
    }
    bool is_swa(int64_t layer) const {
        if (sliding_window <= 0 || sliding_window_pattern <= 0) {
            return false;
        }
        const int64_t global = layer_offset + layer;
        if (swa_dense_first) return global % sliding_window_pattern != 0;
        return (global % sliding_window_pattern) < (sliding_window_pattern - 1);
    }
    int64_t kv_heads_for(int64_t layer) const { return head_count_kv[static_cast<size_t>(layer)]; }
    int64_t q_heads_for(int64_t layer) const { return head_count[static_cast<size_t>(layer)]; }
    bool is_shortconv(int64_t layer) const {
        return shortconv_l_cache > 0 && kv_heads_for(layer) == 0;
    }
    bool is_moe_layer(int64_t layer) const {
        if (expert_count <= 0) return false;
        return layer_offset + layer >= leading_dense_block_count;
    }
    int64_t mamba_num_angles() const {
        int64_t split = static_cast<int64_t>(mamba_d_state * mamba_rope_fraction);
        if (split % 2 != 0) --split;
        return split / 2;
    }
    int64_t mamba_d_in_proj() const {
        return 2 * mamba_d_inner +
               2 * mamba_mimo_rank * mamba_ngroups * mamba_d_state +
               3 * mamba_nheads + mamba_num_angles();
    }
    int64_t q_dim() const {
        for (int64_t layer = 0; layer < block_count; ++layer) {
            if (!is_shortconv(layer)) return q_heads_for(layer) * key_length;
        }
        return 0;
    }
    int64_t kv_dim() const {
        for (int64_t layer = 0; layer < block_count; ++layer) {
            if (!is_shortconv(layer)) return kv_heads_for(layer) * value_length;
        }
        return 0;
    }
    uint64_t kv_bytes_per_token(int64_t element_bytes = 2) const;

    Json as_json() const;
};

struct TensorCheck {
    std::string name;
    std::vector<uint64_t> expected_shape;
    std::vector<uint64_t> actual_shape;
    std::string role;
    bool ok() const { return expected_shape == actual_shape; }
    Json describe() const;
};

struct TensorValidation {
    ArchitectureSpec spec;
    std::vector<TensorCheck> checks;
    std::vector<std::string> extra_tensors;
    std::vector<std::string> missing_tensors;
    bool output_tied = false;
    std::vector<std::string> errors;

    bool ok() const { return errors.empty(); }
    Json describe() const;
};

ArchitectureSpec resolve_architecture(const GgufModel & model);
// Returns a copy with layers [begin, end) and a matching layer_offset. Used by
// the persistent layer split: the GPU prefix and the CPU tail each get a slice.
ArchitectureSpec slice_architecture(const ArchitectureSpec & spec, int64_t begin, int64_t end);
TensorValidation validate_llama_tensors(const GgufModel & model, const ArchitectureSpec & spec,
                                        bool allow_attention_bias = false,
                                        bool qk_norm = false,
                                        bool post_norms = false);
TensorValidation validate_model(const GgufModel & model);
TensorValidation validate_moe_tensors(const GgufModel & model, const ArchitectureSpec & spec,
                                      bool qk_norm = false);

} // namespace ih
