#include "architecture.hpp"

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <set>

#include "errors.hpp"

namespace ih {
namespace {

int64_t require_int(const Metadata & metadata, const std::string & key) {
    const auto position = metadata.find(key);
    if (position == metadata.end()) {
        throw ModelFormatError("missing required metadata key " + key);
    }
    return position->second.as_int(key);
}

std::vector<int64_t> per_layer_int(const MetaValue & value, const std::string & key,
                                   int64_t layers) {
    std::vector<int64_t> values;
    if (value.is_array()) {
        if (static_cast<int64_t>(value.array_values.size()) != layers) {
            throw ModelFormatError("metadata " + key + " has " +
                                   std::to_string(value.array_values.size()) + " entries for " +
                                   std::to_string(layers) + " layers; expected one per layer");
        }
        for (size_t index = 0; index < value.array_values.size(); ++index) {
            values.push_back(value.array_values[index].as_int(
                key + "[" + std::to_string(index) + "]"));
        }
    } else {
        const int64_t scalar = value.as_int(key);
        values.assign(static_cast<size_t>(layers), scalar);
    }
    for (int64_t item : values) {
        if (item < 0) {
            throw ModelFormatError("metadata " + key + " must contain non-negative values");
        }
    }
    return values;
}

std::optional<int64_t> optional_int(const Metadata & metadata, const std::string & key) {
    const auto position = metadata.find(key);
    if (position == metadata.end()) {
        return std::nullopt;
    }
    return position->second.as_int(key);
}

void expect_tensor(const GgufModel & model, const std::string & name,
                   const std::vector<uint64_t> & shape, const std::string & role,
                   TensorValidation & validation, bool required = true) {
    if (!model.has_tensor(name)) {
        if (required) {
            validation.missing_tensors.push_back(name);
            validation.errors.push_back("missing required tensor " + name + " (" + role + ")");
        }
        return;
    }
    const TensorInfo & info = model.tensor(name);
    TensorCheck check;
    check.name = name;
    check.expected_shape = shape;
    check.actual_shape = info.shape;
    check.role = role;
    validation.checks.push_back(std::move(check));
    if (validation.checks.back().actual_shape != validation.checks.back().expected_shape) {
        std::string actual;
        for (size_t index = 0; index < info.shape.size(); ++index) {
            actual += (index ? "x" : "") + std::to_string(info.shape[index]);
        }
        std::string expected;
        for (size_t index = 0; index < shape.size(); ++index) {
            expected += (index ? "x" : "") + std::to_string(shape[index]);
        }
        validation.errors.push_back("tensor " + name + " (" + role + ") shape " + actual +
                                    " != expected " + expected);
    }
}

} // namespace

uint64_t ArchitectureSpec::kv_bytes_per_token(int64_t element_bytes) const {
    if (element_bytes <= 0) {
        throw ModelFormatError("KV element size must be positive");
    }
    uint64_t total = 0;
    for (int64_t layer = 0; layer < block_count; ++layer) {
        total += static_cast<uint64_t>(head_count_kv[static_cast<size_t>(layer)]) *
                 static_cast<uint64_t>(key_length + value_length) *
                 static_cast<uint64_t>(element_bytes);
    }
    return total;
}

Json ArchitectureSpec::as_json() const {
    Json out = Json::object();
    out["architecture"] = architecture;
    out["name"] = name;
    out["block_count"] = block_count;
    out["embedding_length"] = embedding_length;
    out["feed_forward_length"] = feed_forward_length;
    if (expert_count > 0) {
        out["expert_count"] = expert_count;
        out["expert_used_count"] = expert_used_count;
        out["expert_feed_forward_length"] = expert_feed_forward_length;
        out["moe_norm_weights"] = moe_norm_weights;
    }
    if (shortconv_l_cache > 0) {
        out["shortconv_l_cache"] = shortconv_l_cache;
    }
    Json attention = Json::object();
    attention["head_count"] = json_int_array(head_count);
    attention["head_count_kv"] = json_int_array(head_count_kv);
    attention["key_length"] = key_length;
    attention["value_length"] = value_length;
    attention["head_dim"] = head_dim();
    attention["gqa"] = head_count[0] != head_count_kv[0];
    if (sliding_window > 0) {
        attention["sliding_window"] = sliding_window;
        attention["sliding_window_pattern"] = sliding_window_pattern;
    }
    out["attention"] = attention;
    out["rms_epsilon"] = rms_epsilon;
    if (attention_scale > 0.0) {
        out["attention_scale"] = attention_scale;
    }
    Json rope = Json::object();
    rope["dimension_count"] = rope_dimension_count;
    rope["freq_base"] = rope_freq_base;
    if (sliding_window > 0) {
        rope["freq_base_swa"] = rope_freq_base_swa;
    }
    if (rope_scale != 1.0) {
        rope["scale"] = rope_scale;
    }
    out["rope"] = rope;
    if (no_rope_layer_step > 0) {
        out["no_rope_layer_step"] = no_rope_layer_step;
    }
    if (final_logit_softcapping > 0.0) {
        out["final_logit_softcapping"] = final_logit_softcapping;
    }
    if (post_norms) {
        out["post_norms"] = true;
    }
    if (embedding_scale != 0.0 && expert_count <= 0) {
        out["embedding_scale"] = embedding_scale;
    }
    out["context_length"] = context_length;
    out["vocab_size"] = vocab_size;
    if (expert_count > 0) {
        out["expert_count"] = expert_count;
        out["expert_used_count"] = expert_used_count;
        out["moe_norm_weights"] = moe_norm_weights;
        out["embedding_scale"] = embedding_scale;
        out["residual_scale"] = residual_scale;
        out["logit_scale"] = logit_scale;
    }
    out["file_type"] = file_type ? Json(*file_type) : Json(nullptr);
    out["quantization_version"] =
        quantization_version ? Json(*quantization_version) : Json(nullptr);
    return out;
}

Json TensorCheck::describe() const {
    Json out = Json::object();
    out["name"] = name;
    out["role"] = role;
    out["expected_shape"] = json_uint_array(expected_shape);
    out["actual_shape"] = json_uint_array(actual_shape);
    out["ok"] = ok();
    return out;
}

Json TensorValidation::describe() const {
    Json out = Json::object();
    out["ok"] = ok();
    out["output_tied"] = output_tied;
    out["missing_tensors"] = json_string_array(missing_tensors);
    out["extra_tensors"] = json_string_array(extra_tensors);
    Json checks_json = Json::array();
    for (const auto & check : checks) {
        checks_json.push_back(check.describe());
    }
    out["tensor_checks"] = checks_json;
    out["errors"] = json_string_array(errors);
    return out;
}

ArchitectureSpec slice_architecture(const ArchitectureSpec & spec, int64_t begin, int64_t end) {
    if (begin < 0 || end < begin || end > spec.block_count) {
        throw UnsupportedOperationError(
            "invalid layer slice [" + std::to_string(begin) + ", " + std::to_string(end) +
            ") for " + std::to_string(spec.block_count) + " layers");
    }
    ArchitectureSpec out = spec;
    out.block_count = end - begin;
    out.layer_offset = spec.layer_offset + begin;
    out.head_count.assign(spec.head_count.begin() + begin, spec.head_count.begin() + end);
    out.head_count_kv.assign(spec.head_count_kv.begin() + begin,
                             spec.head_count_kv.begin() + end);
    return out;
}

ArchitectureSpec resolve_architecture(const GgufModel & model) {
    const auto architecture = model.architecture();
    if (!architecture) {
        throw ModelFormatError("GGUF metadata is missing general.architecture");
    }
    if (*architecture != "llama" && *architecture != "qwen2" &&
        *architecture != "qwen3" && *architecture != "smollm3" &&
        *architecture != "granitemoe" && *architecture != "olmoe" &&
        *architecture != "mixtral" && *architecture != "qwen3moe" &&
        *architecture != "gemma3" && *architecture != "lfm2" &&
        *architecture != "lfm2moe" && *architecture != "smallthinker" &&
        *architecture != "mamba3" && *architecture != "dflash") {
        throw UnsupportedModelError("architecture '" + *architecture +
                                    "' is not supported by the engine; supported: "
                                    "[llama, qwen2, qwen3, smollm3, granitemoe, olmoe, "
                                    "mixtral, qwen3moe, gemma3, lfm2, lfm2moe, "
                                    "smallthinker, mamba3, dflash]");
    }
    const Metadata & metadata = model.metadata();
    const std::string prefix = *architecture + ".";

    ArchitectureSpec spec;
    spec.architecture = *architecture;
    const auto name = metadata.find("general.name");
    spec.name = name == metadata.end() ? "" : name->second.as_string("general.name");
    spec.block_count = require_int(metadata, prefix + "block_count");
    spec.embedding_length = require_int(metadata, prefix + "embedding_length");
    spec.feed_forward_length = require_int(metadata, prefix + "feed_forward_length");
    spec.context_length = require_int(metadata, prefix + "context_length");
    if (spec.block_count <= 0 || spec.block_count > 1000) {
        throw ModelFormatError("implausible block_count " + std::to_string(spec.block_count));
    }
    if (spec.embedding_length <= 0 || spec.embedding_length > 1000000) {
        throw ModelFormatError("implausible embedding_length " +
                               std::to_string(spec.embedding_length));
    }
    if (spec.feed_forward_length <= 0 || spec.feed_forward_length > 10000000) {
        throw ModelFormatError("implausible feed_forward_length " +
                               std::to_string(spec.feed_forward_length));
    }
    if (spec.architecture == "lfm2" || spec.architecture == "lfm2moe") {
        spec.shortconv_l_cache = require_int(metadata, prefix + "shortconv.l_cache");
        if (spec.shortconv_l_cache < 2 || spec.shortconv_l_cache > 16) {
            throw ModelFormatError("implausible lfm2/lfm2moe.shortconv.l_cache " +
                                   std::to_string(spec.shortconv_l_cache));
        }
    }
    if (spec.architecture == "mamba3") {
        spec.mamba_d_state = require_int(metadata, prefix + "d_state");
        spec.mamba_d_inner = require_int(metadata, prefix + "d_inner");
        spec.mamba_headdim = require_int(metadata, prefix + "headdim");
        spec.mamba_nheads = require_int(metadata, prefix + "nheads");
        spec.mamba_ngroups = require_int(metadata, prefix + "ngroups");
        spec.mamba_mimo_rank = require_int(metadata, prefix + "mimo_rank");
        spec.mamba_chunk_size = require_int(metadata, prefix + "chunk_size");
        spec.mamba_ffn_inner = require_int(metadata, prefix + "ffn_inner");
        spec.mamba_rope_fraction =
            metadata.at(prefix + "rope_fraction").as_double(prefix + "rope_fraction");
        spec.mamba_A_floor = metadata.at(prefix + "A_floor").as_double(prefix + "A_floor");
        spec.rms_epsilon = metadata.at(prefix + "rms_eps").as_double(prefix + "rms_eps");
        const auto tie_position = metadata.find(prefix + "tie_embeddings");
        spec.mamba_tied_embeddings =
            tie_position == metadata.end() || tie_position->second.boolean_value;
        if (spec.mamba_d_state <= 0 || spec.mamba_d_inner <= 0 ||
            spec.mamba_headdim <= 0 || spec.mamba_nheads <= 0 ||
            spec.mamba_ngroups <= 0 || spec.mamba_mimo_rank <= 0 ||
            spec.mamba_chunk_size <= 0 || spec.mamba_ffn_inner <= 0) {
            throw ModelFormatError("invalid mamba3 dimensions");
        }
        spec.key_length = spec.mamba_headdim;
        spec.value_length = spec.mamba_headdim;
        spec.rope_dimension_count = spec.mamba_d_state;
        spec.head_count.assign(static_cast<size_t>(spec.block_count), spec.mamba_nheads);
        spec.head_count_kv.assign(static_cast<size_t>(spec.block_count), 0);
        int64_t vocab_from_tokens = 0;
        const auto tokens_position = metadata.find("tokenizer.ggml.tokens");
        if (tokens_position != metadata.end() && tokens_position->second.is_array()) {
            vocab_from_tokens =
                static_cast<int64_t>(tokens_position->second.array_values.size());
        }
        spec.vocab_size = metadata.find(prefix + "vocab_size") != metadata.end()
                              ? metadata.at(prefix + "vocab_size").as_int(prefix + "vocab_size")
                              : vocab_from_tokens;
        spec.file_type = optional_int(metadata, "general.file_type");
        spec.quantization_version = optional_int(metadata, "general.quantization_version");
        return spec;
    }
    if (spec.architecture == "dflash") {
        spec.head_count.assign(static_cast<size_t>(spec.block_count),
                               require_int(metadata, prefix + "attention.head_count"));
        spec.head_count_kv.assign(
            static_cast<size_t>(spec.block_count),
            require_int(metadata, prefix + "attention.head_count_kv"));
        spec.key_length = require_int(metadata, prefix + "attention.key_length");
        spec.value_length = require_int(metadata, prefix + "attention.value_length");
        // DFlash applies RoPE over the full key head; the metadata has no
        // separate rope.dimension_count key.
        spec.rope_dimension_count = spec.key_length;
        spec.rms_epsilon =
            metadata.at(prefix + "attention.layer_norm_rms_epsilon")
                .as_double(prefix + "attention.layer_norm_rms_epsilon");
        spec.rope_freq_base =
            metadata.at(prefix + "rope.freq_base").as_double(prefix + "rope.freq_base");
        spec.dflash_block_size = require_int(metadata, prefix + "block_size");
        const auto target_layers = metadata.find(prefix + "target_layers");
        if (target_layers != metadata.end() && target_layers->second.is_array()) {
            for (const auto & value : target_layers->second.array_values)
                spec.dflash_target_layers.push_back(
                    value.as_int(prefix + "target_layers"));
        }
        spec.dflash_num_target_layers =
            static_cast<int64_t>(spec.dflash_target_layers.size());
        spec.markov_rank = optional_int(metadata, prefix + "markov_rank")
                               .value_or(256);
        spec.mask_token_id = optional_int(metadata, prefix + "mask_token_id")
                                 .value_or(-1);
        const auto confidence = metadata.find(prefix + "enable_confidence_head");
        spec.dflash_confidence_head =
            confidence == metadata.end() || confidence->second.boolean_value;
        int64_t vocab_from_tokens = 0;
        const auto tokens_position = metadata.find("tokenizer.ggml.tokens");
        if (tokens_position != metadata.end() && tokens_position->second.is_array())
            vocab_from_tokens =
                static_cast<int64_t>(tokens_position->second.array_values.size());
        spec.vocab_size = metadata.find(prefix + "vocab_size") != metadata.end()
                              ? metadata.at(prefix + "vocab_size").as_int(prefix + "vocab_size")
                              : vocab_from_tokens;
        spec.file_type = optional_int(metadata, "general.file_type");
        spec.quantization_version = optional_int(metadata, "general.quantization_version");
        if (spec.dflash_block_size < 1 || spec.dflash_block_size > 32 ||
            spec.markov_rank <= 0 || spec.dflash_target_layers.empty())
            throw ModelFormatError("invalid dflash draft metadata");
        return spec;
    }
    if (spec.context_length <= 0) {
        throw ModelFormatError("implausible context_length");
    }
    // Generic MoE detection: Granite/OLMoE have their own architecture names,
    // while Mixtral GGUFs are normally tagged `llama` plus expert metadata.
    const bool llama_experts =
        spec.architecture == "llama" &&
        metadata.find(prefix + "expert_count") != metadata.end();
    const bool moe = spec.architecture == "granitemoe" ||
                     spec.architecture == "olmoe" ||
                     spec.architecture == "mixtral" ||
                     spec.architecture == "qwen3moe" ||
                     spec.architecture == "lfm2moe" ||
                     spec.architecture == "smallthinker" || llama_experts;
    spec.expert_feed_forward_length = spec.feed_forward_length;
    if (moe) {
        spec.expert_count = require_int(metadata, prefix + "expert_count");
        spec.expert_used_count = require_int(metadata, prefix + "expert_used_count");
        if (spec.expert_count <= 0 || spec.expert_used_count <= 0 ||
            spec.expert_used_count > spec.expert_count) {
            throw ModelFormatError("invalid expert_count/expert_used_count");
        }
        spec.expert_feed_forward_length =
            optional_int(metadata, prefix + "expert_feed_forward_length")
                .value_or(spec.feed_forward_length);
        if (spec.expert_feed_forward_length <= 0 ||
            spec.expert_feed_forward_length > 10000000) {
            throw ModelFormatError("implausible expert_feed_forward_length " +
                                   std::to_string(spec.expert_feed_forward_length));
        }
        // Granite and Mixtral (the llama MoE graph) renormalise the selected
        // top-k; OLMoE keeps the raw softmax probabilities (norm_w=false).
        spec.moe_norm_weights = spec.architecture != "olmoe";
        spec.expert_gating_func =
            optional_int(metadata, prefix + "expert_gating_func").value_or(1);
        if (spec.architecture == "smallthinker") {
            spec.pre_attention_router = true;
            spec.moe_relu = true;
            spec.no_rope_layer_step = 4;
            spec.no_rope_dense_first = true;
            spec.sliding_window_pattern = 4;
            spec.swa_dense_first = true;
            if (const auto value = metadata.find(prefix + "attention.sliding_window");
                value != metadata.end()) {
                spec.sliding_window = value->second.as_int(prefix + "attention.sliding_window");
            }
        }
        if (spec.architecture == "lfm2moe") {
            spec.leading_dense_block_count =
                optional_int(metadata, prefix + "leading_dense_block_count")
                    .value_or(0);
            if (spec.leading_dense_block_count < 0 ||
                spec.leading_dense_block_count > spec.block_count) {
                throw ModelFormatError("invalid lfm2moe.leading_dense_block_count");
            }
        }
        if (spec.architecture == "granitemoe") {
            if (const auto value = metadata.find(prefix + "embedding_scale");
                value != metadata.end()) {
                spec.embedding_scale = value->second.as_double(prefix + "embedding_scale");
            }
            if (const auto value = metadata.find(prefix + "residual_scale");
                value != metadata.end()) {
                spec.residual_scale = value->second.as_double(prefix + "residual_scale");
            }
            if (const auto value = metadata.find(prefix + "logit_scale");
                value != metadata.end()) {
                spec.logit_scale = value->second.as_double(prefix + "logit_scale");
            }
            // Match llama_model_granite::graph in llama.cpp, the project oracle:
            // build_inp_embd applies embedding_scale, the graph applies
            // residual_scale and attention_scale, and the logits are divided by
            // logit_scale. The MoE weights are renormalised over the top-k.
            if (spec.logit_scale != 0.0) {
                spec.logit_scale = 1.0 / spec.logit_scale;
            } else {
                spec.logit_scale = 1.0;
            }
        }
    }

    const auto head_position = metadata.find(prefix + "attention.head_count");
    if (head_position == metadata.end()) {
        throw ModelFormatError("missing required metadata key " + prefix + "attention.head_count");
    }
    spec.head_count = per_layer_int(head_position->second, prefix + "attention.head_count",
                                    spec.block_count);
    for (int64_t heads : spec.head_count) {
        if (heads <= 0) {
            throw ModelFormatError("attention.head_count must contain positive values");
        }
    }
    const auto kv_position = metadata.find(prefix + "attention.head_count_kv");
    if (kv_position == metadata.end()) {
        spec.head_count_kv = spec.head_count;
    } else {
        spec.head_count_kv =
            per_layer_int(kv_position->second, prefix + "attention.head_count_kv",
                          spec.block_count);
    }
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const int64_t kv_heads = spec.head_count_kv[static_cast<size_t>(layer)];
        // LFM2 marks its short-convolution layers with head_count_kv = 0.
        if (kv_heads == 0) {
            continue;
        }
        if (spec.head_count[static_cast<size_t>(layer)] % kv_heads != 0) {
            throw UnsupportedModelError(
                "layer " + std::to_string(layer) + ": head_count " +
                std::to_string(spec.head_count[static_cast<size_t>(layer)]) +
                " is not divisible by head_count_kv " +
                std::to_string(spec.head_count_kv[static_cast<size_t>(layer)]) +
                "; this GQA layout is not supported");
        }
    }
    const std::optional<int64_t> explicit_key_length =
        optional_int(metadata, prefix + "attention.key_length");
    if (!explicit_key_length.has_value() &&
        spec.embedding_length % spec.head_count[0] != 0) {
        throw UnsupportedModelError("embedding_length " + std::to_string(spec.embedding_length) +
                                    " is not divisible by head_count " +
                                    std::to_string(spec.head_count[0]));
    }
    const int64_t default_head_dim = spec.embedding_length / spec.head_count[0];
    spec.key_length = explicit_key_length.value_or(default_head_dim);
    spec.value_length = optional_int(metadata, prefix + "attention.value_length")
                            .value_or(default_head_dim);
    if (spec.key_length <= 0 || spec.value_length <= 0) {
        throw ModelFormatError("invalid key/value head length");
    }
    const auto epsilon_position = metadata.find(prefix + "attention.layer_norm_rms_epsilon");
    spec.rms_epsilon = epsilon_position == metadata.end()
                           ? 1e-5
                           : epsilon_position->second.as_double(prefix +
                                                                "attention.layer_norm_rms_epsilon");
    if (spec.rms_epsilon < 0) {
        throw ModelFormatError("negative RMS epsilon");
    }
    if (const auto value = metadata.find(prefix + "attention.scale");
        value != metadata.end()) {
        spec.attention_scale = value->second.as_double(prefix + "attention.scale");
    }
    if (spec.architecture == "granitemoe") {
    }
    spec.rope_dimension_count =
        optional_int(metadata, prefix + "rope.dimension_count").value_or(spec.key_length);
    if (spec.rope_dimension_count <= 0 || spec.rope_dimension_count > spec.key_length) {
        throw ModelFormatError("rope.dimension_count " + std::to_string(spec.rope_dimension_count) +
                               " must be in [1, key_length=" + std::to_string(spec.key_length) +
                               "]");
    }
    const auto freq_position = metadata.find(prefix + "rope.freq_base");
    spec.rope_freq_base =
        freq_position == metadata.end() ? 10000.0
                                        : freq_position->second.as_double(prefix + "rope.freq_base");
    if (spec.rope_freq_base <= 0) {
        throw ModelFormatError("rope.freq_base must be positive");
    }

    if (spec.architecture == "gemma3") {
        // Gemma 3 alternates five local (sliding-window) layers with one
        // global layer; llama.cpp hardcodes the same pattern when the GGUF
        // does not carry attention.sliding_window_pattern.
        spec.sliding_window_pattern = 6;
        if (const auto value = metadata.find(prefix + "attention.sliding_window");
            value != metadata.end()) {
            spec.sliding_window = value->second.as_int(prefix + "attention.sliding_window");
        }
        if (spec.sliding_window < 0) {
            throw ModelFormatError("attention.sliding_window must be non-negative");
        }
        if (const auto value = metadata.find(prefix + "rope.freq_base_swa");
            value != metadata.end()) {
            spec.rope_freq_base_swa =
                value->second.as_double(prefix + "rope.freq_base_swa");
        }
        if (spec.rope_freq_base_swa <= 0) {
            throw ModelFormatError("rope.freq_base_swa must be positive");
        }
        if (const auto type = metadata.find(prefix + "rope.scaling.type");
            type != metadata.end()) {
            const std::string scaling = type->second.as_string(prefix + "rope.scaling.type");
            if (scaling != "linear") {
                throw UnsupportedModelError("gemma3 rope scaling type '" + scaling +
                                            "' is not supported");
            }
            const auto factor = metadata.find(prefix + "rope.scaling.factor");
            if (factor == metadata.end()) {
                throw ModelFormatError("rope.scaling.factor is required for linear scaling");
            }
            const double value = factor->second.as_double(prefix + "rope.scaling.factor");
            if (value <= 0.0) {
                throw ModelFormatError("rope.scaling.factor must be positive");
            }
            spec.rope_scale = 1.0 / value;
        }
        if (const auto value = metadata.find(prefix + "final_logit_softcapping");
            value != metadata.end()) {
            spec.final_logit_softcapping =
                value->second.as_double(prefix + "final_logit_softcapping");
        }
        spec.post_norms = true;
        spec.embedding_scale =
            std::sqrt(static_cast<double>(spec.embedding_length));
        if (spec.attention_scale <= 0.0) {
            // 27B uses 1/sqrt(n_embd/heads); the rest use 1/sqrt(head_dim).
            spec.attention_scale = spec.block_count == 62
                                       ? 1.0 / std::sqrt(static_cast<double>(spec.embedding_length) /
                                                         static_cast<double>(spec.head_count[0]))
                                       : 1.0 / std::sqrt(static_cast<double>(spec.key_length));
        }
    }

    int64_t vocab_from_tokens = 0;
    const auto tokens_position = metadata.find("tokenizer.ggml.tokens");
    if (tokens_position != metadata.end() && tokens_position->second.is_array()) {
        vocab_from_tokens = static_cast<int64_t>(tokens_position->second.array_values.size());
    }
    const auto vocab_position = metadata.find(prefix + "vocab_size");
    spec.vocab_size = vocab_position != metadata.end()
                          ? vocab_position->second.as_int(prefix + "vocab_size")
                          : vocab_from_tokens;
    if (spec.vocab_size <= 0 && model.has_tensor("token_embd.weight")) {
        const auto & shape = model.tensor("token_embd.weight").shape;
        if (shape.size() >= 2) {
            spec.vocab_size = static_cast<int64_t>(shape[1]);
        }
    }
    if (spec.vocab_size <= 0) {
        throw ModelFormatError(
            "cannot determine vocabulary size from metadata or token_embd shape");
    }

    if (spec.architecture == "smollm3") {
        // SmolLM3 omits RoPE on layers 3, 7, 11... (NoPE every fourth layer).
        spec.no_rope_layer_step = 4;
    }
    spec.file_type = optional_int(metadata, "general.file_type");
    spec.quantization_version = optional_int(metadata, "general.quantization_version");
    return spec;
}

TensorValidation validate_llama_tensors(const GgufModel & model, const ArchitectureSpec & spec,
                                        bool allow_attention_bias, bool qk_norm,
                                        bool post_norms) {
    TensorValidation validation;
    validation.spec = spec;
    const int64_t n_embd = spec.embedding_length;
    const int64_t n_ff = spec.feed_forward_length;
    const uint64_t embd = static_cast<uint64_t>(n_embd);
    const uint64_t ff = static_cast<uint64_t>(n_ff);
    const uint64_t vocab = static_cast<uint64_t>(spec.vocab_size);

    expect_tensor(model, "token_embd.weight", {embd, vocab}, "token embedding", validation);
    expect_tensor(model, "output_norm.weight", {embd}, "final RMS norm", validation);
    expect_tensor(model, "output.weight", {embd, vocab}, "output projection", validation, false);
    validation.output_tied = !model.has_tensor("output.weight");
    if (validation.output_tied && !model.has_tensor("token_embd.weight")) {
        validation.errors.push_back(
            "both output.weight and token_embd.weight are missing; no output projection is available");
    }
    if (model.has_tensor("rope_freqs.weight")) {
        const auto & info = model.tensor("rope_freqs.weight");
        const std::vector<uint64_t> expected{
            static_cast<uint64_t>(spec.rope_dimension_count / 2)};
        TensorCheck check;
        check.name = info.name;
        check.expected_shape = expected;
        check.actual_shape = info.shape;
        check.role = "RoPE frequencies";
        validation.checks.push_back(std::move(check));
        if (info.shape != expected) {
            validation.errors.push_back("tensor rope_freqs.weight shape does not match "
                                        "rope.dimension_count/2");
        }
    }

    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        const uint64_t q_heads = static_cast<uint64_t>(spec.head_count[static_cast<size_t>(layer)]);
        const uint64_t kv_heads =
            static_cast<uint64_t>(spec.head_count_kv[static_cast<size_t>(layer)]);
        const uint64_t layer_q = q_heads * static_cast<uint64_t>(spec.key_length);
        const uint64_t layer_kv = kv_heads * static_cast<uint64_t>(spec.value_length);
        expect_tensor(model, prefix + "attn_norm.weight", {embd},
                      "layer " + std::to_string(layer) + " attention RMS norm", validation);
        expect_tensor(model, prefix + "ffn_norm.weight", {embd},
                      "layer " + std::to_string(layer) + " FFN RMS norm", validation);
        expect_tensor(model, prefix + "attn_q.weight", {embd, layer_q},
                      "layer " + std::to_string(layer) + " query projection", validation);
        expect_tensor(model, prefix + "attn_k.weight", {embd, layer_kv},
                      "layer " + std::to_string(layer) + " key projection", validation);
        expect_tensor(model, prefix + "attn_v.weight", {embd, layer_kv},
                      "layer " + std::to_string(layer) + " value projection", validation);
        expect_tensor(model, prefix + "attn_output.weight", {layer_q, embd},
                      "layer " + std::to_string(layer) + " attention output", validation);
        if (qk_norm) {
            const uint64_t head_dim = static_cast<uint64_t>(spec.key_length);
            expect_tensor(model, prefix + "attn_q_norm.weight", {head_dim},
                          "layer " + std::to_string(layer) + " Q norm", validation);
            expect_tensor(model, prefix + "attn_k_norm.weight", {head_dim},
                          "layer " + std::to_string(layer) + " K norm", validation);
        }
        if (post_norms) {
            expect_tensor(model, prefix + "post_attention_norm.weight", {embd},
                          "layer " + std::to_string(layer) + " post-attention RMS norm",
                          validation);
            expect_tensor(model, prefix + "post_ffw_norm.weight", {embd},
                          "layer " + std::to_string(layer) + " post-FFW RMS norm",
                          validation);
        }
        expect_tensor(model, prefix + "ffn_gate.weight", {embd, ff},
                      "layer " + std::to_string(layer) + " FFN gate", validation);
        expect_tensor(model, prefix + "ffn_up.weight", {embd, ff},
                      "layer " + std::to_string(layer) + " FFN up", validation);
        expect_tensor(model, prefix + "ffn_down.weight", {ff, embd},
                      "layer " + std::to_string(layer) + " FFN down", validation);
        for (const char * suffix : {"attn_q.bias", "attn_k.bias", "attn_v.bias",
                                    "attn_output.bias", "ffn_gate.bias", "ffn_up.bias",
                                    "ffn_down.bias"}) {
            const std::string name = prefix + suffix;
            if (!model.has_tensor(name)) {
                continue;
            }
            const bool attention_bias = std::string(suffix) == "attn_q.bias" ||
                                        std::string(suffix) == "attn_k.bias" ||
                                        std::string(suffix) == "attn_v.bias";
            if (allow_attention_bias && attention_bias) {
                const bool query = std::string(suffix) == "attn_q.bias";
                const std::vector<uint64_t> shape{
                    query ? layer_q : layer_kv};
                expect_tensor(model, name, shape,
                              "layer " + std::to_string(layer) + " attention bias",
                              validation);
            } else {
                validation.errors.push_back("tensor " + name +
                                            " is present but this path does not implement that bias");
            }
        }
    }

    std::set<std::string> known = {"token_embd.weight", "output_norm.weight", "output.weight",
                                   "rope_freqs.weight"};
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        for (const char * suffix : {"attn_norm.weight", "ffn_norm.weight", "attn_q.weight",
                                    "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
            known.insert(prefix + suffix);
        }
        if (qk_norm) {
            known.insert(prefix + "attn_q_norm.weight");
            known.insert(prefix + "attn_k_norm.weight");
        }
        if (post_norms) {
            known.insert(prefix + "post_attention_norm.weight");
            known.insert(prefix + "post_ffw_norm.weight");
        }
        if (allow_attention_bias) {
            for (const char * suffix : {"attn_q.bias", "attn_k.bias", "attn_v.bias"}) {
                known.insert(prefix + suffix);
            }
        }
    }
    for (const auto & tensor : model.tensors()) {
        if (known.count(tensor.name) == 0) {
            validation.extra_tensors.push_back(tensor.name);
        }
    }
    std::sort(validation.extra_tensors.begin(), validation.extra_tensors.end());
    if (!validation.extra_tensors.empty()) {
        std::string names;
        for (size_t index = 0; index < validation.extra_tensors.size() && index < 8; ++index) {
            names += (index ? ", " : "") + validation.extra_tensors[index];
        }
        if (validation.extra_tensors.size() > 8) {
            names += " ...";
        }
        validation.errors.push_back(
            "tensor set contains entries the M0 Llama path does not account for: " + names);
    }
    return validation;
}

TensorValidation validate_moe_tensors(const GgufModel & model, const ArchitectureSpec & spec,
                                      bool qk_norm) {
    TensorValidation validation;
    validation.spec = spec;
    const int64_t n_embd = spec.embedding_length;
    const int64_t n_ff = spec.expert_feed_forward_length > 0
                             ? spec.expert_feed_forward_length
                             : spec.feed_forward_length;
    const int64_t experts = spec.expert_count;
    const uint64_t embd = static_cast<uint64_t>(n_embd);
    const uint64_t ff = static_cast<uint64_t>(n_ff);
    const uint64_t exp = static_cast<uint64_t>(experts);
    const uint64_t vocab = static_cast<uint64_t>(spec.vocab_size);

    expect_tensor(model, "token_embd.weight", {embd, vocab}, "token embedding", validation);
    expect_tensor(model, "output_norm.weight", {embd}, "final RMS norm", validation);
    expect_tensor(model, "output.weight", {embd, vocab}, "output projection", validation, false);
    validation.output_tied = !model.has_tensor("output.weight");
    if (validation.output_tied && !model.has_tensor("token_embd.weight")) {
        validation.errors.push_back(
            "both output.weight and token_embd.weight are missing; no output projection is available");
    }
    if (model.has_tensor("rope_freqs.weight")) {
        const auto & info = model.tensor("rope_freqs.weight");
        const std::vector<uint64_t> expected{
            static_cast<uint64_t>(spec.rope_dimension_count / 2)};
        TensorCheck check;
        check.name = info.name;
        check.expected_shape = expected;
        check.actual_shape = info.shape;
        check.role = "RoPE frequencies";
        validation.checks.push_back(std::move(check));
        if (info.shape != expected) {
            validation.errors.push_back("tensor rope_freqs.weight shape does not match "
                                        "rope.dimension_count/2");
        }
    }

    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        const std::string where = "layer " + std::to_string(layer) + " ";
        const uint64_t q_heads = static_cast<uint64_t>(spec.head_count[static_cast<size_t>(layer)]);
        const uint64_t kv_heads =
            static_cast<uint64_t>(spec.head_count_kv[static_cast<size_t>(layer)]);
        const uint64_t layer_q = q_heads * static_cast<uint64_t>(spec.key_length);
        const uint64_t layer_kv = kv_heads * static_cast<uint64_t>(spec.value_length);
        expect_tensor(model, prefix + "attn_norm.weight", {embd}, where + "attention RMS norm",
                      validation);
        expect_tensor(model, prefix + "ffn_norm.weight", {embd}, where + "FFN RMS norm", validation);
        expect_tensor(model, prefix + "attn_q.weight", {embd, layer_q},
                      where + "query projection", validation);
        expect_tensor(model, prefix + "attn_k.weight", {embd, layer_kv},
                      where + "key projection", validation);
        expect_tensor(model, prefix + "attn_v.weight", {embd, layer_kv},
                      where + "value projection", validation);
        expect_tensor(model, prefix + "attn_output.weight", {layer_q, embd},
                      where + "attention output", validation);
        if (qk_norm) {
            auto expect_qk_norm = [&](const std::string & name, const std::string & role) {
                if (!model.has_tensor(name)) {
                    validation.errors.push_back(where + "missing " + role);
                    return;
                }
                const auto & info = model.tensor(name);
                TensorCheck check;
                check.name = info.name;
                check.expected_shape = {static_cast<uint64_t>(spec.key_length)};
                check.actual_shape = info.shape;
                check.role = role;
                validation.checks.push_back(std::move(check));
                if (info.shape != std::vector<uint64_t>{static_cast<uint64_t>(spec.key_length)} &&
                    info.shape != std::vector<uint64_t>{embd}) {
                    validation.errors.push_back(
                        name + " must be [key_length] or [n_embd]");
                }
            };
            expect_qk_norm(prefix + "attn_q_norm.weight", "Q RMS norm");
            expect_qk_norm(prefix + "attn_k_norm.weight", "K RMS norm");
        }
        expect_tensor(model, prefix + "ffn_gate_inp.weight", {embd, exp},
                      where + "MoE router", validation);
        if (model.has_tensor(prefix + "ffn_gate_exps.weight")) {
            expect_tensor(model, prefix + "ffn_gate_exps.weight", {embd, ff, exp},
                          where + "MoE gate experts", validation);
            expect_tensor(model, prefix + "ffn_up_exps.weight", {embd, ff, exp},
                          where + "MoE up experts", validation);
            expect_tensor(model, prefix + "ffn_down_exps.weight", {ff, embd, exp},
                          where + "MoE down experts", validation);
        } else {
            for (int64_t expert = 0; expert < experts; ++expert) {
                const std::string suffix = "." + std::to_string(expert) + ".weight";
                expect_tensor(model, prefix + "ffn_gate" + suffix, {embd, ff},
                              where + "MoE gate expert " + std::to_string(expert),
                              validation);
                expect_tensor(model, prefix + "ffn_up" + suffix, {embd, ff},
                              where + "MoE up expert " + std::to_string(expert),
                              validation);
                expect_tensor(model, prefix + "ffn_down" + suffix, {ff, embd},
                              where + "MoE down expert " + std::to_string(expert),
                              validation);
            }
        }
        for (const char * suffix : {"attn_q.bias", "attn_k.bias", "attn_v.bias",
                                    "attn_output.bias", "ffn_gate.bias", "ffn_up.bias",
                                    "ffn_down.bias"}) {
            const std::string name = prefix + suffix;
            if (model.has_tensor(name)) {
                validation.errors.push_back("tensor " + name +
                                            " is present but the MoE path does not implement it");
            }
        }
    }

    std::set<std::string> known = {"token_embd.weight", "output_norm.weight", "output.weight",
                                   "rope_freqs.weight"};
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        for (const char * suffix : {"attn_norm.weight", "ffn_norm.weight", "attn_q.weight",
                                    "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                    "ffn_gate_inp.weight"}) {
            known.insert(prefix + suffix);
        }
        if (model.has_tensor(prefix + "ffn_gate_exps.weight")) {
            known.insert(prefix + "ffn_gate_exps.weight");
            known.insert(prefix + "ffn_up_exps.weight");
            known.insert(prefix + "ffn_down_exps.weight");
        } else {
            for (int64_t expert = 0; expert < experts; ++expert) {
                const std::string suffix = "." + std::to_string(expert) + ".weight";
                known.insert(prefix + "ffn_gate" + suffix);
                known.insert(prefix + "ffn_up" + suffix);
                known.insert(prefix + "ffn_down" + suffix);
            }
        }
        if (qk_norm) {
            known.insert(prefix + "attn_q_norm.weight");
            known.insert(prefix + "attn_k_norm.weight");
        }
    }
    for (const auto & tensor : model.tensors()) {
        if (known.count(tensor.name) == 0) {
            validation.extra_tensors.push_back(tensor.name);
        }
    }
    std::sort(validation.extra_tensors.begin(), validation.extra_tensors.end());
    if (!validation.extra_tensors.empty()) {
        std::string names;
        for (size_t index = 0; index < validation.extra_tensors.size() && index < 8; ++index) {
            names += (index ? ", " : "") + validation.extra_tensors[index];
        }
        if (validation.extra_tensors.size() > 8) {
            names += " ...";
        }
        validation.errors.push_back(
            "tensor set contains entries the MoE path does not account for: " + names);
    }
    return validation;
}

TensorValidation validate_lfm2_tensors(const GgufModel & model,
                                       const ArchitectureSpec & spec) {
    TensorValidation validation;
    validation.spec = spec;
    const uint64_t embd = static_cast<uint64_t>(spec.embedding_length);
    const uint64_t ff = static_cast<uint64_t>(spec.feed_forward_length);
    const uint64_t vocab = static_cast<uint64_t>(spec.vocab_size);

    expect_tensor(model, "token_embd.weight", {embd, vocab}, "token embedding", validation);
    expect_tensor(model, "token_embd_norm.weight", {embd}, "final RMS norm", validation);
    expect_tensor(model, "output.weight", {embd, vocab}, "output projection", validation,
                  false);
    validation.output_tied = !model.has_tensor("output.weight");

    std::set<std::string> known = {"token_embd.weight", "token_embd_norm.weight",
                                   "output.weight"};
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        const std::string label = "layer " + std::to_string(layer);
        expect_tensor(model, prefix + "attn_norm.weight", {embd},
                      label + " operator RMS norm", validation);
        expect_tensor(model, prefix + "ffn_norm.weight", {embd},
                      label + " FFN RMS norm", validation);
        expect_tensor(model, prefix + "ffn_gate.weight", {embd, ff},
                      label + " FFN gate", validation);
        expect_tensor(model, prefix + "ffn_up.weight", {embd, ff},
                      label + " FFN up", validation);
        expect_tensor(model, prefix + "ffn_down.weight", {ff, embd},
                      label + " FFN down", validation);
        known.insert(prefix + "attn_norm.weight");
        known.insert(prefix + "ffn_norm.weight");
        known.insert(prefix + "ffn_gate.weight");
        known.insert(prefix + "ffn_up.weight");
        known.insert(prefix + "ffn_down.weight");
        if (spec.is_shortconv(layer)) {
            expect_tensor(model, prefix + "shortconv.conv.weight",
                          {static_cast<uint64_t>(spec.shortconv_l_cache), embd},
                          label + " short convolution taps", validation);
            expect_tensor(model, prefix + "shortconv.in_proj.weight",
                          {embd, 3 * embd}, label + " short convolution input",
                          validation);
            expect_tensor(model, prefix + "shortconv.out_proj.weight",
                          {embd, embd}, label + " short convolution output", validation);
            known.insert(prefix + "shortconv.conv.weight");
            known.insert(prefix + "shortconv.in_proj.weight");
            known.insert(prefix + "shortconv.out_proj.weight");
        } else {
            const uint64_t q_dim = static_cast<uint64_t>(spec.q_heads_for(layer)) *
                                   static_cast<uint64_t>(spec.key_length);
            const uint64_t kv_dim = static_cast<uint64_t>(spec.kv_heads_for(layer)) *
                                    static_cast<uint64_t>(spec.value_length);
            expect_tensor(model, prefix + "attn_q.weight", {embd, q_dim},
                          label + " query projection", validation);
            expect_tensor(model, prefix + "attn_k.weight", {embd, kv_dim},
                          label + " key projection", validation);
            expect_tensor(model, prefix + "attn_v.weight", {embd, kv_dim},
                          label + " value projection", validation);
            expect_tensor(model, prefix + "attn_output.weight", {q_dim, embd},
                          label + " attention output", validation);
            const uint64_t head_dim = static_cast<uint64_t>(spec.key_length);
            expect_tensor(model, prefix + "attn_q_norm.weight", {head_dim},
                          label + " Q norm", validation);
            expect_tensor(model, prefix + "attn_k_norm.weight", {head_dim},
                          label + " K norm", validation);
            for (const char * suffix : {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                                        "attn_output.weight", "attn_q_norm.weight",
                                        "attn_k_norm.weight"}) {
                known.insert(prefix + suffix);
            }
        }
    }
    for (const auto & tensor : model.tensors()) {
        if (known.count(tensor.name) == 0) {
            validation.extra_tensors.push_back(tensor.name);
        }
    }
    std::sort(validation.extra_tensors.begin(), validation.extra_tensors.end());
    if (!validation.extra_tensors.empty()) {
        std::string names;
        for (size_t index = 0; index < validation.extra_tensors.size() && index < 8; ++index) {
            names += (index ? ", " : "") + validation.extra_tensors[index];
        }
        if (validation.extra_tensors.size() > 8) {
            names += " ...";
        }
        validation.errors.push_back(
            "tensor set contains entries the LFM2 path does not account for: " + names);
    }
    return validation;
}

TensorValidation validate_mamba3_tensors(const GgufModel & model,
                                         const ArchitectureSpec & spec) {
    TensorValidation validation;
    validation.spec = spec;
    const uint64_t embd = static_cast<uint64_t>(spec.embedding_length);
    const uint64_t vocab = static_cast<uint64_t>(spec.vocab_size);
    const uint64_t d_state = static_cast<uint64_t>(spec.mamba_d_state);
    const uint64_t d_inner = static_cast<uint64_t>(spec.mamba_d_inner);
    const uint64_t headdim = static_cast<uint64_t>(spec.mamba_headdim);
    const uint64_t nheads = static_cast<uint64_t>(spec.mamba_nheads);
    const uint64_t rank = static_cast<uint64_t>(spec.mamba_mimo_rank);
    const uint64_t ffn = static_cast<uint64_t>(spec.mamba_ffn_inner);
    const uint64_t b_shape = nheads * rank * d_state;
    const uint64_t mimo_shape = nheads * rank * headdim;

    expect_tensor(model, "token_embd.weight", {embd, vocab}, "token embedding", validation);
    expect_tensor(model, "output_norm.weight", {embd}, "final RMS norm", validation);
    expect_tensor(model, "output.weight", {embd, vocab}, "output projection", validation,
                  false);
    validation.output_tied = !model.has_tensor("output.weight");

    std::set<std::string> known = {"token_embd.weight", "output_norm.weight", "output.weight"};
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        const std::string label = "layer " + std::to_string(layer);
        expect_tensor(model, prefix + "norm.weight", {embd}, label + " pre-mixer norm",
                      validation);
        expect_tensor(model, prefix + "norm2.weight", {embd}, label + " pre-FFN norm",
                      validation);
        expect_tensor(model, prefix + "mixer.in_proj.weight",
                      {embd, static_cast<uint64_t>(spec.mamba_d_in_proj())},
                      label + " SSM input projection", validation);
        expect_tensor(model, prefix + "mixer.out_proj.weight", {static_cast<uint64_t>(spec.mamba_d_inner), embd},
                      label + " SSM output projection", validation);
        expect_tensor(model, prefix + "mixer.dt_bias", {nheads}, label + " dt bias",
                      validation);
        expect_tensor(model, prefix + "mixer.B_bias", {b_shape}, label + " B bias",
                      validation);
        expect_tensor(model, prefix + "mixer.C_bias", {b_shape}, label + " C bias",
                      validation);
        expect_tensor(model, prefix + "mixer.B_norm.weight", {d_state}, label + " B norm",
                      validation);
        expect_tensor(model, prefix + "mixer.C_norm.weight", {d_state}, label + " C norm",
                      validation);
        expect_tensor(model, prefix + "mixer.mimo_x", {mimo_shape}, label + " MIMO X",
                      validation);
        expect_tensor(model, prefix + "mixer.mimo_z", {mimo_shape}, label + " MIMO Z",
                      validation);
        expect_tensor(model, prefix + "mixer.mimo_o", {mimo_shape}, label + " MIMO O",
                      validation);
        expect_tensor(model, prefix + "mixer.D", {nheads}, label + " D skip", validation);
        expect_tensor(model, prefix + "mlp.fc1.weight", {embd, 2 * ffn},
                      label + " MLP fc1", validation);
        expect_tensor(model, prefix + "mlp.fc2.weight", {ffn, embd},
                      label + " MLP fc2", validation);
        for (const char * suffix : {"norm.weight", "norm2.weight", "mixer.in_proj.weight",
                                    "mixer.out_proj.weight", "mixer.dt_bias", "mixer.B_bias",
                                    "mixer.C_bias", "mixer.B_norm.weight",
                                    "mixer.C_norm.weight", "mixer.mimo_x", "mixer.mimo_z",
                                    "mixer.mimo_o", "mixer.D", "mlp.fc1.weight",
                                    "mlp.fc2.weight"}) {
            known.insert(prefix + suffix);
        }
    }
    for (const auto & tensor : model.tensors()) {
        if (known.count(tensor.name) == 0) {
            validation.extra_tensors.push_back(tensor.name);
        }
    }
    std::sort(validation.extra_tensors.begin(), validation.extra_tensors.end());
    if (!validation.extra_tensors.empty()) {
        std::string names;
        for (size_t index = 0; index < validation.extra_tensors.size() && index < 8; ++index) {
            names += (index ? ", " : "") + validation.extra_tensors[index];
        }
        if (validation.extra_tensors.size() > 8) {
            names += " ...";
        }
        validation.errors.push_back(
            "tensor set contains entries the Mamba-3 path does not account for: " + names);
    }
    return validation;
}

TensorValidation validate_lfm2moe_tensors(const GgufModel & model,
                                          const ArchitectureSpec & spec) {
    TensorValidation validation;
    validation.spec = spec;
    const uint64_t embd = static_cast<uint64_t>(spec.embedding_length);
    const uint64_t ff = static_cast<uint64_t>(spec.feed_forward_length);
    const uint64_t expert_ff = static_cast<uint64_t>(spec.expert_feed_forward_length);
    const uint64_t experts = static_cast<uint64_t>(spec.expert_count);
    const uint64_t vocab = static_cast<uint64_t>(spec.vocab_size);

    expect_tensor(model, "token_embd.weight", {embd, vocab}, "token embedding", validation);
    expect_tensor(model, "token_embd_norm.weight", {embd}, "final RMS norm", validation);
    expect_tensor(model, "output.weight", {embd, vocab}, "output projection", validation,
                  false);
    validation.output_tied = !model.has_tensor("output.weight");

    std::set<std::string> known = {"token_embd.weight", "token_embd_norm.weight",
                                   "output.weight"};
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        const std::string label = "layer " + std::to_string(layer);
        expect_tensor(model, prefix + "attn_norm.weight", {embd},
                      label + " operator RMS norm", validation);
        expect_tensor(model, prefix + "ffn_norm.weight", {embd},
                      label + " FFN RMS norm", validation);
        known.insert(prefix + "attn_norm.weight");
        known.insert(prefix + "ffn_norm.weight");

        if (spec.is_shortconv(layer)) {
            expect_tensor(model, prefix + "shortconv.conv.weight",
                          {static_cast<uint64_t>(spec.shortconv_l_cache), embd},
                          label + " short convolution taps", validation);
            expect_tensor(model, prefix + "shortconv.in_proj.weight",
                          {embd, 3 * embd}, label + " short convolution input",
                          validation);
            expect_tensor(model, prefix + "shortconv.out_proj.weight",
                          {embd, embd}, label + " short convolution output", validation);
            for (const char * suffix : {"shortconv.conv.weight", "shortconv.in_proj.weight",
                                        "shortconv.out_proj.weight"}) {
                known.insert(prefix + suffix);
            }
        } else {
            const uint64_t q_dim = static_cast<uint64_t>(spec.q_heads_for(layer)) *
                                   static_cast<uint64_t>(spec.key_length);
            const uint64_t kv_dim = static_cast<uint64_t>(spec.kv_heads_for(layer)) *
                                    static_cast<uint64_t>(spec.value_length);
            expect_tensor(model, prefix + "attn_q.weight", {embd, q_dim},
                          label + " query projection", validation);
            expect_tensor(model, prefix + "attn_k.weight", {embd, kv_dim},
                          label + " key projection", validation);
            expect_tensor(model, prefix + "attn_v.weight", {embd, kv_dim},
                          label + " value projection", validation);
            expect_tensor(model, prefix + "attn_output.weight", {q_dim, embd},
                          label + " attention output", validation);
            expect_tensor(model, prefix + "attn_q_norm.weight",
                          {static_cast<uint64_t>(spec.key_length)}, label + " Q norm",
                          validation);
            expect_tensor(model, prefix + "attn_k_norm.weight",
                          {static_cast<uint64_t>(spec.key_length)}, label + " K norm",
                          validation);
            for (const char * suffix : {"attn_q.weight", "attn_k.weight", "attn_v.weight",
                                        "attn_output.weight", "attn_q_norm.weight",
                                        "attn_k_norm.weight"}) {
                known.insert(prefix + suffix);
            }
        }

        if (!spec.is_moe_layer(layer)) {
            expect_tensor(model, prefix + "ffn_gate.weight", {embd, ff},
                          label + " FFN gate", validation);
            expect_tensor(model, prefix + "ffn_up.weight", {embd, ff},
                          label + " FFN up", validation);
            expect_tensor(model, prefix + "ffn_down.weight", {ff, embd},
                          label + " FFN down", validation);
            for (const char * suffix : {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
                known.insert(prefix + suffix);
            }
        } else {
            expect_tensor(model, prefix + "ffn_gate_inp.weight", {embd, experts},
                          label + " MoE router", validation);
            expect_tensor(model, prefix + "exp_probs_b.bias", {experts},
                          label + " MoE router bias", validation);
            expect_tensor(model, prefix + "ffn_gate_exps.weight",
                          {embd, expert_ff, experts}, label + " MoE gate experts",
                          validation);
            expect_tensor(model, prefix + "ffn_up_exps.weight",
                          {embd, expert_ff, experts}, label + " MoE up experts",
                          validation);
            expect_tensor(model, prefix + "ffn_down_exps.weight",
                          {expert_ff, embd, experts}, label + " MoE down experts",
                          validation);
            for (const char * suffix : {"ffn_gate_inp.weight", "exp_probs_b.bias",
                                        "ffn_gate_exps.weight", "ffn_up_exps.weight",
                                        "ffn_down_exps.weight"}) {
                known.insert(prefix + suffix);
            }
        }
    }
    for (const auto & tensor : model.tensors()) {
        if (known.count(tensor.name) == 0) {
            validation.extra_tensors.push_back(tensor.name);
        }
    }
    std::sort(validation.extra_tensors.begin(), validation.extra_tensors.end());
    if (!validation.extra_tensors.empty()) {
        std::string names;
        for (size_t index = 0; index < validation.extra_tensors.size() && index < 8; ++index) {
            names += (index ? ", " : "") + validation.extra_tensors[index];
        }
        if (validation.extra_tensors.size() > 8) names += " ...";
        validation.errors.push_back(
            "tensor set contains entries the lfm2moe path does not account for: " + names);
    }
    return validation;
}

TensorValidation validate_dflash_tensors(const GgufModel & model,
                                         const ArchitectureSpec & spec) {
    TensorValidation validation;
    validation.spec = spec;
    const uint64_t embd = static_cast<uint64_t>(spec.embedding_length);
    const uint64_t ff = static_cast<uint64_t>(spec.feed_forward_length);
    const uint64_t vocab = static_cast<uint64_t>(spec.vocab_size);
    const uint64_t rank = static_cast<uint64_t>(spec.markov_rank);
    expect_tensor(model, "fc.weight", {5 * embd, embd}, "DFlash context projection",
                  validation);
    expect_tensor(model, "enc.output_norm.weight", {embd},
                  "DFlash context norm", validation);
    expect_tensor(model, "output_norm.weight", {embd}, "DFlash output norm", validation);
    expect_tensor(model, "markov_w1.weight", {rank, vocab},
                  "Markov token embedding", validation);
    expect_tensor(model, "markov_w2.weight", {rank, vocab},
                  "Markov token projection", validation);
    expect_tensor(model, "conf_proj.weight", {2304}, "confidence projection",
                  validation, false);
    expect_tensor(model, "conf_proj.bias", {1}, "confidence bias", validation, false);
    std::set<std::string> known = {"fc.weight", "enc.output_norm.weight",
                                   "output_norm.weight", "markov_w1.weight",
                                   "markov_w2.weight", "conf_proj.weight",
                                   "conf_proj.bias"};
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        const std::string label = "DFlash layer " + std::to_string(layer);
        const uint64_t q_dim = static_cast<uint64_t>(spec.q_heads_for(layer)) *
                               static_cast<uint64_t>(spec.key_length);
        const uint64_t kv_dim = static_cast<uint64_t>(spec.kv_heads_for(layer)) *
                                static_cast<uint64_t>(spec.value_length);
        expect_tensor(model, prefix + "attn_norm.weight", {embd},
                      label + " attention norm", validation);
        expect_tensor(model, prefix + "ffn_norm.weight", {embd},
                      label + " FFN norm", validation);
        expect_tensor(model, prefix + "attn_q.weight", {embd, q_dim},
                      label + " query", validation);
        expect_tensor(model, prefix + "attn_k.weight", {embd, kv_dim},
                      label + " key", validation);
        expect_tensor(model, prefix + "attn_v.weight", {embd, kv_dim},
                      label + " value", validation);
        expect_tensor(model, prefix + "attn_output.weight", {q_dim, embd},
                      label + " attention output", validation);
        expect_tensor(model, prefix + "attn_q_norm.weight",
                      {static_cast<uint64_t>(spec.key_length)}, label + " Q norm",
                      validation);
        expect_tensor(model, prefix + "attn_k_norm.weight",
                      {static_cast<uint64_t>(spec.key_length)}, label + " K norm",
                      validation);
        expect_tensor(model, prefix + "ffn_gate.weight", {embd, ff},
                      label + " FFN gate", validation);
        expect_tensor(model, prefix + "ffn_up.weight", {embd, ff},
                      label + " FFN up", validation);
        expect_tensor(model, prefix + "ffn_down.weight", {ff, embd},
                      label + " FFN down", validation);
        for (const char * suffix : {"attn_norm.weight", "ffn_norm.weight",
                                    "attn_q.weight", "attn_k.weight", "attn_v.weight",
                                    "attn_output.weight", "attn_q_norm.weight",
                                    "attn_k_norm.weight", "ffn_gate.weight",
                                    "ffn_up.weight", "ffn_down.weight"})
            known.insert(prefix + suffix);
    }
    for (const auto & tensor : model.tensors())
        if (known.count(tensor.name) == 0)
            validation.extra_tensors.push_back(tensor.name);
    std::sort(validation.extra_tensors.begin(), validation.extra_tensors.end());
    if (!validation.extra_tensors.empty()) {
        std::string names;
        for (size_t index = 0; index < validation.extra_tensors.size() && index < 8;
             ++index)
            names += (index ? ", " : "") + validation.extra_tensors[index];
        if (validation.extra_tensors.size() > 8) names += " ...";
        validation.errors.push_back(
            "tensor set contains entries the dflash path does not account for: " + names);
    }
    validation.output_tied = true;
    return validation;
}

TensorValidation validate_model(const GgufModel & model) {
    const ArchitectureSpec spec = resolve_architecture(model);
    if (spec.architecture == "dflash") {
        return validate_dflash_tensors(model, spec);
    }
    if (spec.architecture == "lfm2moe") {
        return validate_lfm2moe_tensors(model, spec);
    }
    if (spec.architecture == "smallthinker") {
        return validate_moe_tensors(model, spec, false);
    }
    if (spec.expert_count > 0) {
        // Granite/Mixtral have no QK-norm; OLMoE and Qwen3-MoE apply it.
        const bool qk_norm = spec.architecture == "olmoe" ||
                             spec.architecture == "qwen3moe";
        return validate_moe_tensors(model, spec, qk_norm);
    }
    if (spec.architecture == "gemma3") {
        return validate_llama_tensors(model, spec, false, true, true);
    }
    if (spec.architecture == "lfm2") {
        return validate_lfm2_tensors(model, spec);
    }
    if (spec.architecture == "mamba3") {
        return validate_mamba3_tensors(model, spec);
    }
    if (spec.architecture == "llama") {
        return validate_llama_tensors(model, spec, false);
    }
    if (spec.architecture == "qwen2") {
        return validate_llama_tensors(model, spec, true);
    }
    if (spec.architecture == "qwen3") {
        return validate_llama_tensors(model, spec, false, true);
    }
    if (spec.architecture == "smollm3") {
        return validate_llama_tensors(model, spec, false, false);
    }
    throw UnsupportedModelError("no tensor validator for architecture " + spec.architecture);
}

} // namespace ih
