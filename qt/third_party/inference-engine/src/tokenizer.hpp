#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.hpp"

namespace ih {

// GGUF token types.
constexpr int32_t kTokenUndefined = 0;
constexpr int32_t kTokenNormal = 1;
constexpr int32_t kTokenUnknown = 2;
constexpr int32_t kTokenControl = 3;
constexpr int32_t kTokenUserDefined = 4;
constexpr int32_t kTokenUnused = 5;
constexpr int32_t kTokenByte = 6;

bool token_type_is_special(int32_t type);

struct TokenizerMetadata {
    std::string model;
    std::string pre;
    int64_t vocab_size = 0;
    int64_t merge_count = 0;
    std::optional<int64_t> bos_id;
    std::optional<int64_t> eos_id;
    std::optional<int64_t> unk_id;
    bool add_bos = false;
    bool add_eos = false;
    bool chat_template_present = false;

    Json describe() const;
};

// Narrow tokenizer contract (SDD 4.1). Unknown pre-tokenizers are rejected;
// the engine never silently changes the splitting rule.
class GgufTokenizer {
public:
    GgufTokenizer() = default;
    static GgufTokenizer from_gguf(const Metadata & metadata);

    std::vector<int32_t> encode(const std::string & text, bool add_special = true,
                                bool parse_special = true) const;
    std::string decode(const std::vector<int32_t> & ids, bool skip_special = false) const;
    // Text appended by decode() for one token. Supports incremental streaming
    // without re-decoding the whole sequence.
    std::string token_text(int32_t id, bool skip_special = false) const;
    // Raw bytes contributed by a single token; empty for special tokens.
    std::string token_bytes(int32_t id) const;

    const TokenizerMetadata & metadata() const { return metadata_; }

private:
    std::vector<int32_t> encode_spm(const std::string & raw) const;
    std::vector<int32_t> encode_raw(const std::string & raw) const;
    std::vector<std::pair<std::string, int64_t>> partition_specials(
        const std::string & text, bool parse_special) const;

    std::vector<std::string> tokens_;
    std::vector<std::string> merges_;
    std::vector<double> scores_;
    std::vector<int32_t> token_types_;
    std::string pre_;
    std::string model_;
    std::optional<int64_t> bos_id_;
    std::optional<int64_t> eos_id_;
    std::optional<int64_t> unk_id_;
    bool add_bos_ = false;
    bool add_eos_ = false;
    bool ignore_merges_ = false;
    bool llama3_pre_ = false;
    bool qwen2_pre_ = false;
    bool spm_ = false;
    bool add_space_prefix_ = false;

    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<std::pair<int32_t, std::string>> specials_;
    std::vector<std::pair<int32_t, std::string>> user_defined_specials_;
    TokenizerMetadata metadata_;
};

// Exposed for tests: the two pre-tokenizers ported from the pinned llama.cpp
// custom splitters.
std::vector<std::string> pretokenize_llama3(const std::string & text);
std::vector<std::string> pretokenize_qwen2(const std::string & text);
std::vector<std::string> pretokenize_gpt2(const std::string & text);
std::string byte_encode_text(const std::string & utf8);
std::string byte_decode_text(const std::string & token_text);

} // namespace ih
