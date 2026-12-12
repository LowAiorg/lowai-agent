#include "tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_set>

#include <unicode/uchar.h>

#include "errors.hpp"
#include "util.hpp"

namespace ih {
namespace {

const std::unordered_set<std::string> kLlama3Pre = {
    "llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "midm-2.0", "jina-v5-nano",
    "smaug-bpe", "lfm2"};
const std::unordered_set<std::string> kGpt2Pre = {
    "gpt2", "mpt", "olmo", "jais", "trillion", "granite-docling", "smollm", "refact"};
const std::unordered_set<std::string> kQwen2Pre = {"qwen2"};

std::array<std::string, 256> make_byte_encoder() {
    std::array<std::string, 256> encoder;
    std::vector<int> byte_values;
    for (int value = 33; value <= 126; ++value) byte_values.push_back(value);
    for (int value = 161; value <= 172; ++value) byte_values.push_back(value);
    for (int value = 174; value <= 255; ++value) byte_values.push_back(value);
    std::vector<int> codepoints = byte_values;
    int extra = 0;
    std::array<bool, 256> present{};
    for (int value : byte_values) present[static_cast<size_t>(value)] = true;
    for (int value = 0; value < 256; ++value) {
        if (!present[static_cast<size_t>(value)]) {
            byte_values.push_back(value);
            codepoints.push_back(256 + extra);
            ++extra;
        }
    }
    for (size_t index = 0; index < byte_values.size(); ++index) {
        std::string text;
        utf8_append(text, static_cast<char32_t>(codepoints[index]));
        encoder[static_cast<size_t>(byte_values[index])] = text;
    }
    return encoder;
}

const std::array<std::string, 256> & byte_encoder() {
    static const std::array<std::string, 256> table = make_byte_encoder();
    return table;
}

std::unordered_map<char32_t, int> make_byte_decoder() {
    std::unordered_map<char32_t, int> decoder;
    const auto & encoder = byte_encoder();
    for (int value = 0; value < 256; ++value) {
        for (char32_t codepoint : utf8_decode(encoder[static_cast<size_t>(value)])) {
            decoder[codepoint] = value;
        }
    }
    return decoder;
}

const std::unordered_map<char32_t, int> & byte_decoder() {
    static const std::unordered_map<char32_t, int> table = make_byte_decoder();
    return table;
}

bool is_letter(char32_t codepoint) {
    const int8_t category = u_charType(static_cast<UChar32>(codepoint));
    return category >= U_UPPERCASE_LETTER && category <= U_MODIFIER_LETTER;
}

bool is_number(char32_t codepoint) {
    const int8_t category = u_charType(static_cast<UChar32>(codepoint));
    return category >= U_DECIMAL_DIGIT_NUMBER && category <= U_OTHER_NUMBER;
}

bool is_whitespace(char32_t codepoint) {
    if (codepoint >= 0x1C && codepoint <= 0x1F) {
        return true;
    }
    return u_isUWhiteSpace(static_cast<UChar32>(codepoint)) != 0;
}

struct Flags {
    bool letter = false;
    bool number = false;
    bool whitespace = false;
};

std::optional<Flags> flags_at(const std::vector<char32_t> & text, size_t position) {
    if (position >= text.size()) {
        return std::nullopt;
    }
    const char32_t codepoint = text[position];
    return Flags{is_letter(codepoint), is_number(codepoint), is_whitespace(codepoint)};
}

void add_token(std::vector<std::string> & out, const std::vector<char32_t> & text, size_t start,
               size_t end) {
    if (end > start) {
        out.push_back(utf8_from_codepoints(text, start, end));
    }
}

std::optional<size_t> split_contraction(const std::vector<char32_t> & text, size_t position,
                                        bool case_insensitive) {
    if (position >= text.size() || text[position] != U'\'' || position + 1 >= text.size()) {
        return std::nullopt;
    }
    char32_t next = text[position + 1];
    if (case_insensitive) {
        next = static_cast<char32_t>(u_tolower(static_cast<UChar32>(next)));
    }
    if (next == U's' || next == U't' || next == U'm' || next == U'd') {
        return position + 2;
    }
    if (position + 2 < text.size()) {
        char32_t next2 = text[position + 2];
        if (case_insensitive) {
            next2 = static_cast<char32_t>(u_tolower(static_cast<UChar32>(next2)));
        }
        if ((next == U'r' && next2 == U'e') || (next == U'v' && next2 == U'e') ||
            (next == U'l' && next2 == U'l')) {
            return position + 3;
        }
    }
    return std::nullopt;
}

std::vector<std::string> split_codepoints(const std::string & text) {
    std::vector<std::string> symbols;
    const auto codepoints = utf8_decode(text);
    for (char32_t codepoint : codepoints) {
        std::string symbol;
        utf8_append(symbol, codepoint);
        symbols.push_back(std::move(symbol));
    }
    return symbols;
}

std::string normalize_pre(const std::string & pre, const std::string & model) {
    std::string normalized = to_lower(pre);
    while (!normalized.empty() && std::isspace(static_cast<unsigned char>(normalized.back()))) {
        normalized.pop_back();
    }
    size_t start = 0;
    while (start < normalized.size() &&
           std::isspace(static_cast<unsigned char>(normalized[start]))) {
        ++start;
    }
    normalized = normalized.substr(start);
    if (normalized.empty()) {
        throw UnsupportedModelError(
            "GGUF metadata is missing tokenizer.ggml.pre; refusing to choose a pre-tokenizer implicitly");
    }
    if (kLlama3Pre.count(normalized) != 0 || kGpt2Pre.count(normalized) != 0 ||
        kQwen2Pre.count(normalized) != 0) {
        return normalized;
    }
    throw UnsupportedModelError("pre-tokenizer '" + pre +
                                "' is not supported by the engine (model=" + model + ")");
}

const MetaValue & require_metadata(const Metadata & metadata, const std::string & key) {
    const auto position = metadata.find(key);
    if (position == metadata.end()) {
        throw TokenizerError("GGUF metadata has no " + key);
    }
    return position->second;
}

std::optional<int64_t> optional_token_int(const Metadata & metadata, const std::string & key) {
    const auto position = metadata.find(key);
    if (position == metadata.end()) {
        return std::nullopt;
    }
    return position->second.as_int(key);
}

} // namespace

bool token_type_is_special(int32_t type) {
    return type == kTokenUnknown || type == kTokenControl || type == kTokenUserDefined;
}

Json TokenizerMetadata::describe() const {
    Json out = Json::object();
    out["model"] = model;
    out["pre"] = pre;
    out["vocab_size"] = vocab_size;
    out["merge_count"] = merge_count;
    out["bos_id"] = bos_id ? Json(*bos_id) : Json(nullptr);
    out["eos_id"] = eos_id ? Json(*eos_id) : Json(nullptr);
    out["unk_id"] = unk_id ? Json(*unk_id) : Json(nullptr);
    out["add_bos"] = add_bos;
    out["add_eos"] = add_eos;
    out["chat_template_present"] = chat_template_present;
    return out;
}

std::vector<std::string> pretokenize_llama3(const std::string & text_utf8) {
    const std::vector<char32_t> text = utf8_decode(text_utf8);
    std::vector<std::string> out;
    const size_t length = text.size();
    size_t position = 0;
    while (position < length) {
        const char32_t codepoint = text[position];
        const auto flags = flags_at(text, position);
        if (!flags) {
            break;
        }
        const bool letter = flags->letter;
        const bool number = flags->number;

        if (const auto end = split_contraction(text, position, true)) {
            add_token(out, text, position, *end);
            position = *end;
            continue;
        }

        const auto next_flags = flags_at(text, position + 1);
        const bool next_is_letter = next_flags && next_flags->letter;
        if (!(codepoint == U'\r' || codepoint == U'\n' || number)) {
            if (letter || next_is_letter) {
                const size_t start = position;
                ++position;
                while (position < length && is_letter(text[position])) {
                    ++position;
                }
                add_token(out, text, start, position);
                continue;
            }
        }

        if (number) {
            size_t chunk_start = position;
            while (position < length && is_number(text[position])) {
                ++position;
                if (position - chunk_start >= 3) {
                    out.push_back(utf8_from_codepoints(text, chunk_start, position));
                    chunk_start = position;
                }
            }
            if (position > chunk_start) {
                out.push_back(utf8_from_codepoints(text, chunk_start, position));
            }
            continue;
        }

        const auto flags2 = codepoint == U' ' ? flags_at(text, position + 1) : flags;
        if (flags2 && !(flags2->whitespace || flags2->letter || flags2->number)) {
            const size_t start = position;
            if (codepoint == U' ') {
                ++position;
            }
            while (position < length) {
                const auto current = flags_at(text, position);
                if (!current || current->whitespace || current->letter || current->number) {
                    break;
                }
                ++position;
            }
            while (position < length && (text[position] == U'\r' || text[position] == U'\n')) {
                ++position;
            }
            add_token(out, text, start, position);
            continue;
        }

        size_t whitespace_count = 0;
        size_t last_end_r_or_n = 0;
        while (position + whitespace_count < length &&
               is_whitespace(text[position + whitespace_count])) {
            const char32_t value = text[position + whitespace_count];
            if (value == U'\r' || value == U'\n') {
                last_end_r_or_n = position + whitespace_count + 1;
            }
            ++whitespace_count;
        }
        if (last_end_r_or_n > 0) {
            const size_t start = position;
            position = last_end_r_or_n;
            add_token(out, text, start, position);
            continue;
        }
        if (whitespace_count > 1 && position + whitespace_count < length) {
            const size_t start = position;
            position += whitespace_count - 1;
            add_token(out, text, start, position);
            continue;
        }
        if (whitespace_count > 0) {
            const size_t start = position;
            position += whitespace_count;
            add_token(out, text, start, position);
            continue;
        }

        out.push_back(utf8_from_codepoints(text, position, position + 1));
        ++position;
    }
    return out;
}

std::vector<std::string> pretokenize_qwen2(const std::string & text_utf8) {
    const std::vector<char32_t> text = utf8_decode(text_utf8);
    std::vector<std::string> out;
    const size_t length = text.size();
    size_t position = 0;
    while (position < length) {
        const char32_t codepoint = text[position];
        const auto flags = flags_at(text, position);
        if (!flags) {
            break;
        }
        const bool letter = flags->letter;
        const bool number = flags->number;

        if (const auto end = split_contraction(text, position, true)) {
            add_token(out, text, position, *end);
            position = *end;
            continue;
        }

        const auto next_flags = flags_at(text, position + 1);
        const bool next_is_letter = next_flags && next_flags->letter;
        if (!(codepoint == U'\r' || codepoint == U'\n' || number)) {
            if (letter || next_is_letter) {
                const size_t start = position;
                ++position;
                while (position < length && is_letter(text[position])) {
                    ++position;
                }
                add_token(out, text, start, position);
                continue;
            }
        }

        if (number) {
            add_token(out, text, position, position + 1);
            ++position;
            continue;
        }

        const auto flags2 = codepoint == U' ' ? flags_at(text, position + 1) : flags;
        if (flags2 && !(flags2->whitespace || flags2->letter || flags2->number)) {
            const size_t start = position;
            if (codepoint == U' ') {
                ++position;
            }
            while (position < length) {
                const auto current = flags_at(text, position);
                if (!current || current->whitespace || current->letter || current->number) {
                    break;
                }
                ++position;
            }
            while (position < length && (text[position] == U'\r' || text[position] == U'\n')) {
                ++position;
            }
            add_token(out, text, start, position);
            continue;
        }

        size_t whitespace_count = 0;
        size_t last_end_r_or_n = 0;
        while (position + whitespace_count < length &&
               is_whitespace(text[position + whitespace_count])) {
            const char32_t value = text[position + whitespace_count];
            if (value == U'\r' || value == U'\n') {
                last_end_r_or_n = position + whitespace_count + 1;
            }
            ++whitespace_count;
        }
        if (last_end_r_or_n > 0) {
            const size_t start = position;
            position = last_end_r_or_n;
            add_token(out, text, start, position);
            continue;
        }
        if (whitespace_count > 1 && position + whitespace_count < length) {
            const size_t start = position;
            position += whitespace_count - 1;
            add_token(out, text, start, position);
            continue;
        }
        if (whitespace_count > 0) {
            const size_t start = position;
            position += whitespace_count;
            add_token(out, text, start, position);
            continue;
        }

        out.push_back(utf8_from_codepoints(text, position, position + 1));
        ++position;
    }
    return out;
}

std::vector<std::string> pretokenize_gpt2(const std::string & text_utf8) {
    const std::vector<char32_t> text = utf8_decode(text_utf8);
    std::vector<std::string> out;
    const size_t length = text.size();
    size_t position = 0;
    while (position < length) {
        const char32_t codepoint = text[position];
        const auto flags = flags_at(text, position);
        if (!flags) {
            break;
        }

        if (const auto end = split_contraction(text, position, false)) {
            add_token(out, text, position, *end);
            position = *end;
            continue;
        }

        const auto flags2 = codepoint == U' ' ? flags_at(text, position + 1) : flags;
        if (flags2 && flags2->letter) {
            const size_t start = position;
            if (codepoint == U' ') {
                ++position;
            }
            while (position < length && is_letter(text[position])) {
                ++position;
            }
            add_token(out, text, start, position);
            continue;
        }
        if (flags2 && flags2->number) {
            const size_t start = position;
            if (codepoint == U' ') {
                ++position;
            }
            while (position < length && is_number(text[position])) {
                ++position;
            }
            add_token(out, text, start, position);
            continue;
        }
        if (flags2 && !(flags2->whitespace || flags2->letter || flags2->number)) {
            const size_t start = position;
            if (codepoint == U' ') {
                ++position;
            }
            while (position < length) {
                const auto current = flags_at(text, position);
                if (!current || current->whitespace || current->letter || current->number) {
                    break;
                }
                ++position;
            }
            add_token(out, text, start, position);
            continue;
        }

        size_t whitespace_count = 0;
        while (position + whitespace_count < length &&
               is_whitespace(text[position + whitespace_count])) {
            ++whitespace_count;
        }
        if (whitespace_count > 1 && position + whitespace_count < length) {
            const size_t start = position;
            position += whitespace_count - 1;
            add_token(out, text, start, position);
            continue;
        }
        if (whitespace_count > 0) {
            const size_t start = position;
            position += whitespace_count;
            add_token(out, text, start, position);
            continue;
        }

        out.push_back(utf8_from_codepoints(text, position, position + 1));
        ++position;
    }
    return out;
}

std::string byte_encode_text(const std::string & utf8) {
    std::string out;
    out.reserve(utf8.size() * 2);
    for (unsigned char byte : utf8) {
        out += byte_encoder()[byte];
    }
    return out;
}

std::string byte_decode_text(const std::string & token_text) {
    std::string out;
    for (char32_t codepoint : utf8_decode(token_text)) {
        const auto position = byte_decoder().find(codepoint);
        if (position == byte_decoder().end()) {
            utf8_append(out, codepoint);
        } else {
            out.push_back(static_cast<char>(position->second));
        }
    }
    return out;
}

// SentencePiece keeps whitespace as U+2581 (LOWER ONE EIGHTH BLOCK). Tokens are
// raw UTF-8, not GPT-2 byte-encoded text, so decoding is a direct replacement.
std::string spm_decode_text(const std::string & token_text) {
    std::string out;
    out.reserve(token_text.size());
    for (char32_t codepoint : utf8_decode(token_text)) {
        if (codepoint == 0x2581) {
            out.push_back(' ');
        } else {
            utf8_append(out, codepoint);
        }
    }
    return out;
}

bool parse_byte_token(const std::string & text, unsigned char & byte) {
    if (text.size() != 6 || text[0] != '<' || text[1] != '0' || text[2] != 'x' ||
        text[5] != '>') {
        return false;
    }
    auto hex = [](char value) -> int {
        if (value >= '0' && value <= '9') return value - '0';
        if (value >= 'A' && value <= 'F') return value - 'A' + 10;
        if (value >= 'a' && value <= 'f') return value - 'a' + 10;
        return -1;
    };
    const int high = hex(text[3]);
    const int low = hex(text[4]);
    if (high < 0 || low < 0) {
        return false;
    }
    byte = static_cast<unsigned char>((high << 4) | low);
    return true;
}

GgufTokenizer GgufTokenizer::from_gguf(const Metadata & metadata) {
    GgufTokenizer tokenizer;
    const MetaValue * model_value = &require_metadata(metadata, "tokenizer.ggml.model");
    tokenizer.model_ = model_value->as_string("tokenizer.ggml.model");
    tokenizer.spm_ = tokenizer.model_ == "llama" || tokenizer.model_ == "spm";
    if (!tokenizer.spm_ && tokenizer.model_ != "gpt2") {
        throw UnsupportedModelError("tokenizer model '" + tokenizer.model_ +
                                    "' is not supported by the engine; supported: [gpt2, llama]");
    }
    const MetaValue * tokens_value = &require_metadata(metadata, "tokenizer.ggml.tokens");
    if (!tokens_value->is_array()) {
        throw TokenizerError("GGUF metadata has no valid tokenizer.ggml.tokens array");
    }
    for (const auto & token : tokens_value->array_values) {
        if (!token.is_string()) {
            throw TokenizerError("tokenizer.ggml.tokens must contain only strings");
        }
        tokenizer.tokens_.push_back(token.string_value);
    }
    if (tokenizer.tokens_.empty()) {
        throw TokenizerError("tokenizer vocabulary is empty");
    }
    if (!tokenizer.spm_) {
        const MetaValue * merges_value = &require_metadata(metadata, "tokenizer.ggml.merges");
        if (!merges_value->is_array()) {
            throw TokenizerError("GGUF metadata has no valid tokenizer.ggml.merges array");
        }
        for (const auto & merge : merges_value->array_values) {
            if (!merge.is_string()) {
                throw TokenizerError("tokenizer.ggml.merges must contain only strings");
            }
            tokenizer.merges_.push_back(merge.string_value);
        }
    } else {
        const MetaValue * scores_value = &require_metadata(metadata, "tokenizer.ggml.scores");
        if (!scores_value->is_array()) {
            throw TokenizerError("GGUF metadata has no valid tokenizer.ggml.scores array");
        }
        for (const auto & score : scores_value->array_values) {
            tokenizer.scores_.push_back(score.as_double("score"));
        }
        if (tokenizer.scores_.size() != tokenizer.tokens_.size()) {
            throw TokenizerError("scores array length " +
                                 std::to_string(tokenizer.scores_.size()) +
                                 " != vocabulary length " +
                                 std::to_string(tokenizer.tokens_.size()));
        }
    }
    const MetaValue * types_value = &require_metadata(metadata, "tokenizer.ggml.token_type");
    if (!types_value->is_array()) {
        throw TokenizerError("tokenizer.ggml.token_type must be an integer array");
    }
    for (const auto & type : types_value->array_values) {
        tokenizer.token_types_.push_back(static_cast<int32_t>(type.as_int("token_type")));
    }
    if (tokenizer.token_types_.size() != tokenizer.tokens_.size()) {
        throw TokenizerError("token_type array length " + std::to_string(tokenizer.token_types_.size()) +
                             " != vocabulary length " + std::to_string(tokenizer.tokens_.size()));
    }
    if (tokenizer.spm_) {
        tokenizer.pre_ = "spm";
        tokenizer.add_space_prefix_ = true;
        if (const auto prefix = metadata.find("tokenizer.ggml.add_space_prefix");
            prefix != metadata.end()) {
            if (prefix->second.type != MetaType::boolean) {
                throw TokenizerError("tokenizer.ggml.add_space_prefix must be boolean");
            }
            tokenizer.add_space_prefix_ = prefix->second.boolean_value;
        }
    } else {
        const auto pre_position = metadata.find("tokenizer.ggml.pre");
        if (pre_position == metadata.end()) {
            throw UnsupportedModelError(
                "GGUF metadata is missing tokenizer.ggml.pre; refusing to choose a pre-tokenizer implicitly");
        }
        tokenizer.pre_ = normalize_pre(pre_position->second.as_string("tokenizer.ggml.pre"),
                                       tokenizer.model_);
        tokenizer.llama3_pre_ = kLlama3Pre.count(tokenizer.pre_) != 0;
        tokenizer.qwen2_pre_ = kQwen2Pre.count(tokenizer.pre_) != 0;
        const bool smaug_pre = tokenizer.pre_ == "smaug-bpe";
        tokenizer.ignore_merges_ = tokenizer.llama3_pre_ && !smaug_pre;
        if (!tokenizer.llama3_pre_ && !tokenizer.qwen2_pre_ &&
            kGpt2Pre.count(tokenizer.pre_) == 0) {
            throw UnsupportedModelError("no pre-tokenizer for " + tokenizer.pre_);
        }
    }

    tokenizer.bos_id_ = optional_token_int(metadata, "tokenizer.ggml.bos_token_id");
    tokenizer.eos_id_ = optional_token_int(metadata, "tokenizer.ggml.eos_token_id");
    tokenizer.unk_id_ = optional_token_int(metadata, "tokenizer.ggml.unknown_token_id");
    if (!tokenizer.unk_id_) {
        tokenizer.unk_id_ = optional_token_int(metadata, "tokenizer.ggml.unk_token_id");
    }
    const auto add_bos_position = metadata.find("tokenizer.ggml.add_bos_token");
    if (add_bos_position != metadata.end()) {
        if (add_bos_position->second.type != MetaType::boolean) {
            throw TokenizerError("tokenizer.ggml.add_bos_token must be boolean");
        }
        tokenizer.add_bos_ = add_bos_position->second.boolean_value;
    } else {
        tokenizer.add_bos_ = tokenizer.spm_ ||
                             (tokenizer.llama3_pre_ && tokenizer.pre_ != "smaug-bpe");
    }
    const auto add_eos_position = metadata.find("tokenizer.ggml.add_eos_token");
    if (add_eos_position != metadata.end()) {
        if (add_eos_position->second.type != MetaType::boolean) {
            throw TokenizerError("tokenizer.ggml.add_eos_token must be boolean");
        }
        tokenizer.add_eos_ = add_eos_position->second.boolean_value;
    }

    for (size_t index = 0; index < tokenizer.tokens_.size(); ++index) {
        tokenizer.token_to_id_[tokenizer.tokens_[index]] = static_cast<int32_t>(index);
    }
    for (size_t rank = 0; rank < tokenizer.merges_.size(); ++rank) {
        const std::string & merge = tokenizer.merges_[rank];
        if (merge.empty()) {
            continue;
        }
        // Merge strings are "left right"; the byte-level alphabet has no
        // literal space inside either side.
        tokenizer.merge_rank_.emplace(merge, static_cast<int32_t>(rank));
    }
    for (size_t index = 0; index < tokenizer.tokens_.size(); ++index) {
        const int32_t type = tokenizer.token_types_[index];
        if (type == kTokenUnknown || type == kTokenControl || type == kTokenUserDefined) {
            if (!tokenizer.tokens_[index].empty()) {
                tokenizer.specials_.emplace_back(static_cast<int32_t>(index),
                                                 tokenizer.tokens_[index]);
                if (type == kTokenUserDefined) {
                    tokenizer.user_defined_specials_.emplace_back(static_cast<int32_t>(index),
                                                                  tokenizer.tokens_[index]);
                }
            }
        }
    }
    auto by_length = [](const std::pair<int32_t, std::string> & left,
                        const std::pair<int32_t, std::string> & right) {
        return left.second.size() > right.second.size();
    };
    std::stable_sort(tokenizer.specials_.begin(), tokenizer.specials_.end(), by_length);
    std::stable_sort(tokenizer.user_defined_specials_.begin(),
                     tokenizer.user_defined_specials_.end(), by_length);

    tokenizer.metadata_.model = tokenizer.model_;
    tokenizer.metadata_.pre = tokenizer.pre_;
    tokenizer.metadata_.vocab_size = static_cast<int64_t>(tokenizer.tokens_.size());
    tokenizer.metadata_.merge_count = static_cast<int64_t>(tokenizer.merges_.size());
    tokenizer.metadata_.bos_id = tokenizer.bos_id_;
    tokenizer.metadata_.eos_id = tokenizer.eos_id_;
    tokenizer.metadata_.unk_id = tokenizer.unk_id_;
    tokenizer.metadata_.add_bos = tokenizer.add_bos_;
    tokenizer.metadata_.add_eos = tokenizer.add_eos_;
    const auto template_position = metadata.find("tokenizer.chat_template");
    tokenizer.metadata_.chat_template_present =
        template_position != metadata.end() && template_position->second.is_string();
    return tokenizer;
}

std::vector<std::pair<std::string, int64_t>> GgufTokenizer::partition_specials(
    const std::string & text, bool parse_special) const {
    std::vector<std::pair<std::string, int64_t>> fragments;
    if (text.empty()) {
        return fragments;
    }
    const auto & specials = parse_special ? specials_ : user_defined_specials_;
    size_t start = 0;
    size_t position = 0;
    while (position < text.size()) {
        bool matched = false;
        for (const auto & special : specials) {
            if (position + special.second.size() <= text.size() &&
                text.compare(position, special.second.size(), special.second) == 0) {
                if (position > start) {
                    fragments.emplace_back(text.substr(start, position - start), -1);
                }
                fragments.emplace_back(std::string(), special.first);
                position += special.second.size();
                start = position;
                matched = true;
                break;
            }
        }
        if (!matched) {
            ++position;
        }
    }
    if (start < text.size()) {
        fragments.emplace_back(text.substr(start), -1);
    }
    return fragments;
}

std::vector<int32_t> GgufTokenizer::encode(const std::string & text, bool add_special,
                                           bool parse_special) const {
    std::vector<int32_t> output;
    if (add_special && add_bos_) {
        if (!bos_id_) {
            throw TokenizerError("add_bos is enabled but tokenizer.ggml.bos_token_id is missing");
        }
        output.push_back(static_cast<int32_t>(*bos_id_));
    }
    for (const auto & fragment : partition_specials(text, parse_special)) {
        if (fragment.second >= 0) {
            output.push_back(static_cast<int32_t>(fragment.second));
        } else {
            const auto encoded = encode_raw(fragment.first);
            output.insert(output.end(), encoded.begin(), encoded.end());
        }
    }
    if (add_special && add_eos_) {
        if (!eos_id_) {
            throw TokenizerError("add_eos is enabled but tokenizer.ggml.eos_token_id is missing");
        }
        output.push_back(static_cast<int32_t>(*eos_id_));
    }
    return output;
}

std::vector<int32_t> GgufTokenizer::encode_spm(const std::string & raw) const {
    if (raw.empty()) {
        return {};
    }
    // SentencePiece adds a synthetic leading space (▁) and escapes every real
    // space the same way. The GGUF may disable the prefix explicitly.
    std::string text;
    if (add_space_prefix_) {
        text.push_back(' ');
    }
    text += raw;
    std::string escaped;
    escaped.reserve(text.size() * 3);
    for (char byte : text) {
        if (byte == ' ') {
            escaped += "\xE2\x96\x81";
        } else {
            escaped.push_back(byte);
        }
    }
    std::vector<std::string> symbols = split_codepoints(escaped);
    // SentencePiece BPE: merge the adjacent pair whose concatenation has the
    // highest vocabulary score. Unlike GPT-2 this is score-ordered, not rank
    // ordered. Ties keep the leftmost pair (strict >).
    while (symbols.size() > 1) {
        double best_score = -std::numeric_limits<double>::infinity();
        size_t best_index = static_cast<size_t>(-1);
        for (size_t index = 0; index + 1 < symbols.size(); ++index) {
            const std::string merged = symbols[index] + symbols[index + 1];
            const auto token = token_to_id_.find(merged);
            if (token == token_to_id_.end()) {
                continue;
            }
            const double score = scores_[static_cast<size_t>(token->second)];
            if (score > best_score) {
                best_score = score;
                best_index = index;
            }
        }
        if (best_index == static_cast<size_t>(-1)) {
            break;
        }
        const std::string left = symbols[best_index];
        const std::string right = symbols[best_index + 1];
        std::vector<std::string> merged_symbols;
        merged_symbols.reserve(symbols.size());
        size_t index = 0;
        while (index < symbols.size()) {
            if (index + 1 < symbols.size() && symbols[index] == left &&
                symbols[index + 1] == right) {
                merged_symbols.push_back(left + right);
                index += 2;
            } else {
                merged_symbols.push_back(symbols[index]);
                ++index;
            }
        }
        symbols = std::move(merged_symbols);
    }
    std::vector<int32_t> output;
    for (const auto & symbol : symbols) {
        const auto token = token_to_id_.find(symbol);
        if (token != token_to_id_.end()) {
            output.push_back(token->second);
            continue;
        }
        // Byte fallback: unknown symbols become their individual <0xXX> tokens.
        for (unsigned char byte : symbol) {
            char text_byte[7];
            std::snprintf(text_byte, sizeof(text_byte), "<0x%02X>", byte);
            const auto byte_token = token_to_id_.find(text_byte);
            if (byte_token != token_to_id_.end()) {
                output.push_back(byte_token->second);
            } else if (unk_id_) {
                output.push_back(static_cast<int32_t>(*unk_id_));
            } else {
                throw TokenizerError("symbol '" + symbol +
                                     "' and its byte fallback are absent from the vocabulary");
            }
        }
    }
    return output;
}

std::vector<int32_t> GgufTokenizer::encode_raw(const std::string & raw) const {
    if (raw.empty()) {
        return {};
    }
    if (spm_) {
        return encode_spm(raw);
    }
    const std::vector<std::string> words =
        llama3_pre_ ? pretokenize_llama3(raw)
        : qwen2_pre_ ? pretokenize_qwen2(raw)
                     : pretokenize_gpt2(raw);
    std::vector<int32_t> output;
    for (const auto & word : words) {
        const std::string encoded = byte_encode_text(word);
        if (ignore_merges_) {
            const auto direct = token_to_id_.find(encoded);
            if (direct != token_to_id_.end()) {
                output.push_back(direct->second);
                continue;
            }
        }
        std::vector<std::string> symbols = split_codepoints(encoded);
        while (symbols.size() > 1) {
            int32_t best_rank = INT32_MAX;
            std::pair<std::string, std::string> best_pair;
            bool found = false;
            for (size_t index = 0; index + 1 < symbols.size(); ++index) {
                const std::string key = symbols[index] + " " + symbols[index + 1];
                const auto rank = merge_rank_.find(key);
                if (rank != merge_rank_.end() && rank->second < best_rank) {
                    best_rank = rank->second;
                    best_pair = {symbols[index], symbols[index + 1]};
                    found = true;
                }
            }
            if (!found) {
                break;
            }
            std::vector<std::string> merged;
            size_t index = 0;
            while (index < symbols.size()) {
                if (index + 1 < symbols.size() && symbols[index] == best_pair.first &&
                    symbols[index + 1] == best_pair.second) {
                    merged.push_back(best_pair.first + best_pair.second);
                    index += 2;
                } else {
                    merged.push_back(symbols[index]);
                    ++index;
                }
            }
            symbols = std::move(merged);
        }
        for (const auto & symbol : symbols) {
            const auto token = token_to_id_.find(symbol);
            if (token != token_to_id_.end()) {
                output.push_back(token->second);
                continue;
            }
            for (const auto & character : split_codepoints(symbol)) {
                const auto byte_token = token_to_id_.find(character);
                if (byte_token == token_to_id_.end()) {
                    throw TokenizerError("symbol '" + symbol + "' and one of its bytes are absent "
                                         "from the vocabulary");
                }
                output.push_back(byte_token->second);
            }
        }
    }
    return output;
}

std::string GgufTokenizer::token_bytes(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) {
        return std::string();
    }
    const int32_t type = token_types_[static_cast<size_t>(id)];
    if (token_type_is_special(type)) {
        return std::string();
    }
    if (spm_) {
        if (type == kTokenByte) {
            unsigned char byte = 0;
            if (parse_byte_token(tokens_[static_cast<size_t>(id)], byte)) {
                return std::string(1, static_cast<char>(byte));
            }
            return tokens_[static_cast<size_t>(id)];
        }
        return spm_decode_text(tokens_[static_cast<size_t>(id)]);
    }
    return byte_decode_text(tokens_[static_cast<size_t>(id)]);
}

std::string GgufTokenizer::token_text(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= tokens_.size()) {
        throw TokenizerError("token id " + std::to_string(id) + " is outside the vocabulary");
    }
    const int32_t type = token_types_[static_cast<size_t>(id)];
    if (skip_special && token_type_is_special(type)) {
        return std::string();
    }
    if (spm_) {
        if (type == kTokenByte) {
            unsigned char byte = 0;
            if (parse_byte_token(tokens_[static_cast<size_t>(id)], byte)) {
                return std::string(1, static_cast<char>(byte));
            }
            return tokens_[static_cast<size_t>(id)];
        }
        if (type == kTokenControl || type == kTokenUserDefined || type == kTokenUnknown) {
            return tokens_[static_cast<size_t>(id)];
        }
        return spm_decode_text(tokens_[static_cast<size_t>(id)]);
    }
    if (type == kTokenControl || type == kTokenUserDefined) {
        return tokens_[static_cast<size_t>(id)];
    }
    return byte_decode_text(tokens_[static_cast<size_t>(id)]);
}

std::string GgufTokenizer::decode(const std::vector<int32_t> & ids, bool skip_special) const {
    std::string output;
    for (int32_t id : ids) {
        output += token_text(id, skip_special);
    }
    return output;
}

} // namespace ih
