#pragma once

#include <string>
#include <vector>

namespace ih {

struct CorpusPrompt {
    const char * id;
    const char * tags;
    const char * text;
};

// Fixed M0 tokenizer corpus. The set is small enough to inspect by hand and
// hits the llama.cpp pre-tokenizer branches that change token IDs: ASCII,
// Spanish accents, digits, code indentation, entity punctuation, emoji,
// special chat tokens, whitespace runs and contractions.
inline const std::vector<CorpusPrompt> & canonical_prompts() {
    static const std::vector<CorpusPrompt> prompts = {
        {"p01", "ascii", "Hello world"},
        {"p02", "prose", "The quick brown fox jumps over the lazy dog."},
        {"p03", "spanish-digits", "¿Qué hora es? 12:34, 7 años."},
        {"p04", "short", "Hola"},
        {"p05", "code", "def f(x):\n    return x + 1\n"},
        {"p06", "whitespace", "  leading and trailing   "},
        {"p07", "emoji", "emoji 😀🚀 test"},
        {"p08", "special-chat", "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"},
        {"p09", "newlines-tabs", "a\n\n\nb\t c"},
        {"p10", "contractions", "I'll we're they've you'd it's"},
    };
    return prompts;
}

} // namespace ih
