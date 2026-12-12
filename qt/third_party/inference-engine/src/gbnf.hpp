#pragma once

#include <memory>
#include <string>

namespace ih {

// GBNF grammar validator for constrained decoding. The supported subset is:
//   rules `name ::= expression`
//   literals "...", byte classes [a-z] / [^...], `.`
//   concatenation, alternation `|`, grouping `( )`
//   repetition `*`, `+`, `?`, `{m}`, `{m,}` and `{m,n}` and rule references.
// Unicode property classes are not implemented; literals and byte classes are
// UTF-8 bytes.
//
// `accepts` reports whether the text can still become a valid string of the
// language. `complete` reports whether the text is already one.
class GbnfGrammar {
public:
    explicit GbnfGrammar(const std::string & grammar_text);

    bool accepts(const std::string & text) const;
    bool complete(const std::string & text) const;

    // Cache-friendly variant for token masking: checks `prefix + piece`
    // reusing the derivative state of `prefix` across calls with the same
    // prefix. It does not change the observable result of accepts().
    bool accepts_extension(const std::string & prefix, const std::string & piece) const;

private:
    struct Impl;
    struct Cache;
    std::shared_ptr<const Impl> impl_;
    mutable std::shared_ptr<Cache> cache_;
};

}  // namespace ih
