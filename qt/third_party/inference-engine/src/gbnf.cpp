#include "gbnf.hpp"

#include <array>
#include <bitset>
#include <cctype>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "errors.hpp"

namespace ih {
namespace {

enum class Kind { empty, empty_set, charset, concat, alt, star, plus, optional, ref };

struct Node;
using NodePtr = std::shared_ptr<const Node>;

struct Node {
    Kind kind = Kind::empty_set;
    std::array<bool, 256> set{};
    std::vector<NodePtr> children;
    std::string ref;
    std::string key;
};

std::string join_keys(const std::vector<NodePtr> & children) {
    std::string key;
    for (const NodePtr & child : children) {
        if (!key.empty()) key.push_back(',');
        key += child->key;
    }
    return key;
}

struct Builder {
    std::unordered_map<std::string, NodePtr> intern;

    NodePtr intern_node(NodePtr node) {
        const auto found = intern.find(node->key);
        if (found != intern.end()) return found->second;
        intern.emplace(node->key, node);
        return node;
    }

    NodePtr make_empty() {
        auto node = std::make_shared<Node>();
        node->kind = Kind::empty;
        node->key = "E";
        return intern_node(std::move(node));
    }

    NodePtr make_empty_set() {
        auto node = std::make_shared<Node>();
        node->kind = Kind::empty_set;
        node->key = "0";
        return intern_node(std::move(node));
    }

    NodePtr make_charset(const std::array<bool, 256> & set) {
        std::bitset<256> bits;
        for (int index = 0; index < 256; ++index) bits[index] = set[index];
        auto node = std::make_shared<Node>();
        node->kind = Kind::charset;
        node->set = set;
        node->key = "S" + bits.to_string();
        return intern_node(std::move(node));
    }

    NodePtr make_concat(std::vector<NodePtr> children) {
        std::vector<NodePtr> flat;
        for (const NodePtr & child : children) {
            if (child->kind == Kind::empty) continue;
            if (child->kind == Kind::empty_set) return make_empty_set();
            if (child->kind == Kind::concat) {
                flat.insert(flat.end(), child->children.begin(), child->children.end());
            } else {
                flat.push_back(child);
            }
        }
        if (flat.empty()) return make_empty();
        if (flat.size() == 1) return flat.front();
        auto node = std::make_shared<Node>();
        node->kind = Kind::concat;
        node->children = std::move(flat);
        node->key = "C(" + join_keys(node->children) + ")";
        return intern_node(std::move(node));
    }

    NodePtr make_alt(std::vector<NodePtr> children) {
        std::vector<NodePtr> flat;
        std::set<std::string> seen;
        for (const NodePtr & child : children) {
            if (child->kind == Kind::empty_set) continue;
            if (child->kind == Kind::alt) {
                for (const NodePtr & nested : child->children) {
                    if (seen.insert(nested->key).second) flat.push_back(nested);
                }
            } else if (seen.insert(child->key).second) {
                flat.push_back(child);
            }
        }
        if (flat.empty()) return make_empty_set();
        if (flat.size() == 1) return flat.front();
        auto node = std::make_shared<Node>();
        node->kind = Kind::alt;
        node->children = std::move(flat);
        node->key = "A(" + join_keys(node->children) + ")";
        return intern_node(std::move(node));
    }

    NodePtr make_star(const NodePtr & child) {
        if (child->kind == Kind::empty || child->kind == Kind::empty_set) {
            return make_empty();
        }
        auto node = std::make_shared<Node>();
        node->kind = Kind::star;
        node->children = {child};
        node->key = "*(" + child->key + ")";
        return intern_node(std::move(node));
    }

    NodePtr make_plus(const NodePtr & child) {
        if (child->kind == Kind::empty) return make_empty();
        if (child->kind == Kind::empty_set) return make_empty_set();
        auto node = std::make_shared<Node>();
        node->kind = Kind::plus;
        node->children = {child};
        node->key = "+(" + child->key + ")";
        return intern_node(std::move(node));
    }

    NodePtr make_optional(const NodePtr & child) {
        if (child->kind == Kind::empty) return make_empty();
        if (child->kind == Kind::empty_set) return make_empty();
        auto node = std::make_shared<Node>();
        node->kind = Kind::optional;
        node->children = {child};
        node->key = "?(" + child->key + ")";
        return intern_node(std::move(node));
    }

    NodePtr make_ref(const std::string & name) {
        auto node = std::make_shared<Node>();
        node->kind = Kind::ref;
        node->ref = name;
        node->key = "@" + name;
        return intern_node(std::move(node));
    }
};

struct Grammar {
    std::unordered_map<std::string, NodePtr> rules;
    std::string root;
};

struct Token {
    enum class Type {
        end,
        ident,
        literal,
        charset,
        any,
        bar,
        lparen,
        rparen,
        star,
        plus,
        question,
        define,
        lbrace,
        rbrace,
        comma,
        number,
    };
    Type type = Type::end;
    std::string text;
    std::array<bool, 256> set{};
};

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

char decode_escape(const std::string & text, size_t & position) {
    // position points at the backslash.
    if (position + 1 >= text.size()) {
        throw UsageError("GBNF: dangling escape at end of input");
    }
    const char escape = text[position + 1];
    switch (escape) {
        case 'n': position += 2; return '\n';
        case 'r': position += 2; return '\r';
        case 't': position += 2; return '\t';
        case '\\': position += 2; return '\\';
        case '"': position += 2; return '"';
        case ']': position += 2; return ']';
        case '[': position += 2; return '[';
        case '-': position += 2; return '-';
        case 'x': {
            if (position + 3 >= text.size()) {
                throw UsageError("GBNF: short \\x escape");
            }
            const int high = hex_digit(text[position + 2]);
            const int low = hex_digit(text[position + 3]);
            if (high < 0 || low < 0) throw UsageError("GBNF: invalid \\x escape");
            position += 4;
            return static_cast<char>(high * 16 + low);
        }
        default:
            position += 2;
            return escape;
    }
}

class Lexer {
public:
    explicit Lexer(const std::string & text) : text_(text) {}

    Token peek() {
        if (!lookahead_) lookahead_ = lex();
        return *lookahead_;
    }

    Token take() {
        Token token = peek();
        lookahead_.reset();
        return token;
    }

private:
    void skip_space() {
        while (position_ < text_.size()) {
            const char c = text_[position_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++position_;
            } else if (c == '#') {
                while (position_ < text_.size() && text_[position_] != '\n') ++position_;
            } else {
                break;
            }
        }
    }

    Token lex() {
        skip_space();
        Token token;
        if (position_ >= text_.size()) {
            token.type = Token::Type::end;
            return token;
        }
        const char c = text_[position_];
        if (c == ':' && position_ + 2 < text_.size() && text_[position_ + 1] == ':' &&
            text_[position_ + 2] == '=') {
            position_ += 3;
            token.type = Token::Type::define;
            return token;
        }
        if (c == '"') {
            ++position_;
            token.type = Token::Type::literal;
            while (position_ < text_.size() && text_[position_] != '"') {
                if (text_[position_] == '\\') {
                    token.text.push_back(decode_escape(text_, position_));
                } else {
                    token.text.push_back(text_[position_++]);
                }
            }
            if (position_ >= text_.size()) throw UsageError("GBNF: unterminated literal");
            ++position_;
            return token;
        }
        if (c == '[') {
            ++position_;
            bool negate = false;
            if (position_ < text_.size() && text_[position_] == '^') {
                negate = true;
                ++position_;
            }
            token.type = Token::Type::charset;
            token.set.fill(true);
            std::array<bool, 256> included{};
            bool first = true;
            while (position_ < text_.size() && (text_[position_] != ']' || first)) {
                first = false;
                unsigned char start = 0;
                if (text_[position_] == '\\') {
                    start = static_cast<unsigned char>(decode_escape(text_, position_));
                } else {
                    start = static_cast<unsigned char>(text_[position_++]);
                }
                unsigned char end = start;
                if (position_ + 1 < text_.size() && text_[position_] == '-' &&
                    text_[position_ + 1] != ']') {
                    ++position_;
                    if (text_[position_] == '\\') {
                        end = static_cast<unsigned char>(decode_escape(text_, position_));
                    } else {
                        end = static_cast<unsigned char>(text_[position_++]);
                    }
                }
                if (end < start) throw UsageError("GBNF: invalid character range");
                for (int value = start; value <= end; ++value) {
                    included[static_cast<size_t>(value)] = true;
                }
            }
            if (position_ >= text_.size()) throw UsageError("GBNF: unterminated character class");
            ++position_;
            for (int value = 0; value < 256; ++value) {
                token.set[static_cast<size_t>(value)] =
                    negate ? !included[static_cast<size_t>(value)]
                           : included[static_cast<size_t>(value)];
            }
            return token;
        }
        if (c == '.') {
            ++position_;
            token.type = Token::Type::any;
            token.set.fill(true);
            return token;
        }
        if (c == '|') { ++position_; token.type = Token::Type::bar; return token; }
        if (c == '(') { ++position_; token.type = Token::Type::lparen; return token; }
        if (c == ')') { ++position_; token.type = Token::Type::rparen; return token; }
        if (c == '*') { ++position_; token.type = Token::Type::star; return token; }
        if (c == '+') { ++position_; token.type = Token::Type::plus; return token; }
        if (c == '?') { ++position_; token.type = Token::Type::question; return token; }
        if (c == '{') { ++position_; token.type = Token::Type::lbrace; return token; }
        if (c == '}') { ++position_; token.type = Token::Type::rbrace; return token; }
        if (c == ',') { ++position_; token.type = Token::Type::comma; return token; }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            token.type = Token::Type::number;
            while (position_ < text_.size() &&
                   std::isdigit(static_cast<unsigned char>(text_[position_]))) {
                token.text.push_back(text_[position_++]);
            }
            return token;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            token.type = Token::Type::ident;
            while (position_ < text_.size()) {
                const char next = text_[position_];
                if (std::isalnum(static_cast<unsigned char>(next)) || next == '_' ||
                    next == '-') {
                    token.text.push_back(next);
                    ++position_;
                } else {
                    break;
                }
            }
            return token;
        }
        throw UsageError(std::string("GBNF: unexpected character '") + c + "'");
    }

    const std::string & text_;
    size_t position_ = 0;
    std::optional<Token> lookahead_;
};

class Parser {
public:
    explicit Parser(const std::string & text) : lexer_(text) { current_ = lexer_.take(); }

    Grammar parse() {
        Grammar grammar;
        while (current_.type != Token::Type::end) {
            if (current_.type != Token::Type::ident) {
                throw UsageError("GBNF: expected a rule name");
            }
            const std::string name = current_.text;
            advance();
            if (current_.type != Token::Type::define) {
                throw UsageError("GBNF: expected ::=");
            }
            advance();
            if (grammar.rules.count(name) != 0) {
                throw UsageError("GBNF: duplicate rule '" + name + "'");
            }
            grammar.rules[name] = parse_alt();
            if (grammar.root.empty()) grammar.root = name;
        }
        if (grammar.root.empty()) throw UsageError("GBNF: empty grammar");
        return grammar;
    }

private:
    void advance() { current_ = lexer_.take(); }

    bool starts_atom() const {
        switch (current_.type) {
            case Token::Type::literal:
            case Token::Type::charset:
            case Token::Type::any:
            case Token::Type::lparen:
            case Token::Type::ident:
                return true;
            default:
                return false;
        }
    }

    bool next_rule_start() {
        return current_.type == Token::Type::ident &&
               lexer_.peek().type == Token::Type::define;
    }

    NodePtr parse_alt() {
        std::vector<NodePtr> options;
        options.push_back(parse_sequence());
        while (current_.type == Token::Type::bar) {
            advance();
            options.push_back(parse_sequence());
        }
        return builder_.make_alt(std::move(options));
    }

    NodePtr parse_sequence() {
        std::vector<NodePtr> parts;
        while (starts_atom() && !next_rule_start()) {
            parts.push_back(parse_postfix());
        }
        return builder_.make_concat(std::move(parts));
    }

    NodePtr parse_postfix() {
        NodePtr node = parse_atom();
        for (;;) {
            if (current_.type == Token::Type::star) {
                advance();
                node = builder_.make_star(node);
            } else if (current_.type == Token::Type::plus) {
                advance();
                node = builder_.make_plus(node);
            } else if (current_.type == Token::Type::question) {
                advance();
                node = builder_.make_optional(node);
            } else if (current_.type == Token::Type::lbrace) {
                advance();
                if (current_.type != Token::Type::number) {
                    throw UsageError("GBNF: expected a repetition count");
                }
                int64_t minimum = 0;
                try {
                    minimum = std::stoll(current_.text);
                } catch (const std::exception &) {
                    throw UsageError("GBNF: repetition count is too large");
                }
                advance();
                int64_t maximum = minimum;
                if (current_.type == Token::Type::comma) {
                    advance();
                    if (current_.type == Token::Type::number) {
                        try {
                            maximum = std::stoll(current_.text);
                        } catch (const std::exception &) {
                            throw UsageError("GBNF: repetition count is too large");
                        }
                        advance();
                    } else {
                        maximum = -1;
                    }
                }
                if (current_.type != Token::Type::rbrace) {
                    throw UsageError("GBNF: expected } after repetition");
                }
                advance();
                node = make_repeat(node, minimum, maximum);
            } else {
                break;
            }
        }
        return node;
    }

    NodePtr make_repeat(const NodePtr & node, int64_t minimum, int64_t maximum) {
        if (minimum < 0 || (maximum >= 0 && maximum < minimum)) {
            throw UsageError("GBNF: invalid repetition range");
        }
        if (minimum > 1024 || maximum > 1024) {
            throw UsageError("GBNF: repetition count is too large");
        }
        std::vector<NodePtr> parts;
        parts.reserve(static_cast<size_t>(std::max<int64_t>(minimum, maximum)));
        for (int64_t index = 0; index < minimum; ++index) parts.push_back(node);
        if (maximum < 0) {
            parts.push_back(builder_.make_star(node));
        } else {
            for (int64_t index = minimum; index < maximum; ++index) {
                parts.push_back(builder_.make_optional(node));
            }
        }
        return builder_.make_concat(std::move(parts));
    }

    NodePtr parse_atom() {
        switch (current_.type) {
            case Token::Type::literal: {
                const std::string text = current_.text;
                advance();
                std::vector<NodePtr> parts;
                for (unsigned char byte : text) {
                    std::array<bool, 256> set{};
                    set[static_cast<size_t>(byte)] = true;
                    parts.push_back(builder_.make_charset(set));
                }
                return builder_.make_concat(std::move(parts));
            }
            case Token::Type::charset:
            case Token::Type::any: {
                const auto set = current_.set;
                advance();
                return builder_.make_charset(set);
            }
            case Token::Type::lparen: {
                advance();
                NodePtr node = parse_alt();
                if (current_.type != Token::Type::rparen) {
                    throw UsageError("GBNF: expected )");
                }
                advance();
                return node;
            }
            case Token::Type::ident: {
                const std::string name = current_.text;
                advance();
                return builder_.make_ref(name);
            }
            case Token::Type::lbrace:
                throw UsageError("GBNF: {m,n} repetition is not supported");
            default:
                throw UsageError("GBNF: expected an expression");
        }
    }

    Lexer lexer_;
    Token current_;
    Builder builder_;
};

bool nullable(const NodePtr & node, const Grammar & grammar,
              std::set<std::string> & guard,
              std::unordered_map<std::string, bool> & memo);

bool nullable_children(const std::vector<NodePtr> & children, const Grammar & grammar,
                       std::set<std::string> & guard,
                       std::unordered_map<std::string, bool> & memo) {
    for (const NodePtr & child : children) {
        if (!nullable(child, grammar, guard, memo)) return false;
    }
    return true;
}

bool nullable(const NodePtr & node, const Grammar & grammar,
              std::set<std::string> & guard,
              std::unordered_map<std::string, bool> & memo) {
    const auto cached = memo.find(node->key);
    if (cached != memo.end()) return cached->second;
    if (guard.count(node->key) != 0) return false;
    guard.insert(node->key);

    bool result = false;
    switch (node->kind) {
        case Kind::empty: result = true; break;
        case Kind::empty_set: result = false; break;
        case Kind::charset: result = false; break;
        case Kind::concat: result = nullable_children(node->children, grammar, guard, memo); break;
        case Kind::alt:
            for (const NodePtr & child : node->children) {
                if (nullable(child, grammar, guard, memo)) {
                    result = true;
                    break;
                }
            }
            break;
        case Kind::star: result = true; break;
        case Kind::plus: result = nullable(node->children.front(), grammar, guard, memo); break;
        case Kind::optional: result = true; break;
        case Kind::ref: {
            const auto rule = grammar.rules.find(node->ref);
            if (rule == grammar.rules.end()) {
                throw UsageError("GBNF: unknown rule '" + node->ref + "'");
            }
            result = nullable(rule->second, grammar, guard, memo);
            break;
        }
    }
    guard.erase(node->key);
    memo[node->key] = result;
    return result;
}

NodePtr derive(const NodePtr & node, unsigned char byte, Builder & builder,
               const Grammar & grammar, std::unordered_map<std::string, NodePtr> & cache,
               std::set<std::string> & guard);

NodePtr derive_concat(const std::vector<NodePtr> & children, size_t index,
                      unsigned char byte, Builder & builder, const Grammar & grammar,
                      std::unordered_map<std::string, NodePtr> & cache,
                      std::set<std::string> & guard) {
    if (index >= children.size()) return builder.make_empty_set();
    const NodePtr & first = children[index];
    NodePtr derived = derive(first, byte, builder, grammar, cache, guard);
    NodePtr result = builder.make_empty_set();
    if (derived->kind != Kind::empty_set) {
        std::vector<NodePtr> parts;
        if (derived->kind == Kind::concat) {
            parts = derived->children;
        } else {
            parts.push_back(derived);
        }
        parts.insert(parts.end(), children.begin() + static_cast<std::ptrdiff_t>(index + 1),
                     children.end());
        result = builder.make_concat(std::move(parts));
    }
    std::set<std::string> null_guard;
    std::unordered_map<std::string, bool> null_memo;
    if (nullable(first, grammar, null_guard, null_memo)) {
        NodePtr rest = derive_concat(children, index + 1, byte, builder, grammar, cache, guard);
        result = builder.make_alt({result, rest});
    }
    return result;
}

NodePtr derive(const NodePtr & node, unsigned char byte, Builder & builder,
               const Grammar & grammar, std::unordered_map<std::string, NodePtr> & cache,
               std::set<std::string> & guard) {
    const std::string key = node->key + "#" + std::to_string(static_cast<int>(byte));
    const auto cached = cache.find(key);
    if (cached != cache.end()) return cached->second;
    if (guard.count(node->key) != 0) return builder.make_empty_set();
    guard.insert(node->key);

    NodePtr result = builder.make_empty_set();
    switch (node->kind) {
        case Kind::empty:
            result = builder.make_empty_set();
            break;
        case Kind::empty_set:
            result = builder.make_empty_set();
            break;
        case Kind::charset:
            result = node->set[static_cast<size_t>(byte)] ? builder.make_empty()
                                                           : builder.make_empty_set();
            break;
        case Kind::concat:
            result = derive_concat(node->children, 0, byte, builder, grammar, cache, guard);
            break;
        case Kind::alt: {
            std::vector<NodePtr> options;
            for (const NodePtr & child : node->children) {
                options.push_back(derive(child, byte, builder, grammar, cache, guard));
            }
            result = builder.make_alt(std::move(options));
            break;
        }
        case Kind::star: {
            NodePtr inner = derive(node->children.front(), byte, builder, grammar, cache, guard);
            if (inner->kind == Kind::empty_set) {
                result = builder.make_empty_set();
            } else {
                result = builder.make_concat({inner, builder.make_star(node->children.front())});
            }
            break;
        }
        case Kind::plus: {
            NodePtr inner = derive(node->children.front(), byte, builder, grammar, cache, guard);
            if (inner->kind == Kind::empty_set) {
                result = builder.make_empty_set();
            } else {
                result = builder.make_concat({inner, builder.make_star(node->children.front())});
            }
            break;
        }
        case Kind::optional:
            result = derive(node->children.front(), byte, builder, grammar, cache, guard);
            break;
        case Kind::ref: {
            const auto rule = grammar.rules.find(node->ref);
            if (rule == grammar.rules.end()) {
                throw UsageError("GBNF: unknown rule '" + node->ref + "'");
            }
            result = derive(rule->second, byte, builder, grammar, cache, guard);
            break;
        }
    }

    guard.erase(node->key);
    cache[key] = result;
    return result;
}

}  // namespace

struct GbnfGrammar::Impl {
    Grammar grammar;
};

struct GbnfGrammar::Cache {
    std::string prefix;
    NodePtr state;
};

GbnfGrammar::GbnfGrammar(const std::string & grammar_text) {
    Parser parser(grammar_text);
    auto impl = std::make_shared<Impl>();
    impl->grammar = parser.parse();
    impl_ = std::move(impl);
}

bool GbnfGrammar::accepts(const std::string & text) const {
    return accepts_extension(std::string(), text);
}

bool GbnfGrammar::accepts_extension(const std::string & prefix,
                                    const std::string & piece) const {
    if (!cache_) cache_ = std::make_shared<Cache>();
    if (!cache_->state || cache_->prefix != prefix) {
        Builder builder;
        NodePtr state = impl_->grammar.rules.at(impl_->grammar.root);
        std::unordered_map<std::string, NodePtr> cache;
        for (unsigned char byte : prefix) {
            std::set<std::string> guard;
            state = derive(state, byte, builder, impl_->grammar, cache, guard);
            if (state->kind == Kind::empty_set) break;
        }
        cache_->prefix = prefix;
        cache_->state = state;
    }
    if (cache_->state->kind == Kind::empty_set) return false;

    Builder builder;
    NodePtr state = cache_->state;
    std::unordered_map<std::string, NodePtr> cache;
    for (unsigned char byte : piece) {
        std::set<std::string> guard;
        state = derive(state, byte, builder, impl_->grammar, cache, guard);
        if (state->kind == Kind::empty_set) return false;
    }
    return state->kind != Kind::empty_set;
}

bool GbnfGrammar::complete(const std::string & text) const {
    Builder builder;
    NodePtr state = impl_->grammar.rules.at(impl_->grammar.root);
    std::unordered_map<std::string, NodePtr> cache;
    for (unsigned char byte : text) {
        std::set<std::string> guard;
        state = derive(state, byte, builder, impl_->grammar, cache, guard);
        if (state->kind == Kind::empty_set) return false;
    }
    std::set<std::string> guard;
    std::unordered_map<std::string, bool> memo;
    return nullable(state, impl_->grammar, guard, memo);
}

}  // namespace ih
