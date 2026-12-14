#include "chat_template.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "errors.hpp"
#include "util.hpp"

namespace ih {
namespace {

using Opt = std::optional<Json>;

class IncludeError : public UsageError {
public:
    using UsageError::UsageError;
};

std::string metadata_string(const Metadata & metadata, const std::string & key) {
    const auto found = metadata.find(key);
    if (found == metadata.end()) return std::string();
    if (found->second.is_string()) return found->second.string_value;
    // Some GGUFs store an array of chat templates; use the first one.
    if (found->second.is_array()) {
        for (const MetaValue & item : found->second.array_values) {
            if (item.is_string()) return item.string_value;
        }
    }
    return std::string();
}

std::string trim(std::string value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) {
        ++begin;
    }
    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) {
        --end;
    }
    return value.substr(begin, end - begin);
}

bool truthy(const Opt & value) {
    if (!value) return false;
    if (value->is_null()) return false;
    if (value->is_bool()) return value->get<bool>();
    if (value->is_number()) return value->as_double() != 0.0;
    if (value->is_string()) return !value->get<std::string>().empty();
    if (value->is_array()) return !value->array_items().empty();
    if (value->is_object()) return !value->object_items().empty();
    return true;
}

std::string to_string(const Opt & value) {
    if (!value || value->is_null()) return std::string();
    if (value->is_string()) return value->get<std::string>();
    if (value->is_bool()) return value->get<bool>() ? "true" : "false";
    return value->dump(0);
}

Json json_from_message(const ChatMessage & message) {
    Json object = Json::object();
    object["role"] = message.role;
    object["content"] = message.content;
    if (!message.tool_calls.empty()) {
        Json calls = Json::array();
        for (const ToolCall & call : message.tool_calls) {
            Json item = Json::object();
            item["name"] = call.name;
            item["arguments"] = call.arguments;
            Json function = Json::object();
            function["name"] = call.name;
            function["arguments"] = call.arguments;
            item["function"] = function;
            calls.push_back(item);
        }
        object["tool_calls"] = calls;
    }
    return object;
}

struct Token {
    enum class Kind { text, output, statement };
    Kind kind = Kind::text;
    std::string content;
};

void trim_trailing_ws(std::string & text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
        text.pop_back();
    }
}

std::vector<Token> tokenize(const std::string & source) {
    std::vector<Token> tokens;
    size_t position = 0;
    bool trim_next = false;
    while (position < source.size()) {
        const size_t output = source.find("{{", position);
        const size_t statement = source.find("{%", position);
        const size_t comment = source.find("{#", position);
        size_t next = std::string::npos;
        for (size_t candidate : {output, statement, comment}) {
            if (candidate != std::string::npos && (next == std::string::npos || candidate < next)) {
                next = candidate;
            }
        }
        if (next == std::string::npos) {
            std::string text = source.substr(position);
            if (trim_next) {
                size_t start = 0;
                while (start < text.size() &&
                       std::isspace(static_cast<unsigned char>(text[start]))) {
                    ++start;
                }
                text = text.substr(start);
            }
            if (!text.empty()) tokens.push_back({Token::Kind::text, text});
            break;
        }
        std::string text = source.substr(position, next - position);
        if (trim_next) {
            size_t start = 0;
            while (start < text.size() &&
                   std::isspace(static_cast<unsigned char>(text[start]))) {
                ++start;
            }
            text = text.substr(start);
            trim_next = false;
        }
        if (!text.empty()) tokens.push_back({Token::Kind::text, text});

        if (next == comment) {
            const size_t close = source.find("#}", next + 2);
            if (close == std::string::npos) throw UsageError("chat template: unterminated comment");
            std::string content = source.substr(next + 2, close - (next + 2));
            if (!content.empty() && content.front() == '-') {
                if (!tokens.empty() && tokens.back().kind == Token::Kind::text) {
                    trim_trailing_ws(tokens.back().content);
                }
            }
            if (!content.empty() && content.back() == '-') {
                trim_next = true;
            }
            position = close + 2;
            continue;
        }
        const bool is_output = next == output;
        const std::string closer = is_output ? "}}" : "%}";
        size_t close = source.find(closer, next + 2);
        if (close == std::string::npos) {
            throw UsageError("chat template: unterminated tag");
        }
        std::string content = source.substr(next + 2, close - (next + 2));
        if (!content.empty() && content.front() == '-') {
            if (!tokens.empty() && tokens.back().kind == Token::Kind::text) {
                trim_trailing_ws(tokens.back().content);
            }
            content.erase(content.begin());
        }
        if (!content.empty() && content.back() == '-') {
            trim_next = true;
            content.pop_back();
        }
        content = trim(content);
        tokens.push_back({is_output ? Token::Kind::output : Token::Kind::statement, content});
        position = close + 2;
    }
    return tokens;
}

struct ExprToken {
    enum class Type {
        end,
        ident,
        string,
        number,
        op,
        lparen,
        rparen,
        lbracket,
        rbracket,
        dot,
        comma,
        colon,
        pipe,
    };
    Type type = Type::end;
    std::string text;
    int64_t integer = 0;
    double number = 0.0;
    bool is_integer = false;
};

class ExprLexer {
public:
    explicit ExprLexer(const std::string & text) : text_(text) {}

    ExprToken peek() {
        if (!lookahead_) lookahead_ = lex();
        return *lookahead_;
    }
    ExprToken take() {
        ExprToken token = peek();
        lookahead_.reset();
        return token;
    }

private:
    void skip_ws() {
        while (position_ < text_.size() &&
               std::isspace(static_cast<unsigned char>(text_[position_]))) {
            ++position_;
        }
    }

    ExprToken lex() {
        skip_ws();
        ExprToken token;
        if (position_ >= text_.size()) return token;
        const char c = text_[position_];
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            token.type = ExprToken::Type::ident;
            while (position_ < text_.size()) {
                const char next = text_[position_];
                if (std::isalnum(static_cast<unsigned char>(next)) || next == '_') {
                    token.text.push_back(next);
                    ++position_;
                } else {
                    break;
                }
            }
            return token;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            token.type = ExprToken::Type::number;
            size_t start = position_;
            bool floating = false;
            while (position_ < text_.size()) {
                const char next = text_[position_];
                if (std::isdigit(static_cast<unsigned char>(next))) {
                    ++position_;
                } else if (next == '.' && !floating) {
                    floating = true;
                    ++position_;
                } else {
                    break;
                }
            }
            const std::string raw = text_.substr(start, position_ - start);
            if (floating) {
                token.number = std::stod(raw);
            } else {
                token.is_integer = true;
                token.integer = std::stoll(raw);
            }
            return token;
        }
        if (c == '\'' || c == '"') {
            const char quote = c;
            ++position_;
            token.type = ExprToken::Type::string;
            while (position_ < text_.size() && text_[position_] != quote) {
                if (text_[position_] == '\\' && position_ + 1 < text_.size()) {
                    const char escape = text_[position_ + 1];
                    switch (escape) {
                        case 'n': token.text.push_back('\n'); break;
                        case 't': token.text.push_back('\t'); break;
                        case 'r': token.text.push_back('\r'); break;
                        default: token.text.push_back(escape); break;
                    }
                    position_ += 2;
                } else {
                    token.text.push_back(text_[position_++]);
                }
            }
            if (position_ >= text_.size()) throw UsageError("chat template: unterminated string");
            ++position_;
            return token;
        }
        if (c == '(') { ++position_; token.type = ExprToken::Type::lparen; return token; }
        if (c == ')') { ++position_; token.type = ExprToken::Type::rparen; return token; }
        if (c == '[') { ++position_; token.type = ExprToken::Type::lbracket; return token; }
        if (c == ']') { ++position_; token.type = ExprToken::Type::rbracket; return token; }
        if (c == '.') { ++position_; token.type = ExprToken::Type::dot; return token; }
        if (c == ',') { ++position_; token.type = ExprToken::Type::comma; return token; }
        if (c == ':') { ++position_; token.type = ExprToken::Type::colon; return token; }
        if (c == '|') { ++position_; token.type = ExprToken::Type::pipe; return token; }
        token.type = ExprToken::Type::op;
        if (position_ + 1 < text_.size()) {
            const std::string two = text_.substr(position_, 2);
            if (two == "==" || two == "!=" || two == "<=" || two == ">=" || two == "//") {
                token.text = two;
                position_ += 2;
                return token;
            }
        }
        token.text = std::string(1, c);
        ++position_;
        return token;
    }

    const std::string & text_;
    size_t position_ = 0;
    std::optional<ExprToken> lookahead_;
};

struct Macro {
    // name -> optional default expression
    std::vector<std::pair<std::string, std::string>> params;
    std::vector<Token> body;
};

struct Env {
    std::unordered_map<std::string, Json> vars;
    std::unordered_map<std::string, std::shared_ptr<Macro>> macros;
    std::string template_dir;
    int include_depth = 0;
    int macro_depth = 0;
};

struct Arguments {
    std::vector<Opt> positional;
    std::unordered_map<std::string, Opt> named;
};

bool equal_values(const Opt & left, const Opt & right) {
    if (!left || !right) return !left && !right;
    return left->dump(0) == right->dump(0);
}

std::string function_now(const std::string & format) {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char buffer[128];
    std::strftime(buffer, sizeof(buffer), format.c_str(), &local);
    return buffer;
}

std::string render_range(const std::vector<Token> & tokens, size_t begin, size_t end, Env & env);
std::string invoke_macro(const std::string & name, const Arguments & arguments, Env & env);

class ExprParser {
public:
    explicit ExprParser(const std::string & text) : lexer_(text) { current_ = lexer_.take(); }

    Opt parse() { return parse_or(); }
    bool at_end() const { return current_.type == ExprToken::Type::end; }

private:
    void advance() { current_ = lexer_.take(); }
    bool is_ident(const char * name) const {
        return current_.type == ExprToken::Type::ident && current_.text == name;
    }
    bool is_op(const char * op) const {
        return current_.type == ExprToken::Type::op && current_.text == op;
    }

    Opt parse_or() {
        Opt left = parse_and();
        while (is_ident("or")) {
            advance();
            Opt right = parse_and();
            left = Json(truthy(left) || truthy(right));
        }
        return left;
    }
    Opt parse_and() {
        Opt left = parse_not();
        while (is_ident("and")) {
            advance();
            Opt right = parse_not();
            left = Json(truthy(left) && truthy(right));
        }
        return left;
    }
    Opt parse_not() {
        if (is_ident("not")) {
            advance();
            return Json(!truthy(parse_not()));
        }
        return parse_comparison();
    }
    Opt parse_comparison() {
        Opt left = parse_additive();
        for (;;) {
            if (current_.type == ExprToken::Type::op &&
                (current_.text == "==" || current_.text == "!=" ||
                 current_.text == "<" || current_.text == ">" ||
                 current_.text == "<=" || current_.text == ">=")) {
                const std::string op = current_.text;
                advance();
                Opt right = parse_additive();
                if (op == "==") left = Json(equal_values(left, right));
                else if (op == "!=") left = Json(!equal_values(left, right));
                else {
                    const double a = left ? left->as_double() : 0.0;
                    const double b = right ? right->as_double() : 0.0;
                    if (op == "<") left = Json(a < b);
                    else if (op == ">") left = Json(a > b);
                    else if (op == "<=") left = Json(a <= b);
                    else left = Json(a >= b);
                }
                continue;
            }
            if (is_ident("in")) {
                advance();
                Opt right = parse_additive();
                bool found = false;
                if (right && right->is_array() && left) {
                    for (const Json & item : right->array_items()) {
                        if (item.dump(0) == left->dump(0)) {
                            found = true;
                            break;
                        }
                    }
                } else if (right && right->is_string() && left && left->is_string()) {
                    found = right->get<std::string>().find(left->get<std::string>()) !=
                            std::string::npos;
                }
                left = Json(found);
                continue;
            }
            if (is_ident("is")) {
                advance();
                bool negate = false;
                if (is_ident("not")) {
                    negate = true;
                    advance();
                }
                if (current_.type != ExprToken::Type::ident) {
                    throw UsageError("chat template: expected a test after 'is'");
                }
                const std::string test = current_.text;
                advance();
                bool result = false;
                if (test == "defined") result = left.has_value();
                else if (test == "none") result = !left || left->is_null();
                else if (test == "string") result = left && left->is_string();
                else if (test == "iterable")
                    result = left && (left->is_array() || left->is_object() || left->is_string());
                else throw UsageError("chat template: unsupported test '" + test + "'");
                left = Json(negate ? !result : result);
                continue;
            }
            break;
        }
        return left;
    }
    Opt parse_additive() {
        Opt left = parse_multiplicative();
        while (is_op("+") || is_op("-")) {
            const bool add = current_.text == "+";
            advance();
            Opt right = parse_multiplicative();
            if (add) {
                if (left && left->is_string() && right && right->is_string()) {
                    left = Json(left->get<std::string>() + right->get<std::string>());
                } else if (left && right && left->is_number() && right->is_number()) {
                    left = Json(left->as_double() + right->as_double());
                } else {
                    left = Json(to_string(left) + to_string(right));
                }
            } else if (left && right && left->is_number() && right->is_number()) {
                left = Json(left->as_double() - right->as_double());
            } else {
                throw UsageError("chat template: '-' expects numbers");
            }
        }
        return left;
    }
    Opt parse_multiplicative() {
        Opt left = parse_unary();
        while (is_op("*") || is_op("/") || is_op("%") || is_op("//")) {
            const std::string op = current_.text;
            advance();
            Opt right = parse_unary();
            const double a = left ? left->as_double() : 0.0;
            const double b = right ? right->as_double() : 0.0;
            if (op == "*") left = Json(a * b);
            else if (op == "/") left = Json(a / b);
            else if (op == "%") left = Json(static_cast<int64_t>(a) % static_cast<int64_t>(b));
            else left = Json(static_cast<int64_t>(a / b));
        }
        return left;
    }
    Opt parse_unary() {
        if (is_op("-")) {
            advance();
            Opt value = parse_unary();
            if (value && value->is_number()) return Json(-value->as_double());
            return Json(0);
        }
        return parse_postfix();
    }
    Opt parse_postfix() {
        Opt value = parse_primary();
        for (;;) {
            if (current_.type == ExprToken::Type::dot) {
                advance();
                if (current_.type != ExprToken::Type::ident) {
                    throw UsageError("chat template: expected attribute name");
                }
                const std::string name = current_.text;
                advance();
                if (current_.type == ExprToken::Type::lparen) {
                    const Arguments arguments = parse_arguments();
                    value = call_method(value, name, arguments);
                } else {
                    value = attribute(value, name);
                }
                continue;
            }
            if (current_.type == ExprToken::Type::lbracket) {
                advance();
                if (current_.type == ExprToken::Type::colon) {
                    advance();
                    Opt end;
                    if (current_.type != ExprToken::Type::rbracket) end = parse_or();
                    if (current_.type != ExprToken::Type::rbracket) {
                        throw UsageError("chat template: expected ]");
                    }
                    advance();
                    value = slice(value, std::nullopt, end);
                    continue;
                }
                Opt index = parse_or();
                if (current_.type == ExprToken::Type::colon) {
                    advance();
                    Opt end;
                    if (current_.type != ExprToken::Type::rbracket) end = parse_or();
                    if (current_.type != ExprToken::Type::rbracket) {
                        throw UsageError("chat template: expected ]");
                    }
                    advance();
                    value = slice(value, index, end);
                } else {
                    if (current_.type != ExprToken::Type::rbracket) {
                        throw UsageError("chat template: expected ]");
                    }
                    advance();
                    value = index_value(value, index);
                }
                continue;
            }
            if (current_.type == ExprToken::Type::pipe) {
                advance();
                if (current_.type != ExprToken::Type::ident) {
                    throw UsageError("chat template: expected filter name");
                }
                const std::string filter = current_.text;
                advance();
                Arguments arguments;
                if (current_.type == ExprToken::Type::lparen) {
                    arguments = parse_arguments();
                }
                value = apply_filter(filter, value, arguments);
                continue;
            }
            break;
        }
        return value;
    }
    Arguments parse_arguments() {
        Arguments arguments;
        if (current_.type != ExprToken::Type::lparen) return arguments;
        advance();
        if (current_.type == ExprToken::Type::rparen) {
            advance();
            return arguments;
        }
        for (;;) {
            const bool named =
                current_.type == ExprToken::Type::ident &&
                lexer_.peek().type == ExprToken::Type::op &&
                lexer_.peek().text == "=";
            if (named) {
                const std::string name = current_.text;
                advance();
                if (!is_op("=")) throw UsageError("chat template: expected =");
                advance();
                arguments.named[name] = parse_or();
            } else {
                arguments.positional.push_back(parse_or());
            }
            if (current_.type == ExprToken::Type::comma) {
                advance();
                if (current_.type == ExprToken::Type::rparen) break;
                continue;
            }
            break;
        }
        if (current_.type != ExprToken::Type::rparen) {
            throw UsageError("chat template: expected )");
        }
        advance();
        return arguments;
    }

    Opt parse_primary() {
        if (current_.type == ExprToken::Type::string) {
            const std::string text = current_.text;
            advance();
            return Json(text);
        }
        if (current_.type == ExprToken::Type::number) {
            Opt value;
            if (current_.is_integer) value = Json(current_.integer);
            else value = Json(current_.number);
            advance();
            return value;
        }
        if (current_.type == ExprToken::Type::lparen) {
            advance();
            Opt value = parse_or();
            if (current_.type != ExprToken::Type::rparen) {
                throw UsageError("chat template: expected )");
            }
            advance();
            return value;
        }
        if (current_.type == ExprToken::Type::ident) {
            const std::string name = current_.text;
            advance();
            if (name == "true" || name == "True") return Json(true);
            if (name == "false" || name == "False") return Json(false);
            if (name == "none" || name == "None") return Json(nullptr);
            if (current_.type == ExprToken::Type::lparen) {
                const Arguments arguments = parse_arguments();
                if (env_->macros.count(name) != 0) {
                    return Json(invoke_macro(name, arguments, *env_));
                }
                if (name == "raise_exception") {
                    throw std::runtime_error(arguments.positional.empty()
                                                 ? "template error"
                                                 : to_string(arguments.positional.front()));
                }
                if (name == "strftime_now") {
                    return Json(function_now(arguments.positional.empty()
                                                 ? "%d %b %Y"
                                                 : to_string(arguments.positional.front())));
                }
                throw UsageError("chat template: unsupported function '" + name + "'");
            }
            Opt base;
            const auto found = env_->vars.find(name);
            if (found != env_->vars.end()) base = found->second;

            if (current_.type == ExprToken::Type::dot) {
                advance();
                if (current_.type != ExprToken::Type::ident) {
                    throw UsageError("chat template: expected attribute name");
                }
                const std::string attribute_name = current_.text;
                advance();
                if (current_.type == ExprToken::Type::lparen) {
                    const std::string macro_name = name + "." + attribute_name;
                    if (env_->macros.count(macro_name) != 0) {
                        const Arguments arguments = parse_arguments();
                        return Json(invoke_macro(macro_name, arguments, *env_));
                    }
                    const Arguments arguments = parse_arguments();
                    return call_method(base, attribute_name, arguments);
                }
                return attribute(base, attribute_name);
            }
            return base;
        }
        throw UsageError("chat template: unexpected expression token");
    }

    Opt attribute(const Opt & value, const std::string & name) const {
        if (!value || !value->is_object()) return std::nullopt;
        const Json * found = value->find(name);
        if (found == nullptr) return std::nullopt;
        return *found;
    }
    Opt index_value(const Opt & value, const Opt & index) const {
        if (!value || !index) return std::nullopt;
        if (value->is_object() && index->is_string()) {
            const Json * found = value->find(index->get<std::string>());
            return found == nullptr ? Opt() : Opt(*found);
        }
        if (value->is_array() && index->is_number()) {
            const int64_t at = index->as_int64();
            if (at < 0 || at >= static_cast<int64_t>(value->array_items().size())) {
                return std::nullopt;
            }
            return value->array_items()[static_cast<size_t>(at)];
        }
        return std::nullopt;
    }
    Opt slice(const Opt & value, const Opt & begin, const Opt & end) const {
        if (!value || !value->is_array()) return std::nullopt;
        const auto & items = value->array_items();
        int64_t start = begin ? begin->as_int64() : 0;
        int64_t stop = end ? end->as_int64() : static_cast<int64_t>(items.size());
        if (start < 0) start += static_cast<int64_t>(items.size());
        if (stop < 0) stop += static_cast<int64_t>(items.size());
        start = std::max<int64_t>(0, start);
        stop = std::min<int64_t>(static_cast<int64_t>(items.size()), stop);
        Json out = Json::array();
        for (int64_t at = start; at < stop; ++at) out.push_back(items[static_cast<size_t>(at)]);
        return out;
    }
    Opt call_method(const Opt & value, const std::string & name,
                    const Arguments & arguments) const {
        if (name == "replace" || name == "lower" || name == "upper" ||
            name == "trim" || name == "tojson")
            return apply_filter(name, value, arguments);
        if (name == "strip" || name == "lstrip" || name == "rstrip") {
            std::string text = to_string(value);
            const std::string chars =
                arguments.positional.empty()
                    ? std::string(" \t\r\n\f\v")
                    : to_string(arguments.positional.front());
            if (name == "strip" || name == "lstrip") {
                const size_t start = text.find_first_not_of(chars);
                text.erase(0, start == std::string::npos ? text.size() : start);
            }
            if (name == "strip" || name == "rstrip") {
                const size_t end = text.find_last_not_of(chars);
                if (end == std::string::npos) text.clear();
                else text.erase(end + 1);
            }
            return Json(text);
        }
        if (name == "startswith" || name == "endswith") {
            if (arguments.positional.empty()) return Json(false);
            const std::string text = to_string(value);
            const std::string needle = to_string(arguments.positional.front());
            const bool result =
                name == "startswith"
                    ? text.rfind(needle, 0) == 0
                    : (text.size() >= needle.size() &&
                       text.compare(text.size() - needle.size(), needle.size(), needle) == 0);
            return Json(result);
        }
        throw UsageError("chat template: unsupported method '" + name + "'");
    }
    Opt apply_filter(const std::string & name, const Opt & value,
                     const Arguments & arguments) const {
        if (name == "trim") return Json(trim(to_string(value)));
        if (name == "lower") {
            std::string text = to_string(value);
            std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return Json(text);
        }
        if (name == "upper") {
            std::string text = to_string(value);
            std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
                return static_cast<char>(std::toupper(c));
            });
            return Json(text);
        }
        if (name == "length") {
            if (value && value->is_array()) return Json(static_cast<int64_t>(value->array_items().size()));
            if (value && value->is_object()) return Json(static_cast<int64_t>(value->object_items().size()));
            if (value && value->is_string()) return Json(static_cast<int64_t>(value->get<std::string>().size()));
            return Json(static_cast<int64_t>(0));
        }
        if (name == "tojson") {
            if (!value) return Json("null");
            int indent = 0;
            if (const auto found = arguments.named.find("indent");
                found != arguments.named.end() && found->second && found->second->is_number()) {
                indent = static_cast<int>(found->second->as_int64());
                indent = std::max(0, std::min(8, indent));
            }
            return Json(value->dump(indent));
        }
        if (name == "default") {
            if (!value || value->is_null()) {
                return arguments.positional.empty() ? Opt(Json(""))
                                                    : arguments.positional.front();
            }
            return value;
        }
        if (name == "string") return Json(to_string(value));
        if (name == "join") {
            const std::string separator =
                arguments.positional.empty() ? std::string() : to_string(arguments.positional.front());
            if (!value || !value->is_array()) return Json(to_string(value));
            std::string output;
            for (size_t index = 0; index < value->array_items().size(); ++index) {
                if (index > 0) output += separator;
                output += to_string(value->array_items()[index]);
            }
            return Json(output);
        }
        if (name == "replace") {
            if (arguments.positional.size() < 2) {
                throw UsageError("chat template: replace expects two arguments");
            }
            std::string text = to_string(value);
            const std::string from = to_string(arguments.positional[0]);
            const std::string to = to_string(arguments.positional[1]);
            if (!from.empty()) {
                size_t position = 0;
                while ((position = text.find(from, position)) != std::string::npos) {
                    text.replace(position, from.size(), to);
                    position += to.size();
                }
            }
            return Json(text);
        }
        if (name == "first") {
            if (value && value->is_array() && !value->array_items().empty()) {
                return value->array_items().front();
            }
            if (value && value->is_string() && !value->get<std::string>().empty()) {
                return Json(std::string(1, value->get<std::string>().front()));
            }
            return std::nullopt;
        }
        if (name == "last") {
            if (value && value->is_array() && !value->array_items().empty()) {
                return value->array_items().back();
            }
            if (value && value->is_string() && !value->get<std::string>().empty()) {
                return Json(std::string(1, value->get<std::string>().back()));
            }
            return std::nullopt;
        }
        if (name == "int") {
            if (!value) return Json(static_cast<int64_t>(0));
            if (value->is_number()) return Json(value->as_int64());
            if (value->is_string()) {
                try {
                    return Json(static_cast<int64_t>(std::stoll(value->get<std::string>())));
                } catch (const std::exception &) {
                    return Json(static_cast<int64_t>(0));
                }
            }
            return Json(static_cast<int64_t>(0));
        }
        if (name == "float") {
            if (!value) return Json(0.0);
            if (value->is_number()) return Json(value->as_double());
            if (value->is_string()) {
                try {
                    return Json(std::stod(value->get<std::string>()));
                } catch (const std::exception &) {
                    return Json(0.0);
                }
            }
            return Json(0.0);
        }
        throw UsageError("chat template: unsupported filter '" + name + "'");
    }

public:
    void set_env(Env & env) { env_ = &env; }

private:
    ExprLexer lexer_;
    ExprToken current_;
    Env * env_ = nullptr;
};

std::pair<std::string, std::string> split_statement(const std::string & content) {
    size_t position = 0;
    while (position < content.size() &&
           !std::isspace(static_cast<unsigned char>(content[position]))) {
        ++position;
    }
    return {content.substr(0, position), trim(content.substr(position))};
}

size_t find_matching(const std::vector<Token> & tokens, size_t start, size_t end,
                     const std::string & open, const std::string & close) {
    int depth = 1;
    for (size_t index = start + 1; index < end; ++index) {
        if (tokens[index].kind != Token::Kind::statement) continue;
        const auto parts = split_statement(tokens[index].content);
        if (parts.first == open) ++depth;
        if (parts.first == close) {
            --depth;
            if (depth == 0) return index;
        }
    }
    throw UsageError("chat template: missing " + close);
}

std::vector<std::string> split_parameters(const std::string & text) {
    std::vector<std::string> parts;
    std::string current;
    char quote = 0;
    int depth = 0;
    for (char c : text) {
        if (quote != 0) {
            current.push_back(c);
            if (c == quote) quote = 0;
            continue;
        }
        if (c == '\'' || c == '"') {
            quote = c;
            current.push_back(c);
        } else if (c == '(' || c == '[') {
            ++depth;
            current.push_back(c);
        } else if (c == ')' || c == ']') {
            --depth;
            current.push_back(c);
        } else if (c == ',' && depth == 0) {
            parts.push_back(trim(current));
            current.clear();
        } else {
            current.push_back(c);
        }
    }
    if (!trim(current).empty()) parts.push_back(trim(current));
    return parts;
}

void parse_macro_definition(const std::vector<Token> & tokens, size_t index, size_t end,
                            Env & env, size_t & next, const std::string & prefix = "") {
    const auto parts = split_statement(tokens[index].content);
    const std::string rest = parts.second;
    const size_t open = rest.find('(');
    const size_t close = rest.rfind(')');
    if (open == std::string::npos || close == std::string::npos || close < open) {
        throw UsageError("chat template: expected macro name(params)");
    }
    const std::string name = trim(rest.substr(0, open));
    if (name.empty()) throw UsageError("chat template: macro without name");
    auto macro = std::make_shared<Macro>();
    const std::string params = rest.substr(open + 1, close - open - 1);
    for (const std::string & item : split_parameters(params)) {
        const size_t equals = item.find('=');
        if (equals == std::string::npos) {
            macro->params.push_back({trim(item), std::string()});
        } else {
            macro->params.push_back(
                {trim(item.substr(0, equals)), trim(item.substr(equals + 1))});
        }
    }
    const size_t body_end = find_matching(tokens, index, end, "macro", "endmacro");
    macro->body.assign(tokens.begin() + static_cast<std::ptrdiff_t>(index + 1),
                       tokens.begin() + static_cast<std::ptrdiff_t>(body_end));
    const std::string key = prefix.empty() ? name : prefix + "." + name;
    env.macros[key] = macro;
    // Imported macros may call each other by their original names.
    if (!prefix.empty() && env.macros.count(name) == 0) env.macros[name] = macro;
    next = body_end;
}

std::string safe_template_path(const std::string & base, const std::string & name) {
    if (base.empty()) {
        throw IncludeError("chat template include/import requires --chat-template-dir");
    }
    std::filesystem::path root;
    std::filesystem::path target;
    try {
        root = std::filesystem::weakly_canonical(std::filesystem::path(base));
        const std::filesystem::path file(name);
        if (file.is_absolute()) {
            throw IncludeError("chat template: include/import must be relative");
        }
        target = std::filesystem::weakly_canonical(root / file);
    } catch (const std::filesystem::filesystem_error & error) {
        throw IncludeError(std::string("chat template: invalid path: ") + error.what());
    }
    const std::string root_text = root.string();
    const std::string target_text = target.string();
    if (target_text.compare(0, root_text.size(), root_text) != 0 ||
        (target_text.size() > root_text.size() &&
         target_text[root_text.size()] != std::filesystem::path::preferred_separator)) {
        throw IncludeError("chat template: include/import escapes --chat-template-dir");
    }
    std::error_code error;
    const auto size = std::filesystem::file_size(target, error);
    if (error) {
        throw IncludeError("chat template: cannot read included file '" + name + "'");
    }
    if (size > 1024 * 1024) {
        throw IncludeError("chat template: included file is larger than 1 MiB");
    }
    return target_text;
}

std::vector<Token> load_template_tokens(const std::string & path) {
    try {
        return tokenize(read_file_text(path));
    } catch (const IncludeError &) {
        throw;
    } catch (const std::exception & error) {
        throw IncludeError(std::string("chat template: cannot load included file: ") +
                           error.what());
    }
}

std::string parse_string_argument(const std::string & expression, Env & env) {
    ExprParser parser(expression);
    parser.set_env(env);
    const Opt value = parser.parse();
    if (!value || !value->is_string()) {
        throw UsageError("chat template: expected a string path");
    }
    return value->get<std::string>();
}

void extract_macros(const std::vector<Token> & tokens, Env & env, const std::string & prefix) {
    size_t index = 0;
    while (index < tokens.size()) {
        if (tokens[index].kind == Token::Kind::statement) {
            const auto parts = split_statement(tokens[index].content);
            if (parts.first == "macro") {
                size_t next = index;
                parse_macro_definition(tokens, index, tokens.size(), env, next, prefix);
                index = next + 1;
                continue;
            }
        }
        ++index;
    }
}

std::string render_range(const std::vector<Token> & tokens, size_t begin, size_t end, Env & env);

std::string render_if(const std::vector<Token> & tokens, size_t index, size_t end, Env & env,
                      size_t & next) {
    const auto parts = split_statement(tokens[index].content);
    const size_t close = find_matching(tokens, index, end, "if", "endif");
    std::vector<std::pair<Opt, std::pair<size_t, size_t>>> branches;
    std::pair<size_t, size_t> else_range{0, 0};
    bool has_else = false;
    size_t branch_start = index + 1;
    size_t depth = 0;
    Opt condition;
    {
        ExprParser parser(parts.second);
        parser.set_env(env);
        condition = parser.parse();
    }
    for (size_t position = index + 1; position < close; ++position) {
        if (tokens[position].kind != Token::Kind::statement) continue;
        const auto inner = split_statement(tokens[position].content);
        if (inner.first == "if" || inner.first == "for") { ++depth; continue; }
        if (inner.first == "endif" || inner.first == "endfor") { --depth; continue; }
        if (depth != 0) continue;
        if (inner.first == "elif") {
            branches.push_back({condition, {branch_start, position}});
            ExprParser parser(inner.second);
            parser.set_env(env);
            condition = parser.parse();
            branch_start = position + 1;
        } else if (inner.first == "else") {
            branches.push_back({condition, {branch_start, position}});
            has_else = true;
            else_range = {position + 1, close};
            break;
        }
    }
    if (!has_else) {
        branches.push_back({condition, {branch_start, close}});
    }
    for (const auto & branch : branches) {
        if (truthy(branch.first)) {
            next = close;
            return render_range(tokens, branch.second.first, branch.second.second, env);
        }
    }
    next = close;
    return has_else ? render_range(tokens, else_range.first, else_range.second, env)
                    : std::string();
}

std::string render_for(const std::vector<Token> & tokens, size_t index, size_t end, Env & env,
                       size_t & next) {
    const auto parts = split_statement(tokens[index].content);
    const std::string rest = parts.second;
    const size_t in_position = rest.find(" in ");
    if (in_position == std::string::npos) {
        throw UsageError("chat template: expected 'for name in expression'");
    }
    const std::string name = trim(rest.substr(0, in_position));
    const std::string expression = trim(rest.substr(in_position + 4));
    const size_t close = find_matching(tokens, index, end, "for", "endfor");
    ExprParser parser(expression);
    parser.set_env(env);
    Opt collection = parser.parse();
    std::string output;
    if (collection && collection->is_array()) {
        const auto & items = collection->array_items();
        for (size_t at = 0; at < items.size(); ++at) {
            env.vars[name] = items[at];
            Json loop = Json::object();
            loop["first"] = at == 0;
            loop["last"] = at + 1 == items.size();
            loop["index0"] = static_cast<int64_t>(at);
            loop["index"] = static_cast<int64_t>(at + 1);
            loop["length"] = static_cast<int64_t>(items.size());
            env.vars["loop"] = loop;
            output += render_range(tokens, index + 1, close, env);
        }
    }
    env.vars.erase(name);
    next = close;
    return output;
}

std::string render_range(const std::vector<Token> & tokens, size_t begin, size_t end, Env & env) {
    std::string output;
    size_t index = begin;
    while (index < end) {
        const Token & token = tokens[index];
        if (token.kind == Token::Kind::text) {
            output += token.content;
            ++index;
            continue;
        }
        if (token.kind == Token::Kind::output) {
            ExprParser parser(token.content);
            parser.set_env(env);
            Opt value = parser.parse();
            output += to_string(value);
            ++index;
            continue;
        }
        const auto parts = split_statement(token.content);
        if (parts.first == "macro") {
            size_t next = index;
            parse_macro_definition(tokens, index, end, env, next);
            index = next + 1;
            continue;
        }
        if (parts.first == "include") {
            if (env.include_depth >= 8) {
                throw UsageError("chat template: include nesting is too deep");
            }
            const std::string name = parse_string_argument(parts.second, env);
            const std::string path = safe_template_path(env.template_dir, name);
            const std::vector<Token> included = load_template_tokens(path);
            Env child = env;
            ++child.include_depth;
            output += render_range(included, 0, included.size(), child);
            ++index;
            continue;
        }
        if (parts.first == "import") {
            const size_t as_position = parts.second.rfind(" as ");
            if (as_position == std::string::npos) {
                throw UsageError("chat template: expected 'import \"file\" as name'");
            }
            const std::string name =
                parse_string_argument(trim(parts.second.substr(0, as_position)), env);
            const std::string alias = trim(parts.second.substr(as_position + 4));
            if (alias.empty()) throw UsageError("chat template: import without alias");
            const std::string path = safe_template_path(env.template_dir, name);
            const std::vector<Token> imported = load_template_tokens(path);
            extract_macros(imported, env, alias);
            ++index;
            continue;
        }
        if (parts.first == "from") {
            const size_t import_position = parts.second.rfind(" import ");
            if (import_position == std::string::npos) {
                throw UsageError("chat template: expected 'from \"file\" import name'");
            }
            const std::string name =
                parse_string_argument(trim(parts.second.substr(0, import_position)), env);
            const std::string path = safe_template_path(env.template_dir, name);
            const std::vector<Token> imported = load_template_tokens(path);
            extract_macros(imported, env, "");
            ++index;
            continue;
        }
        if (parts.first == "if") {
            size_t next = index;
            output += render_if(tokens, index, end, env, next);
            index = next + 1;
            continue;
        }
        if (parts.first == "for") {
            size_t next = index;
            output += render_for(tokens, index, end, env, next);
            index = next + 1;
            continue;
        }
        if (parts.first == "set") {
            const size_t equals = parts.second.find('=');
            if (equals == std::string::npos) {
                throw UsageError("chat template: expected 'set name = expression'");
            }
            const std::string name = trim(parts.second.substr(0, equals));
            const std::string expression = trim(parts.second.substr(equals + 1));
            ExprParser parser(expression);
            parser.set_env(env);
            env.vars[name] = parser.parse().value_or(Json(nullptr));
            ++index;
            continue;
        }
        throw UsageError("chat template: unsupported statement '" + parts.first + "'");
    }
    return output;
}

std::string invoke_macro(const std::string & name, const Arguments & arguments, Env & env) {
    const auto found = env.macros.find(name);
    if (found == env.macros.end()) {
        throw UsageError("chat template: unknown macro '" + name + "'");
    }
    const std::shared_ptr<Macro> macro = found->second;
    if (env.macro_depth >= 64) {
        throw UsageError("chat template: macro recursion is too deep");
    }
    Env child = env;
    ++child.macro_depth;
    size_t positional = 0;
    for (const auto & parameter : macro->params) {
        Opt value;
        if (positional < arguments.positional.size()) {
            value = arguments.positional[positional++];
        } else {
            const auto named = arguments.named.find(parameter.first);
            if (named != arguments.named.end()) value = named->second;
        }
        if (!value && !parameter.second.empty()) {
            ExprParser parser(parameter.second);
            parser.set_env(child);
            value = parser.parse();
        }
        child.vars[parameter.first] = value.value_or(Json(nullptr));
    }
    return render_range(macro->body, 0, macro->body.size(), child);
}

std::string render_jinja(const std::string & source, const std::vector<ChatMessage> & messages,
                         bool add_generation_prompt, const std::vector<Json> & tools,
                         const std::string & bos_token, const std::string & template_dir,
                         bool enable_thinking) {
    const std::vector<Token> tokens = tokenize(source);
    Env env;
    env.template_dir = template_dir;
    Json message_array = Json::array();
    for (const ChatMessage & message : messages) message_array.push_back(json_from_message(message));
    env.vars["messages"] = message_array;
    env.vars["add_generation_prompt"] = add_generation_prompt;
    env.vars["bos_token"] = bos_token;
    env.vars["enable_thinking"] = enable_thinking;
    // Templates often guard with `if strftime_now is defined`. The function
    // itself is resolved by name in the parser, so a sentinel makes the guard
    // take the current-date branch.
    env.vars["strftime_now"] = Json(true);
    if (!tools.empty()) {
        Json tool_array = Json::array();
        for (const Json & tool : tools) tool_array.push_back(tool);
        env.vars["tools"] = tool_array;
    }
    return render_range(tokens, 0, tokens.size(), env);
}

}  // namespace

ChatTemplate ChatTemplate::from_metadata(const Metadata & metadata,
                                         const std::string & bos_token,
                                         const std::string & template_dir) {
    ChatTemplate result;
    result.bos_token_ = bos_token;
    result.template_dir_ = template_dir;
    const std::string source = metadata_string(metadata, "tokenizer.chat_template");
    if (source.empty()) {
        throw UnsupportedOperationError("model has no tokenizer.chat_template");
    }
    result.source_ = source;
    result.source_mentions_tools_ =
        source.find("tools") != std::string::npos ||
        source.find("tool_call") != std::string::npos;
    try {
        result.family_ = detect_chat_family(metadata);
        result.known_ = true;
    } catch (const std::runtime_error &) {
        result.known_ = false;
    }
    return result;
}

std::string ChatTemplate::render(const std::vector<ChatMessage> & messages,
                                 bool add_generation_prompt,
                                 const std::vector<Json> & tools,
                                 bool enable_thinking) const {
    // Templates that do not mention tools cannot render the tool protocol;
    // keep the validated hardcoded renderer for known families.
    if (!tools.empty() && known_ && !source_mentions_tools_) {
        return render_chat_prompt(family_, messages, add_generation_prompt, tools);
    }
    if (!source_.empty()) {
        auto effective = messages;
        if (!enable_thinking &&
            source_.find("/no_think") != std::string::npos) {
            auto system = std::find_if(
                effective.begin(), effective.end(),
                [](const ChatMessage & message) { return message.role == "system"; });
            if (system == effective.end()) {
                ChatMessage message;
                message.role = "system";
                message.content = "/no_think";
                effective.insert(effective.begin(), std::move(message));
            } else if (system->content.find("/no_think") == std::string::npos) {
                if (!system->content.empty()) system->content += " ";
                system->content += "/no_think";
            }
        }
        try {
            return render_jinja(source_, effective, add_generation_prompt, tools, bos_token_,
                                template_dir_, enable_thinking);
        } catch (const IncludeError &) {
            throw;
        } catch (const UsageError &) {
            if (!known_) throw;
            // Known families keep the byte-validated hardcoded renderer as an
            // explicit fallback when the template uses unsupported Jinja.
        }
    }
    if (known_) {
        return render_chat_prompt(family_, messages, add_generation_prompt, tools);
    }
    throw UnsupportedOperationError("chat template could not be rendered");
}

std::string ChatTemplate::name() const {
    return known_ ? std::string(chat_family_name(family_)) : std::string("jinja");
}

}  // namespace ih
