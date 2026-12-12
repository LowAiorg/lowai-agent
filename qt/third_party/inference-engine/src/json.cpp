#include "json.hpp"

#include <cmath>
#include <stdexcept>
#include <cstdio>

#include "util.hpp"

namespace ih {
namespace {

void escape_into(std::string & out, const std::string & text) {
    out.push_back('"');
    for (unsigned char character : text) {
        switch (character) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (character < 0x20) {
                char buffer[8];
                std::snprintf(buffer, sizeof(buffer), "\\u%04x", character);
                out += buffer;
            } else {
                out.push_back(static_cast<char>(character));
            }
        }
    }
    out.push_back('"');
}

void newline(std::string & out, int indent, int depth) {
    if (indent <= 0) {
        return;
    }
    out.push_back('\n');
    out.append(static_cast<size_t>(indent * depth), ' ');
}

} // namespace

Json::Json() : value_(nullptr) {}
Json::Json(std::nullptr_t) : value_(nullptr) {}
Json::Json(bool value) : value_(value) {}
Json::Json(int value) : value_(static_cast<int64_t>(value)) {}
Json::Json(int64_t value) : value_(value) {}
Json::Json(uint64_t value) : value_(value) {}
Json::Json(double value) : value_(value) {}
Json::Json(const char * value) : value_(std::string(value)) {}
Json::Json(std::string value) : value_(std::move(value)) {}

Json Json::array() {
    Json value;
    value.value_ = Array{};
    return value;
}

Json Json::object() {
    Json value;
    value.value_ = Object{};
    return value;
}

bool Json::is_null() const { return std::holds_alternative<std::nullptr_t>(value_); }
bool Json::is_object() const { return std::holds_alternative<Object>(value_); }
bool Json::is_array() const { return std::holds_alternative<Array>(value_); }
bool Json::is_string() const { return std::holds_alternative<std::string>(value_); }
bool Json::is_bool() const { return std::holds_alternative<bool>(value_); }
bool Json::is_integer() const {
    return std::holds_alternative<int64_t>(value_) || std::holds_alternative<uint64_t>(value_);
}
bool Json::is_number() const {
    return is_integer() || std::holds_alternative<double>(value_);
}

double Json::as_double() const {
    if (std::holds_alternative<int64_t>(value_)) return static_cast<double>(std::get<int64_t>(value_));
    if (std::holds_alternative<uint64_t>(value_)) return static_cast<double>(std::get<uint64_t>(value_));
    return std::get<double>(value_);
}

int64_t Json::as_int64() const {
    if (std::holds_alternative<int64_t>(value_)) return std::get<int64_t>(value_);
    if (std::holds_alternative<uint64_t>(value_)) return static_cast<int64_t>(std::get<uint64_t>(value_));
    return static_cast<int64_t>(std::get<double>(value_));
}

namespace {

void skip_space(const std::string & text, size_t & position) {
    while (position < text.size()) {
        const char c = text[position];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++position;
        } else {
            break;
        }
    }
}

void expect(const std::string & text, size_t & position, char expected) {
    skip_space(text, position);
    if (position >= text.size() || text[position] != expected) {
        throw std::runtime_error(std::string("JSON: expected '") + expected + "' at " +
                                 std::to_string(position));
    }
    ++position;
}

void append_utf8(std::string & out, uint32_t code) {
    if (code < 0x80) {
        out.push_back(static_cast<char>(code));
    } else if (code < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (code >> 6)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else if (code < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (code >> 12)));
        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (code >> 18)));
        out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
}

std::string parse_string_body(const std::string & text, size_t & position) {
    expect(text, position, '"');
    std::string out;
    while (position < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[position++]);
        if (c == '"') {
            return out;
        }
        if (c != '\\') {
            out.push_back(static_cast<char>(c));
            continue;
        }
        if (position >= text.size()) {
            throw std::runtime_error("JSON: truncated escape");
        }
        const char escape = text[position++];
        switch (escape) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (position + 4 > text.size()) {
                    throw std::runtime_error("JSON: truncated \\u escape");
                }
                uint32_t code = 0;
                for (int i = 0; i < 4; ++i) {
                    const char digit = text[position++];
                    code <<= 4;
                    if (digit >= '0' && digit <= '9') code |= static_cast<uint32_t>(digit - '0');
                    else if (digit >= 'a' && digit <= 'f') code |= static_cast<uint32_t>(digit - 'a' + 10);
                    else if (digit >= 'A' && digit <= 'F') code |= static_cast<uint32_t>(digit - 'A' + 10);
                    else throw std::runtime_error("JSON: bad \\u escape");
                }
                append_utf8(out, code);
                break;
            }
            default:
                throw std::runtime_error("JSON: unknown escape");
        }
    }
    throw std::runtime_error("JSON: unterminated string");
}

double parse_number_value(const std::string & text, size_t & position) {
    const size_t start = position;
    if (position < text.size() && (text[position] == '-' || text[position] == '+')) ++position;
    while (position < text.size() &&
           ((text[position] >= '0' && text[position] <= '9') || text[position] == '.' ||
            text[position] == 'e' || text[position] == 'E' || text[position] == '-' ||
            text[position] == '+')) {
        ++position;
    }
    if (position == start) {
        throw std::runtime_error("JSON: expected a number");
    }
    return std::stod(text.substr(start, position - start));
}

Json parse_value(const std::string & text, size_t & position);

Json parse_object(const std::string & text, size_t & position) {
    expect(text, position, '{');
    Json out = Json::object();
    skip_space(text, position);
    if (position < text.size() && text[position] == '}') {
        ++position;
        return out;
    }
    for (;;) {
        skip_space(text, position);
        std::string key = parse_string_body(text, position);
        expect(text, position, ':');
        out[key] = parse_value(text, position);
        skip_space(text, position);
        if (position >= text.size()) throw std::runtime_error("JSON: unterminated object");
        if (text[position] == ',') {
            ++position;
            continue;
        }
        if (text[position] == '}') {
            ++position;
            return out;
        }
        throw std::runtime_error("JSON: expected ',' or '}'");
    }
}

Json parse_array(const std::string & text, size_t & position) {
    expect(text, position, '[');
    Json out = Json::array();
    skip_space(text, position);
    if (position < text.size() && text[position] == ']') {
        ++position;
        return out;
    }
    for (;;) {
        out.push_back(parse_value(text, position));
        skip_space(text, position);
        if (position >= text.size()) throw std::runtime_error("JSON: unterminated array");
        if (text[position] == ',') {
            ++position;
            continue;
        }
        if (text[position] == ']') {
            ++position;
            return out;
        }
        throw std::runtime_error("JSON: expected ',' or ']'");
    }
}

Json parse_value(const std::string & text, size_t & position) {
    skip_space(text, position);
    if (position >= text.size()) {
        throw std::runtime_error("JSON: unexpected end of input");
    }
    const char c = text[position];
    if (c == '{') return parse_object(text, position);
    if (c == '[') return parse_array(text, position);
    if (c == '"') return Json(parse_string_body(text, position));
    if (text.compare(position, 4, "true") == 0) {
        position += 4;
        return Json(true);
    }
    if (text.compare(position, 5, "false") == 0) {
        position += 5;
        return Json(false);
    }
    if (text.compare(position, 4, "null") == 0) {
        position += 4;
        return Json(nullptr);
    }
    const double number = parse_number_value(text, position);
    if (std::floor(number) == number && number >= static_cast<double>(INT64_MIN) &&
        number <= static_cast<double>(INT64_MAX)) {
        return Json(static_cast<int64_t>(number));
    }
    return Json(number);
}

}  // namespace

Json Json::parse(const std::string & text) {
    size_t position = 0;
    Json value = parse_value(text, position);
    skip_space(text, position);
    if (position != text.size()) {
        throw std::runtime_error("JSON: trailing characters after document");
    }
    return value;
}

Json Json::parse_prefix(const std::string & text, size_t & position) {
    return parse_value(text, position);
}

Json & Json::operator[](const std::string & key) {
    if (!is_object()) {
        value_ = Object{};
    }
    return std::get<Object>(value_)[key];
}

const Json & Json::operator[](const std::string & key) const {
    const Json * value = find(key);
    if (value == nullptr) {
        throw std::out_of_range("JSON key not found: " + key);
    }
    return *value;
}

const Json * Json::find(const std::string & key) const {
    if (!is_object()) {
        return nullptr;
    }
    const auto & object = std::get<Object>(value_);
    const auto position = object.find(key);
    return position == object.end() ? nullptr : &position->second;
}

void Json::push_back(Json value) {
    if (!is_array()) {
        value_ = Array{};
    }
    std::get<Array>(value_).push_back(std::move(value));
}

const Json::Object & Json::object_items() const {
    if (!is_object()) {
        throw std::runtime_error("JSON value is not an object");
    }
    return std::get<Object>(value_);
}

Json::Object & Json::object_items() {
    if (!is_object()) {
        value_ = Object{};
    }
    return std::get<Object>(value_);
}

const Json::Array & Json::array_items() const {
    if (!is_array()) {
        throw std::runtime_error("JSON value is not an array");
    }
    return std::get<Array>(value_);
}

std::string Json::dump(int indent) const {
    std::string out;
    dump_into(out, indent, 0);
    return out;
}

std::string Json::dump_spaced() const {
    std::string out;
    dump_into(out, 0, 0, true);
    return out;
}

void Json::dump_into(std::string & out, int indent, int depth, bool spaced) const {
    if (std::holds_alternative<std::nullptr_t>(value_)) {
        out += "null";
    } else if (const auto * boolean = std::get_if<bool>(&value_)) {
        out += *boolean ? "true" : "false";
    } else if (const auto * integer = std::get_if<int64_t>(&value_)) {
        out += std::to_string(*integer);
    } else if (const auto * integer = std::get_if<uint64_t>(&value_)) {
        out += std::to_string(*integer);
    } else if (const auto * number = std::get_if<double>(&value_)) {
        out += format_double(*number);
    } else if (const auto * text = std::get_if<std::string>(&value_)) {
        escape_into(out, *text);
    } else if (const auto * array = std::get_if<Array>(&value_)) {
        out.push_back('[');
        for (size_t index = 0; index < array->size(); ++index) {
            if (index > 0) {
                out.push_back(',');
                if (spaced && indent <= 0) out.push_back(' ');
            }
            newline(out, indent, depth + 1);
            (*array)[index].dump_into(out, indent, depth + 1, spaced);
        }
        if (!array->empty()) {
            newline(out, indent, depth);
        }
        out.push_back(']');
    } else if (const auto * object = std::get_if<Object>(&value_)) {
        out.push_back('{');
        size_t index = 0;
        for (const auto & entry : *object) {
            if (index++ > 0) {
                out.push_back(',');
                if (spaced && indent <= 0) out.push_back(' ');
            }
            newline(out, indent, depth + 1);
            escape_into(out, entry.first);
            out.push_back(':');
            if (indent > 0 || spaced) {
                out.push_back(' ');
            }
            entry.second.dump_into(out, indent, depth + 1, spaced);
        }
        if (!object->empty()) {
            newline(out, indent, depth);
        }
        out.push_back('}');
    }
}

Json json_string_array(const std::vector<std::string> & values) {
    Json out = Json::array();
    for (const auto & value : values) {
        out.push_back(Json(value));
    }
    return out;
}

Json json_int_array(const std::vector<int64_t> & values) {
    Json out = Json::array();
    for (const auto & value : values) {
        out.push_back(Json(value));
    }
    return out;
}

Json json_uint_array(const std::vector<uint64_t> & values) {
    Json out = Json::array();
    for (const auto & value : values) {
        out.push_back(Json(value));
    }
    return out;
}

Json json_double_array(const std::vector<float> & values) {
    Json out = Json::array();
    for (float value : values) {
        out.push_back(Json(static_cast<double>(value)));
    }
    return out;
}

} // namespace ih
