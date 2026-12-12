#include "json_prefix.hpp"

#include <cctype>
#include <cstring>

namespace ih {
namespace {

enum class Status { invalid, incomplete, complete };

void skip_ws(const std::string & text, size_t & position) {
    while (position < text.size()) {
        const char c = text[position];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ++position;
        } else {
            break;
        }
    }
}

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

Status parse_string(const std::string & text, size_t & position) {
    // Assumes text[position] == '"'.
    ++position;
    while (position < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[position]);
        if (c == '"') {
            ++position;
            return Status::complete;
        }
        if (c == '\\') {
            if (position + 1 >= text.size()) {
                position = text.size();
                return Status::incomplete;
            }
            const char escape = text[position + 1];
            if (escape == 'u') {
                if (position + 6 > text.size()) {
                    position = text.size();
                    return Status::incomplete;
                }
                for (size_t i = 2; i < 6; ++i) {
                    if (hex_value(text[position + i]) < 0) return Status::invalid;
                }
                position += 6;
                continue;
            }
            if (std::strchr("\"\\/bfnrt", escape) == nullptr) return Status::invalid;
            position += 2;
            continue;
        }
        if (c < 0x20) return Status::invalid;
        ++position;
    }
    return Status::incomplete;
}

Status parse_number(const std::string & text, size_t & position) {
    if (position < text.size() && text[position] == '-') ++position;
    if (position >= text.size()) return Status::incomplete;
    if (text[position] == '0') {
        ++position;
    } else if (std::isdigit(static_cast<unsigned char>(text[position]))) {
        while (position < text.size() &&
               std::isdigit(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
    } else {
        return Status::invalid;
    }
    if (position < text.size() && text[position] == '.') {
        ++position;
        if (position >= text.size()) return Status::incomplete;
        if (!std::isdigit(static_cast<unsigned char>(text[position]))) return Status::invalid;
        while (position < text.size() &&
               std::isdigit(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
    }
    if (position < text.size() && (text[position] == 'e' || text[position] == 'E')) {
        ++position;
        if (position < text.size() && (text[position] == '+' || text[position] == '-')) ++position;
        if (position >= text.size()) return Status::incomplete;
        if (!std::isdigit(static_cast<unsigned char>(text[position]))) return Status::invalid;
        while (position < text.size() &&
               std::isdigit(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
    }
    // A number that reaches the end can still grow (e.g. "1" -> "12").
    return position >= text.size() ? Status::incomplete : Status::complete;
}

Status parse_literal(const std::string & text, size_t & position, const char * literal) {
    const size_t length = std::strlen(literal);
    for (size_t i = 0; i < length; ++i) {
        if (position + i >= text.size()) {
            position = text.size();
            return Status::incomplete;
        }
        if (text[position + i] != literal[i]) return Status::invalid;
    }
    position += length;
    return Status::complete;
}

Status parse_value(const std::string & text, size_t & position, size_t & value_end);

Status parse_object(const std::string & text, size_t & position, size_t & value_end) {
    ++position;  // '{'
    skip_ws(text, position);
    if (position >= text.size()) return Status::incomplete;
    if (text[position] == '}') {
        ++position;
        value_end = position;
        return Status::complete;
    }
    for (;;) {
        skip_ws(text, position);
        if (position >= text.size()) return Status::incomplete;
        if (text[position] != '"') return Status::invalid;
        const Status key = parse_string(text, position);
        if (key != Status::complete) return key;
        skip_ws(text, position);
        if (position >= text.size()) return Status::incomplete;
        if (text[position] != ':') return Status::invalid;
        ++position;
        const Status value = parse_value(text, position, value_end);
        if (value != Status::complete) return value;
        skip_ws(text, position);
        if (position >= text.size()) return Status::incomplete;
        if (text[position] == ',') {
            ++position;
            continue;
        }
        if (text[position] == '}') {
            ++position;
            value_end = position;
            return Status::complete;
        }
        return Status::invalid;
    }
}

Status parse_array(const std::string & text, size_t & position, size_t & value_end) {
    ++position;  // '['
    skip_ws(text, position);
    if (position >= text.size()) return Status::incomplete;
    if (text[position] == ']') {
        ++position;
        value_end = position;
        return Status::complete;
    }
    for (;;) {
        const Status value = parse_value(text, position, value_end);
        if (value != Status::complete) return value;
        skip_ws(text, position);
        if (position >= text.size()) return Status::incomplete;
        if (text[position] == ',') {
            ++position;
            continue;
        }
        if (text[position] == ']') {
            ++position;
            value_end = position;
            return Status::complete;
        }
        return Status::invalid;
    }
}

Status parse_value(const std::string & text, size_t & position, size_t & value_end) {
    skip_ws(text, position);
    if (position >= text.size()) return Status::incomplete;
    const char c = text[position];
    if (c == '{') return parse_object(text, position, value_end);
    if (c == '[') return parse_array(text, position, value_end);
    if (c == '"') {
        const Status status = parse_string(text, position);
        if (status == Status::complete) value_end = position;
        return status;
    }
    if (c == 't' || c == 'f' || c == 'n') {
        const Status status =
            parse_literal(text, position, c == 't' ? "true" : (c == 'f' ? "false" : "null"));
        if (status == Status::complete) {
            value_end = position;
        }
        return status;
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
        const size_t start = position;
        const Status status = parse_number(text, position);
        if (status == Status::complete) {
            value_end = position;
        } else if (status == Status::incomplete && position >= text.size()) {
            // Still growing.
        } else {
            (void)start;
        }
        return status;
    }
    return Status::invalid;
}

}  // namespace

bool json_prefix_status(const std::string & text, bool & complete, size_t & value_end) {
    size_t position = 0;
    skip_ws(text, position);
    complete = false;
    value_end = 0;
    if (position >= text.size()) {
        return true;  // empty prefix
    }
    const Status status = parse_value(text, position, value_end);
    if (status == Status::invalid) {
        return false;
    }
    if (status == Status::incomplete) {
        return true;
    }
    complete = true;
    return true;
}

}  // namespace ih
