#include "tool_grammar.hpp"

#include <cctype>
#include <cstring>

#include "json_prefix.hpp"

namespace ih {
namespace {

enum class Scan { ok, incomplete, invalid };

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

bool is_prefix_of_any(const std::string & candidate, const std::vector<std::string> & allowed) {
    for (const auto & item : allowed) {
        if (item.size() >= candidate.size() &&
            item.compare(0, candidate.size(), candidate) == 0) {
            return true;
        }
    }
    return false;
}

bool is_exact(const std::string & candidate, const std::vector<std::string> & allowed) {
    for (const auto & item : allowed) {
        if (item == candidate) {
            return true;
        }
    }
    return false;
}

// Scans a JSON string that is constrained to one of `allowed`. `exact` is set
// when the closing quote was reached.
Scan scan_constrained_string(const std::string & text, size_t & position,
                             const std::vector<std::string> & allowed, std::string & value,
                             bool & exact) {
    exact = false;
    if (position >= text.size() || text[position] != '"') {
        return position >= text.size() ? Scan::incomplete : Scan::invalid;
    }
    ++position;
    std::string accumulator;
    while (position < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[position]);
        if (c == '"') {
            ++position;
            if (!is_exact(accumulator, allowed)) {
                return Scan::invalid;
            }
            value = accumulator;
            exact = true;
            return Scan::ok;
        }
        if (c == '\\' || c < 0x20) {
            return Scan::invalid;
        }
        accumulator.push_back(static_cast<char>(c));
        if (!is_prefix_of_any(accumulator, allowed)) {
            return Scan::invalid;
        }
        ++position;
    }
    value = accumulator;
    return Scan::incomplete;
}

Scan scan_free_string(const std::string & text, size_t & position) {
    if (position >= text.size() || text[position] != '"') {
        return position >= text.size() ? Scan::incomplete : Scan::invalid;
    }
    ++position;
    while (position < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[position]);
        if (c == '"') {
            ++position;
            return Scan::ok;
        }
        if (c == '\\') {
            if (position + 1 >= text.size()) {
                position = text.size();
                return Scan::incomplete;
            }
            const char escape = text[position + 1];
            if (escape == 'u') {
                if (position + 6 > text.size()) {
                    position = text.size();
                    return Scan::incomplete;
                }
                position += 6;
                continue;
            }
            if (std::strchr("\"\\/bfnrt", escape) == nullptr) {
                return Scan::invalid;
            }
            position += 2;
            continue;
        }
        if (c < 0x20) {
            return Scan::invalid;
        }
        ++position;
    }
    return Scan::incomplete;
}

Scan scan_number(const std::string & text, size_t & position) {
    if (position < text.size() && text[position] == '-') ++position;
    if (position >= text.size()) return Scan::incomplete;
    if (text[position] == '0') {
        ++position;
    } else if (std::isdigit(static_cast<unsigned char>(text[position]))) {
        while (position < text.size() &&
               std::isdigit(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
    } else {
        return Scan::invalid;
    }
    if (position < text.size() && text[position] == '.') {
        ++position;
        if (position >= text.size()) return Scan::incomplete;
        if (!std::isdigit(static_cast<unsigned char>(text[position]))) return Scan::invalid;
        while (position < text.size() &&
               std::isdigit(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
    }
    if (position < text.size() && (text[position] == 'e' || text[position] == 'E')) {
        ++position;
        if (position < text.size() && (text[position] == '+' || text[position] == '-')) ++position;
        if (position >= text.size()) return Scan::incomplete;
        if (!std::isdigit(static_cast<unsigned char>(text[position]))) return Scan::invalid;
        while (position < text.size() &&
               std::isdigit(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
    }
    return Scan::ok;
}

Scan scan_boolean(const std::string & text, size_t & position) {
    if (position >= text.size()) return Scan::incomplete;
    const char * literals[2] = {"true", "false"};
    for (const char * literal : literals) {
        const size_t length = std::strlen(literal);
        bool matches = true;
        for (size_t i = 0; i < length; ++i) {
            if (position + i >= text.size()) {
                if (text.compare(position, text.size() - position, literal, text.size() - position) ==
                    0) {
                    position = text.size();
                    return Scan::incomplete;
                }
                matches = false;
                break;
            }
            if (text[position + i] != literal[i]) {
                matches = false;
                break;
            }
        }
        if (matches) {
            position += length;
            return Scan::ok;
        }
    }
    return Scan::invalid;
}

Scan scan_generic_value(const std::string & text, size_t & position) {
    bool complete = false;
    size_t end = 0;
    const std::string rest = text.substr(position);
    if (!json_prefix_status(rest, complete, end)) {
        return Scan::invalid;
    }
    if (!complete) {
        position = text.size();
        return Scan::incomplete;
    }
    position += end;
    return Scan::ok;
}

struct ObjectKey {
    std::string name;
    std::string type;  // JSON schema type of the value, empty when unknown
};

std::vector<ObjectKey> schema_keys(const Json & parameters) {
    std::vector<ObjectKey> keys;
    const Json * properties = parameters.find("properties");
    if (!properties || !properties->is_object()) {
        return keys;
    }
    for (const auto & entry : properties->object_items()) {
        ObjectKey key;
        key.name = entry.first;
        if (const Json * type = entry.second.find("type"); type && type->is_string()) {
            key.type = type->get<std::string>();
        }
        keys.push_back(key);
    }
    return keys;
}

Scan scan_typed_value(const std::string & text, size_t & position, const std::string & type) {
    if (type == "string") {
        return scan_free_string(text, position);
    }
    if (type == "number" || type == "integer") {
        return scan_number(text, position);
    }
    if (type == "boolean") {
        return scan_boolean(text, position);
    }
    return scan_generic_value(text, position);
}

// Scans the arguments object for one tool. `position` points at '{'.
Scan scan_arguments(const std::string & text, size_t & position, const std::vector<ObjectKey> & keys,
                    std::vector<std::string> & used) {
    if (position >= text.size()) return Scan::incomplete;
    if (text[position] != '{') return Scan::invalid;
    ++position;
    skip_ws(text, position);
    if (position >= text.size()) return Scan::incomplete;
    if (text[position] == '}') {
        ++position;
        return Scan::ok;
    }
    for (;;) {
        skip_ws(text, position);
        std::vector<std::string> allowed;
        for (const auto & key : keys) {
            bool taken = false;
            for (const auto & seen : used) {
                if (seen == key.name) {
                    taken = true;
                    break;
                }
            }
            if (!taken) {
                allowed.push_back(key.name);
            }
        }
        if (allowed.empty()) {
            return Scan::invalid;
        }
        std::string name;
        bool exact = false;
        const Scan key_scan = scan_constrained_string(text, position, allowed, name, exact);
        if (key_scan != Scan::ok) {
            return key_scan;
        }
        skip_ws(text, position);
        if (position >= text.size()) return Scan::incomplete;
        if (text[position] != ':') return Scan::invalid;
        ++position;
        skip_ws(text, position);
        if (position >= text.size()) return Scan::incomplete;
        std::string type;
        for (const auto & key : keys) {
            if (key.name == name) {
                type = key.type;
                break;
            }
        }
        const Scan value_scan = scan_typed_value(text, position, type);
        if (value_scan != Scan::ok) {
            return value_scan;
        }
        used.push_back(name);
        skip_ws(text, position);
        if (position >= text.size()) return Scan::incomplete;
        if (text[position] == ',') {
            ++position;
            continue;
        }
        if (text[position] == '}') {
            ++position;
            return Scan::ok;
        }
        return Scan::invalid;
    }
}

}  // namespace

bool tool_prefix_status(const std::string & prefix, const std::vector<ToolSchema> & tools,
                        bool & complete, size_t & value_end) {
    complete = false;
    value_end = 0;
    std::vector<std::string> names;
    for (const auto & tool : tools) {
        names.push_back(tool.name);
    }
    size_t position = 0;
    skip_ws(prefix, position);
    if (position >= prefix.size()) {
        return true;  // still before '{'
    }
    if (prefix[position] != '{') {
        return false;
    }
    ++position;
    bool have_name = false;
    bool have_arguments = false;
    std::string tool_name;
    for (;;) {
        skip_ws(prefix, position);
        if (position >= prefix.size()) {
            return true;
        }
        if (prefix[position] == '}') {
            ++position;
            if (!have_name) {
                return false;
            }
            complete = true;
            value_end = position;
            return true;
        }
        // Top-level key: only name/arguments/parameters, in any order.
        std::vector<std::string> top_keys;
        if (!have_name) {
            top_keys.push_back("name");
        }
        if (have_name && !have_arguments) {
            top_keys.push_back("arguments");
            top_keys.push_back("parameters");
        }
        if (top_keys.empty()) {
            return false;
        }
        std::string key;
        bool exact = false;
        const Scan key_scan = scan_constrained_string(prefix, position, top_keys, key, exact);
        if (key_scan == Scan::incomplete) {
            return true;
        }
        if (key_scan != Scan::ok) {
            return false;
        }
        skip_ws(prefix, position);
        if (position >= prefix.size()) return true;
        if (prefix[position] != ':') return false;
        ++position;
        skip_ws(prefix, position);
        if (position >= prefix.size()) return true;
        if (key == "name") {
            std::string name;
            bool name_exact = false;
            const Scan name_scan =
                scan_constrained_string(prefix, position, names, name, name_exact);
            if (name_scan == Scan::incomplete) {
                return true;
            }
            if (name_scan != Scan::ok) {
                return false;
            }
            tool_name = name;
            have_name = true;
        } else {
            // arguments/parameters: object constrained by the tool schema.
            if (!have_name) {
                return false;
            }
            std::vector<ObjectKey> keys;
            for (const auto & tool : tools) {
                if (tool.name == tool_name) {
                    keys = schema_keys(tool.parameters);
                    break;
                }
            }
            std::vector<std::string> used;
            const Scan args_scan = scan_arguments(prefix, position, keys, used);
            if (args_scan == Scan::incomplete) {
                return true;
            }
            if (args_scan != Scan::ok) {
                return false;
            }
            have_arguments = true;
        }
        skip_ws(prefix, position);
        if (position >= prefix.size()) return true;
        if (prefix[position] == ',') {
            ++position;
            continue;
        }
        if (prefix[position] == '}') {
            ++position;
            if (!have_name) {
                return false;
            }
            complete = true;
            value_end = position;
            return true;
        }
        return false;
    }
}

}  // namespace ih
