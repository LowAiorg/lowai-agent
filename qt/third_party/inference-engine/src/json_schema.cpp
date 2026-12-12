#include "json_schema.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#include "json_prefix.hpp"
#include "util.hpp"

namespace ih {
namespace {

enum class Scan { invalid, incomplete, complete };

const Json * member(const Json & object, const char * key) {
    if (!object.is_object()) return nullptr;
    return object.find(key);
}

bool schema_is_empty(const Json & schema) {
    return !schema.is_object() || schema.object_items().empty();
}

std::vector<std::string> type_list(const Json & schema) {
    std::vector<std::string> types;
    const Json * type = member(schema, "type");
    if (type == nullptr) return types;
    if (type->is_string()) {
        types.push_back(type->get<std::string>());
    } else if (type->is_array()) {
        for (const Json & item : type->array_items()) {
            if (item.is_string()) types.push_back(item.get<std::string>());
        }
    }
    return types;
}

bool type_matches(const Json & value, const std::string & type) {
    if (type == "object") return value.is_object();
    if (type == "array") return value.is_array();
    if (type == "string") return value.is_string();
    if (type == "number") return value.is_number();
    if (type == "integer") {
        return value.is_number() && std::floor(value.as_double()) == value.as_double();
    }
    if (type == "boolean") return value.is_bool();
    if (type == "null") return value.is_null();
    return true;
}

bool value_in(const Json & value, const Json & options) {
    if (!options.is_array()) return false;
    const std::string target = value.dump(0);
    for (const Json & option : options.array_items()) {
        if (option.dump(0) == target) return true;
    }
    return false;
}

bool validate_value(const Json & value, const Json & schema);

bool validate_object(const Json & value, const Json & schema) {
    const Json * required = member(schema, "required");
    if (required != nullptr && required->is_array()) {
        for (const Json & key : required->array_items()) {
            if (!key.is_string() || !value.find(key.get<std::string>())) return false;
        }
    }
    const Json * properties = member(schema, "properties");
    const Json * additional = member(schema, "additionalProperties");
    for (const auto & entry : value.object_items()) {
        const Json * property_schema = nullptr;
        if (properties != nullptr && properties->is_object()) {
            property_schema = properties->find(entry.first);
        }
        if (property_schema != nullptr) {
            if (!validate_value(entry.second, *property_schema)) return false;
        } else if (additional != nullptr) {
            if (additional->is_bool() && !additional->get<bool>()) return false;
            if (additional->is_object() && !validate_value(entry.second, *additional)) {
                return false;
            }
        }
    }
    return true;
}

bool validate_array(const Json & value, const Json & schema) {
    const Json * items = member(schema, "items");
    const Json * minimum = member(schema, "minItems");
    const Json * maximum = member(schema, "maxItems");
    const int64_t count = static_cast<int64_t>(value.array_items().size());
    if (minimum != nullptr && minimum->is_number() && count < minimum->as_int64()) {
        return false;
    }
    if (maximum != nullptr && maximum->is_number() && count > maximum->as_int64()) {
        return false;
    }
    if (items != nullptr && items->is_object()) {
        for (const Json & item : value.array_items()) {
            if (!validate_value(item, *items)) return false;
        }
    }
    return true;
}

bool validate_string(const Json & value, const Json & schema) {
    const std::string text = value.get<std::string>();
    const Json * minimum = member(schema, "minLength");
    const Json * maximum = member(schema, "maxLength");
    const int64_t length = static_cast<int64_t>(text.size());
    if (minimum != nullptr && minimum->is_number() && length < minimum->as_int64()) {
        return false;
    }
    if (maximum != nullptr && maximum->is_number() && length > maximum->as_int64()) {
        return false;
    }
    return true;
}

bool validate_number(const Json & value, const Json & schema) {
    const double number = value.as_double();
    const Json * minimum = member(schema, "minimum");
    const Json * maximum = member(schema, "maximum");
    if (minimum != nullptr && minimum->is_number() && number < minimum->as_double()) {
        return false;
    }
    if (maximum != nullptr && maximum->is_number() && number > maximum->as_double()) {
        return false;
    }
    return true;
}

bool validate_value(const Json & value, const Json & schema) {
    if (!schema.is_object() || schema_is_empty(schema)) return true;

    if (const Json * any_of = member(schema, "anyOf"); any_of && any_of->is_array()) {
        for (const Json & option : any_of->array_items()) {
            if (validate_value(value, option)) return true;
        }
        return false;
    }
    if (const Json * one_of = member(schema, "oneOf"); one_of && one_of->is_array()) {
        int matches = 0;
        for (const Json & option : one_of->array_items()) {
            if (validate_value(value, option)) ++matches;
        }
        return matches == 1;
    }
    if (const Json * enumeration = member(schema, "enum"); enumeration) {
        if (!value_in(value, *enumeration)) return false;
    }
    if (const Json * constant = member(schema, "const"); constant) {
        if (value.dump(0) != constant->dump(0)) return false;
    }

    const std::vector<std::string> types = type_list(schema);
    if (!types.empty()) {
        bool matched = false;
        for (const std::string & type : types) {
            if (type_matches(value, type)) {
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }

    if (value.is_object() && !validate_object(value, schema)) return false;
    if (value.is_array() && !validate_array(value, schema)) return false;
    if (value.is_string() && !validate_string(value, schema)) return false;
    if (value.is_number() && !validate_number(value, schema)) return false;
    return true;
}

class Scanner {
public:
    explicit Scanner(const std::string & text) : text_(text) {}

    size_t position() const { return position_; }
    void set_position(size_t position) { position_ = position; }

    void skip_ws() {
        while (position_ < text_.size()) {
            const char c = text_[position_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++position_;
            } else {
                break;
            }
        }
    }

    Scan scan_value(const Json & schema, size_t & position);

private:
    Scan scan_string(std::string & value, bool & closed);
    Scan scan_number(double & value, bool & closed);
    Scan scan_literal(const char * literal);
    Scan scan_object(const Json & schema);
    Scan scan_array(const Json & schema);
    Scan scan_unknown();
    Scan scan_typed(const std::string & type, const Json & schema);
    bool string_allowed(const std::string & value, bool closed, const Json & schema) const;
    bool key_prefix_allowed(const std::string & value, const Json & schema,
                            const std::set<std::string> & used) const;
    bool has_unused_property(const Json & schema,
                             const std::set<std::string> & used) const;
    bool required_present(const Json & schema,
                          const std::set<std::string> & used) const;

    const std::string & text_;
    size_t position_ = 0;
};

bool Scanner::string_allowed(const std::string & value, bool closed,
                             const Json & schema) const {
    const Json * enumeration = member(schema, "enum");
    const Json * constant = member(schema, "const");
    std::vector<std::string> allowed;
    if (constant != nullptr && constant->is_string()) {
        allowed.push_back(constant->get<std::string>());
    }
    if (enumeration != nullptr && enumeration->is_array()) {
        for (const Json & item : enumeration->array_items()) {
            if (item.is_string()) allowed.push_back(item.get<std::string>());
        }
    }
    if (!allowed.empty()) {
        bool ok = false;
        for (const std::string & candidate : allowed) {
            if (closed ? candidate == value : candidate.compare(0, value.size(), value) == 0) {
                ok = true;
                break;
            }
        }
        if (!ok) return false;
    }
    const Json * maximum = member(schema, "maxLength");
    if (maximum != nullptr && maximum->is_number() &&
        static_cast<int64_t>(value.size()) > maximum->as_int64()) {
        return false;
    }
    return true;
}

bool Scanner::key_prefix_allowed(const std::string & value, const Json & schema,
                                 const std::set<std::string> & used) const {
    const Json * properties = member(schema, "properties");
    const Json * additional = member(schema, "additionalProperties");
    bool additional_allowed = true;
    if (additional != nullptr) {
        if (additional->is_bool()) {
            additional_allowed = additional->get<bool>();
        } else if (additional->is_object()) {
            additional_allowed = true;
        }
    }
    if (properties != nullptr && properties->is_object()) {
        for (const auto & entry : properties->object_items()) {
            if (used.count(entry.first) != 0) continue;
            if (entry.first.compare(0, value.size(), value) == 0) return true;
        }
    } else {
        return true;
    }
    return additional_allowed;
}

bool Scanner::has_unused_property(const Json & schema,
                                  const std::set<std::string> & used) const {
    const Json * properties = member(schema, "properties");
    const Json * additional = member(schema, "additionalProperties");
    if (additional != nullptr) {
        if (additional->is_bool() && additional->get<bool>()) return true;
        if (additional->is_object()) return true;
    }
    if (properties == nullptr || !properties->is_object()) return true;
    for (const auto & entry : properties->object_items()) {
        if (used.count(entry.first) == 0) return true;
    }
    return false;
}

Scan Scanner::scan_string(std::string & value, bool & closed) {
    closed = false;
    if (position_ >= text_.size() || text_[position_] != '"') {
        return position_ >= text_.size() ? Scan::incomplete : Scan::invalid;
    }
    ++position_;
    value.clear();
    while (position_ < text_.size()) {
        const unsigned char c = static_cast<unsigned char>(text_[position_]);
        if (c == '"') {
            ++position_;
            closed = true;
            return Scan::complete;
        }
        if (c == '\\') {
            if (position_ + 1 >= text_.size()) {
                position_ = text_.size();
                return Scan::incomplete;
            }
            const char escape = text_[position_ + 1];
            if (escape == 'u') {
                if (position_ + 6 > text_.size()) {
                    position_ = text_.size();
                    return Scan::incomplete;
                }
                int code = 0;
                for (size_t offset = 2; offset < 6; ++offset) {
                    const char digit = text_[position_ + offset];
                    int value_digit = -1;
                    if (digit >= '0' && digit <= '9') value_digit = digit - '0';
                    else if (digit >= 'a' && digit <= 'f') value_digit = digit - 'a' + 10;
                    else if (digit >= 'A' && digit <= 'F') value_digit = digit - 'A' + 10;
                    if (value_digit < 0) return Scan::invalid;
                    code = code * 16 + value_digit;
                }
                utf8_append(value, static_cast<char32_t>(code));
                position_ += 6;
                continue;
            }
            switch (escape) {
                case '"': value.push_back('"'); break;
                case '\\': value.push_back('\\'); break;
                case '/': value.push_back('/'); break;
                case 'b': value.push_back('\b'); break;
                case 'f': value.push_back('\f'); break;
                case 'n': value.push_back('\n'); break;
                case 'r': value.push_back('\r'); break;
                case 't': value.push_back('\t'); break;
                default: return Scan::invalid;
            }
            position_ += 2;
            continue;
        }
        if (c < 0x20) return Scan::invalid;
        value.push_back(static_cast<char>(c));
        ++position_;
    }
    return Scan::incomplete;
}

Scan Scanner::scan_number(double & value, bool & closed) {
    closed = false;
    const size_t start = position_;
    if (position_ < text_.size() && text_[position_] == '-') ++position_;
    if (position_ >= text_.size()) return Scan::incomplete;
    if (text_[position_] == '0') {
        ++position_;
    } else if (std::isdigit(static_cast<unsigned char>(text_[position_]))) {
        while (position_ < text_.size() &&
               std::isdigit(static_cast<unsigned char>(text_[position_]))) {
            ++position_;
        }
    } else {
        return Scan::invalid;
    }
    if (position_ < text_.size() && text_[position_] == '.') {
        ++position_;
        if (position_ >= text_.size()) return Scan::incomplete;
        if (!std::isdigit(static_cast<unsigned char>(text_[position_]))) return Scan::invalid;
        while (position_ < text_.size() &&
               std::isdigit(static_cast<unsigned char>(text_[position_]))) {
            ++position_;
        }
    }
    if (position_ < text_.size() && (text_[position_] == 'e' || text_[position_] == 'E')) {
        ++position_;
        if (position_ < text_.size() && (text_[position_] == '+' || text_[position_] == '-')) {
            ++position_;
        }
        if (position_ >= text_.size()) return Scan::incomplete;
        if (!std::isdigit(static_cast<unsigned char>(text_[position_]))) return Scan::invalid;
        while (position_ < text_.size() &&
               std::isdigit(static_cast<unsigned char>(text_[position_]))) {
            ++position_;
        }
    }
    closed = position_ < text_.size();
    value = std::strtod(text_.substr(start, position_ - start).c_str(), nullptr);
    return closed ? Scan::complete : Scan::incomplete;
}

Scan Scanner::scan_literal(const char * literal) {
    const size_t length = std::string(literal).size();
    for (size_t offset = 0; offset < length; ++offset) {
        if (position_ + offset >= text_.size()) {
            position_ = text_.size();
            return Scan::incomplete;
        }
        if (text_[position_ + offset] != literal[offset]) return Scan::invalid;
    }
    position_ += length;
    return Scan::complete;
}

bool Scanner::required_present(const Json & schema,
                               const std::set<std::string> & used) const {
    const Json * required = member(schema, "required");
    if (required == nullptr || !required->is_array()) return true;
    for (const Json & key : required->array_items()) {
        if (!key.is_string()) continue;
        if (used.count(key.get<std::string>()) == 0) return false;
    }
    return true;
}

Scan Scanner::scan_object(const Json & schema) {
    if (position_ >= text_.size() || text_[position_] != '{') {
        return position_ >= text_.size() ? Scan::incomplete : Scan::invalid;
    }
    ++position_;
    skip_ws();
    if (position_ >= text_.size()) return Scan::incomplete;
    std::set<std::string> used;
    if (text_[position_] == '}') {
        ++position_;
        return required_present(schema, used) ? Scan::complete : Scan::invalid;
    }
    const Json * properties = member(schema, "properties");
    const Json * additional = member(schema, "additionalProperties");
    for (;;) {
        skip_ws();
        std::string key;
        bool closed = false;
        const Scan key_scan = scan_string(key, closed);
        if (key_scan == Scan::invalid) return Scan::invalid;
        if (key_scan == Scan::incomplete) {
            return key_prefix_allowed(key, schema, used) ? Scan::incomplete : Scan::invalid;
        }
        if (used.count(key) != 0) return Scan::invalid;

        const Json * property_schema = nullptr;
        if (properties != nullptr && properties->is_object()) {
            property_schema = properties->find(key);
        }
        if (property_schema == nullptr && additional != nullptr) {
            if (additional->is_bool() && !additional->get<bool>()) return Scan::invalid;
            if (additional->is_object()) property_schema = additional;
        }
        skip_ws();
        if (position_ >= text_.size()) return Scan::incomplete;
        if (text_[position_] != ':') return Scan::invalid;
        ++position_;
        skip_ws();
        if (position_ >= text_.size()) return Scan::incomplete;
        size_t value_position = position_;
        const Scan value_scan =
            property_schema != nullptr ? scan_value(*property_schema, value_position)
                                       : scan_unknown();
        // scan_value already advanced position_ through the value.
        if (value_scan == Scan::invalid) return Scan::invalid;
        if (value_scan == Scan::incomplete) return Scan::incomplete;
        used.insert(key);
        skip_ws();
        if (position_ >= text_.size()) return Scan::incomplete;
        if (text_[position_] == ',') {
            if (!has_unused_property(schema, used)) return Scan::invalid;
            ++position_;
            skip_ws();
            if (position_ >= text_.size()) return Scan::incomplete;
            continue;
        }
        if (text_[position_] == '}') {
            ++position_;
            return required_present(schema, used) ? Scan::complete : Scan::invalid;
        }
        return Scan::invalid;
    }
}

Scan Scanner::scan_array(const Json & schema) {
    if (position_ >= text_.size() || text_[position_] != '[') {
        return position_ >= text_.size() ? Scan::incomplete : Scan::invalid;
    }
    ++position_;
    skip_ws();
    const Json * items = member(schema, "items");
    const Json * minimum = member(schema, "minItems");
    const Json * maximum = member(schema, "maxItems");
    int64_t count = 0;
    if (position_ >= text_.size()) return Scan::incomplete;
    if (text_[position_] == ']') {
        ++position_;
        if (minimum != nullptr && minimum->is_number() &&
            minimum->as_int64() > 0) {
            return Scan::invalid;
        }
        return Scan::complete;
    }
    for (;;) {
        size_t value_position = position_;
        const Scan value_scan =
            (items != nullptr && items->is_object()) ? scan_value(*items, value_position)
                                                     : scan_unknown();
        if (value_scan == Scan::invalid) return Scan::invalid;
        if (value_scan == Scan::incomplete) return Scan::incomplete;
        ++count;
        if (maximum != nullptr && maximum->is_number() && count > maximum->as_int64()) {
            return Scan::invalid;
        }
        skip_ws();
        if (position_ >= text_.size()) return Scan::incomplete;
        if (text_[position_] == ',') {
            ++position_;
            skip_ws();
            if (position_ >= text_.size()) return Scan::incomplete;
            continue;
        }
        if (text_[position_] == ']') {
            ++position_;
            if (minimum != nullptr && minimum->is_number() &&
                count < minimum->as_int64()) {
                return Scan::invalid;
            }
            return Scan::complete;
        }
        return Scan::invalid;
    }
}

Scan Scanner::scan_unknown() {
    bool complete = false;
    size_t end = 0;
    if (!json_prefix_status(text_.substr(position_), complete, end)) {
        return Scan::invalid;
    }
    if (!complete) {
        position_ = text_.size();
        return Scan::incomplete;
    }
    position_ += end;
    return Scan::complete;
}

Scan Scanner::scan_typed(const std::string & type, const Json & schema) {
    if (type == "string") {
        std::string value;
        bool closed = false;
        const Scan status = scan_string(value, closed);
        if (status == Scan::invalid) return status;
        if (!string_allowed(value, closed, schema)) return Scan::invalid;
        if (closed) {
            const Json * minimum = member(schema, "minLength");
            if (minimum != nullptr && minimum->is_number() &&
                static_cast<int64_t>(value.size()) < minimum->as_int64()) {
                return Scan::invalid;
            }
        }
        return status;
    }
    if (type == "number" || type == "integer") {
        const size_t start = position_;
        double value = 0.0;
        bool closed = false;
        const Scan status = scan_number(value, closed);
        if (status == Scan::invalid) return status;
        const std::string raw = text_.substr(start, position_ - start);
        if (type == "integer" &&
            raw.find_first_of(".eE") != std::string::npos) {
            return Scan::invalid;
        }
        if (closed) {
            const Json * minimum = member(schema, "minimum");
            const Json * maximum = member(schema, "maximum");
            if (minimum != nullptr && minimum->is_number() &&
                value < minimum->as_double()) {
                return Scan::invalid;
            }
            if (maximum != nullptr && maximum->is_number() &&
                value > maximum->as_double()) {
                return Scan::invalid;
            }
        }
        return status;
    }
    if (type == "boolean") {
        if (position_ >= text_.size()) return Scan::incomplete;
        if (text_[position_] == 't') return scan_literal("true");
        if (text_[position_] == 'f') return scan_literal("false");
        return Scan::invalid;
    }
    if (type == "null") return scan_literal("null");
    if (type == "object") return scan_object(schema);
    if (type == "array") return scan_array(schema);
    return scan_unknown();
}

Scan Scanner::scan_value(const Json & schema, size_t & position) {
    position_ = position;

    if (schema.is_object()) {
        if (const Json * any_of = member(schema, "anyOf"); any_of && any_of->is_array()) {
            bool incomplete = false;
            for (const Json & option : any_of->array_items()) {
                Scanner candidate(text_);
                candidate.position_ = position_;
                size_t option_position = position_;
                const Scan status = candidate.scan_value(option, option_position);
                if (status == Scan::complete) {
                    position_ = candidate.position_;
                    position = position_;
                    return Scan::complete;
                }
                if (status == Scan::incomplete) incomplete = true;
            }
            position_ = text_.size();
            position = position_;
            return incomplete ? Scan::incomplete : Scan::invalid;
        }
        if (const Json * one_of = member(schema, "oneOf"); one_of && one_of->is_array()) {
            bool incomplete = false;
            for (const Json & option : one_of->array_items()) {
                Scanner candidate(text_);
                candidate.position_ = position_;
                size_t option_position = position_;
                const Scan status = candidate.scan_value(option, option_position);
                if (status == Scan::complete) {
                    position_ = candidate.position_;
                    position = position_;
                    return Scan::complete;
                }
                if (status == Scan::incomplete) incomplete = true;
            }
            position_ = text_.size();
            position = position_;
            return incomplete ? Scan::incomplete : Scan::invalid;
        }
    }

    std::vector<std::string> types = type_list(schema);
    if (types.empty() && schema.is_object()) {
        if (member(schema, "properties") || member(schema, "required")) {
            types.push_back("object");
        } else if (member(schema, "items")) {
            types.push_back("array");
        } else if (member(schema, "enum") || member(schema, "const")) {
            const Json * enumeration = member(schema, "enum");
            const Json * constant = member(schema, "const");
            bool all_strings = true;
            if (constant != nullptr && constant->is_string()) {
                types.push_back("string");
            } else if (enumeration != nullptr && enumeration->is_array()) {
                for (const Json & item : enumeration->array_items()) {
                    if (!item.is_string()) all_strings = false;
                }
                if (all_strings) types.push_back("string");
            }
        }
    }

    if (types.empty()) {
        const Scan status = scan_unknown();
        position = position_;
        return status;
    }

    bool incomplete = false;
    for (const std::string & type : types) {
        Scanner candidate(text_);
        candidate.position_ = position_;
        size_t candidate_position = position_;
        const Scan status = candidate.scan_typed(type, schema);
        if (status == Scan::complete) {
            position_ = candidate.position_;
            position = position_;
            return Scan::complete;
        }
        if (status == Scan::incomplete) incomplete = true;
    }
    position_ = text_.size();
    position = position_;
    return incomplete ? Scan::incomplete : Scan::invalid;
}

}  // namespace

JsonSchemaGrammar::JsonSchemaGrammar(Json schema) : schema_(std::move(schema)) {}

bool JsonSchemaGrammar::accepts(const std::string & text) const {
    Scanner scanner(text);
    scanner.skip_ws();
    if (scanner.position() >= text.size()) return true;
    size_t position = scanner.position();
    const Scan status = scanner.scan_value(schema_, position);
    if (status == Scan::invalid) return false;
    if (status == Scan::complete) {
        scanner.set_position(position);
        scanner.skip_ws();
        return scanner.position() >= text.size();
    }
    return true;
}

bool JsonSchemaGrammar::complete(const std::string & text) const {
    try {
        const Json value = Json::parse(text);
        return validate_value(value, schema_);
    } catch (const std::exception &) {
        return false;
    }
}

}  // namespace ih
