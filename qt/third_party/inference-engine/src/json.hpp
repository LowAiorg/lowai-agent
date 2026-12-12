#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace ih {

// Small deterministic JSON value. Objects use std::map so keys are always
// sorted, which makes evidence documents and their digests reproducible.
class Json {
public:
    using Array = std::vector<Json>;
    using Object = std::map<std::string, Json>;

    Json();
    Json(std::nullptr_t);
    Json(bool value);
    Json(int value);
    Json(int64_t value);
    Json(uint64_t value);
    Json(double value);
    Json(const char * value);
    Json(std::string value);

    static Json array();
    static Json object();

    bool is_null() const;
    bool is_object() const;
    bool is_array() const;
    bool is_string() const;
    bool is_number() const;
    bool is_bool() const;
    bool is_integer() const;
    // Numeric accessors that accept int64, uint64 and double storage.
    double as_double() const;
    int64_t as_int64() const;

    // Parses a complete JSON document (throws std::runtime_error on error).
    static Json parse(const std::string & text);
    // Parses one value starting at `position` and advances it past the value.
    static Json parse_prefix(const std::string & text, size_t & position);

    Json & operator[](const std::string & key);
    const Json & operator[](const std::string & key) const;
    const Json * find(const std::string & key) const;
    void push_back(Json value);

    template <typename T>
    const T & get() const {
        return std::get<T>(value_);
    }

    const Object & object_items() const;
    Object & object_items();
    const Array & array_items() const;

    std::string dump(int indent = 2) const;
    // Single-line JSON with Python's default separators (", " and ": ").
    std::string dump_spaced() const;
    std::string canonical() const { return dump(0); }

private:
    using Storage =
        std::variant<std::nullptr_t, bool, int64_t, uint64_t, double, std::string, Array, Object>;
    Storage value_;

    void dump_into(std::string & out, int indent, int depth, bool spaced = false) const;
};

Json json_string_array(const std::vector<std::string> & values);
Json json_int_array(const std::vector<int64_t> & values);
Json json_uint_array(const std::vector<uint64_t> & values);
Json json_double_array(const std::vector<float> & values);

template <typename T>
const T & json_get(const Json & value) {
    return value.get<T>();
}

} // namespace ih
