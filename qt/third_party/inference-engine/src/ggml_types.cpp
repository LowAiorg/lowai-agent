#include "ggml_types.hpp"

#include <algorithm>

#include "errors.hpp"

namespace ih {
namespace {

const std::vector<GgmlType> kTypes = {
    {"F32", 0, 1, 4, false},
    {"F16", 1, 1, 2, false},
    {"Q4_0", 2, 32, 18, true},
    {"Q4_1", 3, 32, 20, true},
    {"Q5_0", 6, 32, 22, true},
    {"Q5_1", 7, 32, 24, true},
    {"Q8_0", 8, 32, 34, true},
    {"Q8_1", 9, 32, 40, true},
    {"Q2_K", 10, kQkK, 84, true},
    {"Q3_K", 11, kQkK, 110, true},
    {"Q4_K", 12, kQkK, 144, true},
    {"Q5_K", 13, kQkK, 176, true},
    {"Q6_K", 14, kQkK, 210, true},
    {"Q8_K", 15, kQkK, 292, true},
    {"IQ2_XXS", 16, kQkK, 66, true},
    {"IQ2_XS", 17, kQkK, 74, true},
    {"IQ3_XXS", 18, kQkK, 98, true},
    {"IQ1_S", 19, kQkK, 50, true},
    {"IQ4_NL", 20, 32, 18, true},
    {"IQ3_S", 21, kQkK, 110, true},
    {"IQ2_S", 22, kQkK, 82, true},
    {"IQ4_XS", 23, kQkK, 136, true},
    {"I8", 24, 1, 1, false},
    {"I16", 25, 1, 2, false},
    {"I32", 26, 1, 4, false},
    {"I64", 27, 1, 8, false},
    {"F64", 28, 1, 8, false},
    {"IQ1_M", 29, kQkK, 56, true},
    {"BF16", 30, 1, 2, false},
    {"TQ1_0", 34, kQkK, 54, true},
    {"TQ2_0", 35, kQkK, 66, true},
    {"MXFP4", 39, 32, 17, true},
    {"NVFP4", 40, 64, 36, true},
    {"Q1_0", 41, 128, 18, true},
    {"Q2_0", 42, 64, 18, true},
    {"F8_E4M3", 43, 1, 1, false},
};

} // namespace

const std::vector<GgmlType> & ggml_type_table() { return kTypes; }

const GgmlType & ggml_type_by_id(uint32_t id) {
    for (const auto & type : kTypes) {
        if (type.id == id) {
            return type;
        }
    }
    throw UnsupportedModelError(
        "GGML tensor type id " + std::to_string(id) +
        " is unknown/removed in this engine; refusing to guess its block layout");
}

const GgmlType * ggml_type_by_name(const std::string & name) {
    for (const auto & type : kTypes) {
        if (name == type.name) {
            return &type;
        }
    }
    return nullptr;
}

uint64_t tensor_bytes_for(const GgmlType & type, const std::vector<uint64_t> & shape) {
    if (shape.empty()) {
        throw ModelFormatError("tensor shape is empty");
    }
    const uint64_t first = shape[0];
    if (first % type.block_size != 0) {
        throw ModelFormatError("tensor type " + std::string(type.name) + " requires a multiple of " +
                               std::to_string(type.block_size) + " elements in ne[0], got " +
                               std::to_string(first));
    }
    uint64_t total = (first / type.block_size) * type.type_size;
    for (size_t index = 1; index < shape.size(); ++index) {
        if (shape[index] == 0) {
            throw ModelFormatError("tensor shape contains a zero dimension");
        }
        total *= shape[index];
    }
    return total;
}

std::map<std::string, int64_t> summarize_type_counts(const std::vector<std::string> & type_names) {
    std::map<std::string, int64_t> counts;
    for (const auto & name : type_names) {
        counts[name] += 1;
    }
    return counts;
}

} // namespace ih
