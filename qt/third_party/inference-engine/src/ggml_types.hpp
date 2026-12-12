#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace ih {

constexpr uint32_t kQkK = 256;

struct GgmlType {
    const char * name;
    uint32_t id;
    uint32_t block_size;
    uint32_t type_size;
    bool quantized;

    double bits_per_weight() const {
        return 8.0 * static_cast<double>(type_size) / static_cast<double>(block_size);
    }
};

const GgmlType & ggml_type_by_id(uint32_t id);
const GgmlType * ggml_type_by_name(const std::string & name);
const std::vector<GgmlType> & ggml_type_table();

// Bytes of a tensor whose GGUF shape is stored ne[0] first. Only ne[0] must be
// divisible by the block size; the remaining dimensions are row counts.
uint64_t tensor_bytes_for(const GgmlType & type, const std::vector<uint64_t> & shape);

std::map<std::string, int64_t> summarize_type_counts(
    const std::vector<std::string> & type_names);

} // namespace ih
