#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "json.hpp"

namespace ih {

float half_to_float(uint16_t value);
uint16_t float_to_half(float value);

enum class KvType { f32, f16, q8_0, q4_0 };

KvType kv_type_from_string(const std::string & dtype);
std::string kv_type_name(KvType type);
int64_t kv_block_size(KvType type);
int64_t kv_block_bytes(KvType type);
int64_t kv_dim_bytes(int64_t dim, KvType type);

struct KVCacheSpec {
    int64_t layer_count = 0;
    std::vector<int64_t> kv_heads_per_layer;
    int64_t head_dim = 0;
    int64_t capacity = 0;
    // Optional per-layer capacity for sliding-window layers. Empty means all
    // layers use `capacity`.
    std::vector<int64_t> capacity_per_layer;
    int64_t element_bytes = 2;
    std::string dtype = "f16";
    // Paged KV: logical positions map through a per-layer block table. When
    // sinks/recent are non-zero, old non-sink blocks are reused.
    bool paged = false;
    int64_t block_size = 256;
    int64_t sinks = 0;
    int64_t recent = 0;
    std::vector<uint8_t> paged_per_layer;

    void validate() const;
    int64_t kv_dim(int64_t layer) const;
    int64_t layer_capacity(int64_t layer) const;
    bool layer_paged(int64_t layer) const;
    uint64_t total_bytes() const;
    Json describe() const;
};

// Dense reference KV cache. Keys are stored after RoPE; values are stored
// directly. Layout is [position][kv_head][head_dim] per layer.
class ReferenceKVCache {
public:
    explicit ReferenceKVCache(KVCacheSpec spec);

    int64_t length() const { return length_; }
    int64_t capacity() const { return spec_.capacity; }
    const KVCacheSpec & spec() const { return spec_; }

    void reset();
    bool truncate_dense(int64_t length);
    void write(int64_t layer, int64_t position, const std::vector<float> & keys,
               const std::vector<float> & values);
    void read(int64_t layer, int64_t position, std::vector<float> & keys,
              std::vector<float> & values) const;
    void read_range(int64_t layer, int64_t end_position, std::vector<float> & keys,
                    std::vector<float> & values) const;
    // Reads absolute positions [first_position, last_position] preserving
    // order. SWA layers use a ring buffer, so this is the safe read path.
    void read_window(int64_t layer, int64_t first_position, int64_t last_position,
                     std::vector<float> & keys, std::vector<float> & values) const;
    bool block_mapped(int64_t layer, int64_t logical_block) const;
    bool read_block(int64_t layer, int64_t logical_block, std::vector<float> & keys,
                    std::vector<float> & values) const;
    int64_t slot_for(int64_t layer, int64_t position) const;
    const std::vector<float> & layer_keys(int64_t layer) const;
    const std::vector<float> & layer_values(int64_t layer) const;
    uint64_t memory_bytes() const;
    // Session snapshot of the cache contents (not the immutable spec).
    std::vector<uint8_t> snapshot() const;
    void restore(const std::vector<uint8_t> & state);

private:
    KVCacheSpec spec_;
    std::vector<std::vector<float>> keys_;
    std::vector<std::vector<float>> values_;
    // f16 storage for the compact path. Only one pair of matrices is live,
    // selected by spec_.dtype.
    std::vector<std::vector<uint16_t>> keys_half_;
    std::vector<std::vector<uint16_t>> values_half_;
    // q8_0/q4_0 block storage: [capacity][ceil(kv_dim / 32) * block_bytes].
    std::vector<std::vector<uint8_t>> keys_quant_;
    std::vector<std::vector<uint8_t>> values_quant_;
    mutable std::vector<float> layer_keys_cache_;
    mutable std::vector<float> layer_values_cache_;
    int64_t length_ = 0;
    std::vector<int64_t> layer_length_;
    std::vector<std::vector<int64_t>> block_tables_;
    std::vector<std::vector<int64_t>> physical_to_logical_;
    std::vector<int64_t> next_sink_block_;
    std::vector<int64_t> recent_counter_;

    void check_layer(int64_t layer) const;
};

} // namespace ih
