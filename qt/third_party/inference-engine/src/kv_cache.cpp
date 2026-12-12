#include "kv_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "errors.hpp"

namespace ih {

float half_to_float(uint16_t value) {
    const uint32_t sign = (value & 0x8000u) << 16;
    const uint32_t exponent = (value >> 10) & 0x1F;
    uint32_t mantissa = value & 0x3FF;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int shift = 0;
            while ((mantissa & 0x400) == 0) {
                mantissa <<= 1;
                ++shift;
            }
            mantissa &= 0x3FF;
            bits = sign | static_cast<uint32_t>((127 - 15 + 1 - shift) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1F) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    float result = 0.0f;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t float_to_half(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFFu;
    if (exponent <= 0) {
        if (exponent < -10) {
            return static_cast<uint16_t>(sign);
        }
        mantissa |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exponent);
        uint32_t shifted = mantissa >> shift;
        if ((mantissa >> (shift - 1)) & 1u) {
            ++shifted;
        }
        return static_cast<uint16_t>(sign | shifted);
    }
    if (exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t result = sign | (static_cast<uint32_t>(exponent) << 10) | (mantissa >> 13);
    if (mantissa & 0x1000u) {
        ++result;
    }
    return static_cast<uint16_t>(result);
}

namespace {

constexpr int64_t kKvBlock = 32;

void quantize_q8(const float * source, int64_t count, uint8_t * destination) {
    const int64_t blocks = (count + kKvBlock - 1) / kKvBlock;
    for (int64_t block = 0; block < blocks; ++block) {
        const int64_t begin = block * kKvBlock;
        const int64_t end = std::min<int64_t>(count, begin + kKvBlock);
        float max_abs = 0.0f;
        for (int64_t index = begin; index < end; ++index) {
            max_abs = std::max(max_abs, std::fabs(source[index]));
        }
        const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        uint8_t * out = destination + block * 36;
        std::memcpy(out, &scale, sizeof(float));
        for (int64_t offset = 0; offset < kKvBlock; ++offset) {
            int value = 0;
            if (begin + offset < end) {
                const float scaled = source[begin + offset] / scale;
                value = static_cast<int>(std::lround(scaled));
                value = std::max(-127, std::min(127, value));
            }
            out[4 + offset] = static_cast<uint8_t>(static_cast<int8_t>(value));
        }
    }
}

void dequantize_q8(const uint8_t * source, int64_t count, float * destination) {
    const int64_t blocks = (count + kKvBlock - 1) / kKvBlock;
    for (int64_t block = 0; block < blocks; ++block) {
        const int64_t begin = block * kKvBlock;
        const int64_t end = std::min<int64_t>(count, begin + kKvBlock);
        const uint8_t * in = source + block * 36;
        float scale = 1.0f;
        std::memcpy(&scale, in, sizeof(float));
        for (int64_t offset = 0; offset < kKvBlock; ++offset) {
            const int8_t value = static_cast<int8_t>(in[4 + offset]);
            if (begin + offset < end) destination[begin + offset] = scale * value;
        }
    }
}

void quantize_q4(const float * source, int64_t count, uint8_t * destination) {
    const int64_t blocks = (count + kKvBlock - 1) / kKvBlock;
    for (int64_t block = 0; block < blocks; ++block) {
        const int64_t begin = block * kKvBlock;
        const int64_t end = std::min<int64_t>(count, begin + kKvBlock);
        float minimum = source[begin];
        float maximum = source[begin];
        for (int64_t index = begin + 1; index < end; ++index) {
            minimum = std::min(minimum, source[index]);
            maximum = std::max(maximum, source[index]);
        }
        const float scale = maximum > minimum ? (maximum - minimum) / 15.0f : 1.0f;
        uint8_t * out = destination + block * 24;
        std::memcpy(out, &minimum, sizeof(float));
        std::memcpy(out + 4, &scale, sizeof(float));
        for (int64_t offset = 0; offset < kKvBlock; offset += 2) {
            int low = 0;
            int high = 0;
            if (begin + offset < end) {
                low = static_cast<int>(std::lround((source[begin + offset] - minimum) / scale));
                low = std::max(0, std::min(15, low));
            }
            if (begin + offset + 1 < end) {
                high =
                    static_cast<int>(std::lround((source[begin + offset + 1] - minimum) / scale));
                high = std::max(0, std::min(15, high));
            }
            out[8 + offset / 2] = static_cast<uint8_t>(low | (high << 4));
        }
    }
}

void dequantize_q4(const uint8_t * source, int64_t count, float * destination) {
    const int64_t blocks = (count + kKvBlock - 1) / kKvBlock;
    for (int64_t block = 0; block < blocks; ++block) {
        const int64_t begin = block * kKvBlock;
        const int64_t end = std::min<int64_t>(count, begin + kKvBlock);
        const uint8_t * in = source + block * 24;
        float minimum = 0.0f;
        float scale = 1.0f;
        std::memcpy(&minimum, in, sizeof(float));
        std::memcpy(&scale, in + 4, sizeof(float));
        for (int64_t offset = 0; offset < kKvBlock; offset += 2) {
            const uint8_t packed = in[8 + offset / 2];
            if (begin + offset < end) {
                destination[begin + offset] =
                    minimum + static_cast<float>(packed & 0x0F) * scale;
            }
            if (begin + offset + 1 < end) {
                destination[begin + offset + 1] =
                    minimum + static_cast<float>(packed >> 4) * scale;
            }
        }
    }
}

} // namespace

KvType kv_type_from_string(const std::string & dtype) {
    if (dtype == "f32") return KvType::f32;
    if (dtype == "f16") return KvType::f16;
    if (dtype == "q8_0") return KvType::q8_0;
    if (dtype == "q4_0") return KvType::q4_0;
    throw KVError("unknown KV dtype '" + dtype + "'; available: [f32, f16, q8_0, q4_0]");
}

std::string kv_type_name(KvType type) {
    switch (type) {
        case KvType::f32: return "f32";
        case KvType::f16: return "f16";
        case KvType::q8_0: return "q8_0";
        case KvType::q4_0: return "q4_0";
    }
    return "f32";
}

int64_t kv_block_size(KvType type) {
    return type == KvType::q8_0 || type == KvType::q4_0 ? kKvBlock : 1;
}

int64_t kv_block_bytes(KvType type) {
    if (type == KvType::q8_0) return 36;
    if (type == KvType::q4_0) return 24;
    return type == KvType::f16 ? 2 : 4;
}

int64_t kv_dim_bytes(int64_t dim, KvType type) {
    if (type == KvType::q8_0 || type == KvType::q4_0) {
        return ((dim + kKvBlock - 1) / kKvBlock) * kv_block_bytes(type);
    }
    return dim * kv_block_bytes(type);
}

void KVCacheSpec::validate() const {
    if (layer_count <= 0) {
        throw KVError("layer_count must be positive");
    }
    if (static_cast<int64_t>(kv_heads_per_layer.size()) != layer_count) {
        throw KVError("kv_heads_per_layer does not match layer_count");
    }
    for (int64_t heads : kv_heads_per_layer) {
        // LFM2 uses head_count_kv = 0 for its short-convolution layers.
        if (heads < 0) {
            throw KVError("kv_heads_per_layer must be non-negative");
        }
    }
    if (head_dim <= 0) {
        throw KVError("head_dim must be positive");
    }
    if (capacity <= 0) {
        throw KVError("capacity must be positive");
    }
    if (!capacity_per_layer.empty()) {
        if (static_cast<int64_t>(capacity_per_layer.size()) != layer_count) {
            throw KVError("capacity_per_layer does not match layer_count");
        }
        for (int64_t value : capacity_per_layer) {
            if (value <= 0) throw KVError("capacity_per_layer must be positive");
        }
    }
    if (paged) {
        if (block_size <= 0) throw KVError("paged block_size must be positive");
        if (sinks < 0 || recent < 0) throw KVError("sinks/recent must be non-negative");
        if (!paged_per_layer.empty() &&
            static_cast<int64_t>(paged_per_layer.size()) != layer_count) {
            throw KVError("paged_per_layer does not match layer_count");
        }
        for (int64_t layer = 0; layer < layer_count; ++layer) {
            if (layer_paged(layer) && layer_capacity(layer) % block_size != 0) {
                throw KVError("paged capacity must be a multiple of block_size");
            }
        }
    }
    const KvType type = kv_type_from_string(dtype);
    if (type == KvType::f16 && element_bytes != 2) {
        throw KVError("element_bytes must be 2 for f16 KV");
    }
    if (type == KvType::f32 && element_bytes != 4) {
        throw KVError("element_bytes must be 4 for f32 KV");
    }
    if ((type == KvType::q8_0 || type == KvType::q4_0) &&
        element_bytes != 1 && element_bytes != 2 && element_bytes != 4) {
        throw KVError("element_bytes must be positive for quantized KV");
    }
    if (type == KvType::q8_0 || type == KvType::q4_0) {
        for (size_t index = 0; index < kv_heads_per_layer.size(); ++index) {
            if ((kv_heads_per_layer[index] * head_dim) % kKvBlock != 0) {
                throw KVError("quantized KV requires kv_dim to be a multiple of 32");
            }
        }
    }
}

int64_t KVCacheSpec::kv_dim(int64_t layer) const {
    return kv_heads_per_layer[static_cast<size_t>(layer)] * head_dim;
}

int64_t KVCacheSpec::layer_capacity(int64_t layer) const {
    if (capacity_per_layer.empty()) return capacity;
    return capacity_per_layer[static_cast<size_t>(layer)];
}

bool KVCacheSpec::layer_paged(int64_t layer) const {
    if (!paged) return false;
    if (paged_per_layer.empty()) return true;
    return paged_per_layer[static_cast<size_t>(layer)] != 0;
}

uint64_t KVCacheSpec::total_bytes() const {
    const KvType type = kv_type_from_string(dtype);
    uint64_t total = 0;
    for (int64_t layer = 0; layer < layer_count; ++layer) {
        total += 2ull * static_cast<uint64_t>(layer_capacity(layer)) *
                 static_cast<uint64_t>(kv_dim_bytes(kv_dim(layer), type));
    }
    return total;
}

Json KVCacheSpec::describe() const {
    Json out = Json::object();
    out["layer_count"] = layer_count;
    out["kv_heads_per_layer"] = json_int_array(kv_heads_per_layer);
    out["head_dim"] = head_dim;
    out["capacity"] = capacity;
    if (!capacity_per_layer.empty()) {
        out["capacity_per_layer"] = json_int_array(capacity_per_layer);
    }
    if (paged) {
        out["paged"] = true;
        out["block_size"] = block_size;
        out["sinks"] = sinks;
        out["recent"] = recent;
    }
    out["element_bytes"] = element_bytes;
    out["dtype"] = dtype;
    out["total_bytes"] = total_bytes();
    out["layout"] = "layer; position; kv_head; head_dim (K after RoPE)";
    return out;
}

ReferenceKVCache::ReferenceKVCache(KVCacheSpec spec) : spec_(std::move(spec)) {
    spec_.validate();
    layer_length_.assign(static_cast<size_t>(spec_.layer_count), 0);
    const KvType type = kv_type_from_string(spec_.dtype);
    if (type == KvType::q8_0 || type == KvType::q4_0) {
        keys_quant_.resize(static_cast<size_t>(spec_.layer_count));
        values_quant_.resize(static_cast<size_t>(spec_.layer_count));
        for (int64_t layer = 0; layer < spec_.layer_count; ++layer) {
            const size_t size = static_cast<size_t>(
                spec_.layer_capacity(layer) * kv_dim_bytes(spec_.kv_dim(layer), type));
            keys_quant_[static_cast<size_t>(layer)].assign(size, 0);
            values_quant_[static_cast<size_t>(layer)].assign(size, 0);
        }
    } else if (type == KvType::f16) {
        keys_half_.resize(static_cast<size_t>(spec_.layer_count));
        values_half_.resize(static_cast<size_t>(spec_.layer_count));
        for (int64_t layer = 0; layer < spec_.layer_count; ++layer) {
            const size_t size =
                static_cast<size_t>(spec_.layer_capacity(layer) * spec_.kv_dim(layer));
            keys_half_[static_cast<size_t>(layer)].assign(size, 0);
            values_half_[static_cast<size_t>(layer)].assign(size, 0);
        }
    } else {
        keys_.resize(static_cast<size_t>(spec_.layer_count));
        values_.resize(static_cast<size_t>(spec_.layer_count));
        for (int64_t layer = 0; layer < spec_.layer_count; ++layer) {
            const size_t size =
                static_cast<size_t>(spec_.layer_capacity(layer) * spec_.kv_dim(layer));
            keys_[static_cast<size_t>(layer)].assign(size, 0.0f);
            values_[static_cast<size_t>(layer)].assign(size, 0.0f);
        }
    }

    // Keep all storage variants sized by layer so snapshots can index the
    // inactive ones safely (they stay empty when the dtype does not use them).
    keys_.resize(static_cast<size_t>(spec_.layer_count));
    values_.resize(static_cast<size_t>(spec_.layer_count));
    keys_half_.resize(static_cast<size_t>(spec_.layer_count));
    values_half_.resize(static_cast<size_t>(spec_.layer_count));
    keys_quant_.resize(static_cast<size_t>(spec_.layer_count));
    values_quant_.resize(static_cast<size_t>(spec_.layer_count));
    block_tables_.resize(static_cast<size_t>(spec_.layer_count));
    physical_to_logical_.resize(static_cast<size_t>(spec_.layer_count));
    next_sink_block_.assign(static_cast<size_t>(spec_.layer_count), 0);
    recent_counter_.assign(static_cast<size_t>(spec_.layer_count), 0);
    for (int64_t layer = 0; layer < spec_.layer_count; ++layer) {
        if (!spec_.layer_paged(layer)) continue;
        const int64_t physical_blocks = spec_.layer_capacity(layer) / spec_.block_size;
        const int64_t logical_blocks =
            (spec_.capacity + spec_.block_size - 1) / spec_.block_size;
        block_tables_[static_cast<size_t>(layer)].assign(
            static_cast<size_t>(logical_blocks), -1);
        physical_to_logical_[static_cast<size_t>(layer)].assign(
            static_cast<size_t>(physical_blocks), -1);
        if (spec_.sinks == 0 && spec_.recent == 0) {
            for (int64_t block = 0; block < std::min(logical_blocks, physical_blocks);
                 ++block) {
                block_tables_[static_cast<size_t>(layer)][static_cast<size_t>(block)] = block;
                physical_to_logical_[static_cast<size_t>(layer)][static_cast<size_t>(block)] =
                    block;
            }
        }
    }
}

std::vector<uint8_t> ReferenceKVCache::snapshot() const {
    std::vector<uint8_t> out;
    auto append_raw = [&](const void * data, size_t bytes) {
        const uint8_t * ptr = static_cast<const uint8_t *>(data);
        out.insert(out.end(), ptr, ptr + bytes);
    };
    auto append_size = [&](size_t value) {
        append_raw(&value, sizeof(value));
    };
    auto append_floats = [&](const std::vector<float> & values) {
        append_size(values.size());
        if (!values.empty()) append_raw(values.data(), values.size() * sizeof(float));
    };
    auto append_halfs = [&](const std::vector<uint16_t> & values) {
        append_size(values.size());
        if (!values.empty()) append_raw(values.data(), values.size() * sizeof(uint16_t));
    };
    auto append_bytes = [&](const std::vector<uint8_t> & values) {
        append_size(values.size());
        if (!values.empty()) append_raw(values.data(), values.size());
    };
    auto append_ints = [&](const std::vector<int64_t> & values) {
        append_size(values.size());
        if (!values.empty()) append_raw(values.data(), values.size() * sizeof(int64_t));
    };
    append_raw(&length_, sizeof(length_));
    append_size(static_cast<size_t>(spec_.layer_count));
    for (int64_t layer = 0; layer < spec_.layer_count; ++layer) {
        append_raw(&layer_length_[static_cast<size_t>(layer)], sizeof(int64_t));
        append_floats(keys_[static_cast<size_t>(layer)]);
        append_floats(values_[static_cast<size_t>(layer)]);
        append_halfs(keys_half_[static_cast<size_t>(layer)]);
        append_halfs(values_half_[static_cast<size_t>(layer)]);
        append_bytes(keys_quant_[static_cast<size_t>(layer)]);
        append_bytes(values_quant_[static_cast<size_t>(layer)]);
        append_ints(block_tables_[static_cast<size_t>(layer)]);
        append_ints(physical_to_logical_[static_cast<size_t>(layer)]);
    }
    append_ints(next_sink_block_);
    append_ints(recent_counter_);
    return out;
}

void ReferenceKVCache::restore(const std::vector<uint8_t> & state) {
    size_t offset = 0;
    auto read_raw = [&](void * data, size_t bytes) {
        if (offset + bytes > state.size()) {
            throw UnsupportedOperationError("truncated KV snapshot");
        }
        std::memcpy(data, state.data() + offset, bytes);
        offset += bytes;
    };
    auto read_size = [&]() {
        size_t value = 0;
        read_raw(&value, sizeof(value));
        return value;
    };
    auto read_floats = [&](std::vector<float> & values) {
        values.resize(read_size());
        if (!values.empty()) read_raw(values.data(), values.size() * sizeof(float));
    };
    auto read_halfs = [&](std::vector<uint16_t> & values) {
        values.resize(read_size());
        if (!values.empty()) read_raw(values.data(), values.size() * sizeof(uint16_t));
    };
    auto read_bytes = [&](std::vector<uint8_t> & values) {
        values.resize(read_size());
        if (!values.empty()) read_raw(values.data(), values.size());
    };
    auto read_ints = [&](std::vector<int64_t> & values) {
        values.resize(read_size());
        if (!values.empty()) read_raw(values.data(), values.size() * sizeof(int64_t));
    };
    read_raw(&length_, sizeof(length_));
    const size_t layers = read_size();
    if (layers != static_cast<size_t>(spec_.layer_count)) {
        throw UnsupportedOperationError("KV snapshot layer count does not match");
    }
    for (size_t layer = 0; layer < layers; ++layer) {
        read_raw(&layer_length_[layer], sizeof(int64_t));
        read_floats(keys_[layer]);
        read_floats(values_[layer]);
        read_halfs(keys_half_[layer]);
        read_halfs(values_half_[layer]);
        read_bytes(keys_quant_[layer]);
        read_bytes(values_quant_[layer]);
        read_ints(block_tables_[layer]);
        read_ints(physical_to_logical_[layer]);
    }
    read_ints(next_sink_block_);
    read_ints(recent_counter_);
    if (offset != state.size()) {
        throw UnsupportedOperationError("KV snapshot has trailing bytes");
    }
}

bool ReferenceKVCache::truncate_dense(int64_t length) {
    if (length < 0 || length > length_) return false;
    for (int64_t layer = 0; layer < spec_.layer_count; ++layer) {
        if (spec_.layer_paged(layer) || spec_.layer_capacity(layer) != capacity() ||
            layer_length_[layer] < length) return false;
    }
    length_ = length;
    std::fill(layer_length_.begin(), layer_length_.end(), length);
    return true;
}

void ReferenceKVCache::reset() {
    length_ = 0;
    std::fill(layer_length_.begin(), layer_length_.end(), 0);
    std::fill(next_sink_block_.begin(), next_sink_block_.end(), 0);
    std::fill(recent_counter_.begin(), recent_counter_.end(), 0);
    for (int64_t layer = 0; layer < spec_.layer_count; ++layer) {
        if (!spec_.layer_paged(layer)) continue;
        std::fill(block_tables_[static_cast<size_t>(layer)].begin(),
                  block_tables_[static_cast<size_t>(layer)].end(), -1);
        std::fill(physical_to_logical_[static_cast<size_t>(layer)].begin(),
                  physical_to_logical_[static_cast<size_t>(layer)].end(), -1);
        if (spec_.sinks == 0 && spec_.recent == 0) {
            const int64_t physical_blocks = spec_.layer_capacity(layer) / spec_.block_size;
            const int64_t logical_blocks =
                (spec_.capacity + spec_.block_size - 1) / spec_.block_size;
            for (int64_t block = 0; block < std::min(logical_blocks, physical_blocks);
                 ++block) {
                block_tables_[static_cast<size_t>(layer)][static_cast<size_t>(block)] = block;
                physical_to_logical_[static_cast<size_t>(layer)][static_cast<size_t>(block)] =
                    block;
            }
        }
    }
}

void ReferenceKVCache::check_layer(int64_t layer) const {
    if (layer < 0 || layer >= spec_.layer_count) {
        throw KVError("layer " + std::to_string(layer) + " outside [0, " +
                      std::to_string(spec_.layer_count) + ")");
    }
}

int64_t ReferenceKVCache::slot_for(int64_t layer, int64_t position) const {
    check_layer(layer);
    if (position < 0 || position >= spec_.capacity) {
        throw KVError("position " + std::to_string(position) + " outside KV capacity");
    }
    if (spec_.layer_paged(layer)) {
        const int64_t logical = position / spec_.block_size;
        const auto & table = block_tables_[static_cast<size_t>(layer)];
        if (logical < 0 || logical >= static_cast<int64_t>(table.size())) {
            throw KVError("logical block outside the block table");
        }
        const int64_t physical = table[static_cast<size_t>(logical)];
        if (physical < 0) throw KVError("logical block was evicted");
        return physical * spec_.block_size + position % spec_.block_size;
    }
    return position % spec_.layer_capacity(layer);
}

bool ReferenceKVCache::block_mapped(int64_t layer, int64_t logical_block) const {
    check_layer(layer);
    if (!spec_.layer_paged(layer)) {
        return logical_block * spec_.block_size < spec_.layer_capacity(layer);
    }
    const auto & table = block_tables_[static_cast<size_t>(layer)];
    return logical_block >= 0 && logical_block < static_cast<int64_t>(table.size()) &&
           table[static_cast<size_t>(logical_block)] >= 0;
}

void ReferenceKVCache::write(int64_t layer, int64_t position, const std::vector<float> & keys,
                             const std::vector<float> & values) {
    check_layer(layer);
    if (position < 0 || position >= spec_.capacity) {
        throw KVError("position " + std::to_string(position) + " outside KV capacity");
    }
    if (spec_.layer_paged(layer)) {
        const int64_t logical = position / spec_.block_size;
        auto & table = block_tables_[static_cast<size_t>(layer)];
        if (table[static_cast<size_t>(logical)] < 0) {
            const int64_t physical_blocks =
                spec_.layer_capacity(layer) / spec_.block_size;
            const int64_t sink_blocks =
                (spec_.sinks + spec_.block_size - 1) / spec_.block_size;
            int64_t physical = -1;
            if (spec_.sinks > 0 && logical < sink_blocks) {
                physical = next_sink_block_[static_cast<size_t>(layer)]++;
                if (physical >= sink_blocks) {
                    throw KVError("sink block pool exhausted");
                }
            } else if (spec_.recent > 0) {
                const int64_t recent_blocks = physical_blocks - sink_blocks;
                if (recent_blocks <= 0) throw KVError("no recent KV blocks");
                physical =
                    sink_blocks + (recent_counter_[static_cast<size_t>(layer)]++ %
                                   recent_blocks);
                const int64_t old =
                    physical_to_logical_[static_cast<size_t>(layer)]
                                        [static_cast<size_t>(physical)];
                if (old >= 0 && table[static_cast<size_t>(old)] == physical) {
                    table[static_cast<size_t>(old)] = -1;
                }
            } else {
                physical = logical;
                if (physical >= physical_blocks) {
                    throw KVError("paged block outside the physical pool");
                }
            }
            table[static_cast<size_t>(logical)] = physical;
            physical_to_logical_[static_cast<size_t>(layer)]
                                [static_cast<size_t>(physical)] = logical;
        }
    }
    const int64_t storage_position = slot_for(layer, position);
    const size_t dim = static_cast<size_t>(spec_.kv_dim(layer));
    if (keys.size() != dim || values.size() != dim) {
        throw KVError("layer " + std::to_string(layer) + ": expected " +
                      std::to_string(dim) + " K/V values");
    }
    const KvType type = kv_type_from_string(spec_.dtype);
    const size_t offset = static_cast<size_t>(storage_position) * dim;
    if (type == KvType::q8_0 || type == KvType::q4_0) {
        auto & key_buffer = keys_quant_[static_cast<size_t>(layer)];
        auto & value_buffer = values_quant_[static_cast<size_t>(layer)];
        const size_t row_bytes = static_cast<size_t>(kv_dim_bytes(spec_.kv_dim(layer), type));
        const size_t byte_offset = static_cast<size_t>(storage_position) * row_bytes;
        if (type == KvType::q8_0) {
            quantize_q8(keys.data(), dim, key_buffer.data() + byte_offset);
            quantize_q8(values.data(), dim, value_buffer.data() + byte_offset);
        } else {
            quantize_q4(keys.data(), dim, key_buffer.data() + byte_offset);
            quantize_q4(values.data(), dim, value_buffer.data() + byte_offset);
        }
    } else if (type == KvType::f16) {
        auto & key_buffer = keys_half_[static_cast<size_t>(layer)];
        auto & value_buffer = values_half_[static_cast<size_t>(layer)];
        for (size_t index = 0; index < dim; ++index) {
            key_buffer[offset + index] = float_to_half(keys[index]);
            value_buffer[offset + index] = float_to_half(values[index]);
        }
    } else {
        std::copy(keys.begin(), keys.end(), keys_[static_cast<size_t>(layer)].begin() + offset);
        std::copy(values.begin(), values.end(),
                  values_[static_cast<size_t>(layer)].begin() + offset);
    }
    if (position >= layer_length_[static_cast<size_t>(layer)]) {
        layer_length_[static_cast<size_t>(layer)] = position + 1;
    }
    if (position >= length_) {
        length_ = position + 1;
    }
}

void ReferenceKVCache::read(int64_t layer, int64_t position, std::vector<float> & keys,
                            std::vector<float> & values) const {
    check_layer(layer);
    const int64_t capacity = spec_.layer_capacity(layer);
    const int64_t written = layer_length_[static_cast<size_t>(layer)];
    if (position < 0 || position >= written) {
        throw KVError("position is outside the written KV range");
    }
    if (!spec_.layer_paged(layer) && position < written - capacity) {
        throw KVError("position is not in the live KV window [" +
                      std::to_string(std::max<int64_t>(0, written - capacity)) + ", " +
                      std::to_string(written) + ")");
    }
    const int64_t storage_position = slot_for(layer, position);
    const KvType type = kv_type_from_string(spec_.dtype);
    const size_t dim = static_cast<size_t>(spec_.kv_dim(layer));
    const size_t offset = static_cast<size_t>(storage_position) * dim;
    if (type == KvType::q8_0 || type == KvType::q4_0) {
        const auto & key_buffer = keys_quant_[static_cast<size_t>(layer)];
        const auto & value_buffer = values_quant_[static_cast<size_t>(layer)];
        const size_t row_bytes = static_cast<size_t>(kv_dim_bytes(spec_.kv_dim(layer), type));
        const size_t byte_offset = static_cast<size_t>(storage_position) * row_bytes;
        keys.resize(dim);
        values.resize(dim);
        if (type == KvType::q8_0) {
            dequantize_q8(key_buffer.data() + byte_offset, dim, keys.data());
            dequantize_q8(value_buffer.data() + byte_offset, dim, values.data());
        } else {
            dequantize_q4(key_buffer.data() + byte_offset, dim, keys.data());
            dequantize_q4(value_buffer.data() + byte_offset, dim, values.data());
        }
    } else if (type == KvType::f16) {
        const auto & key_buffer = keys_half_[static_cast<size_t>(layer)];
        const auto & value_buffer = values_half_[static_cast<size_t>(layer)];
        keys.resize(dim);
        values.resize(dim);
        for (size_t index = 0; index < dim; ++index) {
            keys[index] = half_to_float(key_buffer[offset + index]);
            values[index] = half_to_float(value_buffer[offset + index]);
        }
    } else {
        keys.assign(keys_[static_cast<size_t>(layer)].begin() + offset,
                    keys_[static_cast<size_t>(layer)].begin() + offset + dim);
        values.assign(values_[static_cast<size_t>(layer)].begin() + offset,
                      values_[static_cast<size_t>(layer)].begin() + offset + dim);
    }
}

void ReferenceKVCache::read_range(int64_t layer, int64_t end_position, std::vector<float> & keys,
                                  std::vector<float> & values) const {
    check_layer(layer);
    const int64_t written = layer_length_[static_cast<size_t>(layer)];
    if (end_position < 0 || end_position > written) {
        throw KVError("end_position outside the written KV range");
    }
    if (end_position == 0) {
        keys.clear();
        values.clear();
        return;
    }
    const int64_t capacity = spec_.layer_capacity(layer);
    const int64_t first = std::max<int64_t>(0, end_position - capacity);
    read_window(layer, first, end_position - 1, keys, values);
}

void ReferenceKVCache::read_window(int64_t layer, int64_t first_position,
                                   int64_t last_position, std::vector<float> & keys,
                                   std::vector<float> & values) const {
    check_layer(layer);
    const int64_t capacity = spec_.layer_capacity(layer);
    const int64_t written = layer_length_[static_cast<size_t>(layer)];
    if (first_position < 0 || last_position < first_position || last_position >= written) {
        throw KVError("invalid KV window [" + std::to_string(first_position) + ", " +
                      std::to_string(last_position) + ")");
    }
    if (!spec_.layer_paged(layer) && first_position < written - capacity) {
        throw KVError("KV window starts before the live range (layer " +
                      std::to_string(layer) + ", first " + std::to_string(first_position) +
                      ", last " + std::to_string(last_position) + ", length " +
                      std::to_string(written) + ", capacity " +
                      std::to_string(capacity) + ")");
    }
    const size_t dim = static_cast<size_t>(spec_.kv_dim(layer));
    const size_t rows = static_cast<size_t>(last_position - first_position + 1);
    keys.resize(rows * dim);
    values.resize(rows * dim);
    const KvType type = kv_type_from_string(spec_.dtype);
    const size_t row_bytes = static_cast<size_t>(kv_dim_bytes(spec_.kv_dim(layer), type));
    for (int64_t position = first_position; position <= last_position; ++position) {
        const int64_t storage = slot_for(layer, position);
        const size_t destination = static_cast<size_t>(position - first_position) * dim;
        if (type == KvType::q8_0 || type == KvType::q4_0) {
            const auto & key_quant = keys_quant_[static_cast<size_t>(layer)];
            const auto & value_quant = values_quant_[static_cast<size_t>(layer)];
            const size_t offset = static_cast<size_t>(storage) * row_bytes;
            if (type == KvType::q8_0) {
                dequantize_q8(key_quant.data() + offset, static_cast<int64_t>(dim),
                              keys.data() + destination);
                dequantize_q8(value_quant.data() + offset, static_cast<int64_t>(dim),
                              values.data() + destination);
            } else {
                dequantize_q4(key_quant.data() + offset, static_cast<int64_t>(dim),
                              keys.data() + destination);
                dequantize_q4(value_quant.data() + offset, static_cast<int64_t>(dim),
                              values.data() + destination);
            }
        } else if (type == KvType::f16) {
            const size_t offset = static_cast<size_t>(storage) * dim;
            const auto & key_buffer = keys_half_[static_cast<size_t>(layer)];
            const auto & value_buffer = values_half_[static_cast<size_t>(layer)];
            for (size_t index = 0; index < dim; ++index) {
                keys[destination + index] = half_to_float(key_buffer[offset + index]);
                values[destination + index] = half_to_float(value_buffer[offset + index]);
            }
        } else {
            const size_t offset = static_cast<size_t>(storage) * dim;
            const auto & key_buffer = keys_[static_cast<size_t>(layer)];
            const auto & value_buffer = values_[static_cast<size_t>(layer)];
            std::copy(key_buffer.begin() + static_cast<std::ptrdiff_t>(offset),
                      key_buffer.begin() + static_cast<std::ptrdiff_t>(offset + dim),
                      keys.begin() + static_cast<std::ptrdiff_t>(destination));
            std::copy(value_buffer.begin() + static_cast<std::ptrdiff_t>(offset),
                      value_buffer.begin() + static_cast<std::ptrdiff_t>(offset + dim),
                      values.begin() + static_cast<std::ptrdiff_t>(destination));
        }
    }
}

bool ReferenceKVCache::read_block(int64_t layer, int64_t logical_block,
                                  std::vector<float> & keys,
                                  std::vector<float> & values) const {
    check_layer(layer);
    if (!spec_.layer_paged(layer)) {
        const int64_t first = logical_block * spec_.block_size;
        const int64_t last = std::min<int64_t>(
            spec_.capacity - 1, first + spec_.block_size - 1);
        if (first >= spec_.capacity) return false;
        read_window(layer, first, last, keys, values);
        return true;
    }
    if (!block_mapped(layer, logical_block)) return false;
    const int64_t physical =
        block_tables_[static_cast<size_t>(layer)][static_cast<size_t>(logical_block)];
    const int64_t slot = physical * spec_.block_size;
    const size_t dim = static_cast<size_t>(spec_.kv_dim(layer));
    const size_t count = static_cast<size_t>(spec_.block_size);
    keys.resize(count * dim);
    values.resize(count * dim);
    const KvType type = kv_type_from_string(spec_.dtype);
    if (type == KvType::q8_0 || type == KvType::q4_0) {
        const auto & key_buffer = keys_quant_[static_cast<size_t>(layer)];
        const auto & value_buffer = values_quant_[static_cast<size_t>(layer)];
        const size_t row_bytes = static_cast<size_t>(kv_dim_bytes(spec_.kv_dim(layer), type));
        const size_t offset = static_cast<size_t>(slot) * row_bytes;
        if (type == KvType::q8_0) {
            dequantize_q8(key_buffer.data() + offset,
                          static_cast<int64_t>(count * dim), keys.data());
            dequantize_q8(value_buffer.data() + offset,
                          static_cast<int64_t>(count * dim), values.data());
        } else {
            dequantize_q4(key_buffer.data() + offset,
                          static_cast<int64_t>(count * dim), keys.data());
            dequantize_q4(value_buffer.data() + offset,
                          static_cast<int64_t>(count * dim), values.data());
        }
    } else if (type == KvType::f16) {
        const auto & key_buffer = keys_half_[static_cast<size_t>(layer)];
        const auto & value_buffer = values_half_[static_cast<size_t>(layer)];
        const size_t offset = static_cast<size_t>(slot) * dim;
        for (size_t index = 0; index < count * dim; ++index) {
            keys[index] = half_to_float(key_buffer[offset + index]);
            values[index] = half_to_float(value_buffer[offset + index]);
        }
    } else {
        const auto & key_buffer = keys_[static_cast<size_t>(layer)];
        const auto & value_buffer = values_[static_cast<size_t>(layer)];
        const size_t offset = static_cast<size_t>(slot) * dim;
        std::copy(key_buffer.begin() + static_cast<std::ptrdiff_t>(offset),
                  key_buffer.begin() + static_cast<std::ptrdiff_t>(offset + count * dim),
                  keys.begin());
        std::copy(value_buffer.begin() + static_cast<std::ptrdiff_t>(offset),
                  value_buffer.begin() + static_cast<std::ptrdiff_t>(offset + count * dim),
                  values.begin());
    }
    return true;
}

uint64_t ReferenceKVCache::memory_bytes() const {
    uint64_t total = 0;
    const KvType type = kv_type_from_string(spec_.dtype);
    if (type == KvType::q8_0 || type == KvType::q4_0) {
        for (const auto & buffer : keys_quant_) total += buffer.size();
        for (const auto & buffer : values_quant_) total += buffer.size();
    } else if (type == KvType::f16) {
        for (const auto & buffer : keys_half_) total += buffer.size() * sizeof(uint16_t);
        for (const auto & buffer : values_half_) total += buffer.size() * sizeof(uint16_t);
    } else {
        for (const auto & buffer : keys_) total += buffer.size() * sizeof(float);
        for (const auto & buffer : values_) total += buffer.size() * sizeof(float);
    }
    return total;
}

const std::vector<float> & ReferenceKVCache::layer_keys(int64_t layer) const {
    check_layer(layer);
    if (spec_.layer_paged(layer)) {
        throw KVError("layer_keys is not available for paged KV; use read_block/read_window");
    }
    const KvType type = kv_type_from_string(spec_.dtype);
    if (type == KvType::q8_0 || type == KvType::q4_0) {
        const auto & source = keys_quant_[static_cast<size_t>(layer)];
        const int64_t dim = spec_.kv_dim(layer);
        layer_keys_cache_.resize(static_cast<size_t>(spec_.capacity * dim));
        if (type == KvType::q8_0) {
            dequantize_q8(source.data(), static_cast<int64_t>(layer_keys_cache_.size()),
                          layer_keys_cache_.data());
        } else {
            dequantize_q4(source.data(), static_cast<int64_t>(layer_keys_cache_.size()),
                          layer_keys_cache_.data());
        }
        return layer_keys_cache_;
    }
    if (type == KvType::f16) {
        const auto & source = keys_half_[static_cast<size_t>(layer)];
        layer_keys_cache_.resize(source.size());
        for (size_t index = 0; index < source.size(); ++index) {
            layer_keys_cache_[index] = half_to_float(source[index]);
        }
        return layer_keys_cache_;
    }
    return keys_[static_cast<size_t>(layer)];
}

const std::vector<float> & ReferenceKVCache::layer_values(int64_t layer) const {
    check_layer(layer);
    if (spec_.layer_paged(layer)) {
        throw KVError("layer_values is not available for paged KV; use read_block/read_window");
    }
    const KvType type = kv_type_from_string(spec_.dtype);
    if (type == KvType::q8_0 || type == KvType::q4_0) {
        const auto & source = values_quant_[static_cast<size_t>(layer)];
        const int64_t dim = spec_.kv_dim(layer);
        layer_values_cache_.resize(static_cast<size_t>(spec_.capacity * dim));
        if (type == KvType::q8_0) {
            dequantize_q8(source.data(), static_cast<int64_t>(layer_values_cache_.size()),
                          layer_values_cache_.data());
        } else {
            dequantize_q4(source.data(), static_cast<int64_t>(layer_values_cache_.size()),
                          layer_values_cache_.data());
        }
        return layer_values_cache_;
    }
    if (type == KvType::f16) {
        const auto & source = values_half_[static_cast<size_t>(layer)];
        layer_values_cache_.resize(source.size());
        for (size_t index = 0; index < source.size(); ++index) {
            layer_values_cache_[index] = half_to_float(source[index]);
        }
        return layer_values_cache_;
    }
    return values_[static_cast<size_t>(layer)];
}

} // namespace ih
