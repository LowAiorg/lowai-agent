#include "dequant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "errors.hpp"
#include "ggml_types.hpp"
#include "kv_cache.hpp"

namespace ih {
namespace {

inline uint16_t read_u16(const uint8_t * data) {
    return static_cast<uint16_t>(data[0] | (data[1] << 8));
}

inline int8_t read_i8(const uint8_t * data) { return static_cast<int8_t>(data[0]); }

void decode_q4_0(const std::vector<uint8_t> & data, std::vector<float> & output) {
    constexpr size_t kBlock = 18;
    for (size_t base = 0; base + kBlock <= data.size(); base += kBlock) {
        const float d = half_to_float(read_u16(data.data() + base));
        for (int index = 0; index < 16; ++index) {
            const uint8_t byte = data[base + 2 + static_cast<size_t>(index)];
            output.push_back(d * static_cast<float>((byte & 0x0F) - 8));
        }
        for (int index = 0; index < 16; ++index) {
            const uint8_t byte = data[base + 2 + static_cast<size_t>(index)];
            output.push_back(d * static_cast<float>((byte >> 4) - 8));
        }
    }
}

void decode_q4_1(const std::vector<uint8_t> & data, std::vector<float> & output) {
    constexpr size_t kBlock = 20;
    for (size_t base = 0; base + kBlock <= data.size(); base += kBlock) {
        const float d = half_to_float(read_u16(data.data() + base));
        const float m = half_to_float(read_u16(data.data() + base + 2));
        for (int index = 0; index < 16; ++index) {
            const uint8_t byte = data[base + 4 + static_cast<size_t>(index)];
            output.push_back(d * static_cast<float>(byte & 0x0F) + m);
        }
        for (int index = 0; index < 16; ++index) {
            const uint8_t byte = data[base + 4 + static_cast<size_t>(index)];
            output.push_back(d * static_cast<float>(byte >> 4) + m);
        }
    }
}

void decode_q5_0(const std::vector<uint8_t> & data, std::vector<float> & output) {
    constexpr size_t kBlock = 22;
    for (size_t base = 0; base + kBlock <= data.size(); base += kBlock) {
        const float d = half_to_float(read_u16(data.data() + base));
        const uint32_t high = static_cast<uint32_t>(data[base + 2]) |
                              (static_cast<uint32_t>(data[base + 3]) << 8) |
                              (static_cast<uint32_t>(data[base + 4]) << 16) |
                              (static_cast<uint32_t>(data[base + 5]) << 24);
        for (int index = 0; index < 16; ++index) {
            const uint8_t byte = data[base + 6 + static_cast<size_t>(index)];
            const int value = (byte & 0x0F) | (((high >> index) & 1u) << 4);
            output.push_back(d * static_cast<float>(value - 16));
        }
        for (int index = 0; index < 16; ++index) {
            const uint8_t byte = data[base + 6 + static_cast<size_t>(index)];
            const int value = (byte >> 4) | (((high >> (index + 16)) & 1u) << 4);
            output.push_back(d * static_cast<float>(value - 16));
        }
    }
}

void decode_q5_1(const std::vector<uint8_t> & data, std::vector<float> & output) {
    constexpr size_t kBlock = 24;
    for (size_t base = 0; base + kBlock <= data.size(); base += kBlock) {
        const float d = half_to_float(read_u16(data.data() + base));
        const float m = half_to_float(read_u16(data.data() + base + 2));
        const uint32_t high = static_cast<uint32_t>(data[base + 4]) |
                              (static_cast<uint32_t>(data[base + 5]) << 8) |
                              (static_cast<uint32_t>(data[base + 6]) << 16) |
                              (static_cast<uint32_t>(data[base + 7]) << 24);
        for (int index = 0; index < 16; ++index) {
            const uint8_t byte = data[base + 8 + static_cast<size_t>(index)];
            const int value = (byte & 0x0F) | (((high >> index) & 1u) << 4);
            output.push_back(d * static_cast<float>(value) + m);
        }
        for (int index = 0; index < 16; ++index) {
            const uint8_t byte = data[base + 8 + static_cast<size_t>(index)];
            const int value = (byte >> 4) | (((high >> (index + 16)) & 1u) << 4);
            output.push_back(d * static_cast<float>(value) + m);
        }
    }
}

void decode_q8_0(const std::vector<uint8_t> & data, std::vector<float> & output) {
    constexpr size_t kBlock = 34;
    for (size_t base = 0; base + kBlock <= data.size(); base += kBlock) {
        const float d = half_to_float(read_u16(data.data() + base));
        for (int index = 0; index < 32; ++index) {
            output.push_back(d * static_cast<float>(read_i8(data.data() + base + 2 + index)));
        }
    }
}

void q4_k_scales(const uint8_t * scales, float * sc, float * mn) {
    for (int index = 0; index < 4; ++index) {
        sc[index] = static_cast<float>(scales[index] & 0x3F);
        mn[index] = static_cast<float>(scales[4 + index] & 0x3F);
        sc[index + 4] = static_cast<float>((scales[8 + index] & 0x0F) |
                                           ((scales[index] >> 2) & 0x30));
        mn[index + 4] = static_cast<float>((scales[8 + index] >> 4) |
                                           ((scales[4 + index] >> 2) & 0x30));
    }
}

void decode_q4_k(const std::vector<uint8_t> & data, std::vector<float> & output) {
    constexpr size_t kBlock = 144;
    for (size_t base = 0; base + kBlock <= data.size(); base += kBlock) {
        const float d = half_to_float(read_u16(data.data() + base));
        const float dmin = half_to_float(read_u16(data.data() + base + 2));
        float sc[8];
        float mn[8];
        q4_k_scales(data.data() + base + 4, sc, mn);
        const uint8_t * qs = data.data() + base + 16;
        for (int sub = 0; sub < 8; ++sub) {
            const float scale = d * sc[sub];
            const float minv = dmin * mn[sub];
            const uint8_t * q = qs + (sub >> 1) * 32;
            for (int index = 0; index < 32; ++index) {
                const int value = (sub & 1) ? (q[index] >> 4) : (q[index] & 0x0F);
                output.push_back(scale * static_cast<float>(value) - minv);
            }
        }
    }
}

void decode_q5_k(const std::vector<uint8_t> & data, std::vector<float> & output) {
    constexpr size_t kBlock = 176;
    for (size_t base = 0; base + kBlock <= data.size(); base += kBlock) {
        const float d = half_to_float(read_u16(data.data() + base));
        const float dmin = half_to_float(read_u16(data.data() + base + 2));
        float sc[8];
        float mn[8];
        q4_k_scales(data.data() + base + 4, sc, mn);
        const uint8_t * qh = data.data() + base + 16;
        const uint8_t * qs = data.data() + base + 48;
        for (int sub = 0; sub < 8; ++sub) {
            const float scale = d * sc[sub];
            const float minv = dmin * mn[sub];
            const uint8_t * q = qs + (sub >> 1) * 32;
            for (int index = 0; index < 32; ++index) {
                const int low = (sub & 1) ? (q[index] >> 4) : (q[index] & 0x0F);
                const int high = (qh[index] >> sub) & 1;
                output.push_back(scale * static_cast<float>(low | (high << 4)) - minv);
            }
        }
    }
}

void decode_q6_k(const std::vector<uint8_t> & data, std::vector<float> & output) {
    constexpr size_t kBlock = 210;
    for (size_t base = 0; base + kBlock <= data.size(); base += kBlock) {
        const uint8_t * ql = data.data() + base;
        const uint8_t * qh = data.data() + base + 128;
        const int8_t * scales = reinterpret_cast<const int8_t *>(data.data() + base + 192);
        const float d = half_to_float(read_u16(data.data() + base + 208));
        for (int sub = 0; sub < 8; ++sub) {
            for (int index = 0; index < 32; ++index) {
                const int ql_index = (sub >> 2) * 64 + (sub & 1) * 32 + index;
                const int low = (sub & 2) ? ((ql[ql_index] >> 4) & 0x0F)
                                          : (ql[ql_index] & 0x0F);
                const int qh_index = (sub >> 2) * 32 + index;
                const int high = (qh[qh_index] >> ((sub & 3) * 2)) & 0x03;
                const int value = (low | (high << 4)) - 32;
                const int group = (sub * 32 + index) >> 4;
                output.push_back(d * static_cast<float>(scales[group]) *
                                 static_cast<float>(value));
            }
        }
    }
}

void decode_q3_k(const std::vector<uint8_t> & data, std::vector<float> & output) {
    constexpr size_t kBlock = 110;
    constexpr uint32_t kMask1 = 0x03030303;
    constexpr uint32_t kMask2 = 0x0f0f0f0f;
    for (size_t base = 0; base + kBlock <= data.size(); base += kBlock) {
        const uint8_t * hm = data.data() + base;
        const uint8_t * q = data.data() + base + 32;
        uint32_t aux[4] = {0, 0, 0, 0};
        std::memcpy(aux, data.data() + base + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kMask2) | (((tmp >> 4) & kMask1) << 4);
        aux[3] = ((aux[1] >> 4) & kMask2) | (((tmp >> 6) & kMask1) << 4);
        aux[0] = (aux[0] & kMask2) | (((tmp >> 0) & kMask1) << 4);
        aux[1] = (aux[1] & kMask2) | (((tmp >> 2) & kMask1) << 4);
        const int8_t * scales = reinterpret_cast<const int8_t *>(aux);
        const float d = half_to_float(read_u16(data.data() + base + 108));
        uint8_t m = 1;
        int is = 0;
        for (int half = 0; half < 256; half += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl0 = d * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int value = static_cast<int>((q[l] >> shift) & 0x03) -
                                      ((hm[l] & m) ? 0 : 4);
                    output.push_back(dl0 * static_cast<float>(value));
                }
                const float dl1 = d * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int value = static_cast<int>((q[l + 16] >> shift) & 0x03) -
                                      ((hm[l + 16] & m) ? 0 : 4);
                    output.push_back(dl1 * static_cast<float>(value));
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

void decode_f32(const std::vector<uint8_t> & data, std::vector<float> & output) {
    for (size_t offset = 0; offset + 4 <= data.size(); offset += 4) {
        uint32_t bits = static_cast<uint32_t>(data[offset]) |
                        (static_cast<uint32_t>(data[offset + 1]) << 8) |
                        (static_cast<uint32_t>(data[offset + 2]) << 16) |
                        (static_cast<uint32_t>(data[offset + 3]) << 24);
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        output.push_back(value);
    }
}

void decode_f16(const std::vector<uint8_t> & data, std::vector<float> & output) {
    for (size_t offset = 0; offset + 2 <= data.size(); offset += 2) {
        output.push_back(half_to_float(read_u16(data.data() + offset)));
    }
}

void decode_bf16(const std::vector<uint8_t> & data, std::vector<float> & output) {
    for (size_t offset = 0; offset + 2 <= data.size(); offset += 2) {
        const uint32_t bits = static_cast<uint32_t>(read_u16(data.data() + offset)) << 16;
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        output.push_back(value);
    }
}

void decode_f64(const std::vector<uint8_t> & data, std::vector<float> & output) {
    for (size_t offset = 0; offset + 8 <= data.size(); offset += 8) {
        uint64_t bits = 0;
        for (int index = 0; index < 8; ++index) {
            bits |= static_cast<uint64_t>(data[offset + static_cast<size_t>(index)])
                    << (index * 8);
        }
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof(value));
        output.push_back(static_cast<float>(value));
    }
}

} // namespace

std::vector<float> dequantize_tensor(const std::vector<uint8_t> & data,
                                     const std::string & type_name,
                                     const std::vector<uint64_t> & gguf_shape) {
    if (gguf_shape.empty()) {
        throw ModelFormatError("tensor shape is empty");
    }
    uint64_t elements = 1;
    for (uint64_t dim : gguf_shape) {
        elements *= dim;
    }
    std::vector<float> values;
    values.reserve(static_cast<size_t>(elements));

    if (type_name == "F32") {
        if (data.size() != elements * 4) {
            throw UnsupportedModelError("F32 tensor byte size does not match its shape");
        }
        decode_f32(data, values);
    } else if (type_name == "F16") {
        if (data.size() != elements * 2) {
            throw UnsupportedModelError("F16 tensor byte size does not match its shape");
        }
        decode_f16(data, values);
    } else if (type_name == "BF16") {
        if (data.size() != elements * 2) {
            throw UnsupportedModelError("BF16 tensor byte size does not match its shape");
        }
        decode_bf16(data, values);
    } else if (type_name == "F64") {
        if (data.size() != elements * 8) {
            throw UnsupportedModelError("F64 tensor byte size does not match its shape");
        }
        decode_f64(data, values);
    } else {
        const GgmlType * type = ggml_type_by_name(type_name);
        if (type == nullptr || !type->quantized) {
            throw UnsupportedOperationError("CPU reference dequantization does not implement '" +
                                            type_name + "'");
        }
        if (elements % type->block_size != 0) {
            throw UnsupportedModelError(type_name + " tensor with " + std::to_string(elements) +
                                        " elements is not a multiple of " +
                                        std::to_string(type->block_size));
        }
        const uint64_t expected = elements / type->block_size * type->type_size;
        if (data.size() != expected) {
            throw UnsupportedModelError(type_name + " tensor has " + std::to_string(data.size()) +
                                        " bytes, expected " + std::to_string(expected));
        }
        if (type_name == "Q4_0") {
            decode_q4_0(data, values);
        } else if (type_name == "Q4_1") {
            decode_q4_1(data, values);
        } else if (type_name == "Q5_0") {
            decode_q5_0(data, values);
        } else if (type_name == "Q5_1") {
            decode_q5_1(data, values);
        } else if (type_name == "Q8_0") {
            decode_q8_0(data, values);
        } else if (type_name == "Q3_K") {
            decode_q3_k(data, values);
        } else if (type_name == "Q4_K") {
            decode_q4_k(data, values);
        } else if (type_name == "Q5_K") {
            decode_q5_k(data, values);
        } else if (type_name == "Q6_K") {
            decode_q6_k(data, values);
        } else {
            throw UnsupportedOperationError("CPU reference dequantization does not implement '" +
                                            type_name + "'");
        }
    }

    if (values.size() != elements) {
        throw UnsupportedModelError("dequantized " + type_name + " tensor produced " +
                                    std::to_string(values.size()) + " values, expected " +
                                    std::to_string(elements));
    }
    if (gguf_shape.size() == 1) {
        return values;
    }
    std::vector<uint64_t> reversed(gguf_shape.rbegin(), gguf_shape.rend());
    // The decoder already emits ne0-contiguous rows. The reverse shape is the
    // declared orientation for matrix multiplication; no data movement needed.
    (void)reversed;
    return values;
}

} // namespace ih
