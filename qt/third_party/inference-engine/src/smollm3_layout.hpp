#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ih::smollm3 {

// One physical copy per tensor. No conversion of scales or quantized values.
// A tile of 32 Q6_K blocks occupies 105 cache lines. Keep the 192 bytes of
// each block's low/high bits aligned, followed by its scales and half factor.
inline std::vector<uint8_t> pack_q6(const uint8_t * data, size_t bytes) {
    constexpr size_t tile = 32 * 210;
    if (bytes % tile != 0) throw std::invalid_argument("incomplete Q6_K tile");
    std::vector<uint8_t> packed(bytes);
    for (size_t t = 0; t < bytes; t += tile) {
        for (size_t i = 0; i < 32; ++i) {
            const auto * block = data + t + i * 210;
            std::memcpy(packed.data() + t + i * 192, block, 192);
            std::memcpy(packed.data() + t + 32 * 192 + i * 18, block + 192, 18);
        }
    }
    return packed;
}

// Each SIMD8 subgroup consumes gate[r], gate[r+1], up[r], up[r+1] for the
// same input block. Prefill indexes the same allocation through two views.
inline std::vector<uint8_t> interleave_q4(const uint8_t * gate, const uint8_t * up,
                                          size_t rows, size_t blocks) {
    if (rows % 2 != 0) throw std::invalid_argument("unpaired Q4_K rows");
    std::vector<uint8_t> packed(2 * rows * blocks * 144);
    for (size_t r = 0; r < rows; r += 2) {
        for (size_t b = 0; b < blocks; ++b) {
            const size_t offset = (r * blocks + b) * 144;
            auto * dst = packed.data() + (r / 2 * blocks + b) * 4 * 144;
            std::memcpy(dst, gate + offset, 144);
            std::memcpy(dst + 144, gate + offset + blocks * 144, 144);
            std::memcpy(dst + 288, up + offset, 144);
            std::memcpy(dst + 432, up + offset + blocks * 144, 144);
        }
    }
    return packed;
}

} // namespace ih::smollm3
