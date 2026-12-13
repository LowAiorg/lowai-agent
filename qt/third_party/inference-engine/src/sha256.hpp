#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace ih {

class Sha256 {
public:
    using Digest = std::array<uint8_t, 32>;

    Sha256();
    void update(const void * data, size_t size);
    void update(const std::string & text);
    std::array<uint8_t, 32> digest();
    static std::array<uint8_t, 32> hash(const void * data, size_t size);
    static std::array<uint8_t, 32> hash(const std::string & text);
    static std::string hex(const std::array<uint8_t, 32> & value);
    static std::string hex(const void * data, size_t size);
    static std::string hex(const std::string & text);

private:
    void transform(const uint8_t * block);

    std::array<uint32_t, 8> state_;
    std::array<uint8_t, 64> buffer_{};
    uint64_t total_bytes_ = 0;
    size_t buffer_size_ = 0;
};

std::string sha256_file_hex(const std::string & path);

} // namespace ih
