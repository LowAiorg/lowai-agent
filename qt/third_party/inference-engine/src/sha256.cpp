#include "sha256.hpp"

#include <cstring>
#include <fstream>
#include <vector>

#include "errors.hpp"

namespace ih {
namespace {

constexpr std::array<uint32_t, 64> kRound = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2};

inline uint32_t rotate_right(uint32_t value, uint32_t bits) {
    return (value >> bits) | (value << (32 - bits));
}

} // namespace

Sha256::Sha256()
    : state_{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
             0x1f83d9ab, 0x5be0cd19} {}

void Sha256::transform(const uint8_t * block) {
    uint32_t words[64];
    for (int index = 0; index < 16; ++index) {
        words[index] = (static_cast<uint32_t>(block[index * 4]) << 24) |
                       (static_cast<uint32_t>(block[index * 4 + 1]) << 16) |
                       (static_cast<uint32_t>(block[index * 4 + 2]) << 8) |
                       static_cast<uint32_t>(block[index * 4 + 3]);
    }
    for (int index = 16; index < 64; ++index) {
        const uint32_t s0 = rotate_right(words[index - 15], 7) ^ rotate_right(words[index - 15], 18) ^
                            (words[index - 15] >> 3);
        const uint32_t s1 = rotate_right(words[index - 2], 17) ^ rotate_right(words[index - 2], 19) ^
                            (words[index - 2] >> 10);
        words[index] = words[index - 16] + s0 + words[index - 7] + s1;
    }
    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];
    for (int index = 0; index < 64; ++index) {
        const uint32_t s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
        const uint32_t choose = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + s1 + choose + kRound[index] + words[index];
        const uint32_t s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
        const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = s0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    total_bytes_ += size;
    while (size > 0) {
        const size_t space = 64 - buffer_size_;
        const size_t take = size < space ? size : space;
        std::memcpy(buffer_.data() + buffer_size_, bytes, take);
        buffer_size_ += take;
        bytes += take;
        size -= take;
        if (buffer_size_ == 64) {
            transform(buffer_.data());
            buffer_size_ = 0;
        }
    }
}

void Sha256::update(const std::string & text) {
    update(text.data(), text.size());
}

std::array<uint8_t, 32> Sha256::digest() {
    const uint64_t bit_length = total_bytes_ * 8;
    const uint8_t padding = 0x80;
    update(&padding, 1);
    const uint8_t zero = 0;
    while (buffer_size_ != 56) {
        update(&zero, 1);
    }
    uint8_t length[8];
    for (int index = 0; index < 8; ++index) {
        length[index] = static_cast<uint8_t>((bit_length >> (56 - index * 8)) & 0xFF);
    }
    update(length, 8);

    std::array<uint8_t, 32> output{};
    for (int index = 0; index < 8; ++index) {
        output[index * 4] = static_cast<uint8_t>((state_[index] >> 24) & 0xFF);
        output[index * 4 + 1] = static_cast<uint8_t>((state_[index] >> 16) & 0xFF);
        output[index * 4 + 2] = static_cast<uint8_t>((state_[index] >> 8) & 0xFF);
        output[index * 4 + 3] = static_cast<uint8_t>(state_[index] & 0xFF);
    }
    return output;
}

std::array<uint8_t, 32> Sha256::hash(const void * data, size_t size) {
    Sha256 context;
    context.update(data, size);
    return context.digest();
}

std::array<uint8_t, 32> Sha256::hash(const std::string & text) {
    return hash(text.data(), text.size());
}

std::string Sha256::hex(const std::array<uint8_t, 32> & value) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t byte : value) {
        out.push_back(digits[byte >> 4]);
        out.push_back(digits[byte & 0x0F]);
    }
    return out;
}

std::string Sha256::hex(const void * data, size_t size) {
    return hex(hash(data, size));
}

std::string Sha256::hex(const std::string & text) {
    return hex(text.data(), text.size());
}

std::string sha256_file_hex(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw ModelFormatError("cannot hash missing file: " + path);
    }
    Sha256 context;
    std::vector<char> buffer(4 * 1024 * 1024);
    while (in) {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize count = in.gcount();
        if (count > 0) {
            context.update(buffer.data(), static_cast<size_t>(count));
        }
    }
    return Sha256::hex(context.digest());
}

} // namespace ih
