#include "session_crypto.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "errors.hpp"
#include "sha256.hpp"

namespace ih {
namespace {

constexpr uint8_t kMagic[4] = {'I', 'H', 'S', '1'};
constexpr uint8_t kVersion = 1;
constexpr uint8_t kCipherChacha20Poly1305 = 1;
constexpr uint8_t kKdfPbkdf2Sha256 = 1;
constexpr size_t kHeaderBytes = 48;
constexpr size_t kTagBytes = 16;

inline uint32_t load32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline void store32(uint8_t * p, uint32_t value) {
    p[0] = static_cast<uint8_t>(value);
    p[1] = static_cast<uint8_t>(value >> 8);
    p[2] = static_cast<uint8_t>(value >> 16);
    p[3] = static_cast<uint8_t>(value >> 24);
}

inline void store64(uint8_t * p, uint64_t value) {
    store32(p, static_cast<uint32_t>(value));
    store32(p + 4, static_cast<uint32_t>(value >> 32));
}

inline uint64_t load64(const uint8_t * p) {
    return static_cast<uint64_t>(load32(p)) |
           (static_cast<uint64_t>(load32(p + 4)) << 32);
}

inline uint32_t rotl32(uint32_t value, int bits) {
    return (value << bits) | (value >> (32 - bits));
}

std::vector<uint8_t> random_bytes(size_t count) {
    std::vector<uint8_t> out(count);
    std::ifstream input("/dev/urandom", std::ios::binary);
    if (!input) {
        throw Error("cannot open /dev/urandom for session encryption",
                    ExitCode::failure, "crypto");
    }
    input.read(reinterpret_cast<char *>(out.data()),
               static_cast<std::streamsize>(out.size()));
    if (!input) {
        throw Error("cannot read /dev/urandom for session encryption",
                    ExitCode::failure, "crypto");
    }
    return out;
}

void chacha20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12],
                    uint8_t out[64]) {
    uint32_t state[16];
    state[0] = 0x61707865u;
    state[1] = 0x3320646eu;
    state[2] = 0x79622d32u;
    state[3] = 0x6b206574u;
    for (int index = 0; index < 8; ++index) {
        state[4 + index] = load32(key + 4 * index);
    }
    state[12] = counter;
    for (int index = 0; index < 3; ++index) {
        state[13 + index] = load32(nonce + 4 * index);
    }
    uint32_t worked[16];
    std::memcpy(worked, state, sizeof(worked));
#define IH_QR(a, b, c, d)        \
    a += b;                      \
    d ^= a;                      \
    d = rotl32(d, 16);           \
    c += d;                      \
    b ^= c;                      \
    b = rotl32(b, 12);           \
    a += b;                      \
    d ^= a;                      \
    d = rotl32(d, 8);            \
    c += d;                      \
    b ^= c;                      \
    b = rotl32(b, 7);
    for (int round = 0; round < 10; ++round) {
        IH_QR(worked[0], worked[4], worked[8], worked[12]);
        IH_QR(worked[1], worked[5], worked[9], worked[13]);
        IH_QR(worked[2], worked[6], worked[10], worked[14]);
        IH_QR(worked[3], worked[7], worked[11], worked[15]);
        IH_QR(worked[0], worked[5], worked[10], worked[15]);
        IH_QR(worked[1], worked[6], worked[11], worked[12]);
        IH_QR(worked[2], worked[7], worked[8], worked[13]);
        IH_QR(worked[3], worked[4], worked[9], worked[14]);
    }
#undef IH_QR
    for (int index = 0; index < 16; ++index) {
        store32(out + 4 * index, worked[index] + state[index]);
    }
}

void chacha20_xor(const std::vector<uint8_t> & key, const std::vector<uint8_t> & nonce,
                  uint32_t counter, std::vector<uint8_t> & data) {
    uint8_t block[64];
    for (size_t offset = 0; offset < data.size(); offset += 64) {
        chacha20_block(key.data(), counter++, nonce.data(), block);
        const size_t limit = std::min<size_t>(64, data.size() - offset);
        for (size_t index = 0; index < limit; ++index) {
            data[offset + index] ^= block[index];
        }
    }
}

struct Poly1305State {
    uint32_t r[5];
    uint32_t h[5];
    uint32_t pad[4];
    uint8_t buffer[16];
    size_t leftover = 0;
};

void poly1305_blocks(Poly1305State * state, const uint8_t * message, size_t bytes,
                     uint32_t hibit) {
    uint32_t r0 = state->r[0], r1 = state->r[1], r2 = state->r[2], r3 = state->r[3],
             r4 = state->r[4];
    uint32_t h0 = state->h[0], h1 = state->h[1], h2 = state->h[2], h3 = state->h[3],
             h4 = state->h[4];
    const uint32_t s1 = r1 * 5, s2 = r2 * 5, s3 = r3 * 5, s4 = r4 * 5;
    while (bytes >= 16) {
        h0 += load32(message) & 0x3ffffffu;
        h1 += (load32(message + 3) >> 2) & 0x3ffffffu;
        h2 += (load32(message + 6) >> 4) & 0x3ffffffu;
        h3 += (load32(message + 9) >> 6) & 0x3ffffffu;
        h4 += (load32(message + 12) >> 8) | hibit;

        const uint64_t d0 = static_cast<uint64_t>(h0) * r0 +
                            static_cast<uint64_t>(h1) * s4 +
                            static_cast<uint64_t>(h2) * s3 +
                            static_cast<uint64_t>(h3) * s2 +
                            static_cast<uint64_t>(h4) * s1;
        const uint64_t d1 = static_cast<uint64_t>(h0) * r1 +
                            static_cast<uint64_t>(h1) * r0 +
                            static_cast<uint64_t>(h2) * s4 +
                            static_cast<uint64_t>(h3) * s3 +
                            static_cast<uint64_t>(h4) * s2;
        const uint64_t d2 = static_cast<uint64_t>(h0) * r2 +
                            static_cast<uint64_t>(h1) * r1 +
                            static_cast<uint64_t>(h2) * r0 +
                            static_cast<uint64_t>(h3) * s4 +
                            static_cast<uint64_t>(h4) * s3;
        const uint64_t d3 = static_cast<uint64_t>(h0) * r3 +
                            static_cast<uint64_t>(h1) * r2 +
                            static_cast<uint64_t>(h2) * r1 +
                            static_cast<uint64_t>(h3) * r0 +
                            static_cast<uint64_t>(h4) * s4;
        const uint64_t d4 = static_cast<uint64_t>(h0) * r4 +
                            static_cast<uint64_t>(h1) * r3 +
                            static_cast<uint64_t>(h2) * r2 +
                            static_cast<uint64_t>(h3) * r1 +
                            static_cast<uint64_t>(h4) * r0;

        uint32_t carry = static_cast<uint32_t>(d0 >> 26);
        h0 = static_cast<uint32_t>(d0) & 0x3ffffffu;
        uint64_t sum = d1 + carry;
        carry = static_cast<uint32_t>(sum >> 26);
        h1 = static_cast<uint32_t>(sum) & 0x3ffffffu;
        sum = d2 + carry;
        carry = static_cast<uint32_t>(sum >> 26);
        h2 = static_cast<uint32_t>(sum) & 0x3ffffffu;
        sum = d3 + carry;
        carry = static_cast<uint32_t>(sum >> 26);
        h3 = static_cast<uint32_t>(sum) & 0x3ffffffu;
        sum = d4 + carry;
        carry = static_cast<uint32_t>(sum >> 26);
        h4 = static_cast<uint32_t>(sum) & 0x3ffffffu;
        h0 += carry * 5;
        carry = h0 >> 26;
        h0 &= 0x3ffffffu;
        h1 += carry;

        message += 16;
        bytes -= 16;
    }
    state->h[0] = h0;
    state->h[1] = h1;
    state->h[2] = h2;
    state->h[3] = h3;
    state->h[4] = h4;
}

void poly1305_init(Poly1305State * state, const uint8_t key[32]) {
    state->r[0] = load32(key) & 0x3ffffffu;
    state->r[1] = (load32(key + 3) >> 2) & 0x3ffff03u;
    state->r[2] = (load32(key + 6) >> 4) & 0x3ffc0ffu;
    state->r[3] = (load32(key + 9) >> 6) & 0x3f03fffu;
    state->r[4] = (load32(key + 12) >> 8) & 0x00fffffu;
    state->pad[0] = load32(key + 16);
    state->pad[1] = load32(key + 20);
    state->pad[2] = load32(key + 24);
    state->pad[3] = load32(key + 28);
    std::memset(state->h, 0, sizeof(state->h));
    state->leftover = 0;
}

void poly1305_update(Poly1305State * state, const uint8_t * message, size_t bytes) {
    if (state->leftover != 0) {
        size_t want = 16 - state->leftover;
        want = std::min(want, bytes);
        std::memcpy(state->buffer + state->leftover, message, want);
        state->leftover += want;
        message += want;
        bytes -= want;
        if (state->leftover < 16) return;
        poly1305_blocks(state, state->buffer, 16, 1u << 24);
        state->leftover = 0;
    }
    if (bytes >= 16) {
        const size_t aligned = bytes & ~static_cast<size_t>(15);
        poly1305_blocks(state, message, aligned, 1u << 24);
        message += aligned;
        bytes -= aligned;
    }
    if (bytes != 0) {
        std::memcpy(state->buffer + state->leftover, message, bytes);
        state->leftover += bytes;
    }
}

void poly1305_finish(Poly1305State * state, uint8_t mac[16]) {
    if (state->leftover != 0) {
        size_t index = state->leftover;
        state->buffer[index++] = 1;
        for (; index < 16; ++index) state->buffer[index] = 0;
        poly1305_blocks(state, state->buffer, 16, 0);
    }
    uint32_t h0 = state->h[0], h1 = state->h[1], h2 = state->h[2], h3 = state->h[3],
             h4 = state->h[4];
    uint32_t carry;
    carry = h1 >> 26;
    h1 &= 0x3ffffffu;
    h2 += carry;
    carry = h2 >> 26;
    h2 &= 0x3ffffffu;
    h3 += carry;
    carry = h3 >> 26;
    h3 &= 0x3ffffffu;
    h4 += carry;
    carry = h4 >> 26;
    h4 &= 0x3ffffffu;
    h0 += carry * 5;
    carry = h0 >> 26;
    h0 &= 0x3ffffffu;
    h1 += carry;

    uint32_t g0 = h0 + 5;
    carry = g0 >> 26;
    g0 &= 0x3ffffffu;
    uint32_t g1 = h1 + carry;
    carry = g1 >> 26;
    g1 &= 0x3ffffffu;
    uint32_t g2 = h2 + carry;
    carry = g2 >> 26;
    g2 &= 0x3ffffffu;
    uint32_t g3 = h3 + carry;
    carry = g3 >> 26;
    g3 &= 0x3ffffffu;
    uint32_t g4 = h4 + carry - (1u << 26);

    uint32_t mask = (g4 >> 31) - 1;
    g0 &= mask;
    g1 &= mask;
    g2 &= mask;
    g3 &= mask;
    g4 &= mask;
    mask = ~mask;
    h0 = (h0 & mask) | g0;
    h1 = (h1 & mask) | g1;
    h2 = (h2 & mask) | g2;
    h3 = (h3 & mask) | g3;
    h4 = (h4 & mask) | g4;

    h0 = h0 | (h1 << 26);
    h1 = (h1 >> 6) | (h2 << 20);
    h2 = (h2 >> 12) | (h3 << 14);
    h3 = (h3 >> 18) | (h4 << 8);

    uint64_t sum = static_cast<uint64_t>(h0) + state->pad[0];
    h0 = static_cast<uint32_t>(sum);
    sum = static_cast<uint64_t>(h1) + state->pad[1] + (sum >> 32);
    h1 = static_cast<uint32_t>(sum);
    sum = static_cast<uint64_t>(h2) + state->pad[2] + (sum >> 32);
    h2 = static_cast<uint32_t>(sum);
    sum = static_cast<uint64_t>(h3) + state->pad[3] + (sum >> 32);
    h3 = static_cast<uint32_t>(sum);
    store32(mac, h0);
    store32(mac + 4, h1);
    store32(mac + 8, h2);
    store32(mac + 12, h3);
}

std::array<uint8_t, 32> hmac_sha256(const std::string & key, const uint8_t * data,
                                   size_t size) {
    std::vector<uint8_t> block_key(key.begin(), key.end());
    if (block_key.size() > 64) {
        const auto digest = Sha256::hash(block_key.data(), block_key.size());
        block_key.assign(digest.begin(), digest.end());
    }
    block_key.resize(64, 0);
    std::array<uint8_t, 64> inner_pad{};
    std::array<uint8_t, 64> outer_pad{};
    for (size_t index = 0; index < 64; ++index) {
        inner_pad[index] = static_cast<uint8_t>(block_key[index] ^ 0x36);
        outer_pad[index] = static_cast<uint8_t>(block_key[index] ^ 0x5c);
    }
    Sha256 inner;
    inner.update(inner_pad.data(), inner_pad.size());
    inner.update(data, size);
    const auto inner_digest = inner.digest();
    Sha256 outer;
    outer.update(outer_pad.data(), outer_pad.size());
    outer.update(inner_digest.data(), inner_digest.size());
    return outer.digest();
}

std::array<uint8_t, 32> hmac_sha256(const std::string & key,
                                   const std::vector<uint8_t> & data) {
    return hmac_sha256(key, data.data(), data.size());
}

bool constant_time_equal(const uint8_t * left, const uint8_t * right, size_t size) {
    uint8_t difference = 0;
    for (size_t index = 0; index < size; ++index) {
        difference |= static_cast<uint8_t>(left[index] ^ right[index]);
    }
    return difference == 0;
}

void append_padding(std::vector<uint8_t> & out) {
    while (out.size() % 16 != 0) out.push_back(0);
}

std::vector<uint8_t> aead_mac_data(const std::vector<uint8_t> & aad,
                                   const std::vector<uint8_t> & ciphertext) {
    std::vector<uint8_t> data;
    data.reserve(aad.size() + ciphertext.size() + 32);
    data.insert(data.end(), aad.begin(), aad.end());
    append_padding(data);
    data.insert(data.end(), ciphertext.begin(), ciphertext.end());
    append_padding(data);
    uint8_t lengths[16];
    store64(lengths, aad.size());
    store64(lengths + 8, ciphertext.size());
    data.insert(data.end(), lengths, lengths + 16);
    return data;
}

}  // namespace

bool is_encrypted_session_blob(const std::vector<uint8_t> & blob) {
    return blob.size() >= 4 && std::memcmp(blob.data(), kMagic, 4) == 0;
}

std::vector<uint8_t> poly1305_mac(const std::vector<uint8_t> & key,
                                  const std::vector<uint8_t> & message) {
    if (key.size() != 32) {
        throw Error("Poly1305 key must be 32 bytes", ExitCode::failure, "crypto");
    }
    Poly1305State state;
    poly1305_init(&state, key.data());
    poly1305_update(&state, message.data(), message.size());
    std::vector<uint8_t> tag(16);
    poly1305_finish(&state, tag.data());
    return tag;
}

std::vector<uint8_t> pbkdf2_hmac_sha256(const std::string & passphrase,
                                        const std::vector<uint8_t> & salt,
                                        uint32_t iterations, size_t length) {
    if (iterations == 0) iterations = 1;
    std::vector<uint8_t> output;
    output.reserve(length);
    for (uint32_t block = 1; output.size() < length; ++block) {
        std::vector<uint8_t> input = salt;
        input.push_back(static_cast<uint8_t>(block >> 24));
        input.push_back(static_cast<uint8_t>(block >> 16));
        input.push_back(static_cast<uint8_t>(block >> 8));
        input.push_back(static_cast<uint8_t>(block));
        std::array<uint8_t, 32> u = hmac_sha256(passphrase, input);
        std::array<uint8_t, 32> accumulated = u;
        for (uint32_t round = 1; round < iterations; ++round) {
            u = hmac_sha256(passphrase, u.data(), u.size());
            for (size_t index = 0; index < u.size(); ++index) {
                accumulated[index] ^= u[index];
            }
        }
        output.insert(output.end(), accumulated.begin(), accumulated.end());
    }
    output.resize(length);
    return output;
}

std::vector<uint8_t> chacha20_poly1305_encrypt(const std::vector<uint8_t> & key,
                                               const std::vector<uint8_t> & nonce,
                                               const std::vector<uint8_t> & aad,
                                               const std::vector<uint8_t> & plaintext,
                                               std::vector<uint8_t> & tag) {
    if (key.size() != 32 || nonce.size() != 12) {
        throw Error("ChaCha20-Poly1305 expects a 32-byte key and 12-byte nonce",
                    ExitCode::failure, "crypto");
    }
    uint8_t block[64];
    chacha20_block(key.data(), 0, nonce.data(), block);
    std::vector<uint8_t> poly_key(block, block + 32);
    std::vector<uint8_t> ciphertext = plaintext;
    chacha20_xor(key, nonce, 1, ciphertext);
    tag = poly1305_mac(poly_key, aead_mac_data(aad, ciphertext));
    return ciphertext;
}

bool chacha20_poly1305_decrypt(const std::vector<uint8_t> & key,
                               const std::vector<uint8_t> & nonce,
                               const std::vector<uint8_t> & aad,
                               const std::vector<uint8_t> & ciphertext,
                               const std::vector<uint8_t> & tag,
                               std::vector<uint8_t> & plaintext) {
    if (key.size() != 32 || nonce.size() != 12 || tag.size() != kTagBytes) {
        throw Error("invalid ChaCha20-Poly1305 parameters", ExitCode::failure,
                    "crypto");
    }
    uint8_t block[64];
    chacha20_block(key.data(), 0, nonce.data(), block);
    std::vector<uint8_t> poly_key(block, block + 32);
    const std::vector<uint8_t> expected =
        poly1305_mac(poly_key, aead_mac_data(aad, ciphertext));
    if (!constant_time_equal(expected.data(), tag.data(), kTagBytes)) return false;
    plaintext = ciphertext;
    chacha20_xor(key, nonce, 1, plaintext);
    return true;
}

std::vector<uint8_t> encrypt_session_blob(const std::vector<uint8_t> & plaintext,
                                          const std::string & passphrase,
                                          uint32_t iterations) {
    if (passphrase.empty()) {
        throw Error("session encryption requires a non-empty passphrase",
                    ExitCode::failure, "crypto");
    }
    if (iterations == 0) iterations = 1;
    const std::vector<uint8_t> salt = random_bytes(16);
    const std::vector<uint8_t> nonce = random_bytes(12);
    std::vector<uint8_t> header(kHeaderBytes, 0);
    std::memcpy(header.data(), kMagic, 4);
    header[4] = kVersion;
    header[5] = kCipherChacha20Poly1305;
    header[6] = kKdfPbkdf2Sha256;
    header[7] = 0;
    store32(header.data() + 8, iterations);
    std::memcpy(header.data() + 12, salt.data(), salt.size());
    std::memcpy(header.data() + 28, nonce.data(), nonce.size());
    store64(header.data() + 40, plaintext.size());

    const std::vector<uint8_t> key =
        pbkdf2_hmac_sha256(passphrase, salt, iterations, 32);
    std::vector<uint8_t> tag;
    const std::vector<uint8_t> ciphertext =
        chacha20_poly1305_encrypt(key, nonce, header, plaintext, tag);

    std::vector<uint8_t> blob;
    blob.reserve(header.size() + ciphertext.size() + tag.size());
    blob.insert(blob.end(), header.begin(), header.end());
    blob.insert(blob.end(), ciphertext.begin(), ciphertext.end());
    blob.insert(blob.end(), tag.begin(), tag.end());
    return blob;
}

std::vector<uint8_t> decrypt_session_blob(const std::vector<uint8_t> & blob,
                                          const std::string & passphrase) {
    if (!is_encrypted_session_blob(blob) || blob.size() < kHeaderBytes + kTagBytes) {
        throw Error("not an encrypted session snapshot", ExitCode::failure, "crypto");
    }
    if (blob[4] != kVersion || blob[5] != kCipherChacha20Poly1305 ||
        blob[6] != kKdfPbkdf2Sha256) {
        throw Error("unsupported session snapshot format", ExitCode::failure,
                    "crypto");
    }
    const uint32_t iterations = load32(blob.data() + 8);
    if (iterations == 0) {
        throw Error("invalid session snapshot KDF iterations", ExitCode::failure,
                    "crypto");
    }
    const std::vector<uint8_t> salt(blob.begin() + 12, blob.begin() + 28);
    const std::vector<uint8_t> nonce(blob.begin() + 28, blob.begin() + 40);
    const uint64_t plaintext_length = load64(blob.data() + 40);
    const size_t ciphertext_offset = kHeaderBytes;
    if (plaintext_length != blob.size() - kHeaderBytes - kTagBytes) {
        throw Error("session snapshot length mismatch", ExitCode::failure, "crypto");
    }
    const std::vector<uint8_t> header(blob.begin(), blob.begin() + kHeaderBytes);
    const std::vector<uint8_t> ciphertext(blob.begin() + ciphertext_offset,
                                          blob.end() - kTagBytes);
    const std::vector<uint8_t> tag(blob.end() - kTagBytes, blob.end());
    const std::vector<uint8_t> key =
        pbkdf2_hmac_sha256(passphrase, salt, iterations, 32);
    std::vector<uint8_t> plaintext;
    if (!chacha20_poly1305_decrypt(key, nonce, header, ciphertext, tag, plaintext)) {
        throw Error("session snapshot authentication failed", ExitCode::failure,
                    "crypto");
    }
    return plaintext;
}

}  // namespace ih
