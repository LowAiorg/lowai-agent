#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ih {

// Authenticated encryption for session snapshots.
//
// Format (little-endian):
//   magic "IHS1" | u8 version | u8 cipher | u8 kdf | u8 reserved
//   u32 kdf_iterations | salt[16] | nonce[12] | u64 plaintext_length
//   ciphertext[plaintext_length] | tag[16]
//
// cipher=1 is ChaCha20-Poly1305 (RFC 8439); kdf=1 is PBKDF2-HMAC-SHA256.
// The header is authenticated as AAD. The passphrase is never stored.
bool is_encrypted_session_blob(const std::vector<uint8_t> & blob);

std::vector<uint8_t> encrypt_session_blob(const std::vector<uint8_t> & plaintext,
                                          const std::string & passphrase,
                                          uint32_t iterations = 120000);

std::vector<uint8_t> decrypt_session_blob(const std::vector<uint8_t> & blob,
                                          const std::string & passphrase);

// ChaCha20-Poly1305 AEAD, exposed for tests.
std::vector<uint8_t> chacha20_poly1305_encrypt(const std::vector<uint8_t> & key,
                                               const std::vector<uint8_t> & nonce,
                                               const std::vector<uint8_t> & aad,
                                               const std::vector<uint8_t> & plaintext,
                                               std::vector<uint8_t> & tag);
bool chacha20_poly1305_decrypt(const std::vector<uint8_t> & key,
                               const std::vector<uint8_t> & nonce,
                               const std::vector<uint8_t> & aad,
                               const std::vector<uint8_t> & ciphertext,
                               const std::vector<uint8_t> & tag,
                               std::vector<uint8_t> & plaintext);

// PBKDF2-HMAC-SHA256 and Poly1305, exposed for tests.
std::vector<uint8_t> pbkdf2_hmac_sha256(const std::string & passphrase,
                                        const std::vector<uint8_t> & salt,
                                        uint32_t iterations, size_t length);
std::vector<uint8_t> poly1305_mac(const std::vector<uint8_t> & key,
                                  const std::vector<uint8_t> & message);

}  // namespace ih
