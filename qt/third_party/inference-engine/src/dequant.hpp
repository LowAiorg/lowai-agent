#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ih {

// Dequantizes a tensor to float32 and returns it oriented for matrix
// multiplication: GGUF shape (ne0, ne1, ...) becomes float32
// (ne1, ..., ne0). This mirrors the M1 reference and makes token_embd[token]
// a row lookup.
std::vector<float> dequantize_tensor(const std::vector<uint8_t> & data,
                                     const std::string & type_name,
                                     const std::vector<uint64_t> & gguf_shape);

} // namespace ih
