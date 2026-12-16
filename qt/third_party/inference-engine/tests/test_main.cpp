#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <iostream>
#include <string>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>

#include "agent_tools.hpp"
#include "architecture.hpp"
#include "chat.hpp"
#include "chat_template.hpp"
#include "corpus.hpp"
#include "batch_cpu.hpp"
#include "batch_scheduler.hpp"
#include "cpu.hpp"
#include "dequant.hpp"
#include "dspark.hpp"
#include "errors.hpp"
#include "generation.hpp"
#include "ggml_types.hpp"
#include "gguf.hpp"
#include "gpu_model.hpp"
#include "smollm3_layout.hpp"
#include "hybrid_model.hpp"
#include "json.hpp"
#include "opencl_runtime.hpp"
#include "json_prefix.hpp"
#include "session_crypto.hpp"
#include "json_schema.hpp"
#include "gbnf.hpp"
#include "tool_grammar.hpp"
#include "kv_cache.hpp"
#include "model_download.hpp"
#include "plan.hpp"
#include "sampler.hpp"
#include "stop.hpp"
#include "scheduler/cost_model.hpp"
#include "scheduler/device_registry.hpp"
#include "scheduler/planner.hpp"
#include "scheduler/task_graph.hpp"
#include "sha256.hpp"
#include "tokenizer.hpp"
#include "util.hpp"
#include "weights.hpp"

#ifndef IH_SOURCE_DIR
#define IH_SOURCE_DIR "."
#endif

using namespace ih;

namespace {

int failures = 0;
int checks = 0;

#define CHECK(condition)                                                                  \
    do {                                                                                  \
        ++checks;                                                                         \
        if (!(condition)) {                                                               \
            ++failures;                                                                   \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  " << #condition      \
                      << "\n";                                                            \
        }                                                                                 \
    } while (false)

#define CHECK_THROWS(expression, ExceptionType)                                           \
    do {                                                                                  \
        ++checks;                                                                         \
        bool caught = false;                                                              \
        try {                                                                             \
            (void)(expression);                                                           \
        } catch (const ExceptionType &) {                                                 \
            caught = true;                                                                \
        } catch (...) {                                                                   \
        }                                                                                 \
        if (!caught) {                                                                    \
            ++failures;                                                                   \
            std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << "  expected "          \
                      << #ExceptionType << " from " << #expression << "\n";                \
        }                                                                                 \
    } while (false)

std::string fixture_path(const std::string & name) {
    return std::string(IH_SOURCE_DIR) + "/tests/fixtures/" + name;
}

std::string test_model_dir() {
    const char * dir = std::getenv("IH_TEST_MODEL_DIR");
    return dir && *dir ? dir : std::string(IH_SOURCE_DIR) + "/tests/models";
}

const std::string & scratch_dir() {
    struct TempDir {
        std::string path = (std::filesystem::temp_directory_path() / "ih-tests-XXXXXX").string();
        TempDir() {
            if (!::mkdtemp(path.data())) throw std::runtime_error("Cannot create test directory");
        }
        ~TempDir() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };
    static const TempDir dir;
    return dir.path;
}

std::string model_path() {
    return test_model_dir() + "/Llama-3.2-1B-Instruct-Q4_K_M.gguf";
}

std::string spm_model_path() {
    return test_model_dir() + "/stories260K.gguf";
}

std::string gemma3_model_path() {
    return test_model_dir() + "/gemma-3-270m-it-Q4_K_M.gguf";
}

std::string lfm2_model_path() {
    return test_model_dir() + "/LFM2.5-230M-Q4_K_M.gguf";
}

std::string mamba3_model_path() {
    return test_model_dir() + "/mamba3-mimo-187m/mamba3-mimo-187m-f32.gguf";
}

std::vector<uint8_t> read_bytes(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    const auto size = static_cast<size_t>(in.tellg());
    in.seekg(0);
    std::vector<uint8_t> data(size);
    in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(size));
    return data;
}

void test_sha256() {
    CHECK(Sha256::hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(Sha256::hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(Sha256::hex(std::string(1000000, 'a')) ==
          "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

void test_half_and_dequant() {
    for (float value : {0.0f, 1.0f, -1.0f, 0.5f, 0.1f, 65504.0f, -0.37f, 1e-5f}) {
        const uint16_t bits = float_to_half(value);
        const float back = half_to_float(bits);
        CHECK(std::fabs(back - value) <= std::max(1e-6f, std::fabs(value) * 1e-3f));
    }

    struct Fixture {
        const char * type;
        const char * tag;
    };
    for (const Fixture & fixture : {Fixture{"Q4_K", "q4k"}, Fixture{"Q6_K", "q6k"}}) {
        const auto block = read_bytes(fixture_path(std::string("dequant_") + fixture.tag + "_block.bin"));
        const auto expected = read_bytes(fixture_path(std::string("dequant_") + fixture.tag + "_expected.bin"));
        CHECK(expected.size() == 256 * sizeof(float));
        const auto values = dequantize_tensor(block, fixture.type, {256, 1});
        CHECK(values.size() == 256);
        float maximum = 0.0f;
        size_t worst = 0;
        for (size_t index = 0; index < values.size(); ++index) {
            float reference = 0.0f;
            std::memcpy(&reference, expected.data() + index * sizeof(float), sizeof(float));
            if (std::fabs(values[index] - reference) > maximum) {
                maximum = std::fabs(values[index] - reference);
                worst = index;
            }
        }
        if (maximum >= 1e-5f) {
            float reference = 0.0f;
            std::memcpy(&reference, expected.data() + worst * sizeof(float), sizeof(float));
            std::cout << "  worst index " << worst << " got " << values[worst]
                      << " expected " << reference << "\n";
        }
        CHECK(maximum < 1e-5f);
        std::cout << "dequant " << fixture.type << " max_abs=" << maximum << "\n";
    }
}

void check_cpu_matrix(const std::string & type, CpuMatrixType matrix_type,
                      std::vector<uint8_t> block, int64_t cols,
                      const std::vector<uint8_t> * expected_bytes) {
    CpuMatrix matrix;
    matrix.type = matrix_type;
    matrix.rows = 1;
    matrix.cols = cols;
    matrix.row_bytes = block.size();
    matrix.bytes = std::move(block);
    std::vector<float> values(static_cast<size_t>(cols));
    matrix.row_to_float(0, values.data());

    std::vector<float> expected(static_cast<size_t>(cols));
    if (expected_bytes != nullptr) {
        CHECK(expected_bytes->size() == expected.size() * sizeof(float));
        std::memcpy(expected.data(), expected_bytes->data(),
                    expected.size() * sizeof(float));
    } else {
        const std::vector<uint8_t> & bytes = matrix.bytes;
        expected = dequantize_tensor(bytes, type, {static_cast<uint64_t>(cols), 1});
    }
    float maximum = 0.0f;
    for (size_t index = 0; index < values.size(); ++index) {
        maximum = std::max(maximum, std::fabs(values[index] - expected[index]));
    }
    CHECK(maximum < 1e-5f);

    std::vector<float> x(values.size());
    for (size_t index = 0; index < x.size(); ++index) {
        x[index] = std::sin(0.01f * static_cast<float>(index));
    }
    float dot = 0.0f;
    matrix.matmul(x.data(), 1, &dot);
    double reference_dot = 0.0;
    for (size_t index = 0; index < values.size(); ++index) {
        reference_dot += static_cast<double>(expected[index]) * x[index];
    }
    const double dot_tolerance =
        matrix_type == CpuMatrixType::q6_k
            ? std::max(2e-3, std::fabs(reference_dot) * 0.02)
            : 1e-4;
    CHECK(std::fabs(static_cast<double>(dot) - reference_dot) <= dot_tolerance);
    if (matrix_type == CpuMatrixType::q4_k ||
        matrix_type == CpuMatrixType::q6_k) {
        set_cpu_q4k_q8k(false);
        float float_dot = 0.0f;
        matrix.matmul(x.data(), 1, &float_dot);
        set_cpu_q4k_q8k(true);
        const double difference =
            std::fabs(static_cast<double>(dot) - static_cast<double>(float_dot));
        if (difference > std::max(2e-3, std::fabs(float_dot) * 0.01)) {
            std::cerr << "q8k " << type << " dot=" << dot << " float=" << float_dot
                      << " diff=" << difference << "\n";
        }
        CHECK(difference <= std::max(2e-3, std::fabs(float_dot) * 0.01));
    }
    if (matrix_type == CpuMatrixType::q4_k ||
        matrix_type == CpuMatrixType::q6_k) {
        std::vector<float> two(static_cast<size_t>(cols * 2));
        for (size_t index = 0; index < two.size(); ++index) {
            two[index] = std::cos(0.013f * static_cast<float>(index));
        }
        std::vector<float> output(2);
        matrix.matmul(two.data(), 2, output.data());
        for (int token = 0; token < 2; ++token) {
            double reference = 0.0;
            for (int64_t index = 0; index < cols; ++index) {
                reference += static_cast<double>(expected[static_cast<size_t>(index)]) *
                             two[static_cast<size_t>(token * cols + index)];
            }
            const double tolerance = std::max(2e-3, std::fabs(reference) * 0.02);
            CHECK(std::fabs(static_cast<double>(output[static_cast<size_t>(token)]) -
                            reference) <= tolerance);
        }
    }
    std::cout << "cpu matrix " << type << " max_abs=" << maximum << "\n";
}

void test_cpu_matrix_quantized() {
    struct Fixture {
        const char * type;
        const char * tag;
        CpuMatrixType matrix_type;
    };
    for (const Fixture & fixture :
         {Fixture{"Q4_K", "q4k", CpuMatrixType::q4_k},
          Fixture{"Q6_K", "q6k", CpuMatrixType::q6_k}}) {
        const auto block =
            read_bytes(fixture_path(std::string("dequant_") + fixture.tag + "_block.bin"));
        const auto expected =
            read_bytes(fixture_path(std::string("dequant_") + fixture.tag + "_expected.bin"));
        check_cpu_matrix(fixture.type, fixture.matrix_type, block, 256, &expected);
        if (cpu_has_avx2() && cpu_q4k_q8k_enabled()) {
            // Cover multiple rows, blocks, full tiles and all tail lengths.
            CpuMatrix matrix;
            matrix.type = fixture.matrix_type;
            matrix.rows = 3;
            matrix.cols = 3 * 256;
            matrix.row_bytes = 3 * block.size();
            for (int i = 0; i < 9; ++i) {
                auto varied = block;
                varied[36 + i] ^= 0x7f;
                matrix.bytes.insert(matrix.bytes.end(), varied.begin(), varied.end());
            }
            std::vector<float> input(11 * matrix.cols);
            for (size_t i = 0; i < input.size(); ++i)
                input[i] = std::sin(i * 0.017) * (1 + i % 11);
            std::vector<float> single(11 * matrix.rows);
            for (int t = 0; t < 11; ++t)
                matrix.matmul(input.data() + t * matrix.cols, 1, single.data() + t * matrix.rows);
            for (int count : {4, 5, 6, 11}) {
                std::vector<float> tiled(count * matrix.rows);
                matrix.matmul(input.data(), count, tiled.data());
                CHECK(std::equal(tiled.begin(), tiled.end(), single.begin()));
            }

            CpuMatrix other;
            other.type = matrix.type;
            other.rows = matrix.rows;
            other.cols = matrix.cols;
            other.row_bytes = matrix.row_bytes;
            for (int row = 0; row < matrix.rows; ++row) {
                for (int block_index = 0; block_index < 3; ++block_index) {
                    auto varied = block;
                    varied[37 + ((row + block_index) % 8)] ^= 0x5a;
                    other.bytes.insert(other.bytes.end(), varied.begin(), varied.end());
                }
            }
            std::vector<float> other_single(11 * matrix.rows);
            for (int t = 0; t < 11; ++t) {
                other.matmul(input.data() + t * matrix.cols, 1,
                             other_single.data() + t * matrix.rows);
            }
            for (int count : {1, 4, 5, 6, 11}) {
                std::vector<float> paired(count * matrix.rows);
                std::vector<float> paired_other(count * matrix.rows);
                CHECK(matrix.matmul_pair(other, input.data(), count, paired.data(),
                                         paired_other.data()));
                std::vector<float> paired_reference(count * matrix.rows);
                matrix.matmul(input.data(), count, paired_reference.data());
                CHECK(std::equal(paired.begin(), paired.end(), paired_reference.begin()));
                CHECK(std::equal(paired.begin(), paired.end(), single.begin()));
                CHECK(std::equal(paired_other.begin(), paired_other.end(),
                                 other_single.begin()));
            }
            CpuMatrix mismatched = other;
            mismatched.rows = 2;
            std::vector<float> paired(3), paired_other(3);
            CHECK(!matrix.matmul_pair(mismatched, input.data(), 1, paired.data(),
                                      paired_other.data()));
        }
    }

    // Synthetic blocks cover every quantized type in CpuMatrix, including the
    // ones that do not have a binary fixture yet.
    struct Synthetic {
        const char * type;
        CpuMatrixType matrix_type;
        size_t block_bytes;
        int64_t cols;
    };
    for (const Synthetic & item : {
             Synthetic{"Q4_0", CpuMatrixType::q4_0, 18, 32},
             Synthetic{"Q4_1", CpuMatrixType::q4_1, 20, 32},
             Synthetic{"Q5_0", CpuMatrixType::q5_0, 22, 32},
             Synthetic{"Q5_1", CpuMatrixType::q5_1, 24, 32},
             Synthetic{"Q8_0", CpuMatrixType::q8_0, 34, 32},
         }) {
        std::vector<uint8_t> block(item.block_bytes);
        for (size_t index = 0; index < block.size(); ++index) {
            block[index] = static_cast<uint8_t>((index * 37 + 11) & 0xFF);
        }
        const uint16_t d = float_to_half(0.01f);
        const uint16_t m = float_to_half(0.005f);
        const bool has_d = true;
        const bool has_m = std::string(item.type) == "Q4_1" ||
                           std::string(item.type) == "Q5_1";
        if (has_d) {
            block[0] = static_cast<uint8_t>(d & 0xFF);
            block[1] = static_cast<uint8_t>(d >> 8);
        }
        if (has_m) {
            block[2] = static_cast<uint8_t>(m & 0xFF);
            block[3] = static_cast<uint8_t>(m >> 8);
        }
        check_cpu_matrix(item.type, item.matrix_type, block, item.cols, nullptr);
    }
}

void test_json() {
    Json value = Json::object();
    value["z"] = 1;
    value["a"] = "line\nquote\"";
    Json nested = Json::array();
    nested.push_back(true);
    nested.push_back(1.5);
    value["m"] = nested;
    const std::string text = value.canonical();
    CHECK(text == "{\"a\":\"line\\nquote\\\"\",\"m\":[true,1.5],\"z\":1}");
    CHECK(value["m"].array_items().size() == 2);
    const Json & const_value = value;
    CHECK_THROWS(const_value["missing"], std::out_of_range);
}

void test_kv_cache() {
    KVCacheSpec spec;
    spec.layer_count = 2;
    spec.kv_heads_per_layer = {2, 1};
    spec.head_dim = 4;
    spec.capacity = 5;
    spec.element_bytes = 4;
    spec.dtype = "f32";
    ReferenceKVCache cache(spec);
    CHECK(cache.length() == 0);
    std::vector<float> keys = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<float> values = {-1, -2, -3, -4, -5, -6, -7, -8};
    cache.write(0, 0, keys, values);
    CHECK(cache.length() == 1);
    std::vector<float> key_out;
    std::vector<float> value_out;
    cache.read(0, 0, key_out, value_out);
    CHECK(key_out == keys);
    CHECK(value_out == values);
    cache.write(1, 2, std::vector<float>(4, 2.0f), std::vector<float>(4, 3.0f));
    CHECK(cache.length() == 3);
    cache.reset();
    CHECK(cache.length() == 0);
    CHECK_THROWS(cache.read(0, 0, key_out, value_out), KVError);
    CHECK(cache.memory_bytes() == (2 * 5 * 8 + 2 * 5 * 4) * sizeof(float));
}

void test_kv_cache_f16() {
    KVCacheSpec spec;
    spec.layer_count = 2;
    spec.kv_heads_per_layer = {2, 1};
    spec.head_dim = 4;
    spec.capacity = 5;
    spec.element_bytes = 2;
    spec.dtype = "f16";
    ReferenceKVCache cache(spec);
    CHECK(cache.memory_bytes() == spec.total_bytes());

    const std::vector<float> keys = {1.0f, -2.5f, 0.1f, 65504.0f,
                                     0.0f, 1.0f / 3.0f, -0.0f, 123.5f};
    const std::vector<float> values = {-1.0f, 2.0f, -3.0f, 4.0f,
                                       -5.0f, 6.0f, -7.0f, 8.0f};
    cache.write(0, 0, keys, values);
    std::vector<float> key_out;
    std::vector<float> value_out;
    cache.read(0, 0, key_out, value_out);
    for (size_t index = 0; index < keys.size(); ++index) {
        const double tolerance = std::max(1e-3, std::fabs(keys[index]) * 1e-3);
        CHECK(std::fabs(key_out[index] - keys[index]) <= tolerance);
    }
    CHECK(key_out[3] == 65504.0f);
    CHECK(value_out == values);

    const std::vector<float> & layer_keys = cache.layer_keys(0);
    CHECK(layer_keys.size() == 5 * 8);
    CHECK(std::fabs(layer_keys[0] - 1.0f) < 1e-3);

    cache.write(1, 2, std::vector<float>(4, 2.0f), std::vector<float>(4, 3.0f));
    CHECK(cache.length() == 3);
    std::vector<float> range_keys;
    std::vector<float> range_values;
    cache.read_range(1, 3, range_keys, range_values);
    CHECK(range_keys.size() == 12);
    CHECK(std::fabs(range_keys[8] - 2.0f) < 1e-3);

    cache.reset();
    CHECK(cache.length() == 0);
    CHECK_THROWS(cache.read(0, 0, key_out, value_out), KVError);
}

void test_session_crypto() {
    auto hex_bytes = [](const std::string & hex) {
        std::vector<uint8_t> out;
        for (size_t index = 0; index + 1 < hex.size(); index += 2) {
            out.push_back(static_cast<uint8_t>(
                std::stoi(hex.substr(index, 2), nullptr, 16)));
        }
        return out;
    };

    // RFC 8439 section 2.5.2 Poly1305 test vector.
    const std::vector<uint8_t> poly_key = hex_bytes(
        "85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b");
    const std::string poly_message = "Cryptographic Forum Research Group";
    const std::vector<uint8_t> poly_tag = poly1305_mac(
        poly_key, std::vector<uint8_t>(poly_message.begin(), poly_message.end()));
    CHECK(poly_tag == hex_bytes("a8061dc1305136c6c22b8baf0c0127a9"));

    // RFC 8439 section 2.8.2 AEAD test vector.
    const std::vector<uint8_t> key = hex_bytes(
        "808182838485868788898a8b8c8d8e8f"
        "909192939495969798999a9b9c9d9e9f");
    const std::vector<uint8_t> nonce = hex_bytes("070000004041424344454647");
    const std::vector<uint8_t> aad = hex_bytes("50515253c0c1c2c3c4c5c6c7");
    const std::string plain_text =
        "Ladies and Gentlemen of the class of '99: If I could offer you only one "
        "tip for the future, sunscreen would be it.";
    const std::vector<uint8_t> plaintext(plain_text.begin(), plain_text.end());
    std::vector<uint8_t> tag;
    const std::vector<uint8_t> ciphertext =
        chacha20_poly1305_encrypt(key, nonce, aad, plaintext, tag);
    CHECK(ciphertext.size() == plaintext.size());
    CHECK(tag == hex_bytes("1ae10b594f09e26a7e902ecbd0600691"));
    CHECK(ciphertext == hex_bytes(
        "d31a8d34648e60db7b86afbc53ef7ec2"
        "a4aded51296e08fea9e2b5a736ee62d6"
        "3dbea45e8ca9671282fafb69da92728b"
        "1a71de0a9e060b2905d6a5b67ecd3b36"
        "92ddbd7f2d778b8c9803aee328091b58"
        "fab324e4fad675945585808b4831d7bc"
        "3ff4def08e4b7a9de576d26586cec64b"
        "6116"));
    std::vector<uint8_t> decrypted;
    CHECK(chacha20_poly1305_decrypt(key, nonce, aad, ciphertext, tag, decrypted));
    CHECK(decrypted == plaintext);
    std::vector<uint8_t> bad_tag = tag;
    bad_tag[0] ^= 0x01;
    CHECK(!chacha20_poly1305_decrypt(key, nonce, aad, ciphertext, bad_tag,
                                     decrypted));

    // PBKDF2-HMAC-SHA256, RFC 7914 section 11 (first 32 of 64 bytes).
    const std::vector<uint8_t> salt = {'s', 'a', 'l', 't'};
    CHECK(pbkdf2_hmac_sha256("passwd", salt, 1, 32) ==
          hex_bytes("55ac046e56e3089fec1691c22544b605"
                    "f94185216dde0465e68b9d57c20dacbc"));

    // Snapshot round trip and tamper detection.
    std::vector<uint8_t> state;
    for (int index = 0; index < 4096; ++index) {
        state.push_back(static_cast<uint8_t>(index * 31 + 7));
    }
    const std::vector<uint8_t> blob = encrypt_session_blob(state, "clave", 64);
    CHECK(is_encrypted_session_blob(blob));
    CHECK(blob.size() == state.size() + 48 + 16);
    CHECK(decrypt_session_blob(blob, "clave") == state);
    CHECK_THROWS(decrypt_session_blob(blob, "otra"), Error);
    std::vector<uint8_t> tampered = blob;
    tampered[tampered.size() / 2] ^= 0x80;
    CHECK_THROWS(decrypt_session_blob(tampered, "clave"), Error);
    CHECK(!is_encrypted_session_blob(state));
}

void test_kv_cache_snapshot() {
    for (const std::string dtype : {"f32", "f16", "q8_0"}) {
        KVCacheSpec spec;
        spec.layer_count = 2;
        spec.kv_heads_per_layer = {1, 2};
        spec.head_dim = 32;
        spec.capacity = 6;
        spec.element_bytes = dtype == "f32" ? 4 : (dtype == "f16" ? 2 : 1);
        spec.dtype = dtype;
        ReferenceKVCache cache(spec);
        std::vector<float> keys(32);
        std::vector<float> values(32);
        for (int index = 0; index < 32; ++index) {
            keys[static_cast<size_t>(index)] = static_cast<float>(index) / 7.0f;
            values[static_cast<size_t>(index)] = static_cast<float>(index - 16) / 5.0f;
        }
        cache.write(0, 0, keys, values);
        cache.write(0, 1, values, keys);
        cache.write(1, 2, std::vector<float>(64, 0.75f),
                    std::vector<float>(64, -0.25f));
        const std::vector<uint8_t> snapshot = cache.snapshot();
        CHECK(!snapshot.empty());

        cache.reset();
        CHECK(cache.length() == 0);
        cache.write(0, 0, std::vector<float>(32, 9.0f),
                    std::vector<float>(32, 9.0f));
        cache.restore(snapshot);
        CHECK(cache.length() == 3);
        std::vector<float> key_out;
        std::vector<float> value_out;
        cache.read(0, 0, key_out, value_out);
        const double tolerance = dtype == "f32" ? 1e-6 : (dtype == "f16" ? 1e-2 : 0.05);
        double max_error = 0.0;
        for (size_t index = 0; index < keys.size(); ++index) {
            max_error = std::max(
                max_error, static_cast<double>(std::fabs(key_out[index] - keys[index])));
        }
        CHECK(max_error <= tolerance);
        cache.read(1, 2, key_out, value_out);
        CHECK(key_out.size() == 64);
        CHECK(std::fabs(key_out[0] - 0.75f) <= tolerance);

        // Truncated and trailing-byte snapshots are rejected.
        std::vector<uint8_t> truncated = snapshot;
        truncated.pop_back();
        CHECK_THROWS(cache.restore(truncated), UnsupportedOperationError);
        std::vector<uint8_t> trailing = snapshot;
        trailing.push_back(0);
        CHECK_THROWS(cache.restore(trailing), UnsupportedOperationError);
    }
}

void test_kv_cache_quantized() {
    CHECK(kv_type_name(kv_type_from_string("f32")) == "f32");
    CHECK(kv_type_name(kv_type_from_string("q8_0")) == "q8_0");
    CHECK(kv_type_name(kv_type_from_string("q4_0")) == "q4_0");
    CHECK_THROWS(kv_type_from_string("nope"), KVError);

    for (const std::string dtype : {"q8_0", "q4_0"}) {
        KVCacheSpec spec;
        spec.layer_count = 2;
        spec.kv_heads_per_layer = {1, 2};
        spec.head_dim = 32;
        spec.capacity = 5;
        spec.element_bytes = 1;
        spec.dtype = dtype;
        ReferenceKVCache cache(spec);
        CHECK(cache.memory_bytes() == spec.total_bytes());
        CHECK(spec.total_bytes() < static_cast<uint64_t>(spec.capacity * 2 * 32 * 2 * 4));

        std::vector<float> keys(32);
        std::vector<float> values(32);
        for (int index = 0; index < 32; ++index) {
            keys[static_cast<size_t>(index)] = static_cast<float>(index - 16) / 4.0f;
            values[static_cast<size_t>(index)] = static_cast<float>(16 - index) / 8.0f;
        }
        cache.write(0, 0, keys, values);
        std::vector<float> key_out;
        std::vector<float> value_out;
        cache.read(0, 0, key_out, value_out);
        const double tolerance = dtype == "q8_0" ? 0.05 : 0.70;
        double max_error = 0.0;
        for (size_t index = 0; index < keys.size(); ++index) {
            max_error = std::max(
                max_error, static_cast<double>(std::fabs(key_out[index] - keys[index])));
            max_error = std::max(
                max_error, static_cast<double>(std::fabs(value_out[index] - values[index])));
        }
        CHECK(max_error <= tolerance);

        std::vector<float> second(32);
        for (int index = 0; index < 32; ++index) {
            second[static_cast<size_t>(index)] = static_cast<float>(index) / 3.0f - 2.0f;
        }
        cache.write(0, 1, second, second);
        std::vector<float> range_keys;
        std::vector<float> range_values;
        cache.read_range(0, 2, range_keys, range_values);
        CHECK(range_keys.size() == 2 * 32);
        double range_error = 0.0;
        for (size_t index = 0; index < keys.size(); ++index) {
            range_error = std::max(
                range_error, static_cast<double>(std::fabs(range_keys[index] - keys[index])));
            range_error = std::max(
                range_error,
                static_cast<double>(std::fabs(range_keys[32 + index] - second[index])));
        }
        CHECK(range_error <= tolerance);

        cache.write(1, 2, std::vector<float>(64, 1.5f), std::vector<float>(64, -1.5f));
        CHECK(cache.length() == 3);
        cache.read_range(1, 3, range_keys, range_values);
        CHECK(range_keys.size() == 3 * 64);
        CHECK(std::fabs(range_keys[2 * 64] - 1.5f) <= tolerance);

        cache.reset();
        CHECK(cache.length() == 0);
        CHECK_THROWS(cache.read(0, 0, key_out, value_out), KVError);
    }

    KVCacheSpec invalid;
    invalid.layer_count = 1;
    invalid.kv_heads_per_layer = {1};
    invalid.head_dim = 8;
    invalid.capacity = 4;
    invalid.element_bytes = 1;
    invalid.dtype = "q8_0";
    CHECK_THROWS(ReferenceKVCache(invalid), KVError);
}

void test_kv_cache_swa() {
    KVCacheSpec spec;
    spec.layer_count = 2;
    spec.kv_heads_per_layer = {1, 1};
    spec.head_dim = 32;
    spec.capacity = 10;
    spec.capacity_per_layer = {4, 10};
    spec.element_bytes = 4;
    spec.dtype = "f32";
    ReferenceKVCache cache(spec);
    CHECK(cache.memory_bytes() == spec.total_bytes());
    CHECK(spec.layer_capacity(0) == 4);
    CHECK(spec.layer_capacity(1) == 10);

    for (int position = 0; position < 10; ++position) {
        std::vector<float> keys(32, static_cast<float>(position));
        std::vector<float> values(32, static_cast<float>(position) + 0.5f);
        cache.write(0, position, keys, values);
        cache.write(1, position, keys, values);
    }
    std::vector<float> keys;
    std::vector<float> values;
    cache.read_window(0, 6, 9, keys, values);
    CHECK(keys.size() == 4 * 32);
    CHECK(keys[0] == 6.0f);
    CHECK(keys[3 * 32] == 9.0f);
    CHECK(values[0] == 6.5f);
    CHECK_THROWS(cache.read(0, 5, keys, values), KVError);
    CHECK_THROWS(cache.read_window(0, 5, 9, keys, values), KVError);
    cache.read(0, 9, keys, values);
    CHECK(keys[0] == 9.0f);
    cache.read(1, 0, keys, values);
    CHECK(keys[0] == 0.0f);
}

void test_kv_paged() {
    KVCacheSpec spec;
    spec.layer_count = 1;
    spec.kv_heads_per_layer = {1};
    spec.head_dim = 32;
    spec.capacity = 32;
    spec.element_bytes = 4;
    spec.dtype = "f32";
    spec.paged = true;
    spec.block_size = 8;
    spec.sinks = 8;
    spec.recent = 8;
    spec.paged_per_layer = {1};
    spec.capacity_per_layer = {16};
    ReferenceKVCache cache(spec);
    CHECK(spec.total_bytes() == 2ull * 16ull * 32ull * 4ull);
    for (int position = 0; position < 32; ++position) {
        std::vector<float> keys(32, static_cast<float>(position));
        std::vector<float> values(32, static_cast<float>(position) + 0.5f);
        cache.write(0, position, keys, values);
    }
    CHECK(cache.block_mapped(0, 0));
    CHECK(!cache.block_mapped(0, 1));
    CHECK(!cache.block_mapped(0, 2));
    CHECK(cache.block_mapped(0, 3));
    std::vector<float> keys;
    std::vector<float> values;
    CHECK(cache.read_block(0, 0, keys, values));
    CHECK(keys[0] == 0.0f);
    CHECK(!cache.read_block(0, 1, keys, values));
    CHECK(cache.read_block(0, 3, keys, values));
    CHECK(keys[0] == 24.0f);
    cache.read_window(0, 0, 7, keys, values);
    CHECK(keys[0] == 0.0f);
    CHECK(keys[7 * 32] == 7.0f);
    cache.read_window(0, 24, 31, keys, values);
    CHECK(keys[0] == 24.0f);
    CHECK_THROWS(cache.read_window(0, 8, 8, keys, values), KVError);

    KVCacheSpec linear = spec;
    linear.paged = false;
    linear.paged_per_layer = {0};
    linear.sinks = 0;
    linear.recent = 0;
    linear.capacity_per_layer = {32};
    ReferenceKVCache plain(linear);
    for (int position = 0; position < 32; ++position) {
        std::vector<float> k(32, static_cast<float>(position));
        std::vector<float> v(32, static_cast<float>(position) + 0.5f);
        plain.write(0, position, k, v);
    }
    plain.read_window(0, 0, 31, keys, values);
    CHECK(keys[0] == 0.0f);
    CHECK(keys[31 * 32] == 31.0f);
}

void test_smollm3_layouts() {
    // Reconstruct every byte, including the last scale and signed zero bits.
    std::vector<uint8_t> data(64 * 210), restored(data.size());
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i * 13 + i / 211);
    const auto packed = smollm3::pack_q6(data.data(), data.size());
    CHECK(packed.size() == data.size());
    for (size_t b = 0; b < 64; ++b) {
        const auto *tile = packed.data() + (b / 32) * 6720;
        std::copy_n(tile + b % 32 * 192, 192, restored.begin() + b * 210);
        std::copy_n(tile + 6144 + b % 32 * 18, 18, restored.begin() + b * 210 + 192);
    }
    CHECK(restored == data);
    constexpr size_t rows = 6, blocks = 3;
    const auto *up = data.data() + rows * blocks * 144;
    const auto pair = smollm3::interleave_q4(data.data(), up, rows, blocks);
    CHECK(pair.size() == rows * blocks * 288);
    for (size_t r = 0; r < rows; ++r) {
        for (size_t b = 0; b < blocks; ++b) {
            const auto *g = pair.data() + ((r / 2 * blocks + b) * 4 + r % 2) * 144;
            const size_t offset = (r * blocks + b) * 144;
            CHECK(std::equal(g, g + 144, data.data() + offset));
            CHECK(std::equal(g + 288, g + 432, up + offset));
        }
    }
    bool incomplete = false, odd = false;
    try { smollm3::pack_q6(data.data(), data.size() - 1); }
    catch (const std::invalid_argument &) { incomplete = true; }
    try { smollm3::interleave_q4(data.data(), up, rows - 1, blocks); }
    catch (const std::invalid_argument &) { odd = true; }
    CHECK(incomplete && odd);
}

void test_intel_sg8_requirements() {
    OpenCLDeviceInfo device;
    device.fp16 = true;
    device.subgroup_sizes = {8, 16, 32};
    device.extensions = "cl_khr_subgroups cl_intel_required_subgroup_size cl_intel_subgroups_short";
    CHECK(!device.supports_intel_sg8_blocks());
    device.extensions += " cl_intel_subgroups";
    CHECK(device.supports_intel_sg8_blocks());
    device.fp16 = false;
    device.half_storage_forced = true;
    CHECK(!device.supports_intel_sg8_blocks());
    device.fp16 = true;
    device.subgroup_sizes = {16, 32};
    CHECK(!device.supports_intel_sg8_blocks());
}

void test_smollm3_rewind() {
    // A small dense decoder exercises the actual attention and KV path even
    // in CI without a GGUF. The edited suffix must reproduce clean logits.
    LlamaWeights weights;
    auto & spec = weights.architecture;
    spec.architecture = "smollm3";
    spec.context_length = 96;
    spec.vocab_size = 32;
    spec.block_count = 2;
    spec.head_count = {4, 4};
    spec.head_count_kv = {2, 2};
    spec.key_length = spec.value_length = spec.rope_dimension_count = 4;
    spec.embedding_length = spec.feed_forward_length = 16;
    auto matrix = [](int rows) {
        CpuMatrix m;
        m.rows = rows;
        m.cols = 16;
        for (int i = 0; i < rows * 16; ++i) m.f32.push_back(0.1f * std::sin(i * 0.7f));
        return m;
    };
    weights.token_embd = matrix(32);
    weights.output_norm.assign(16, 1.0f);
    LayerWeights layer;
    layer.attn_norm = layer.ffn_norm = weights.output_norm;
    layer.wq = layer.wo = layer.w_gate = layer.w_up = layer.w_down = matrix(16);
    layer.wk = layer.wv = matrix(8);
    weights.layers.assign(2, layer);

    LlamaCpu warm(weights, 96), clean(weights, 96);
    std::vector<int32_t> prefix(40, 2);
    warm.forward(prefix, 0, LogitRows::none);
    warm.forward({7, 8, 9}, 40, LogitRows::none);
    CHECK(!warm.rewind_dense(44));
    CHECK(warm.position() == 43);
    CHECK(warm.rewind_dense(40));
    CHECK(warm.position() == 40);
    prefix.insert(prefix.end(), {3, 5});
    const auto edited = warm.forward({3, 5}, std::nullopt, LogitRows::last);
    CHECK(edited == clean.forward(prefix, 0, LogitRows::last));

    LlamaCpu paged(weights, 96, nullptr, 8, "f32", true, true, 8);
    CHECK(!paged.rewind_dense(0));
    spec.architecture = "lfm2";
    spec.shortconv_l_cache = 3;
    LlamaCpu recurrent(weights, 96);
    CHECK(!recurrent.rewind_dense(0));
}

void test_cpu_paged_kv() {
    const std::string path = test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP CPU paged KV: model not found at " << path << "\n";
        return;
    }
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const LlamaWeights weights = load_llama_weights(model, spec, true);
    const std::vector<int32_t> prompt = {1, 400, 500};
    LlamaCpu reference(weights, 64, nullptr, 8, "f16", true, false, 8, 0, 0);
    LlamaCpu paged(weights, 64, nullptr, 8, "f16", true, true, 8, 0, 0);
    LlamaCpu evict(weights, 64, nullptr, 8, "f16", true, true, 8, 0, 32);
    const std::vector<float> a = reference.forward(prompt, 0, LogitRows::last);
    const std::vector<float> b = paged.forward(prompt, 0, LogitRows::last);
    const std::vector<float> c = evict.forward(prompt, 0, LogitRows::last);
    CHECK(a.size() == b.size());
    CHECK(a.size() == c.size());
    double plain_error = 0.0;
    double evict_error = 0.0;
    for (size_t index = 0; index < a.size(); ++index) {
        plain_error = std::max(plain_error,
                               static_cast<double>(std::fabs(a[index] - b[index])));
        evict_error = std::max(evict_error,
                               static_cast<double>(std::fabs(a[index] - c[index])));
    }
    CHECK(plain_error <= 1e-4);
    CHECK(evict_error <= 1e-4);
    CHECK(evict.kv_bytes() < paged.kv_bytes());
}

void test_cpu_swa_kv() {
    if (!file_exists(gemma3_model_path())) {
        std::cout << "SKIP CPU SWA KV: model not found at " << gemma3_model_path() << "\n";
        return;
    }
    GgufModel model(gemma3_model_path(), std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    if (spec.sliding_window <= 0) {
        std::cout << "SKIP CPU SWA KV: model has no sliding window\n";
        return;
    }
    const LlamaWeights weights = load_llama_weights(model, spec, true);
    const int64_t context = std::max<int64_t>(1024, spec.sliding_window * 2);
    std::vector<int32_t> prompt(static_cast<size_t>(spec.sliding_window + 128), 100);
    LlamaCpu swa(weights, context, nullptr, 8, "f16", true);
    LlamaCpu full(weights, context, nullptr, 8, "f16", false);
    const std::vector<float> swa_logits = swa.forward(prompt, 0, LogitRows::last);
    const std::vector<float> full_logits = full.forward(prompt, 0, LogitRows::last);
    CHECK(swa_logits.size() == full_logits.size());
    double max_abs = 0.0;
    for (size_t index = 0; index < swa_logits.size(); ++index) {
        max_abs = std::max(
            max_abs, static_cast<double>(std::fabs(swa_logits[index] - full_logits[index])));
    }
    CHECK(max_abs <= 1e-4);
    CHECK(swa.kv_bytes() < full.kv_bytes());
}

struct GgufBuilder {
    std::string data;

    void u32(uint32_t value) { data.append(reinterpret_cast<const char *>(&value), 4); }
    void u64(uint64_t value) { data.append(reinterpret_cast<const char *>(&value), 8); }
    void string_value(const std::string & value) {
        u64(value.size());
        data += value;
    }
    void align(size_t alignment) {
        while (data.size() % alignment != 0) {
            data.push_back('\0');
        }
    }
};

std::string write_synthetic_gguf(const std::string & name, bool bad_magic, bool bad_version,
                                 bool bad_offset, bool bad_type, bool truncate) {
    GgufBuilder builder;
    builder.data = bad_magic ? "GGUX" : "GGUF";
    builder.u32(bad_version ? 1 : 3);
    builder.u64(1); // tensor count
    builder.u64(2); // metadata count
    builder.string_value("general.architecture");
    builder.u32(8); // string
    builder.string_value("llama");
    builder.string_value("general.alignment");
    builder.u32(4); // uint32
    builder.u32(32);
    builder.string_value("token_embd.weight");
    builder.u32(2);
    builder.u64(4);
    builder.u64(2);
    builder.u32(bad_type ? 4 : 0); // F32 or removed type 4
    builder.u64(bad_offset ? 1 : 0);
    builder.align(32);
    for (int index = 0; index < 8; ++index) {
        const float value = static_cast<float>(index);
        builder.data.append(reinterpret_cast<const char *>(&value), sizeof(value));
    }
    if (truncate) {
        builder.data.resize(builder.data.size() - 8);
    }
    const std::string path = scratch_dir() + "/ih-test-" + name + ".gguf";
    atomic_write_text(path, builder.data);
    return path;
}

std::string write_synthetic_split_gguf() {
    const std::string first = scratch_dir() + "/ih-test-split-00001-of-00002.gguf";
    const std::string second = scratch_dir() + "/ih-test-split-00002-of-00002.gguf";
    auto make_shard = [](const char * tensor_name, uint64_t dim0, uint64_t dim1,
                         const std::vector<float> & values) {
        GgufBuilder builder;
        builder.data = "GGUF";
        builder.u32(3);
        builder.u64(1); // tensor count
        builder.u64(2); // metadata count
        builder.string_value("general.architecture");
        builder.u32(8); // string
        builder.string_value("llama");
        builder.string_value("general.alignment");
        builder.u32(4); // uint32
        builder.u32(32);
        builder.string_value(tensor_name);
        builder.u32(2);
        builder.u64(dim0);
        builder.u64(dim1);
        builder.u32(0); // F32
        builder.u64(0);
        builder.align(32);
        for (float value : values) {
            builder.data.append(reinterpret_cast<const char *>(&value), sizeof(value));
        }
        return builder.data;
    };
    atomic_write_text(first, make_shard("token_embd.weight", 4, 2,
                                        {0, 1, 2, 3, 4, 5, 6, 7}));
    atomic_write_text(second, make_shard("output_norm.weight", 4, 1, {1, 2, 3, 4}));
    return first;
}

void test_gguf_split_shards() {
    const std::string first = write_synthetic_split_gguf();
    const std::string second = scratch_dir() + "/ih-test-split-00002-of-00002.gguf";
    GgufModel model(first, std::nullopt, false);
    model.open();
    CHECK(model.shards().size() == 2);
    CHECK(model.tensors().size() == 2);
    CHECK(model.tensor("token_embd.weight").shard_index == 0);
    CHECK(model.tensor("output_norm.weight").shard_index == 1);
    CHECK(model.tensor_bytes("token_embd.weight").size() == 32);
    CHECK(model.tensor_bytes("output_norm.weight").size() == 16);
    const TensorView first_view = model.tensor_view("token_embd.weight");
    const TensorView second_view = model.tensor_view("output_norm.weight");
#if defined(__unix__) || defined(__APPLE__)
    const char * disable = std::getenv("IH_NO_MMAP");
    if (disable == nullptr || *disable == '\0' || std::strcmp(disable, "0") == 0) {
        CHECK(first_view.valid());
        CHECK(second_view.valid());
    }
#endif
    if (first_view.valid() && second_view.valid()) {
        CHECK(first_view.size == 32);
        CHECK(second_view.size == 16);
        CHECK(first_view.owner != second_view.owner);
    }
    std::filesystem::remove(second);
    GgufModel missing(first, std::nullopt, false);
    CHECK_THROWS(missing.open(), ModelFormatError);
}

void test_gguf_reader() {
    const std::string valid = write_synthetic_gguf("valid", false, false, false, false, false);
    GgufModel model(valid, std::nullopt, false);
    model.open();
    CHECK(model.version() == 3);
    CHECK(model.tensors().size() == 1);
    CHECK(model.tensor("token_embd.weight").type_name == "F32");
    CHECK(model.tensor("token_embd.weight").nbytes == 32);
    CHECK(model.tensor_bytes("token_embd.weight").size() == 32);
    CHECK(model.architecture().value_or("") == "llama");

    const auto expect_failure = [](const std::string & path) {
        GgufModel broken(path, std::nullopt, false);
        try {
            broken.open();
            return false;
        } catch (const Error &) {
            return true;
        }
    };
    CHECK(expect_failure(write_synthetic_gguf("magic", true, false, false, false, false)));
    CHECK(expect_failure(write_synthetic_gguf("version", false, true, false, false, false)));
    CHECK(expect_failure(write_synthetic_gguf("offset", false, false, true, false, false)));
    CHECK(expect_failure(write_synthetic_gguf("type", false, false, false, true, false)));
    CHECK(expect_failure(write_synthetic_gguf("truncated", false, false, false, false, true)));
    CHECK_THROWS(ggml_type_by_id(4), UnsupportedModelError);
}

void test_plan() {
    const std::string path = write_synthetic_gguf("plan", false, false, false, false, false);
    GgufModel model(path, std::nullopt, false);
    model.open();
    ArchitectureSpec spec;
    spec.architecture = "llama";
    spec.name = "synthetic";
    spec.block_count = 1;
    spec.embedding_length = 4;
    spec.feed_forward_length = 8;
    spec.head_count = {1};
    spec.head_count_kv = {1};
    spec.key_length = 4;
    spec.value_length = 4;
    spec.rms_epsilon = 1e-5;
    spec.rope_dimension_count = 4;
    spec.rope_freq_base = 10000.0;
    spec.context_length = 8;
    spec.vocab_size = 2;
    const ExecutionPlan plan = make_plan(model, spec, "cpu", 4, std::nullopt, std::nullopt,
                                         std::nullopt, 1, "f16", std::nullopt);
    CHECK(plan.kv_bytes_per_token == 16);
    CHECK(plan.kv_bytes_total == 64);
    CHECK(plan.weights_bytes == 32);
    CHECK(plan.total_memory_bytes_estimated() > 0);
    CHECK_THROWS(make_plan(model, spec, "cpu", 9, std::nullopt, std::nullopt, std::nullopt, 1,
                           "f16", std::nullopt),
                 PlanError);
    CHECK_THROWS(make_plan(model, spec, "vulkan", 4, std::nullopt, std::nullopt, std::nullopt,
                           1, "f16", std::nullopt),
                 PlanError);
}

void test_tokenizer_against_reference() {
    if (!file_exists(model_path())) {
        std::cout << "SKIP tokenizer integration: model not found at " << model_path() << "\n";
        return;
    }
    GgufModel model(model_path(), std::nullopt, false);
    model.open();
    const GgufTokenizer tokenizer = GgufTokenizer::from_gguf(model.metadata());
    CHECK(tokenizer.metadata().vocab_size == 128256);
    CHECK(tokenizer.metadata().pre == "llama-bpe");
    CHECK(tokenizer.metadata().bos_id.value_or(-1) == 128000);

    struct Reference {
        const char * file;
        bool add_special;
    };
    for (const Reference & reference :
         {Reference{"tokenizer_reference.bin", true},
          Reference{"tokenizer_reference_nobos.bin", false}}) {
        std::ifstream in(fixture_path(reference.file), std::ios::binary);
        CHECK(static_cast<bool>(in));
        for (const auto & prompt : canonical_prompts()) {
            int32_t count = 0;
            in.read(reinterpret_cast<char *>(&count), sizeof(count));
            std::vector<int32_t> expected(static_cast<size_t>(count));
            in.read(reinterpret_cast<char *>(expected.data()),
                    static_cast<std::streamsize>(count * sizeof(int32_t)));
            const auto actual =
                tokenizer.encode(prompt.text, reference.add_special, true);
            if (actual != expected) {
                std::cerr << "tokenizer mismatch " << prompt.id << " (" << reference.file
                          << ")\n  actual:   ";
                for (int32_t value : actual) std::cerr << value << " ";
                std::cerr << "\n  expected: ";
                for (int32_t value : expected) std::cerr << value << " ";
                std::cerr << "\n";
            }
            CHECK(actual == expected);
        }
    }
    CHECK(byte_decode_text(byte_encode_text("Hola, mundo")) == "Hola, mundo");
}

void test_spm_tokenizer() {
    if (!file_exists(spm_model_path())) {
        std::cout << "SKIP SPM tokenizer: model not found at " << spm_model_path() << "\n";
        return;
    }
    GgufModel model(spm_model_path(), std::nullopt, false);
    model.open();
    const GgufTokenizer tokenizer = GgufTokenizer::from_gguf(model.metadata());
    CHECK(tokenizer.metadata().model == "llama");
    CHECK(tokenizer.metadata().pre == "spm");
    CHECK(tokenizer.metadata().add_bos);
    CHECK(tokenizer.metadata().bos_id.value_or(-1) == 1);
    CHECK(tokenizer.metadata().eos_id.value_or(-1) == 2);
    CHECK(tokenizer.metadata().unk_id.value_or(-1) == 0);

    // Reference IDs from llama-tokenize (llama.cpp) on the same GGUF.
    CHECK(tokenizer.encode("Hello world, this is a longer test prompt for the draft encoder.", true, true) ==
          (std::vector<int32_t>{1, 346, 306, 414, 263, 304, 341}));
    CHECK(tokenizer.encode("Once upon a time", true, true) ==
          (std::vector<int32_t>{1, 403, 407, 261, 378}));
    CHECK(tokenizer.encode(" Hello", true, true) ==
          (std::vector<int32_t>{1, 410, 346, 306, 414}));

    // Unknown codepoints become their UTF-8 bytes through <0xXX> tokens. The
    // byte vocabulary starts at id 3 (id 0 is <unk>, 1 <s>, 2 </s>).
    const auto unknown = tokenizer.encode("\xE4\xBD\xA0", true, true);  // 你
    CHECK(unknown.size() == 5);  // <s>, ▁, <0xE4>, <0xBD>, <0xA0>
    CHECK(unknown[2] == 3 + 0xE4);
    CHECK(unknown[3] == 3 + 0xBD);
    CHECK(unknown[4] == 3 + 0xA0);

    // Byte tokens decode back to raw bytes and ▁ decodes to a space.
    CHECK(tokenizer.decode({3 + 0xE4, 3 + 0xBD, 3 + 0xA0}, false) == "\xE4\xBD\xA0");
    CHECK(tokenizer.decode({410}, false) == " ");
}

void test_chat_templates() {
    const std::vector<ChatMessage> messages = {
        {"system", "You are a helpful assistant."},
        {"user", "Hola, quien eres?"},
        {"assistant", "Soy un asistente local."},
        {"user", "Resume en una frase."},
    };
    // Expected bytes produced by llama.cpp's llama_chat_apply_template
    // (tools/chat_prompt_ref.cpp) for the same conversation.
    const std::string chatml =
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nHola, quien eres?<|im_end|>\n"
        "<|im_start|>assistant\nSoy un asistente local.<|im_end|>\n"
        "<|im_start|>user\nResume en una frase.<|im_end|>\n"
        "<|im_start|>assistant\n";
    const std::string llama3 =
        "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nHola, quien eres?<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\nSoy un asistente local.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nResume en una frase.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n";
    const std::string granite =
        "<|start_of_role|>system<|end_of_role|>You are a helpful assistant.<|end_of_text|>\n"
        "<|start_of_role|>user<|end_of_role|>Hola, quien eres?<|end_of_text|>\n"
        "<|start_of_role|>assistant<|end_of_role|>Soy un asistente local.<|end_of_text|>\n"
        "<|start_of_role|>user<|end_of_role|>Resume en una frase.<|end_of_text|>\n"
        "<|start_of_role|>assistant<|end_of_role|>";
    const std::string olmo =
        "<|system|>\nYou are a helpful assistant."
        "<|user|>\nHola, quien eres?"
        "<|assistant|>\nSoy un asistente local."
        "<|user|>\nResume en una frase."
        "<|assistant|>";
    const std::string gemma3 =
        "<start_of_turn>user\nYou are a helpful assistant.\n\nHola, quien eres?<end_of_turn>\n"
        "<start_of_turn>model\nSoy un asistente local.<end_of_turn>\n"
        "<start_of_turn>user\nResume en una frase.<end_of_turn>\n"
        "<start_of_turn>model\n";

    CHECK(render_chat_prompt(ChatFamily::chatml, messages, true) == chatml);
    CHECK(render_chat_prompt(ChatFamily::llama3, messages, true) == llama3);
    CHECK(render_chat_prompt(ChatFamily::granite, messages, true) == granite);
    CHECK(render_chat_prompt(ChatFamily::olmo, messages, true) == olmo);
    CHECK(render_chat_prompt(ChatFamily::gemma3, messages, true) == gemma3);

    Metadata chatml_meta;
    chatml_meta["tokenizer.chat_template"].type = MetaType::string;
    chatml_meta["tokenizer.chat_template"].string_value = "{{ '<|im_start|>' }}";
    CHECK(detect_chat_family(chatml_meta) == ChatFamily::chatml);
    Metadata llama_meta;
    llama_meta["tokenizer.chat_template"].type = MetaType::string;
    llama_meta["tokenizer.chat_template"].string_value = "{{ '<|start_header_id|>' }}";
    CHECK(detect_chat_family(llama_meta) == ChatFamily::llama3);
    Metadata granite_meta;
    granite_meta["tokenizer.chat_template"].type = MetaType::string;
    granite_meta["tokenizer.chat_template"].string_value = "{{ '<|start_of_role|>' }}";
    CHECK(detect_chat_family(granite_meta) == ChatFamily::granite);
    Metadata olmo_meta;
    olmo_meta["tokenizer.chat_template"].type = MetaType::string;
    olmo_meta["tokenizer.chat_template"].string_value = "{{ '<|user|>' }}{{ '<|assistant|>' }}";
    CHECK(detect_chat_family(olmo_meta) == ChatFamily::olmo);
    Metadata gemma3_meta;
    gemma3_meta["tokenizer.chat_template"].type = MetaType::string;
    gemma3_meta["tokenizer.chat_template"].string_value = "{{ '<start_of_turn>' }}";
    CHECK(detect_chat_family(gemma3_meta) == ChatFamily::gemma3);

    // Greedy sampler picks the maximum; temperature with top_k=1 must too.
    const float row[4] = {-1.0f, 2.5f, 0.0f, 2.0f};
    SamplerParams greedy;
    std::mt19937_64 rng(7);
    CHECK(sample_token(row, 4, greedy, rng) == 1);
    SamplerParams hot;
    hot.temperature = 0.8;
    hot.top_k = 1;
    CHECK(sample_token(row, 4, hot, rng) == 1);
    SamplerParams seeded;
    seeded.temperature = 0.9;
    seeded.seed = 42;
    std::mt19937_64 rng_a(42);
    std::mt19937_64 rng_b(42);
    CHECK(sample_token(row, 4, seeded, rng_a) == sample_token(row, 4, seeded, rng_b));
}

void test_chat_template_renderer() {
    Metadata known;
    known["tokenizer.chat_template"].type = MetaType::string;
    known["tokenizer.chat_template"].string_value =
        "{{ '<|im_start|>' }}{% raw %}unsupported{% endraw %}";
    const ChatTemplate known_template = ChatTemplate::from_metadata(known);
    CHECK(known_template.known());
    CHECK(known_template.name() == "chatml");
    std::vector<ChatMessage> messages;
    messages.push_back({"user", "hi"});
    messages.push_back({"assistant", "yo"});
    // Unsupported Jinja falls back to the hardcoded, byte-validated renderer.
    CHECK(known_template.render(messages, true) ==
          render_chat_prompt(ChatFamily::chatml, messages, true));

    Metadata custom;
    custom["tokenizer.chat_template"].type = MetaType::string;
    custom["tokenizer.chat_template"].string_value =
        "{% for message in messages %}{{ message.role }}: {{ message.content }}\n"
        "{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}";
    const ChatTemplate custom_template = ChatTemplate::from_metadata(custom);
    CHECK(!custom_template.known());
    CHECK(custom_template.name() == "jinja");
    CHECK(custom_template.render(messages, true) ==
          "user: hi\nassistant: yo\nassistant: ");

    Metadata smol;
    smol["tokenizer.chat_template"].type = MetaType::string;
    smol["tokenizer.chat_template"].string_value =
        "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
        "{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by "
        "Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + "
        "message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}"
        "{{ '<|im_start|>assistant\n' }}{% endif %}";
    const ChatTemplate smol_template = ChatTemplate::from_metadata(smol);
    CHECK(smol_template.known());
    std::vector<ChatMessage> single;
    single.push_back({"user", "Hello"});
    const std::string rendered = smol_template.render(single, true);
    CHECK(rendered.find("<|im_start|>user\nHello<|im_end|>\n") != std::string::npos);
    CHECK(rendered.find("<|im_start|>assistant\n") != std::string::npos);
    CHECK(rendered.find("You are a helpful AI assistant named SmolLM") != std::string::npos);

    Metadata set_template;
    set_template["tokenizer.chat_template"].type = MetaType::string;
    set_template["tokenizer.chat_template"].string_value =
        "{% if messages[0]['role'] == 'system' %}{% set prefix = messages[0]['content'] %}"
        "{% else %}{% set prefix = 'none' %}{% endif %}{{ prefix }}";
    const ChatTemplate set_rendered = ChatTemplate::from_metadata(set_template);
    CHECK(set_rendered.render(messages, false) == "none");

    Metadata negated;
    negated["tokenizer.chat_template"].type = MetaType::string;
    negated["tokenizer.chat_template"].string_value =
        "{% if tools is not none %}T{% else %}N{% endif %}";
    const ChatTemplate negated_template = ChatTemplate::from_metadata(negated);
    CHECK(negated_template.render(messages, false) == "N");
    CHECK(negated_template.render(messages, false, {Json::object()}) == "T");

    Metadata filters;
    filters["tokenizer.chat_template"].type = MetaType::string;
    filters["tokenizer.chat_template"].string_value =
        "{{ messages | length }}|{{ 'a-b' | replace('-', '_') }}|"
        "{{ tools | tojson(indent=2) }}";
    const ChatTemplate filters_template = ChatTemplate::from_metadata(filters);
    const std::string filtered = filters_template.render(
        messages, false, {Json::parse(R"({"name":"x"})")});
    CHECK(filtered.find("2|a_b|") == 0);
    CHECK(filtered.find("\"name\": \"x\"") != std::string::npos);
    CHECK(filtered.find("\n  ") != std::string::npos);

    Metadata methods;
    methods["tokenizer.chat_template"].type = MetaType::string;
    methods["tokenizer.chat_template"].string_value =
        "{% if messages[0]['role'] == 'system' %}"
        "{% set clean = messages[0]['content'].replace('/no_think', '').rstrip() %}"
        "{% endif %}{{ clean }}|{{ '\\nANSWER\\n'.lstrip('\\n').rstrip('\\n') }}";
    const ChatTemplate methods_template = ChatTemplate::from_metadata(methods);
    std::vector<ChatMessage> method_messages{{"system", "Hola /no_think   "}};
    CHECK(methods_template.render(method_messages, false) == "Hola|ANSWER");

    Metadata thinking_toggle;
    thinking_toggle["tokenizer.chat_template"].type = MetaType::string;
    thinking_toggle["tokenizer.chat_template"].string_value =
        "{% if enable_thinking %}T{% else %}F{% endif %}|"
        "{% if '/no_think' in messages[0]['content'] %}N{% else %}Y{% endif %}|"
        "{{ messages[0]['content'].replace('/no_think', '').rstrip() }}";
    const ChatTemplate toggle_template = ChatTemplate::from_metadata(thinking_toggle);
    std::vector<ChatMessage> toggle_messages{{"system", "Eres Genesys Desktop Agent"}};
    CHECK(toggle_template.render(toggle_messages, false, {}, false) ==
          "F|N|Eres Genesys Desktop Agent");
    CHECK(toggle_template.render(toggle_messages, false, {}, true) ==
          "T|Y|Eres Genesys Desktop Agent");
    std::vector<ChatMessage> user_only{{"user", "Hola"}};
    CHECK(toggle_template.render(user_only, false, {}, false) == "F|N|");

    Metadata whitespace;
    whitespace["tokenizer.chat_template"].type = MetaType::string;
    whitespace["tokenizer.chat_template"].string_value =
        "A \n{%- if true -%}\n B \n{%- endif -%}\n C";
    const ChatTemplate whitespace_template = ChatTemplate::from_metadata(whitespace);
    CHECK(whitespace_template.render(messages, false) == "ABC");

    Metadata comment_whitespace;
    comment_whitespace["tokenizer.chat_template"].type = MetaType::string;
    comment_whitespace["tokenizer.chat_template"].string_value =
        "A \n{#- comment -#}\n B";
    const ChatTemplate comment_template =
        ChatTemplate::from_metadata(comment_whitespace);
    CHECK(comment_template.render(messages, false) == "AB");

    Metadata tools_without_template;
    tools_without_template["tokenizer.chat_template"].type = MetaType::string;
    tools_without_template["tokenizer.chat_template"].string_value =
        "{{ '<|im_start|>' }}{{ message.role }}";
    const ChatTemplate tools_without =
        ChatTemplate::from_metadata(tools_without_template);
    const std::string hardcoded_tools =
        tools_without.render(messages, true, {Json::parse(R"({"name":"x"})")});
    CHECK(hardcoded_tools.find("# Tools") != std::string::npos);

    Metadata tools_with;
    tools_with["tokenizer.chat_template"].type = MetaType::string;
    tools_with["tokenizer.chat_template"].string_value = "{{ tools | length }}";
    const ChatTemplate tools_template = ChatTemplate::from_metadata(tools_with);
    CHECK(tools_template.render(messages, false, {Json::parse(R"({"name":"x"})")}) == "1");

    Metadata missing_include;
    missing_include["tokenizer.chat_template"].type = MetaType::string;
    missing_include["tokenizer.chat_template"].string_value =
        "{{ '<|im_start|>' }}{% include \"missing.jinja\" %}";
    const ChatTemplate missing_include_template =
        ChatTemplate::from_metadata(missing_include);
    bool include_threw = false;
    try {
        missing_include_template.render(messages, false);
    } catch (const std::exception &) {
        include_threw = true;
    }
    CHECK(include_threw);

    Metadata unsupported;
    unsupported["tokenizer.chat_template"].type = MetaType::string;
    unsupported["tokenizer.chat_template"].string_value = "{% raw %}x{% endraw %}";
    const ChatTemplate unsupported_template = ChatTemplate::from_metadata(unsupported);
    bool threw = false;
    try {
        unsupported_template.render(messages, false);
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw);
}

void test_chat_template_macros_includes() {
    Metadata macro_meta;
    macro_meta["tokenizer.chat_template"].type = MetaType::string;
    macro_meta["tokenizer.chat_template"].string_value =
        "{% macro greet(name, suffix='!') %}Hi {{ name }}{{ suffix }}{% endmacro %}"
        "{{ greet('A') }}";
    const ChatTemplate macro_template = ChatTemplate::from_metadata(macro_meta);
    std::vector<ChatMessage> messages;
    messages.push_back({"user", "hi"});
    CHECK(macro_template.render(messages, false) == "Hi A!");

    const auto root = std::filesystem::temp_directory_path() /
                      ("ih-chat-template-" + std::to_string(getpid()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    {
        std::ofstream macros(root / "macros.jinja");
        macros << "{% macro greet(name) %}Hi {{ name }}{% endmacro %}\n";
        std::ofstream part(root / "part.jinja");
        part << "[{{ messages[0].content }}]";
        std::ofstream escape(root.parent_path() / "escape.jinja");
        escape << "escape";
    }

    Metadata import_meta;
    import_meta["tokenizer.chat_template"].type = MetaType::string;
    import_meta["tokenizer.chat_template"].string_value =
        "{% import \"macros.jinja\" as m %}{{ m.greet(\"A\") }}";
    const ChatTemplate import_template =
        ChatTemplate::from_metadata(import_meta, "", root.string());
    CHECK(import_template.render(messages, false) == "Hi A");

    Metadata from_meta;
    from_meta["tokenizer.chat_template"].type = MetaType::string;
    from_meta["tokenizer.chat_template"].string_value =
        "{% from \"macros.jinja\" import greet %}{{ greet(\"B\") }}";
    const ChatTemplate from_template =
        ChatTemplate::from_metadata(from_meta, "", root.string());
    CHECK(from_template.render(messages, false) == "Hi B");

    Metadata include_meta;
    include_meta["tokenizer.chat_template"].type = MetaType::string;
    include_meta["tokenizer.chat_template"].string_value =
        "A{% include \"part.jinja\" %}B";
    const ChatTemplate include_template =
        ChatTemplate::from_metadata(include_meta, "", root.string());
    CHECK(include_template.render(messages, false) == "A[hi]B");

    Metadata escape_meta;
    escape_meta["tokenizer.chat_template"].type = MetaType::string;
    escape_meta["tokenizer.chat_template"].string_value =
        "{% include \"../escape.jinja\" %}";
    const ChatTemplate escape_template =
        ChatTemplate::from_metadata(escape_meta, "", root.string());
    bool threw = false;
    try {
        escape_template.render(messages, false);
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw);
    std::filesystem::remove_all(root);
}

void test_sampler_penalties_and_bias() {
    SamplerParams params;
    params.temperature = 0.0;
    std::vector<float> logits = {4.0f, 3.0f, 0.0f};
    params.repeat_penalty = 2.0;
    params.repeat_last_n = 8;
    apply_sampling_transforms(logits.data(), 3, params, {0});
    CHECK(std::fabs(logits[0] - 2.0f) < 1e-6f);
    std::mt19937_64 rng(1);
    CHECK(sample_token(logits.data(), 3, params, {0}, rng) == 1);

    std::vector<float> biased = {0.0f, 0.0f, 0.0f};
    SamplerParams bias;
    bias.logit_bias = {{2, 5.0f}};
    apply_sampling_transforms(biased.data(), 3, bias, {});
    CHECK(biased[2] == 5.0f);

    std::vector<float> penalized = {2.0f, 4.0f, 0.0f};
    SamplerParams presence;
    presence.presence_penalty = 1.0;
    presence.frequency_penalty = 1.0;
    presence.repeat_last_n = 8;
    apply_sampling_transforms(penalized.data(), 3, presence, {1, 1});
    CHECK(std::fabs(penalized[1] - 1.0f) < 1e-6f);
}

void test_stop_controller() {
    StopController controller({"\nUser"});
    StopController::Feed feed = controller.push("Hel");
    CHECK(feed.text == "Hel");
    CHECK(!feed.stopped);
    feed = controller.push("lo\nUs");
    CHECK(feed.text == "lo");
    CHECK(!feed.stopped);
    feed = controller.push("er!");
    CHECK(feed.text.empty());
    CHECK(feed.stopped);
    CHECK(feed.matched == "\nUser");

    StopController utf8({});
    feed = utf8.push(std::string("\xC3", 1));
    CHECK(feed.text.empty());
    feed = utf8.push(std::string("\xA9X", 2));
    CHECK(feed.text == "\xC3\xA9X");

    StopController early({"bc"});
    feed = early.push("abc");
    CHECK(feed.text == "a");
    CHECK(feed.stopped);
}

void test_generation_session_stop_string() {
    constexpr int64_t vocab = 4;
    int next = 0;
    GenerationForward forward = [&](const std::vector<int32_t> &, int64_t, LogitRows rows,
                                    int32_t *) {
        const int64_t positions = rows == LogitRows::all ? 1 : (rows == LogitRows::last ? 1 : 0);
        std::vector<float> out(static_cast<size_t>(positions * vocab), 0.0f);
        if (positions > 0) {
            out[static_cast<size_t>((next++) % vocab)] = 10.0f;
        }
        return out;
    };
    GenerationConfig config;
    config.context_length = 32;
    config.vocab_size = vocab;
    config.emit_stop_token = false;
    const char * pieces[] = {"a", "b", "c", "d"};
    config.token_text = [&](int32_t id) { return std::string(pieces[id % 4]); };
    GenerationSession session(config, forward, 0);

    GenerationRequest request;
    request.prompt_tokens = {0};
    request.max_new_tokens = 4;
    request.include_top_k = false;
    request.stop_strings = {"bc"};
    std::string streamed;
    request.hooks.text_delta = [&](const std::string & text) { streamed += text; };
    const GenerationResult result = session.generate(request);

    CHECK(result.output_text == "a");
    CHECK(streamed == "a");
    CHECK(result.finish_reason == "stop");
    CHECK(result.stop_reason == "stop_string");
}

struct GenerationCall {
    std::vector<int32_t> tokens;
    int64_t start = 0;
    LogitRows rows = LogitRows::last;
};

// Fake forward whose argmax depends on the absolute position. It lets the
// session tests exercise chunking, stops and greedy decoding without a model.
GenerationForward position_forward(int64_t vocab, std::vector<GenerationCall> * calls = nullptr) {
    return [vocab, calls](const std::vector<int32_t> & tokens, int64_t start, LogitRows rows,
                          int32_t *) {
        if (calls != nullptr) {
            calls->push_back({tokens, start, rows});
        }
        const int64_t positions = rows == LogitRows::all
                                      ? static_cast<int64_t>(tokens.size())
                                      : (rows == LogitRows::last ? 1 : 0);
        std::vector<float> out(static_cast<size_t>(positions * vocab), 0.0f);
        for (int64_t row = 0; row < positions; ++row) {
            const int64_t position = rows == LogitRows::all
                                         ? start + row
                                         : start + static_cast<int64_t>(tokens.size()) - 1;
            out[static_cast<size_t>(row * vocab + position % vocab)] = 10.0f;
        }
        return out;
    };
}

GenerationForward uniform_forward(int64_t vocab) {
    return [vocab](const std::vector<int32_t> & tokens, int64_t, LogitRows rows, int32_t *) {
        const int64_t positions = rows == LogitRows::all
                                      ? static_cast<int64_t>(tokens.size())
                                      : (rows == LogitRows::last ? 1 : 0);
        return std::vector<float>(static_cast<size_t>(positions * vocab), 1.0f);
    };
}

void test_generation_session_greedy() {
    constexpr int64_t vocab = 4;
    std::vector<GenerationCall> calls;
    GenerationConfig config;
    config.context_length = 32;
    config.vocab_size = vocab;
    config.max_batch = 0;
    GenerationSession session(config, position_forward(vocab, &calls), 0);

    GenerationRequest request;
    request.prompt_tokens = {1, 2, 3};
    request.max_new_tokens = 5;
    request.include_logits = true;
    request.include_top_k = false;
    request.sampler.temperature = 0.0;
    const GenerationResult result = session.generate(request);

    // Prefill reads position 2 -> token 2; decode advances 3, 4, 5, 6.
    CHECK(result.generated_tokens == std::vector<int32_t>({2, 3, 0, 1, 2}));
    CHECK(result.steps.size() == 5);
    CHECK(result.steps[0].logits.size() == static_cast<size_t>(vocab));
    CHECK(result.steps[0].top_k.empty());
    CHECK(result.stop_reason == "length");
    CHECK(calls.size() == 5);  // one prefill + four decode forwards
    CHECK(calls[0].tokens == std::vector<int32_t>({1, 2, 3}));
    CHECK(calls[0].start == 0);
    CHECK(calls[0].rows == LogitRows::last);

    GenerationRequest without_logits = request;
    without_logits.include_logits = false;
    const GenerationResult lean = session.generate(without_logits);
    CHECK(lean.steps.size() == 5);
    CHECK(lean.steps[0].logits.empty());
    CHECK(lean.generated_tokens == result.generated_tokens);
}

void test_generation_greedy_request() {
    GenerationConfig config;
    config.context_length = 32;
    config.vocab_size = 4;
    int projections = 0;
    GenerationSession session(config, [&](const std::vector<int32_t> &input, int64_t start,
                                          LogitRows rows, int32_t *id) {
        if (!id) return position_forward(4)(input, start, rows, nullptr);
        ++projections;
        *id = static_cast<int32_t>((start + input.size() - 1) % 4);
        return std::vector<float>{};
    }, 0);
    GenerationRequest r;
    r.prompt_tokens = {1, 2, 3};
    r.max_new_tokens = 3;
    r.include_top_k = false;
    r.use_greedy_token = true;
    r.sampler.temperature = 0.0;
    r.forced_token = [](const std::vector<int32_t> &ids) { return ids.size() == 1 ? 1 : -1; };
    CHECK(session.generate(r).generated_tokens == std::vector<int32_t>({2, 1, 0}));
    CHECK(projections == 3);
    r.forced_token = {};
    r.logits_filter = [](std::vector<float> &row, const std::vector<int32_t> &) { row[1] = 100; };
    CHECK(session.generate(r).generated_tokens == std::vector<int32_t>({1, 1, 1}));
    r.logits_filter = {};
    r.include_logits = true;
    CHECK(session.generate(r).steps[0].logits.size() == 4);
    r.include_logits = false;
    r.logprobs = true;
    CHECK(session.generate(r).steps[0].has_logprob);
    r.logprobs = false;
    r.sampler.temperature = 0.4;
    session.generate(r);
    r.sampler.temperature = 0.0;
    r.sampler.logit_bias.emplace_back(3, 100.0f);
    CHECK(session.generate(r).generated_tokens == std::vector<int32_t>({3, 3, 3}));
    CHECK(projections == 3);
}

void test_generation_session_start_position() {
    constexpr int64_t vocab = 4;
    std::vector<GenerationCall> calls;
    GenerationConfig config;
    config.context_length = 32;
    config.vocab_size = vocab;
    GenerationSession session(config, position_forward(vocab, &calls), 0);

    GenerationRequest request;
    request.prompt_tokens = {1};
    request.start_position = 4;
    request.max_new_tokens = 1;
    request.include_top_k = false;
    const GenerationResult result = session.generate(request);

    CHECK(calls.size() == 1);
    CHECK(calls[0].start == 4);
    CHECK(result.steps.size() == 1);
    CHECK(result.steps[0].position == 5);
}

void test_generation_session_chunking() {
    constexpr int64_t vocab = 4;
    std::vector<GenerationCall> calls;
    GenerationConfig config;
    config.context_length = 32;
    config.vocab_size = vocab;
    config.max_batch = 2;
    GenerationSession session(config, position_forward(vocab, &calls), 0);

    GenerationRequest request;
    request.prompt_tokens = {1, 2, 3, 4, 5};
    request.max_new_tokens = 0;
    request.keep_prompt_logits = true;
    request.include_top_k = false;
    const GenerationResult result = session.generate(request);

    CHECK(calls.size() == 3);
    CHECK(calls[0].tokens.size() == 2);
    CHECK(calls[1].tokens.size() == 2);
    CHECK(calls[2].tokens.size() == 1);
    CHECK(calls[0].start == 0 && calls[1].start == 2 && calls[2].start == 4);
    // keep_prompt_logits forces all rows on every chunk so they can be
    // concatenated without double-projecting the prompt.
    CHECK(calls[0].rows == LogitRows::all);
    CHECK(calls[2].rows == LogitRows::all);
    CHECK(result.prompt_logits.size() == static_cast<size_t>(5 * vocab));
    CHECK(result.generated_tokens.empty());
}

void test_generation_session_tokenwise_prefill() {
    constexpr int64_t vocab = 4;
    std::vector<GenerationCall> calls;
    GenerationConfig config;
    config.context_length = 32;
    config.vocab_size = vocab;
    config.tokenwise_prefill = true;
    config.tokenwise_prefill_limit = 8;
    GenerationSession session(config, position_forward(vocab, &calls), 0);

    GenerationRequest request;
    request.prompt_tokens = {1, 2, 3};
    request.max_new_tokens = 0;
    request.include_top_k = false;
    session.generate(request);

    CHECK(calls.size() == 3);
    CHECK(calls[0].tokens.size() == 1 && calls[0].rows == LogitRows::none);
    CHECK(calls[1].tokens.size() == 1 && calls[1].rows == LogitRows::none);
    CHECK(calls[2].tokens.size() == 1 && calls[2].rows == LogitRows::last);
}

void test_generation_session_stop_token() {
    constexpr int64_t vocab = 4;
    GenerationRequest request;
    request.prompt_tokens = {0};
    request.max_new_tokens = 3;
    request.stop_ids = {0};
    request.include_top_k = false;

    GenerationConfig include;
    include.context_length = 32;
    include.vocab_size = vocab;
    include.emit_stop_token = true;
    GenerationSession with_stop(include, position_forward(vocab), 0);
    const GenerationResult recorded = with_stop.generate(request);
    CHECK(recorded.generated_tokens == std::vector<int32_t>({0}));
    CHECK(recorded.stop_reason == "stop_token");

    GenerationConfig exclude = include;
    exclude.emit_stop_token = false;
    GenerationSession without_stop(exclude, position_forward(vocab), 0);
    const GenerationResult dropped = without_stop.generate(request);
    CHECK(dropped.generated_tokens.empty());
    CHECK(dropped.stop_reason == "stop_token");
}

void test_generation_session_history_prefix() {
    constexpr int64_t vocab = 4;
    GenerationConfig config;
    config.context_length = 32;
    config.vocab_size = vocab;
    GenerationSession session(config, uniform_forward(vocab), 0);

    GenerationRequest request;
    request.prompt_tokens = {2};
    request.max_new_tokens = 1;
    request.include_top_k = false;
    request.sampler.temperature = 0.0;
    request.sampler.repeat_penalty = 100.0;
    request.sampler.repeat_last_n = 8;
    const GenerationResult without_prefix = session.generate(request);
    CHECK(without_prefix.generated_tokens.front() == 0);

    request.history_prefix = {0};
    const GenerationResult with_prefix = session.generate(request);
    CHECK(with_prefix.generated_tokens.front() == 1);
}

void test_generation_session_seed() {
    constexpr int64_t vocab = 8;
    GenerationConfig config;
    config.context_length = 64;
    config.vocab_size = vocab;
    GenerationSession first(config, uniform_forward(vocab), 1234);
    GenerationSession second(config, uniform_forward(vocab), 1234);

    GenerationRequest request;
    request.prompt_tokens = {0};
    request.max_new_tokens = 12;
    request.include_top_k = false;
    request.sampler.temperature = 1.0;
    request.sampler.top_p = 1.0;
    request.sampler.top_k = 0;
    const std::vector<int32_t> a = first.generate(request).generated_tokens;
    const std::vector<int32_t> b = second.generate(request).generated_tokens;
    CHECK(a.size() == 12);
    CHECK(a == b);
}

void test_sampler_filters() {
    const float row[2] = {0.0f, -10.0f};
    std::mt19937_64 rng(1);
    SamplerParams params;
    params.temperature = 1.0;
    params.min_p = 0.5;
    for (int index = 0; index < 20; ++index) {
        CHECK(sample_token(row, 2, params, rng) == 0);
    }
    params.min_p = 0.0;
    params.top_p = 0.5;
    for (int index = 0; index < 20; ++index) {
        CHECK(sample_token(row, 2, params, rng) == 0);
    }
    params.top_p = 1.0;
    params.typical_p = 0.5;
    for (int index = 0; index < 20; ++index) {
        CHECK(sample_token(row, 2, params, rng) == 0);
    }
    params.typical_p = 1.0;
    params.top_k = 1;
    for (int index = 0; index < 20; ++index) {
        CHECK(sample_token(row, 2, params, rng) == 0);
    }
}

void test_logprobs() {
    const std::vector<float> logits = {0.0f, 1.0f, 2.0f, 3.0f};
    SamplerParams params;
    params.temperature = 1.0;
    SamplingLogprobs out;
    compute_logprobs(logits.data(), 4, params, {}, 3, 2, out);
    const double logsumexp =
        std::log(std::exp(0.0) + std::exp(1.0) + std::exp(2.0) + std::exp(3.0));
    CHECK(std::fabs(out.chosen_logprob - static_cast<float>(3.0 - logsumexp)) < 1e-5f);
    CHECK(out.top.size() == 2);
    CHECK(out.top[0].token == 3);
    CHECK(out.top[0].logprob >= out.top[1].logprob);

    // The chosen token logprob is computed on the adjusted distribution.
    params.repeat_penalty = 2.0;
    params.repeat_last_n = 4;
    compute_logprobs(logits.data(), 4, params, {3}, 3, 0, out);
    const double adjusted =
        std::log(std::exp(0.0) + std::exp(1.0) + std::exp(2.0) + std::exp(1.5));
    CHECK(std::fabs(out.chosen_logprob - static_cast<float>(1.5 - adjusted)) < 1e-5f);
    CHECK(out.top.empty());
}

void test_generation_session_logprobs() {
    constexpr int64_t vocab = 4;
    GenerationConfig config;
    config.context_length = 32;
    config.vocab_size = vocab;
    GenerationSession session(config, position_forward(vocab), 0);

    GenerationRequest request;
    request.prompt_tokens = {1, 2};
    request.max_new_tokens = 2;
    request.include_top_k = false;
    request.logprobs = true;
    request.top_logprobs = 2;
    const GenerationResult result = session.generate(request);

    CHECK(result.steps.size() == 2);
    CHECK(result.steps[0].has_logprob);
    CHECK(result.steps[0].logprob <= 0.0f);
    CHECK(result.steps[0].top_logprobs.size() == 2);
    CHECK(result.steps[0].top_logprobs[0].first == result.steps[0].token);

    GenerationRequest without = request;
    without.logprobs = false;
    without.top_logprobs = 0;
    const GenerationResult plain = session.generate(without);
    CHECK(!plain.steps[0].has_logprob);
    CHECK(plain.steps[0].top_logprobs.empty());
}

void test_json_schema_grammar() {
    const Json schema = Json::parse(R"({
        "type":"object",
        "properties":{
            "name":{"type":"string"},
            "age":{"type":"integer","minimum":0}
        },
        "required":["name"],
        "additionalProperties":false
    })");
    JsonSchemaGrammar grammar(schema);
    CHECK(grammar.accepts(""));
    CHECK(grammar.accepts("{\"name\":\"A"));
    CHECK(grammar.accepts("{\"name\":\"A\""));
    CHECK(grammar.accepts("{\"name\":\"A\"}"));
    CHECK(grammar.complete("{\"name\":\"A\"}"));
    CHECK(grammar.accepts("{\"name\":\"A\",\"age\":3}"));
    CHECK(grammar.complete("{\"name\":\"A\",\"age\":3}"));
    CHECK(!grammar.accepts("{\"name\":3"));
    CHECK(!grammar.accepts("{\"other\":1}"));
    CHECK(!grammar.complete("{\"age\":3}"));
    CHECK(!grammar.complete("{\"name\":\"A\",\"age\":-1}"));

    const Json enumeration = Json::parse(R"({"type":"string","enum":["yes","no"]})");
    JsonSchemaGrammar enum_grammar(enumeration);
    CHECK(enum_grammar.accepts("\"y"));
    CHECK(enum_grammar.complete("\"yes\""));
    CHECK(!enum_grammar.accepts("\"maybe"));

    const Json array_schema =
        Json::parse(R"({"type":"array","items":{"type":"integer"},"minItems":1})");
    JsonSchemaGrammar array_grammar(array_schema);
    CHECK(array_grammar.accepts("[1"));
    CHECK(array_grammar.complete("[1,2]"));
    CHECK(!array_grammar.complete("[]"));
}

void test_gbnf_grammar() {
    const std::string json_grammar = R"(
root ::= "{" ws "\"name\"" ws ":" ws string ws "}"
ws ::= [ \t\n]*
string ::= "\"" [a-zA-Z]* "\""
)";
    GbnfGrammar grammar(json_grammar);
    CHECK(grammar.accepts(""));
    CHECK(grammar.accepts("{\"name\""));
    CHECK(grammar.accepts("{\"name\":\"A"));
    CHECK(grammar.accepts("{\"name\":\"Alice\"}"));
    CHECK(grammar.complete("{\"name\":\"Alice\"}"));
    CHECK(!grammar.complete("{\"name\":\"Alice\""));
    CHECK(!grammar.accepts("{\"name\":3"));

    GbnfGrammar repetition(R"(root ::= ("a" | "b")+ "c"?)");
    CHECK(repetition.accepts(""));
    CHECK(repetition.accepts("a"));
    CHECK(repetition.accepts("ab"));
    CHECK(repetition.complete("abc"));
    CHECK(repetition.complete("ab"));

    GbnfGrammar required(R"(root ::= ("a" | "b")+ "c")");
    CHECK(required.accepts("ab"));
    CHECK(!required.complete("ab"));
    CHECK(required.complete("abc"));
    CHECK(!required.accepts("abd"));

    GbnfGrammar recursive(R"(
root ::= list
list ::= "a" list | "b"
)");
    CHECK(recursive.accepts("a"));
    CHECK(recursive.accepts("aab"));
    CHECK(recursive.complete("aab"));
    CHECK(!recursive.accepts("c"));

    GbnfGrammar negated_class(R"(root ::= [^0-9]+)");
    CHECK(negated_class.accepts("abc"));
    CHECK(negated_class.complete("abc"));
    CHECK(!negated_class.accepts("1"));

    GbnfGrammar any_byte(R"(root ::= .)");
    CHECK(any_byte.accepts("x"));
    CHECK(any_byte.complete("x"));
    CHECK(!any_byte.complete("xy"));

    GbnfGrammar bounded(R"(root ::= "a"{2,3})");
    CHECK(!bounded.complete("a"));
    CHECK(bounded.accepts("aa"));
    CHECK(bounded.complete("aa"));
    CHECK(bounded.complete("aaa"));
    CHECK(!bounded.accepts("aaaa"));

    GbnfGrammar unbounded(R"(root ::= "a"{2,})");
    CHECK(unbounded.accepts("aa"));
    CHECK(unbounded.accepts("aaaaa"));
    CHECK(!unbounded.complete("a"));

    GbnfGrammar exact(R"(root ::= "a"{3})");
    CHECK(exact.complete("aaa"));
    CHECK(!exact.complete("aa"));

    bool threw = false;
    try {
        GbnfGrammar duplicate("root ::= \"a\"\nroot ::= \"b\"\n");
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw);
}

void test_json_parser() {
    const Json value = Json::parse(R"({"a":[1,2,{"b":"x\ny"}],"c":true,"d":null,"e":-3.5})");
    CHECK(value.is_object());
    CHECK(value["a"].is_array());
    CHECK(value["a"].array_items().size() == 3);
    CHECK(value["a"].array_items()[0].get<int64_t>() == 1);
    CHECK(value["a"].array_items()[2]["b"].get<std::string>() == "x\ny");
    CHECK(value["c"].is_bool() && value["c"].get<bool>());
    CHECK(value["d"].is_null());
    CHECK(value["e"].is_number());
    CHECK(value.dump_spaced() == R"({"a": [1, 2, {"b": "x\ny"}], "c": true, "d": null, "e": -3.5})");

    size_t position = value.dump(0).size();
    const std::string text = "{\"name\":\"list_dir\"} trailing";
    position = 0;
    const Json prefix = Json::parse_prefix(text, position);
    CHECK(prefix["name"].get<std::string>() == "list_dir");
    CHECK(position == 19);
    bool threw = false;
    try {
        Json::parse("{bad}");
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw);
}

void test_tool_calls() {
    const std::vector<Json> tools = {Json::parse(
        R"({"type":"function","function":{"name":"list_dir","description":"List files.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":[]}}})")};

    std::vector<ChatMessage> messages = {{"user", "list the files"}};
    const std::string prompt = render_chat_prompt(ChatFamily::chatml, messages, true, tools);
    CHECK(prompt.find("<tools>") != std::string::npos);
    CHECK(prompt.find("\"list_dir\"") != std::string::npos);
    CHECK(prompt.find("<tool_call>") != std::string::npos);
    CHECK(prompt.find("<|im_start|>assistant\n") != std::string::npos);

    const std::string reply =
        "Voy a listar.\n<tool_call>\n{\"name\": \"list_dir\", \"arguments\": {\"path\": \".\"}}\n</tool_call>";
    std::string content;
    const std::vector<ToolCall> calls = parse_tool_calls(ChatFamily::chatml, reply, content);
    CHECK(calls.size() == 1);
    CHECK(calls[0].name == "list_dir");
    CHECK(calls[0].arguments["path"].get<std::string>() == ".");
    CHECK(content == "Voy a listar.");

    const std::string malformed =
        "<tool_call>\n{\"name\": \"list_dir\"\n</tool_call>";
    std::string malformed_content;
    const std::vector<ToolCall> malformed_calls =
        parse_tool_calls(ChatFamily::chatml, malformed, malformed_content);
    CHECK(malformed_calls.empty());

    const std::string llama_reply =
        "<|python_tag|>{\"name\": \"list_dir\", \"parameters\": {\"path\": \"sub\"}}";
    const std::vector<ToolCall> llama_calls =
        parse_tool_calls(ChatFamily::llama3, llama_reply, content);
    CHECK(llama_calls.size() == 1);
    CHECK(llama_calls[0].name == "list_dir");
    CHECK(llama_calls[0].arguments["path"].get<std::string>() == "sub");

    std::vector<ChatMessage> with_call = {{"user", "list the files"}};
    ChatMessage assistant;
    assistant.role = "assistant";
    assistant.content = "";
    assistant.tool_calls = calls;
    with_call.push_back(assistant);
    with_call.push_back({"tool", "[\"a.txt\"]", {}});
    const std::string follow =
        render_chat_prompt(ChatFamily::chatml, with_call, true, tools);
    CHECK(follow.find("<tool_response>") != std::string::npos);
    CHECK(follow.find("[\"a.txt\"]") != std::string::npos);
    CHECK(follow.find("<tool_call>\n{\"name\": \"list_dir\", \"arguments\": {\"path\": \".\"}}\n</tool_call>") !=
          std::string::npos);
}

void test_json_prefix_grammar() {
    bool complete = false;
    size_t end = 0;
    CHECK(json_prefix_status("", complete, end) && !complete);
    CHECK(json_prefix_status("  {", complete, end) && !complete);
    CHECK(json_prefix_status("{\"a\":", complete, end) && !complete);
    CHECK(json_prefix_status("{\"a\"", complete, end) && !complete);
    CHECK(json_prefix_status("{\"a\":\"x", complete, end) && !complete);
    CHECK(!json_prefix_status("{\"a\":}", complete, end));
    CHECK(!json_prefix_status("{bad}", complete, end));
    CHECK(json_prefix_status("{\"a\":1}", complete, end) && complete);
    CHECK(end == 7);
    CHECK(json_prefix_status("{\"a\":\"x\\n\"}", complete, end) && complete);
    CHECK(json_prefix_status("{\"a\":[1,2],\"b\":true}", complete, end) && complete);
    CHECK(json_prefix_status("{\"a\":[1,2", complete, end) && !complete);
    CHECK(json_prefix_status("{\"name\":\"list_dir\",\"arguments\":{\"path\":\".\"}}", complete, end) &&
          complete);
}

void test_tool_schema_grammar() {
    std::vector<ToolSchema> tools;
    ToolSchema list_dir;
    list_dir.name = "list_dir";
    list_dir.parameters = Json::parse(
        R"({"type":"object","properties":{"path":{"type":"string"}},"required":[]})");
    ToolSchema calculator;
    calculator.name = "calculator";
    calculator.parameters = Json::parse(
        R"({"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]})");
    tools.push_back(list_dir);
    tools.push_back(calculator);

    auto check = [&](const std::string & prefix, bool expected) {
        bool complete = false;
        size_t end = 0;
        return tool_prefix_status(prefix, tools, complete, end) == expected;
    };
    CHECK(check("", true));
    CHECK(check("{\"name\": \"li", true));
    CHECK(check("{\"name\": \"zzz", false));
    CHECK(check("{\"name\": \"list_dir\"", true));
    CHECK(check("{\"name\": \"list_dir\", \"arguments\": {\"pa", true));
    CHECK(check("{\"name\": \"list_dir\", \"arguments\": {\"properties", false));
    CHECK(check("{\"name\": \"list_dir\", \"arguments\": {\"path\": \"", true));
    CHECK(check("{\"name\": \"calculator\", \"arguments\": {\"expression\": 1", false));
    bool complete = false;
    size_t end = 0;
    CHECK(tool_prefix_status("{\"name\": \"list_dir\", \"arguments\": {\"path\": \".\"}}", tools,
                             complete, end) &&
          complete);
    CHECK(tool_prefix_status("{\"name\": \"list_dir\", \"arguments\": {}}", tools, complete, end) &&
          complete);
}

void test_agent_tools() {
    const auto root = std::filesystem::temp_directory_path() /
                      ("ih-agent-tools-" + std::to_string(getpid()));
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    ToolContext context;
    context.workspace = root;
    context.allow_write = true;
    context.allow_shell = true;
    context.assume_yes = true;

    Json write = execute_tool("write_file",
                              Json::parse(R"({"path":"notes.txt","content":"hello world\nsecond line\n"})"),
                              context);
    CHECK(!write.find("error"));
    Json read = execute_tool("read_file", Json::parse(R"({"path":"notes.txt","offset":1,"limit":1})"),
                             context);
    CHECK(read["content"].get<std::string>() == "second line");
    CHECK(read["total_lines"].get<int64_t>() == 3);

    Json edit = execute_tool(
        "edit_file",
        Json::parse(R"({"path":"notes.txt","old_string":"world","new_string":"there"})"), context);
    CHECK(edit["replaced"].get<int64_t>() == 1);
    read = execute_tool("read_file", Json::parse(R"({"path":"notes.txt","limit":5})"), context);
    CHECK(read["content"].get<std::string>().find("hello there") != std::string::npos);

    Json ambiguous = execute_tool(
        "edit_file", Json::parse(R"({"path":"notes.txt","old_string":"e","new_string":"E"})"),
        context);
    CHECK(ambiguous.find("error") != nullptr);

    Json grep = execute_tool("grep", Json::parse(R"({"pattern":"there","glob":"*.txt"})"), context);
    CHECK(grep.is_array());
    CHECK(grep.array_items().size() == 1);

    Json listing = execute_tool("list_dir", Json::parse(R"({})"), context);
    CHECK(listing.is_array() && listing.array_items().size() == 1);

    Json escaped = execute_tool("read_file", Json::parse(R"({"path":"../outside.txt"})"), context);
    CHECK(escaped.find("error") != nullptr);

    Json written = execute_tool(
        "write_files",
        Json::parse(R"({"files":[{"path":"a.txt","content":"alpha\n"},{"path":"b.txt","content":"beta\n"}]})"),
        context);
    CHECK(written["files"].get<int64_t>() == 2);
    Json many = execute_tool("read_files", Json::parse(R"({"paths":["a.txt","b.txt"]})"), context);
    CHECK(many.is_array() && many.array_items().size() == 2);
    CHECK(many.array_items()[0]["content"].get<std::string>() == "alpha\n");

    Json patched = execute_tool(
        "apply_patch",
        Json::parse(R"({"edits":[{"path":"a.txt","old_string":"alpha","new_string":"ALPHA"},{"path":"b.txt","old_string":"beta","new_string":"BETA"}]})"),
        context);
    CHECK(patched["edits"].get<int64_t>() == 2);
    CHECK(execute_tool("read_file", Json::parse(R"({"path":"a.txt"})"), context)["content"]
              .get<std::string>() == "ALPHA\n");

    // A failing patch must not modify anything.
    Json failed = execute_tool(
        "apply_patch",
        Json::parse(R"({"edits":[{"path":"a.txt","old_string":"ALPHA","new_string":"X"},{"path":"b.txt","old_string":"missing","new_string":"Y"}]})"),
        context);
    CHECK(failed.find("error") != nullptr);
    CHECK(execute_tool("read_file", Json::parse(R"({"path":"a.txt"})"), context)["content"]
              .get<std::string>() == "ALPHA\n");

    execute_tool("write_files",
                 Json::parse(R"({"files":[
                    {"path":"src/main.cpp","content":"class Engine {\nstruct Config {\nint run(int argc) {\n    return argc;\n}\n"},
                    {"path":"lib/util.py","content":"def helper():\n    return 1\nclass Thing:\n    pass\n"},
                    {"path":"README.md","content":"# Title\n\ntext\n"}]})"),
                 context);
    Json globbed = execute_tool("glob", Json::parse(R"({"pattern":"**/*.cpp"})"), context);
    CHECK(globbed.is_array() && globbed.array_items().size() == 1);
    CHECK(globbed.array_items()[0].get<std::string>() == "src/main.cpp");
    Json docs = execute_tool("glob", Json::parse(R"({"pattern":"*.md"})"), context);
    CHECK(docs.array_items().size() == 1);

    Json tree = execute_tool("tree", Json::parse(R"({"depth":1})"), context);
    bool has_src = false, has_readme = false;
    for (const Json & entry : tree.array_items()) {
        const std::string name = entry.get<std::string>();
        if (name == "src/") has_src = true;
        if (name == "README.md") has_readme = true;
    }
    CHECK(has_src && has_readme);

    Json info = execute_tool("file_info", Json::parse(R"({"path":"src/main.cpp"})"), context);
    CHECK(info["bytes"].get<int64_t>() > 0);
    CHECK(info["lines"].get<int64_t>() == 6);

    Json cpp = execute_tool("outline", Json::parse(R"({"path":"src/main.cpp"})"), context);
    bool has_engine = false, has_run = false;
    for (const Json & symbol : cpp.array_items()) {
        const std::string name = symbol["name"].get<std::string>();
        if (name == "Engine") has_engine = true;
        if (name == "run") has_run = true;
    }
    CHECK(has_engine && has_run);
    Json py = execute_tool("outline", Json::parse(R"({"path":"lib/util.py"})"), context);
    bool has_helper = false, has_thing = false;
    for (const Json & symbol : py.array_items()) {
        const std::string name = symbol["name"].get<std::string>();
        if (name == "helper") has_helper = true;
        if (name == "Thing") has_thing = true;
    }
    CHECK(has_helper && has_thing);

    execute_tool("write_files",
                 Json::parse(R"({"files":[{"path":"g.txt","content":"one\ntwo\nthree\n"}]})"),
                 context);
    Json grepped = execute_tool(
        "grep", Json::parse(R"({"pattern":"two","context":1})"), context);
    CHECK(grepped.is_array() && grepped.array_items().size() == 1);
    CHECK(grepped.array_items()[0].find("before") != nullptr);
    CHECK(grepped.array_items()[0]["before"].array_items()[0].get<std::string>() == "one");
    CHECK(grepped.array_items()[0]["after"].array_items()[0].get<std::string>() == "three");

    Json todos = execute_tool(
        "todo_write",
        Json::parse(R"({"items":[{"text":"paso 1","status":"in_progress"},{"text":"paso 2"}]})"),
        context);
    CHECK(todos["items"].array_items().size() == 2);
    Json read_todos = execute_tool("todo_read", Json::parse(R"({})"), context);
    CHECK(read_todos["items"].array_items()[1]["status"].get<std::string>() == "pending");

    Json tests_ok = execute_tool("run_tests", Json::parse(R"({"command":"true"})"), context);
    CHECK(tests_ok["success"].get<bool>());
    Json build_missing = execute_tool("run_build", Json::parse(R"({})"), context);
    CHECK(build_missing.find("error") != nullptr);

    const std::string stripped =
        html_to_text("<html><head><style>x{}</style></head><body><h1>Hi</h1><p>a &amp; b</p>"
                     "<script>bad()</script></body></html>");
    CHECK(stripped.find("Hi") != std::string::npos);
    CHECK(stripped.find("a & b") != std::string::npos);
    CHECK(stripped.find("bad") == std::string::npos);
    CHECK(stripped.find("x{}") == std::string::npos);

    Json no_net = execute_tool("fetch_url", Json::parse(R"({"url":"ftp://example.com"})"), context);
    CHECK(no_net.find("error") != nullptr);

    Json shell = execute_tool("run_shell", Json::parse(R"({"command":"printf hi"})"), context);
    CHECK(shell["exit_code"].get<int64_t>() == 0);
    CHECK(shell["output"].get<std::string>() == "hi");

    ToolContext read_only;
    read_only.workspace = root;
    Json denied = execute_tool("run_shell", Json::parse(R"({"command":"true"})"), read_only);
    CHECK(denied.find("error") != nullptr);

    std::filesystem::remove_all(root);
}

void test_hetero_scheduler() {
    using namespace ih::sched;

    DeviceCaps cpu;
    cpu.kind = BackendKind::cpu;
    cpu.name = "test-cpu";
    cpu.budget_bytes = 1ull << 30;
    cpu.peak_flops = 1.0e9;
    cpu.bandwidth_bytes_s = 2.0e9;
    cpu.submit_latency_s = 1.0e-5;
    DeviceCaps gpu;
    gpu.kind = BackendKind::opencl;
    gpu.name = "test-gpu";
    gpu.budget_bytes = 1ull << 30;
    gpu.peak_flops = 4.0e9;
    gpu.bandwidth_bytes_s = 8.0e9;
    gpu.submit_latency_s = 5.0e-5;
    gpu.host_unified = true;

    DeviceRegistry registry;
    const DeviceId cpu_id = registry.add(cpu);
    const DeviceId gpu_id = registry.add(gpu);
    CHECK(registry.devices().size() == 2);
    CHECK(registry.find(cpu_id) != nullptr);
    CHECK(registry.find(gpu_id) != nullptr);
    CHECK(registry.by_backend(BackendKind::cpu).size() == 1);
    CHECK(registry.by_backend(BackendKind::opencl).size() == 1);

    Task a;
    a.op = OpKind::matvec;
    a.bytes = 1000;
    a.flops = 1000;
    Task b;
    b.op = OpKind::expert_gate_up;
    b.bytes = 2000;
    b.flops = 2000;

    TaskGraph graph;
    const TaskId id_a = graph.add(a);
    const TaskId id_b = graph.add(b);
    graph.depends(id_b, id_a);
    std::string error;
    CHECK(graph.validate_dag(&error));
    const std::vector<TaskId> order = graph.topological_order();
    CHECK(order.size() == 2);
    CHECK(order[0] == id_a);
    CHECK(order[1] == id_b);

    TaskGraph cycle;
    const TaskId c1 = cycle.add(a);
    const TaskId c2 = cycle.add(b);
    cycle.depends(c1, c2);
    cycle.depends(c2, c1);
    CHECK(!cycle.validate_dag(&error));
    CHECK_THROWS(cycle.topological_order(), std::runtime_error);

    LinearCostModel model;
    RuntimeSnapshot snapshot;
    StaticPlanner planner;
    const Plan plan = planner.plan(graph, registry, model, snapshot);
    CHECK(plan.assignments.size() == 2);
    CHECK(planner.validate_plan(graph, registry, plan, nullptr, &error));
    CHECK(plan.validated);

    // A task dominated by memory/compute must go to the much faster device.
    DeviceCaps gpu_fast = gpu;
    gpu_fast.id = 0;
    gpu_fast.peak_flops = 1.0e12;
    gpu_fast.bandwidth_bytes_s = 1.0e12;
    gpu_fast.submit_latency_s = 0.0;
    DeviceRegistry fast_registry;
    fast_registry.add(cpu);
    const DeviceId fast_gpu_id = fast_registry.add(gpu_fast);
    Task big;
    big.bytes = 1000000000ull;
    big.flops = 1000000000.0;
    TaskGraph big_graph;
    big_graph.add(big);
    const Plan big_plan = planner.plan(big_graph, fast_registry, model, snapshot);
    CHECK(big_plan.assignments.size() == 1);
    CHECK(big_plan.assignments[0].device == fast_gpu_id);

    // Exact cover for a MoE route: each (token, expert) appears once.
    const std::vector<RouteItem> route = {
        {0, 0, 0.6f}, {0, 1, 0.4f}, {1, 0, 0.7f}, {1, 1, 0.3f}};
    std::vector<Task> expert_tasks = StaticPlanner::build_expert_tasks(route, 1000, 2000);
    CHECK(expert_tasks.size() == 2);
    TaskGraph moe_graph;
    for (const Task & task : expert_tasks) moe_graph.add(task);
    CHECK(StaticPlanner::validate_exact_cover(moe_graph.tasks(), route, &error));
    const Plan moe_plan = planner.plan(moe_graph, registry, model, snapshot);
    CHECK(planner.validate_plan(moe_graph, registry, moe_plan, &route, &error));

    std::vector<RouteItem> duplicated = route;
    duplicated.push_back(route[0]);
    CHECK(!StaticPlanner::validate_exact_cover(moe_graph.tasks(), duplicated, &error));
    CHECK(!StaticPlanner::validate_exact_cover({moe_graph.tasks()[0]}, route, &error));

    // Budget forces the second task to the other device.
    DeviceCaps small_cpu = cpu;
    small_cpu.id = 0;
    small_cpu.budget_bytes = 1500;
    DeviceCaps small_gpu = gpu;
    small_gpu.id = 0;
    small_gpu.budget_bytes = 1500;
    DeviceRegistry small_registry;
    small_registry.add(small_cpu);
    small_registry.add(small_gpu);
    Task first;
    first.bytes = 1000;
    first.flops = 1000;
    Task second = first;
    TaskGraph budget_graph;
    budget_graph.add(first);
    budget_graph.add(second);
    const Plan budget_plan = planner.plan(budget_graph, small_registry, model, snapshot);
    CHECK(budget_plan.assignments.size() == 2);
    CHECK(budget_plan.assignments[0].device != budget_plan.assignments[1].device);

    Plan duplicate_assignment = plan;
    duplicate_assignment.assignments.push_back(plan.assignments[0]);
    CHECK(!planner.validate_plan(graph, registry, duplicate_assignment, nullptr, &error));
    Plan unknown_device = plan;
    unknown_device.assignments[0].device = 9999;
    CHECK(!planner.validate_plan(graph, registry, unknown_device, nullptr, &error));
}

void test_gemma3_architecture() {
    if (!file_exists(gemma3_model_path())) {
        std::cout << "SKIP Gemma 3 architecture: model not found at "
                  << gemma3_model_path() << "\n";
        return;
    }
    GgufModel model(gemma3_model_path(), std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    CHECK(spec.architecture == "gemma3");
    CHECK(spec.block_count == 18);
    CHECK(spec.sliding_window == 512);
    CHECK(spec.is_swa(0));
    CHECK(!spec.is_swa(5));
    CHECK(std::fabs(spec.rope_freq_base - 1000000.0) < 1.0);
    CHECK(std::fabs(spec.rope_freq_base_swa - 10000.0) < 1.0);
    CHECK(spec.post_norms);
    const TensorValidation validation = validate_model(model);
    CHECK(validation.ok());
    const GgufTokenizer tokenizer = GgufTokenizer::from_gguf(model.metadata());
    CHECK(tokenizer.encode("Hello", true, true) == (std::vector<int32_t>{2, 9259}));
}

void test_lfm2_architecture() {
    if (!file_exists(lfm2_model_path())) {
        std::cout << "SKIP LFM2 architecture: model not found at "
                  << lfm2_model_path() << "\n";
        return;
    }
    GgufModel model(lfm2_model_path(), std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    CHECK(spec.architecture == "lfm2");
    CHECK(spec.block_count == 14);
    CHECK(spec.shortconv_l_cache == 3);
    CHECK(spec.head_count_kv[0] == 0);
    CHECK(spec.is_shortconv(0));
    CHECK(!spec.is_shortconv(2));
    CHECK(spec.q_dim() == 1024);
    CHECK(spec.kv_dim() == 512);
    const TensorValidation validation = validate_model(model);
    CHECK(validation.ok());
    const GgufTokenizer tokenizer = GgufTokenizer::from_gguf(model.metadata());
    CHECK(tokenizer.encode("Hello world", true, true) ==
          (std::vector<int32_t>{1, 36309, 2031}));
}

void test_mamba3_architecture() {
    if (!file_exists(mamba3_model_path())) {
        std::cout << "SKIP Mamba-3 architecture: model not found at "
                  << mamba3_model_path() << "\n";
        return;
    }
    GgufModel model(mamba3_model_path(), std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    CHECK(spec.architecture == "mamba3");
    CHECK(spec.block_count == 12);
    CHECK(spec.mamba_d_state == 128);
    CHECK(spec.mamba_d_inner == 1536);
    CHECK(spec.mamba_nheads == 24);
    CHECK(spec.mamba_mimo_rank == 4);
    CHECK(spec.mamba_num_angles() == 32);
    CHECK(spec.mamba_d_in_proj() == 4200);
    CHECK(spec.key_length == 64);
    CHECK(spec.mamba_tied_embeddings);
    const TensorValidation validation = validate_model(model);
    CHECK(validation.ok());
    const GgufTokenizer tokenizer = GgufTokenizer::from_gguf(model.metadata());
    CHECK(tokenizer.encode("Mamba-3 is", true, true) ==
          (std::vector<int32_t>{128000, 44, 43008, 12, 18, 374}));
}

bool executable_in_path(const std::string & program) {
    const char * path = std::getenv("PATH");
    if (path == nullptr) return false;
    for (const std::string & directory : split(path, ':')) {
        if (!directory.empty() &&
            ::access((directory + "/" + program).c_str(), X_OK) == 0) {
            return true;
        }
    }
    return false;
}

class StdoutCapture {
public:
    StdoutCapture() : previous_(std::cout.rdbuf(buffer_.rdbuf())) {}
    ~StdoutCapture() { std::cout.rdbuf(previous_); }
    std::string str() const { return buffer_.str(); }

private:
    std::ostringstream buffer_;
    std::streambuf * previous_;
};

// Minimal one-shot HTTP server for the download end-to-end test. It binds to
// loopback, serves one GET with the fixture body and stops after 15 s.
class LocalHttpServer {
public:
    ~LocalHttpServer() {
        if (worker_.joinable()) worker_.join();
        if (fd_ >= 0) ::close(fd_);
    }

    bool start(const std::string & body, std::string & error) {
        body_ = body;
        fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd_ < 0) {
            error = std::string("socket: ") + std::strerror(errno);
            return false;
        }
        int one = 1;
        ::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in address {};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = 0;
        if (::bind(fd_, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0) {
            error = std::string("bind: ") + std::strerror(errno);
            return false;
        }
        if (::listen(fd_, 1) != 0) {
            error = std::string("listen: ") + std::strerror(errno);
            return false;
        }
        socklen_t length = sizeof(address);
        if (::getsockname(fd_, reinterpret_cast<sockaddr *>(&address), &length) != 0) {
            error = std::string("getsockname: ") + std::strerror(errno);
            return false;
        }
        port_ = ntohs(address.sin_port);
        worker_ = std::thread([this] { serve(); });
        return true;
    }

    int port() const { return port_; }
    bool served() const { return served_; }

private:
    void serve() {
        struct pollfd descriptor {fd_, POLLIN, 0};
        if (::poll(&descriptor, 1, 15000) <= 0) return;
        const int client = ::accept(fd_, nullptr, nullptr);
        if (client < 0) return;
        char buffer[4096];
        std::string request;
        while (request.find("\r\n\r\n") == std::string::npos) {
            const ssize_t count = ::read(client, buffer, sizeof(buffer));
            if (count <= 0) break;
            request.append(buffer, static_cast<size_t>(count));
            if (request.size() > 65536) break;
        }
        std::ostringstream response;
        response << "HTTP/1.1 200 OK\r\n"
                 << "Content-Type: application/octet-stream\r\n"
                 << "Content-Length: " << body_.size() << "\r\n"
                 << "Connection: close\r\n\r\n"
                 << body_;
        const std::string text = response.str();
        size_t sent = 0;
        while (sent < text.size()) {
            const ssize_t count =
                ::send(client, text.data() + sent, text.size() - sent, MSG_NOSIGNAL);
            if (count <= 0) break;
            sent += static_cast<size_t>(count);
        }
        ::close(client);
        served_ = true;
    }

    int fd_ = -1;
    int port_ = 0;
    std::string body_;
    std::atomic<bool> served_ {false};
    std::thread worker_;
};

void test_cpu_last_logits() {
    const std::string path = test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP CPU last-logits: model not found at " << path << "\n";
        return;
    }
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const LlamaWeights weights = load_llama_weights(model, spec, true);
    const std::vector<int32_t> prompt = {1, 400, 500, 600};
    const int64_t vocab = spec.vocab_size;

    LlamaCpu all(weights, 64);
    const std::vector<float> all_rows = all.forward(prompt, 0, LogitRows::all);
    CHECK(all_rows.size() == prompt.size() * static_cast<size_t>(vocab));

    LlamaCpu last(weights, 64);
    const std::vector<float> last_row = last.forward(prompt, 0, LogitRows::last);
    CHECK(last_row.size() == static_cast<size_t>(vocab));
    double max_abs = 0.0;
    const float * expected =
        all_rows.data() + (prompt.size() - 1) * static_cast<size_t>(vocab);
    for (int64_t index = 0; index < vocab; ++index) {
        max_abs = std::max(max_abs,
                           std::fabs(static_cast<double>(last_row[index]) - expected[index]));
    }
    if (max_abs > 1e-4) {
        std::cerr << "CPU last-logits max_abs=" << max_abs << "\n";
    }
    CHECK(max_abs <= 1e-4);
    CHECK(last.position() == static_cast<int64_t>(prompt.size()));

    LlamaCpu none(weights, 64);
    CHECK(none.forward(prompt, 0, LogitRows::none).empty());
    CHECK(none.position() == static_cast<int64_t>(prompt.size()));

    LlamaCpu gen_last(weights, 64);
    LlamaCpu gen_all(weights, 64);
    const GenerationResult last_result =
        gen_last.generate(prompt, 3, {}, false, LogitRows::last);
    const GenerationResult all_result =
        gen_all.generate(prompt, 3, {}, false, LogitRows::all);
    CHECK(last_result.generated_tokens == all_result.generated_tokens);
    CHECK(last_result.prompt_logits.empty());
    CHECK(all_result.prompt_logits.empty());

    LlamaCpu gen_keep(weights, 64);
    const GenerationResult keep_result =
        gen_keep.generate(prompt, 2, {}, true, LogitRows::last);
    CHECK(keep_result.prompt_logits.size() ==
          prompt.size() * static_cast<size_t>(vocab));
}

void test_batch_cpu_sequences() {
    const std::string path =
        test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP batch CPU: model not found at " << path << "\n";
        return;
    }
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const LlamaWeights weights = load_llama_weights(model, spec, true);
    const int64_t vocab = spec.vocab_size;
    const std::vector<int32_t> prompt_a = {1, 400, 500};
    const std::vector<int32_t> prompt_b = {1, 700, 800, 900};

    BatchCpuModel batch(weights, spec, 64, 2);
    const std::vector<int64_t> seq_a(prompt_a.size(), 0);
    const std::vector<int64_t> seq_b(prompt_b.size(), 1);
    std::vector<int64_t> positions_a;
    std::vector<int64_t> positions_b;
    for (size_t index = 0; index < prompt_a.size(); ++index) {
        positions_a.push_back(static_cast<int64_t>(index));
    }
    for (size_t index = 0; index < prompt_b.size(); ++index) {
        positions_b.push_back(static_cast<int64_t>(index));
    }
    int64_t rows = 0;
    const std::vector<float> a = batch.forward_batch(prompt_a, seq_a, positions_a,
                                                     LogitRows::last, &rows);
    CHECK(rows == 1);
    CHECK(a.size() == static_cast<size_t>(vocab));
    const std::vector<float> b = batch.forward_batch(prompt_b, seq_b, positions_b,
                                                     LogitRows::last, &rows);
    CHECK(rows == 1);
    CHECK(b.size() == static_cast<size_t>(vocab));

    LlamaCpu reference_a(weights, 64);
    LlamaCpu reference_b(weights, 64);
    const std::vector<float> expected_a = reference_a.forward(prompt_a, 0, LogitRows::last);
    const std::vector<float> expected_b = reference_b.forward(prompt_b, 0, LogitRows::last);
    auto max_abs = [&](const std::vector<float> & left, const std::vector<float> & right) {
        double maximum = 0.0;
        for (size_t index = 0; index < left.size(); ++index) {
            maximum = std::max(maximum, std::fabs(static_cast<double>(left[index]) - right[index]));
        }
        return maximum;
    };
    CHECK(max_abs(a, expected_a) <= 1e-4);
    CHECK(max_abs(b, expected_b) <= 1e-4);

    const int32_t next_a = static_cast<int32_t>(
        std::max_element(a.begin(), a.end()) - a.begin());
    const int32_t next_b = static_cast<int32_t>(
        std::max_element(b.begin(), b.end()) - b.begin());
    const std::vector<float> expected_next_a = reference_a.forward(
        {next_a}, static_cast<int64_t>(prompt_a.size()), LogitRows::last);
    const std::vector<float> expected_next_b = reference_b.forward(
        {next_b}, static_cast<int64_t>(prompt_b.size()), LogitRows::last);
    const std::vector<float> next = batch.forward_batch(
        {next_a, next_b}, {0, 1},
        {static_cast<int64_t>(prompt_a.size()), static_cast<int64_t>(prompt_b.size())},
        LogitRows::last, &rows);
    CHECK(rows == 2);
    CHECK(next.size() == static_cast<size_t>(2 * vocab));
    std::vector<float> first(next.begin(), next.begin() + vocab);
    std::vector<float> second(next.begin() + vocab, next.end());
    CHECK(max_abs(first, expected_next_a) <= 2e-4);
    CHECK(max_abs(second, expected_next_b) <= 2e-4);
    CHECK(batch.position(0) == static_cast<int64_t>(prompt_a.size() + 1));
    CHECK(batch.position(1) == static_cast<int64_t>(prompt_b.size() + 1));

    batch.reset_sequence(0);
    CHECK(batch.position(0) == 0);
    CHECK(batch.position(1) == static_cast<int64_t>(prompt_b.size() + 1));
}

void test_cpu_kv_quantized_roundtrip() {
    const std::string path = test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP CPU KV quantized: model not found at " << path << "\n";
        return;
    }
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const LlamaWeights weights = load_llama_weights(model, spec, true);
    const std::vector<int32_t> prompt = {1, 400, 500};
    LlamaCpu reference(weights, 64);
    LlamaCpu compact(weights, 64, nullptr, 8, "q8_0");
    reference.forward(prompt, 0, LogitRows::none);
    compact.forward(prompt, 0, LogitRows::none);
    for (int64_t layer = 0; layer < std::min<int64_t>(3, spec.block_count); ++layer) {
        std::vector<float> ref_keys;
        std::vector<float> ref_values;
        std::vector<float> got_keys;
        std::vector<float> got_values;
        reference.kv_cache().read_range(layer, 3, ref_keys, ref_values);
        compact.kv_cache().read_range(layer, 3, got_keys, got_values);
        CHECK(ref_keys.size() == got_keys.size());
        CHECK(ref_values.size() == got_values.size());
        double max_key_error = 0.0;
        double max_value_error = 0.0;
        for (size_t index = 0; index < ref_keys.size(); ++index) {
            max_key_error = std::max(
                max_key_error, static_cast<double>(std::fabs(ref_keys[index] - got_keys[index])));
            max_value_error = std::max(
                max_value_error,
                static_cast<double>(std::fabs(ref_values[index] - got_values[index])));
        }
        if (max_key_error > 0.25 || max_value_error > 0.25) {
            std::cerr << "KV q8 layer " << layer << " key_error=" << max_key_error
                      << " value_error=" << max_value_error << "\n";
        }
        CHECK(max_key_error <= 0.25);
        CHECK(max_value_error <= 0.25);
    }
}

void test_memory_plan() {
    ArchitectureSpec spec;
    spec.architecture = "llama";
    spec.block_count = 1;
    spec.head_count_kv = {1};
    spec.key_length = 64;
    spec.value_length = 64;
    spec.context_length = 4096;
    spec.vocab_size = 1000;
    spec.embedding_length = 1024;
    spec.feed_forward_length = 2048;

    CHECK(host_available_memory_bytes() > 0);

    const ContextSelection generous =
        select_context(spec, 1ull * 1024 * 1024, 17, 8, 64ull * 1024 * 1024, KvType::f32,
                       false);
    CHECK(generous.context_length > 0);
    CHECK(generous.context_length <= spec.context_length);
    CHECK(generous.total_bytes <= 63ull * 1024 * 1024);
    CHECK(generous.available_bytes == 64ull * 1024 * 1024);

    const ContextSelection impossible =
        select_context(spec, 1ull * 1024 * 1024, 17, 8, 1ull * 1024 * 1024, KvType::f32,
                       false);
    CHECK(impossible.context_length == 0);
    CHECK(!impossible.reason.empty());

    const ContextSelection too_long =
        select_context(spec, 1ull * 1024 * 1024, 8192, 8, 64ull * 1024 * 1024, KvType::f32,
                       false);
    CHECK(too_long.context_length == 0);

    const uint64_t huge = 1ull * 1024 * 1024 * 1024 * 1024;
    const uint64_t small = 1ull * 1024 * 1024;
    BackendSelection cpu =
        select_backend(spec, small, small * 8, 512, 8, "auto", false, false, 0, huge, false,
                       KvType::f32);
    CHECK(cpu.backend == "cpu");
    CHECK(!cpu.cpu_quantized);

    BackendSelection cpu_quantized =
        select_backend(spec, small, huge, 512, 8, "auto", false, false, 0, huge, false,
                       KvType::f32);
    CHECK(cpu_quantized.backend == "cpu");
    CHECK(cpu_quantized.cpu_quantized);

    BackendSelection gpu =
        select_backend(spec, small, small * 8, 512, 8, "auto", false, true, huge, huge, false,
                       KvType::f32);
    CHECK(gpu.backend == "opencl_gen9");

    BackendSelection gpu_too_big =
        select_backend(spec, 8ull * 1024 * 1024 * 1024, small * 8, 512, 8, "auto", false,
                       true, huge, huge, false, KvType::f32);
    CHECK(gpu_too_big.backend == "cpu");

    CHECK_THROWS(select_backend(spec, small, small, 512, 8, "nope", false, true, huge, huge,
                                false, KvType::f32),
                 PlanError);
}

void test_streaming_layers() {
    const std::string path = test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP streaming layers: model not found at " << path << "\n";
        return;
    }
    OpenCLDeviceInfo device;
    try {
        device = select_opencl_device(std::nullopt);
    } catch (...) {
        std::cout << "SKIP streaming layers: OpenCL is not available\n";
        return;
    }
    const KvType kv_type = device.half_storage ? KvType::f16 : KvType::f32;
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const std::vector<int32_t> prompt = {1, 400, 500};
    OpenCLModel full(model, spec, 64, std::nullopt, false, true, true, true, true, false,
                     false, false, true, true, false, 4, kv_type, true, true, false, 256,
                     0, 0);
    OpenCLModel streamed(model, spec, 64, std::nullopt, false, true, true, true, true,
                         false, false, false, true, true, false, 4, kv_type, true, true,
                         false, 256, 0, 0, false, 1);
    CHECK(streamed.stream_weights());
    CHECK(streamed.resident_layers() == 1);
    CHECK(streamed.streamed_source_bytes() > 0);
    CHECK(streamed.weights_bytes() < full.weights_bytes());
    full.reset();
    streamed.reset();
    const std::vector<float> expected =
        full.forward(prompt, 0, OpenCLModel::LogitRows::last);
    const std::vector<float> actual =
        streamed.forward(prompt, 0, OpenCLModel::LogitRows::last);
    CHECK(actual.size() == expected.size());
    double max_abs = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
        max_abs = std::max(max_abs,
                           static_cast<double>(std::fabs(expected[index] - actual[index])));
    }
    const auto expected_best = std::max_element(expected.begin(), expected.end());
    const auto actual_best = std::max_element(actual.begin(), actual.end());
    CHECK(expected_best - expected.begin() == actual_best - actual.begin());
    CHECK(max_abs <= 0.05);
}

void test_batch_scheduler() {
    constexpr int64_t vocab = 8;
    constexpr int64_t max_new = 5;
    std::mutex calls_mutex;
    int64_t max_decode_batch = 0;
    int64_t decode_calls = 0;
    std::mutex model_mutex;
    auto forward = [&](const std::vector<int32_t> & tokens,
                       const std::vector<int64_t> & sequences,
                       const std::vector<int64_t> & positions, int64_t * rows,
                       LogitRows logit_rows) {
        CHECK(tokens.size() == sequences.size());
        CHECK(tokens.size() == positions.size());
        std::vector<float> logits;
        if (logit_rows == LogitRows::none) {
            *rows = 0;
            return logits;
        }
        if (logit_rows == LogitRows::last) {
            *rows = 1;
            logits.assign(static_cast<size_t>(vocab), 0.0f);
            const int32_t next = (tokens.back() + 1) % static_cast<int32_t>(vocab);
            logits[static_cast<size_t>(next)] = 10.0f;
            return logits;
        }
        *rows = static_cast<int64_t>(tokens.size());
        logits.assign(sequences.size() * static_cast<size_t>(vocab), 0.0f);
        for (size_t row = 0; row < tokens.size(); ++row) {
            const int32_t next = (tokens[row] + 1) % static_cast<int32_t>(vocab);
            logits[row * static_cast<size_t>(vocab) + static_cast<size_t>(next)] = 10.0f;
        }
        {
            std::lock_guard<std::mutex> lock(calls_mutex);
            ++decode_calls;
            max_decode_batch = std::max<int64_t>(
                max_decode_batch, static_cast<int64_t>(tokens.size()));
        }
        // Give the second request time to be admitted so the test observes a
        // shared decode step deterministically.
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        return logits;
    };

    auto run_one = [&](BatchScheduler & scheduler, const std::vector<int32_t> & prompt,
                       const std::vector<int32_t> & stop_ids,
                       const std::vector<std::string> & stop_strings,
                       const std::function<std::string(int32_t)> & token_text,
                       GenerationResult & result) {
        BatchScheduler::Request request;
        request.prompt = prompt;
        request.max_new_tokens = max_new;
        request.sampler.temperature = 0.0;
        request.stop_ids = stop_ids;
        request.stop_strings = stop_strings;
        request.token_text = token_text;
        scheduler.run(request, result,
                      [](const std::string &) {},
                      [](int32_t, int64_t) {});
    };

    {
        BatchScheduler scheduler(2, 2, 8, 32, vocab, forward, model_mutex);
        const auto text = [](int32_t token) {
            return std::string(1, static_cast<char>('a' + token));
        };
        GenerationResult first;
        GenerationResult second;
        std::thread first_thread(
            [&] { run_one(scheduler, {1, 2, 3}, {}, {}, text, first); });
        std::thread second_thread(
            [&] { run_one(scheduler, {4, 5}, {}, {}, text, second); });
        first_thread.join();
        second_thread.join();

        CHECK(first.generated_tokens.size() == static_cast<size_t>(max_new));
        CHECK(second.generated_tokens.size() == static_cast<size_t>(max_new));
        for (int64_t step = 0; step < max_new; ++step) {
            CHECK(first.generated_tokens[static_cast<size_t>(step)] ==
                  (3 + step + 1) % vocab);
            CHECK(second.generated_tokens[static_cast<size_t>(step)] ==
                  (5 + step + 1) % vocab);
        }
        CHECK(first.finish_reason == "length");
        CHECK(first.stop_reason == "length");
        CHECK(first.output_text.size() == static_cast<size_t>(max_new));
        // Both requests share at least one decode step.
        CHECK(max_decode_batch == 2);
        CHECK(decode_calls >= max_new - 1);
        const BatchScheduler::Stats stats = scheduler.stats();
        CHECK(stats.requests == 2);
        CHECK(stats.max_batch == 2);
    }

    {
        // Stop token: the token is not recorded and generation ends early.
        BatchScheduler scheduler(1, 1, 8, 32, vocab, forward, model_mutex);
        const auto text = [](int32_t token) {
            return std::string(1, static_cast<char>('a' + token));
        };
        GenerationResult result;
        run_one(scheduler, {1}, {3}, {}, text, result);
        CHECK(result.generated_tokens == std::vector<int32_t>({2}));
        CHECK(result.finish_reason == "stop");
        CHECK(result.stop_reason == "stop_token");
        CHECK(result.output_text == "c");
    }

    {
        // Stop string: the held suffix is exactly the stop string and is not
        // emitted, but the three tokens are recorded.
        BatchScheduler scheduler(1, 1, 8, 32, vocab, forward, model_mutex);
        const auto text = [](int32_t) { return std::string("a"); };
        GenerationResult result;
        run_one(scheduler, {1}, {}, {"aaa"}, text, result);
        CHECK(result.generated_tokens.size() == 3);
        CHECK(result.finish_reason == "stop");
        CHECK(result.stop_reason == "stop_string");
        CHECK(result.output_text.empty());
    }
}

void test_batch_scheduler_advanced() {
    constexpr int64_t vocab = 8;
    std::mutex model_mutex;
    struct Prefill {
        std::vector<int32_t> tokens;
        std::vector<int64_t> positions;
    };
    std::mutex state_mutex;
    std::vector<Prefill> prefills;
    auto forward = [&](const std::vector<int32_t> & tokens,
                       const std::vector<int64_t> & sequences,
                       const std::vector<int64_t> & positions, int64_t * rows,
                       LogitRows logit_rows) {
        CHECK(tokens.size() == sequences.size());
        CHECK(tokens.size() == positions.size());
        if (logit_rows == LogitRows::none) {
            *rows = 0;
            return std::vector<float>();
        }
        std::vector<float> logits;
        if (logit_rows == LogitRows::last) {
            *rows = 1;
            logits.assign(static_cast<size_t>(vocab), 0.0f);
            logits[static_cast<size_t>((tokens.back() + 1) % vocab)] = 10.0f;
            std::lock_guard<std::mutex> lock(state_mutex);
            prefills.push_back({tokens, positions});
            return logits;
        }
        *rows = static_cast<int64_t>(tokens.size());
        logits.assign(tokens.size() * static_cast<size_t>(vocab), 0.0f);
        for (size_t row = 0; row < tokens.size(); ++row) {
            logits[row * static_cast<size_t>(vocab) +
                   static_cast<size_t>((tokens[row] + 1) % vocab)] = 10.0f;
        }
        return logits;
    };
    auto run = [&](BatchScheduler & scheduler, BatchScheduler::Request request,
                   GenerationResult & result) {
        scheduler.run(request, result, [](const std::string &) {},
                      [](int32_t, int64_t) {});
    };
    const auto text = [](int32_t token) {
        return std::string(1, static_cast<char>('a' + token));
    };

    {
        // Session prefix cache: turn 2 prefills only the new suffix at the
        // position where turn 1 stopped.
        BatchScheduler scheduler(2, 2, 8, 32, vocab, forward, model_mutex);
        BatchScheduler::Request first;
        first.prompt = {1, 2, 3};
        first.max_new_tokens = 2;
        first.sampler.temperature = 0.0;
        first.session_id = "s";
        first.token_text = text;
        GenerationResult first_result;
        run(scheduler, first, first_result);
        CHECK(first_result.generated_tokens == std::vector<int32_t>({4, 5}));
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            CHECK(!prefills.empty());
            CHECK(prefills.back().tokens == std::vector<int32_t>({1, 2, 3}));
            CHECK(prefills.back().positions == std::vector<int64_t>({0, 1, 2}));
        }
        BatchScheduler::Request second;
        second.prompt = {1, 2, 3, 4, 5};
        second.max_new_tokens = 1;
        second.sampler.temperature = 0.0;
        second.session_id = "s";
        second.token_text = text;
        GenerationResult second_result;
        run(scheduler, second, second_result);
        CHECK(second_result.generated_tokens == std::vector<int32_t>({6}));
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            CHECK(prefills.back().tokens == std::vector<int32_t>({5}));
            CHECK(prefills.back().positions == std::vector<int64_t>({4}));
        }
        const BatchScheduler::Stats prefixed = scheduler.stats();
        CHECK(prefixed.prefix_hits == 1);
        CHECK(prefixed.prefix_tokens == 4);
        CHECK(prefixed.pinned_sessions == 1);

        // A diverging prompt resets the slot to position zero.
        BatchScheduler::Request third;
        third.prompt = {9, 8};
        third.max_new_tokens = 1;
        third.sampler.temperature = 0.0;
        third.session_id = "s";
        third.token_text = text;
        GenerationResult third_result;
        run(scheduler, third, third_result);
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            CHECK(prefills.back().tokens == std::vector<int32_t>({9, 8}));
            CHECK(prefills.back().positions == std::vector<int64_t>({0, 1}));
        }
        CHECK(scheduler.stats().prefix_hits == 1);

        // A shorter prompt fully contained in the cached KV replays its last
        // token at the same position instead of re-prefilling from zero.
        BatchScheduler::Request shorter;
        shorter.prompt = {9};
        shorter.max_new_tokens = 1;
        shorter.sampler.temperature = 0.0;
        shorter.session_id = "s";
        shorter.token_text = text;
        GenerationResult shorter_result;
        run(scheduler, shorter, shorter_result);
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            CHECK(prefills.back().tokens == std::vector<int32_t>({9}));
            CHECK(prefills.back().positions == std::vector<int64_t>({0}));
        }
        CHECK(scheduler.stats().prefix_hits == 2);
    }

    {
        // Shortconv/stateful rule: only an exact cached extension is reused;
        // a shorter prompt resets the per-sequence state first.
        int resets = 0;
        BatchScheduler scheduler(1, 1, 8, 32, vocab, forward, model_mutex, true,
                                 [&](int64_t) { ++resets; });
        BatchScheduler::Request first;
        first.prompt = {1, 2, 3};
        first.max_new_tokens = 2;
        first.sampler.temperature = 0.0;
        first.session_id = "x";
        first.token_text = text;
        GenerationResult first_result;
        run(scheduler, first, first_result);
        CHECK(resets == 1);
        BatchScheduler::Request shorter;
        shorter.prompt = {1, 2, 3};
        shorter.max_new_tokens = 2;
        shorter.sampler.temperature = 0.0;
        shorter.session_id = "x";
        shorter.token_text = text;
        GenerationResult shorter_result;
        run(scheduler, shorter, shorter_result);
        CHECK(resets == 2);
        BatchScheduler::Request extension;
        extension.prompt = {1, 2, 3, 4, 5};
        extension.max_new_tokens = 1;
        extension.sampler.temperature = 0.0;
        extension.session_id = "x";
        extension.token_text = text;
        GenerationResult extension_result;
        run(scheduler, extension, extension_result);
        CHECK(resets == 2);
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            CHECK(prefills.back().tokens == std::vector<int32_t>({5}));
            CHECK(prefills.back().positions == std::vector<int64_t>({4}));
        }
        // A fully cached prompt must not replay a token on a shortconv model:
        // it re-prefills from zero after resetting the state.
        BatchScheduler::Request equal;
        equal.prompt = {1, 2, 3, 4, 5};
        equal.max_new_tokens = 1;
        equal.sampler.temperature = 0.0;
        equal.session_id = "x";
        equal.token_text = text;
        GenerationResult equal_result;
        run(scheduler, equal, equal_result);
        CHECK(resets == 3);
        {
            std::lock_guard<std::mutex> lock(state_mutex);
            CHECK(prefills.back().tokens == std::vector<int32_t>({1, 2, 3, 4, 5}));
            CHECK(prefills.back().positions ==
                  std::vector<int64_t>({0, 1, 2, 3, 4}));
        }
    }

    {
        // logits_filter + stop_condition + logprobs run inside the batch path.
        BatchScheduler scheduler(1, 0, 8, 32, vocab, forward, model_mutex);
        BatchScheduler::Request request;
        request.prompt = {1};
        request.max_new_tokens = 5;
        request.sampler.temperature = 0.0;
        request.logits_filter = [](std::vector<float> & logits,
                                   const std::vector<int32_t> &) {
            std::fill(logits.begin(), logits.end(), -1.0e9f);
            logits[0] = 1.0f;
        };
        request.stop_condition = [](const std::vector<int32_t> & generated) {
            return generated.size() >= 2 ? std::string("done") : std::string();
        };
        request.logprobs = true;
        request.top_logprobs = 2;
        GenerationResult result;
        run(scheduler, request, result);
        CHECK(result.generated_tokens == std::vector<int32_t>({0, 0}));
        CHECK(result.finish_reason == "stop");
        CHECK(result.stop_reason == "stop_condition");
        CHECK(!result.steps.empty());
        CHECK(result.steps[0].has_logprob);
        CHECK(result.steps[0].top_logprobs.size() <= 2);
    }

    {
        // Cancellation is checked before the first prefill chunk.
        BatchScheduler scheduler(1, 0, 8, 32, vocab, forward, model_mutex);
        BatchScheduler::Request request;
        request.prompt = {1};
        request.max_new_tokens = 3;
        request.sampler.temperature = 0.0;
        request.cancel_check = [] { return true; };
        GenerationResult result;
        run(scheduler, request, result);
        CHECK(result.generated_tokens.empty());
        CHECK(result.finish_reason == "stop");
        CHECK(result.stop_reason == "cancelled");
        CHECK(scheduler.stats().cancelled >= 1);
    }
}

void test_opencl_batch_sequences() {
    const std::string path =
        test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP OpenCL batch sequences: model not found at " << path << "\n";
        return;
    }
    OpenCLDeviceInfo device;
    try {
        device = select_opencl_device(std::nullopt);
    } catch (...) {
        std::cout << "SKIP OpenCL batch sequences: OpenCL is not available\n";
        return;
    }
    const KvType kv_type = device.half_storage ? KvType::f16 : KvType::f32;
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const int64_t vocab = spec.vocab_size;
    const std::vector<int32_t> prompt_a = {1, 400, 500};
    const std::vector<int32_t> prompt_b = {1, 700, 800, 900};

    OpenCLModel batch(model, spec, 64, std::nullopt, false, true, true, true, true, false,
                      false, true, true, true, false, 4, kv_type, true, true, false, 256,
                      0, 0);
    batch.reset();
    std::vector<float> expected_a =
        batch.forward(prompt_a, 0, OpenCLModel::LogitRows::last);
    batch.reset();
    std::vector<float> expected_b =
        batch.forward(prompt_b, 0, OpenCLModel::LogitRows::last);
    batch.reset();

    std::vector<int32_t> tokens;
    std::vector<int64_t> sequences;
    std::vector<int64_t> positions;
    for (size_t index = 0; index < prompt_a.size(); ++index) {
        tokens.push_back(prompt_a[index]);
        sequences.push_back(0);
        positions.push_back(static_cast<int64_t>(index));
    }
    for (size_t index = 0; index < prompt_b.size(); ++index) {
        tokens.push_back(prompt_b[index]);
        sequences.push_back(1);
        positions.push_back(static_cast<int64_t>(index));
    }
    int64_t rows = 0;
    const std::vector<float> batched =
        batch.forward_batch(tokens, sequences, positions, &rows);
    CHECK(rows == static_cast<int64_t>(tokens.size()));
    CHECK(batched.size() == tokens.size() * static_cast<size_t>(vocab));
    std::vector<float> actual_a(batched.begin() + 2 * vocab, batched.begin() + 3 * vocab);
    std::vector<float> actual_b(batched.begin() + 6 * vocab, batched.begin() + 7 * vocab);
    auto max_abs = [](const std::vector<float> & left, const std::vector<float> & right) {
        double maximum = 0.0;
        for (size_t index = 0; index < left.size(); ++index) {
            maximum = std::max(
                maximum, static_cast<double>(std::fabs(left[index] - right[index])));
        }
        return maximum;
    };
    CHECK(max_abs(actual_a, expected_a) <= 0.02);
    CHECK(max_abs(actual_b, expected_b) <= 0.02);
    const int32_t next_a =
        static_cast<int32_t>(std::max_element(actual_a.begin(), actual_a.end()) -
                             actual_a.begin());
    const int32_t next_b =
        static_cast<int32_t>(std::max_element(actual_b.begin(), actual_b.end()) -
                             actual_b.begin());
    CHECK(batch.sequence_position(0) == static_cast<int64_t>(prompt_a.size()));
    CHECK(batch.sequence_position(1) == static_cast<int64_t>(prompt_b.size()));

    const std::vector<float> decoded = batch.forward_batch(
        {next_a, next_b}, {0, 1},
        {static_cast<int64_t>(prompt_a.size()),
         static_cast<int64_t>(prompt_b.size())},
        &rows);
    CHECK(rows == 2);
    CHECK(decoded.size() == static_cast<size_t>(2 * vocab));
    std::vector<float> decoded_a(decoded.begin(), decoded.begin() + vocab);
    std::vector<float> decoded_b(decoded.begin() + vocab, decoded.end());
    CHECK(batch.sequence_position(0) == static_cast<int64_t>(prompt_a.size() + 1));
    CHECK(batch.sequence_position(1) == static_cast<int64_t>(prompt_b.size() + 1));

    batch.reset();
    batch.forward(prompt_a, 0, OpenCLModel::LogitRows::none);
    const std::vector<float> expected_next_a = batch.forward(
        {next_a}, static_cast<int64_t>(prompt_a.size()), OpenCLModel::LogitRows::last);
    batch.reset();
    batch.forward(prompt_b, 0, OpenCLModel::LogitRows::none);
    const std::vector<float> expected_next_b = batch.forward(
        {next_b}, static_cast<int64_t>(prompt_b.size()), OpenCLModel::LogitRows::last);
    CHECK(max_abs(decoded_a, expected_next_a) <= 0.05);
    CHECK(max_abs(decoded_b, expected_next_b) <= 0.05);
}

void test_opencl_batch_quality() {
    const std::string path =
        test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP OpenCL batch quality: model not found at " << path << "\n";
        return;
    }
    OpenCLDeviceInfo device;
    try {
        device = select_opencl_device(std::nullopt);
    } catch (...) {
        std::cout << "SKIP OpenCL batch quality: OpenCL is not available\n";
        return;
    }
    const KvType native_kv = device.half_storage ? KvType::f16 : KvType::f32;
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const int64_t vocab = spec.vocab_size;

    auto make_prompt = [&](int64_t length, int64_t seed) {
        std::vector<int32_t> prompt;
        prompt.reserve(static_cast<size_t>(length));
        for (int64_t index = 0; index < length; ++index) {
            prompt.push_back(static_cast<int32_t>((seed + index * 37) % (vocab - 1) + 1));
        }
        return prompt;
    };
    auto argmax = [](const std::vector<float> & row) {
        return static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
    };
    auto sequential = [&](OpenCLModel & engine, const std::vector<int32_t> & prompt,
                          int64_t steps) {
        std::vector<int32_t> generated;
        std::vector<float> logits =
            engine.forward(prompt, 0, OpenCLModel::LogitRows::last);
        int64_t position = static_cast<int64_t>(prompt.size());
        for (int64_t step = 0; step < steps; ++step) {
            const int32_t token = argmax(logits);
            generated.push_back(token);
            logits = engine.forward({token}, position, OpenCLModel::LogitRows::last);
            ++position;
        }
        return generated;
    };
    auto batched = [&](OpenCLModel & engine, const std::vector<std::vector<int32_t>> & prompts,
                       int64_t steps) {
        const int64_t sequences = static_cast<int64_t>(prompts.size());
        engine.reset();
        std::vector<std::vector<int32_t>> generated(static_cast<size_t>(sequences));
        std::vector<std::vector<float>> logits(static_cast<size_t>(sequences));
        for (int64_t sequence = 0; sequence < sequences; ++sequence) {
            const auto & prompt = prompts[static_cast<size_t>(sequence)];
            std::vector<int64_t> seq_ids(prompt.size(), sequence);
            std::vector<int64_t> positions;
            for (size_t index = 0; index < prompt.size(); ++index) {
                positions.push_back(static_cast<int64_t>(index));
            }
            int64_t rows = 0;
            const std::vector<float> result =
                engine.forward_batch(prompt, seq_ids, positions, &rows);
            if (rows != static_cast<int64_t>(prompt.size()) ||
                result.size() != static_cast<size_t>(rows * vocab)) {
                CHECK(false && "batch prefill shape");
                return generated;
            }
            logits[static_cast<size_t>(sequence)] = std::vector<float>(
                result.begin() + (rows - 1) * vocab, result.begin() + rows * vocab);
        }
        for (int64_t step = 0; step < steps; ++step) {
            std::vector<int32_t> tokens;
            std::vector<int64_t> seq_ids;
            std::vector<int64_t> positions;
            for (int64_t sequence = 0; sequence < sequences; ++sequence) {
                tokens.push_back(argmax(logits[static_cast<size_t>(sequence)]));
                seq_ids.push_back(sequence);
                positions.push_back(engine.sequence_position(sequence));
            }
            int64_t rows = 0;
            const std::vector<float> result =
                engine.forward_batch(tokens, seq_ids, positions, &rows);
            if (rows != sequences || result.size() != static_cast<size_t>(rows * vocab)) {
                CHECK(false && "batch decode shape");
                return generated;
            }
            for (int64_t sequence = 0; sequence < sequences; ++sequence) {
                generated[static_cast<size_t>(sequence)].push_back(tokens[static_cast<size_t>(sequence)]);
                logits[static_cast<size_t>(sequence)] = std::vector<float>(
                    result.begin() + sequence * vocab,
                    result.begin() + (sequence + 1) * vocab);
            }
        }
        return generated;
    };

    // Short model with q8_0 KV: batching must not change greedy tokens.
    {
        const std::vector<std::vector<int32_t>> prompts = {make_prompt(3, 11),
                                                           make_prompt(5, 97)};
        OpenCLModel reference(model, spec, 64, std::nullopt, false, true, true, true,
                              true, false, false, true, true, true, false, 4,
                              KvType::q8_0, true, true, false, 256, 0, 0);
        OpenCLModel batching(model, spec, 64, std::nullopt, false, true, true, true,
                             true, false, false, true, true, true, false, 4,
                             KvType::q8_0, true, true, false, 256, 0, 0);
        const std::vector<int32_t> expected_a = sequential(reference, prompts[0], 8);
        const std::vector<int32_t> expected_b = sequential(reference, prompts[1], 8);
        const std::vector<std::vector<int32_t>> actual = batched(batching, prompts, 8);
        CHECK(actual.size() == 2);
        CHECK(actual[0] == expected_a);
        CHECK(actual[1] == expected_b);
    }

    // Long prompts + 12 decode steps cross position 128, exercising the Flash
    // attention path per token with a different sequence cache each time.
    {
        const std::vector<std::vector<int32_t>> prompts = {make_prompt(120, 5),
                                                           make_prompt(125, 71)};
        OpenCLModel reference(model, spec, 160, std::nullopt, false, true, true, true,
                              true, false, false, true, true, true, false, 4,
                              native_kv, true, true, false, 256, 0, 0);
        OpenCLModel batching(model, spec, 160, std::nullopt, false, true, true, true,
                             true, false, false, true, true, true, false, 4,
                             native_kv, true, true, false, 256, 0, 0);
        const std::vector<int32_t> expected_a = sequential(reference, prompts[0], 12);
        const std::vector<int32_t> expected_b = sequential(reference, prompts[1], 12);
        const std::vector<std::vector<int32_t>> actual = batched(batching, prompts, 12);
        CHECK(actual.size() == 2);
        CHECK(actual[0] == expected_a);
        CHECK(actual[1] == expected_b);
    }
}

void test_opencl_batch_moe() {
    const std::string root = test_model_dir() + "/moe/";
    const std::vector<std::string> paths = {
        root + "granite-3.1-3b-a800m-instruct-Q4_K_M.gguf",
        root + "olmoe-1b-7b-0924-instruct-q4_k_m.gguf"};
    OpenCLDeviceInfo device;
    try {
        device = select_opencl_device(std::nullopt);
    } catch (...) {
        std::cout << "SKIP OpenCL batch MoE: OpenCL is not available\n";
        return;
    }
    const KvType kv_type = device.half_storage ? KvType::f16 : KvType::f32;
    for (const std::string & path : paths) {
        if (!file_exists(path)) {
            std::cout << "SKIP OpenCL batch MoE: model not found at " << path << "\n";
            continue;
        }
        GgufModel model(path, std::nullopt, false);
        model.open();
        const ArchitectureSpec spec = resolve_architecture(model);
        if (spec.expert_count <= 0) {
            CHECK(false && "MoE test model has no experts");
            continue;
        }
        const int64_t vocab = spec.vocab_size;
        auto make_prompt = [&](int64_t length, int64_t seed) {
            std::vector<int32_t> prompt;
            for (int64_t index = 0; index < length; ++index) {
                prompt.push_back(
                    static_cast<int32_t>((seed + index * 37) % (vocab - 1) + 1));
            }
            return prompt;
        };
        auto argmax = [](const std::vector<float> & row) {
            return static_cast<int32_t>(std::max_element(row.begin(), row.end()) -
                                        row.begin());
        };
        auto sequential = [&](OpenCLModel & engine,
                              const std::vector<int32_t> & prompt, int64_t steps) {
            std::vector<int32_t> generated;
            std::vector<float> logits =
                engine.forward(prompt, 0, OpenCLModel::LogitRows::last);
            int64_t position = static_cast<int64_t>(prompt.size());
            for (int64_t step = 0; step < steps; ++step) {
                const int32_t token = argmax(logits);
                generated.push_back(token);
                logits = engine.forward({token}, position,
                                        OpenCLModel::LogitRows::last);
                ++position;
            }
            return generated;
        };
        auto batched = [&](OpenCLModel & engine,
                           const std::vector<std::vector<int32_t>> & prompts,
                           int64_t steps) {
            const int64_t sequences = static_cast<int64_t>(prompts.size());
            engine.reset();
            std::vector<std::vector<int32_t>> generated(
                static_cast<size_t>(sequences));
            std::vector<std::vector<float>> logits(static_cast<size_t>(sequences));
            for (int64_t sequence = 0; sequence < sequences; ++sequence) {
                const auto & prompt = prompts[static_cast<size_t>(sequence)];
                std::vector<int64_t> seq_ids(prompt.size(), sequence);
                std::vector<int64_t> positions;
                for (size_t index = 0; index < prompt.size(); ++index) {
                    positions.push_back(static_cast<int64_t>(index));
                }
                int64_t rows = 0;
                const std::vector<float> result =
                    engine.forward_batch(prompt, seq_ids, positions, &rows);
                if (rows != static_cast<int64_t>(prompt.size()) ||
                    result.size() != static_cast<size_t>(rows * vocab)) {
                    CHECK(false && "MoE batch prefill shape");
                    return generated;
                }
                logits[static_cast<size_t>(sequence)] = std::vector<float>(
                    result.begin() + (rows - 1) * vocab, result.begin() + rows * vocab);
            }
            for (int64_t step = 0; step < steps; ++step) {
                std::vector<int32_t> tokens;
                std::vector<int64_t> seq_ids;
                std::vector<int64_t> positions;
                for (int64_t sequence = 0; sequence < sequences; ++sequence) {
                    tokens.push_back(argmax(logits[static_cast<size_t>(sequence)]));
                    seq_ids.push_back(sequence);
                    positions.push_back(engine.sequence_position(sequence));
                }
                int64_t rows = 0;
                const std::vector<float> result =
                    engine.forward_batch(tokens, seq_ids, positions, &rows);
                if (rows != sequences ||
                    result.size() != static_cast<size_t>(rows * vocab)) {
                    CHECK(false && "MoE batch decode shape");
                    return generated;
                }
                for (int64_t sequence = 0; sequence < sequences; ++sequence) {
                    generated[static_cast<size_t>(sequence)].push_back(
                        tokens[static_cast<size_t>(sequence)]);
                    logits[static_cast<size_t>(sequence)] = std::vector<float>(
                        result.begin() + sequence * vocab,
                        result.begin() + (sequence + 1) * vocab);
                }
            }
            return generated;
        };

        const std::vector<std::vector<int32_t>> prompts = {make_prompt(20, 11),
                                                           make_prompt(25, 97)};
        OpenCLModel reference(model, spec, 512, std::nullopt, false, true, true,
                              true, true, false, false, true, true, true, false, 4,
                              kv_type, true, true, false, 256, 0, 0);
        OpenCLModel batching(model, spec, 512, std::nullopt, false, true, true,
                             true, true, false, false, true, true, true, false, 4,
                             kv_type, true, true, false, 256, 0, 0);
        const std::vector<int32_t> expected_a = sequential(reference, prompts[0], 8);
        const std::vector<int32_t> expected_b = sequential(reference, prompts[1], 8);
        const std::vector<std::vector<int32_t>> actual = batched(batching, prompts, 8);
        CHECK(actual.size() == 2);
        CHECK(actual[0] == expected_a);
        CHECK(actual[1] == expected_b);
    }
}

void test_lfm2moe_metadata() {
    const std::string path =
        test_model_dir() + "/lfm2moe/LFM2.5-24B-A2B-Q4_K_M.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP lfm2moe metadata: model not found at " << path << "\n";
        return;
    }
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    CHECK(spec.architecture == "lfm2moe");
    CHECK(spec.block_count == 40);
    CHECK(spec.embedding_length == 2048);
    CHECK(spec.expert_count == 64);
    CHECK(spec.expert_used_count == 4);
    CHECK(spec.leading_dense_block_count == 2);
    CHECK(spec.expert_gating_func == 2);
    CHECK(spec.expert_feed_forward_length == 1536);
    CHECK(!spec.is_moe_layer(0));
    CHECK(!spec.is_moe_layer(1));
    CHECK(spec.is_moe_layer(2));
    CHECK(spec.is_shortconv(0));
    CHECK(spec.is_shortconv(1));
    CHECK(!spec.is_shortconv(2));
    CHECK(spec.key_length == 64);
    const TensorValidation validation = validate_model(model);
    CHECK(validation.errors.empty());
    CHECK(validation.missing_tensors.empty());
    CHECK(validation.extra_tensors.empty());
}

void test_smallthinker_metadata() {
    const std::string path =
        test_model_dir() + "/smallthinker/SmallThinker-21B-A3B-Instruct-QAT.Q4_K_M.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP smallthinker metadata: model not found at " << path << "\n";
        return;
    }
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    CHECK(spec.architecture == "smallthinker");
    CHECK(spec.block_count == 52);
    CHECK(spec.embedding_length == 2560);
    CHECK(spec.head_count[0] == 28);
    CHECK(spec.head_count_kv[0] == 4);
    CHECK(spec.key_length == 128);
    CHECK(spec.expert_count == 64);
    CHECK(spec.expert_used_count == 6);
    CHECK(spec.expert_feed_forward_length == 768);
    CHECK(spec.pre_attention_router);
    CHECK(spec.moe_relu);
    CHECK(!spec.layer_has_rope(0));
    CHECK(spec.layer_has_rope(1));
    CHECK(!spec.is_swa(0));
    CHECK(spec.is_swa(1));
    CHECK(spec.is_moe_layer(0));
    const TensorValidation validation = validate_model(model);
    CHECK(validation.errors.empty());
    CHECK(validation.missing_tensors.empty());
    CHECK(validation.extra_tensors.empty());
}

void test_hybrid_layer_split() {
    const std::string path = test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP hybrid layer split: model not found at " << path << "\n";
        return;
    }
    OpenCLDeviceInfo device;
    try {
        device = select_opencl_device(std::nullopt);
    } catch (...) {
        std::cout << "SKIP hybrid layer split: OpenCL is not available\n";
        return;
    }
    const KvType kv_type = device.half_storage ? KvType::f16 : KvType::f32;
    const std::string kv_dtype = device.half_storage ? "f16" : "f32";
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec full = resolve_architecture(model);
    if (full.block_count < 4) {
        std::cout << "SKIP hybrid layer split: model has too few layers\n";
        return;
    }
    const int64_t gpu_layers = full.block_count / 2;
    const ArchitectureSpec gpu_spec = slice_architecture(full, 0, gpu_layers);
    const ArchitectureSpec cpu_spec =
        slice_architecture(full, gpu_layers, full.block_count);
    CHECK(gpu_spec.block_count == gpu_layers);
    CHECK(cpu_spec.block_count == full.block_count - gpu_layers);
    CHECK(cpu_spec.layer_offset == gpu_layers);

    const std::vector<int32_t> prompt = {1, 400, 500};
    const int64_t context = 64;
    LlamaWeights full_weights = load_llama_weights(model, full, true);
    LlamaWeights tail_weights = load_llama_weights(model, cpu_spec, true);
    LlamaCpu reference(full_weights, context, nullptr, 8, kv_dtype, true);
    LlamaCpu tail(tail_weights, context, nullptr, 8, kv_dtype, true);
    OpenCLModel prefix(model, gpu_spec, context, std::nullopt, false, true, true, true,
                       true, false, false, false, true, true, false, 4, kv_type, true,
                       true, false, 256, 0, 0, true);
    const std::vector<float> expected = reference.forward(prompt, 0, LogitRows::last);
    const std::vector<float> hidden = prefix.forward_hidden(prompt, 0);
    CHECK(hidden.size() == prompt.size() * static_cast<size_t>(full.embedding_length));
    const std::vector<float> actual =
        tail.forward_hidden(hidden, static_cast<int64_t>(prompt.size()), 0, LogitRows::last);
    CHECK(actual.size() == expected.size());
    double max_abs = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
        max_abs = std::max(max_abs,
                           static_cast<double>(std::fabs(expected[index] - actual[index])));
    }
    const auto expected_best = std::max_element(expected.begin(), expected.end());
    const auto actual_best = std::max_element(actual.begin(), actual.end());
    CHECK(expected_best - expected.begin() == actual_best - actual.begin());
    CHECK(max_abs <= 0.1);
    CHECK(tail.kv_bytes() < reference.kv_bytes());
}

void test_hybrid_moe_split() {
    const std::string path =
        test_model_dir() + "/mixtral/mixtral-4x1.1b-tinydolphin-Q3_K_S.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP hybrid MoE split: model not found at " << path << "\n";
        return;
    }
    OpenCLDeviceInfo device;
    try {
        device = select_opencl_device(std::nullopt);
    } catch (...) {
        std::cout << "SKIP hybrid MoE split: OpenCL is not available\n";
        return;
    }
    const std::string kv_dtype = device.half_storage ? "f16" : "f32";
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const int64_t gpu_layers = spec.block_count / 2;
    LlamaWeights full = load_llama_weights(model, spec, true);
    LlamaCpu reference(full, 64, nullptr, 8, kv_dtype, true);
    const std::vector<int32_t> prompt = {1, 400, 500};
    const std::vector<float> expected = reference.forward(prompt, 0, LogitRows::last);
    HybridOptions options;
    options.context_length = 64;
    options.gpu_layers = gpu_layers;
    options.kv_dtype = kv_dtype;
    HybridModel hybrid(model, spec, options);
    hybrid.reset();
    const std::vector<float> actual = hybrid.forward(prompt, 0, LogitRows::last);
    CHECK(actual.size() == expected.size());
    double max_abs = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
        max_abs = std::max(max_abs,
                           static_cast<double>(std::fabs(expected[index] - actual[index])));
    }
    const auto expected_best = std::max_element(expected.begin(), expected.end());
    const auto actual_best = std::max_element(actual.begin(), actual.end());
    CHECK(expected_best - expected.begin() == actual_best - actual.begin());
    CHECK(max_abs <= 0.5);
}

void test_hybrid_lfm2_split() {
    const std::string path =
        test_model_dir() + "/LFM2.5-230M-Q4_K_M.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP hybrid LFM2 split: model not found at " << path << "\n";
        return;
    }
    // This gate compares two independent accumulations (GPU prefix + CPU tail
    // versus full CPU). Use the exact float dot so activation quantization does
    // not mask split regressions; the production path is validated by PPL.
    struct Q4KFloatScope {
        Q4KFloatScope() { set_cpu_q4k_q8k(false); }
        ~Q4KFloatScope() { set_cpu_q4k_q8k(true); }
    } q4k_float_scope;
    OpenCLDeviceInfo device;
    try {
        device = select_opencl_device(std::nullopt);
    } catch (...) {
        std::cout << "SKIP hybrid LFM2 split: OpenCL is not available\n";
        return;
    }
    const std::string kv_dtype = device.half_storage ? "f16" : "f32";
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const int64_t gpu_layers = spec.block_count / 2;
    LlamaWeights full = load_llama_weights(model, spec, true);
    LlamaCpu reference(full, 64, nullptr, 8, kv_dtype, true);
    const std::vector<int32_t> prompt = {1, 400, 500};
    const std::vector<float> expected = reference.forward(prompt, 0, LogitRows::last);
    HybridOptions options;
    options.context_length = 64;
    options.gpu_layers = gpu_layers;
    options.kv_dtype = kv_dtype;
    HybridModel hybrid(model, spec, options);
    hybrid.reset();
    const std::vector<float> actual = hybrid.forward(prompt, 0, LogitRows::last);
    CHECK(actual.size() == expected.size());
    double max_abs = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
        max_abs = std::max(max_abs,
                           static_cast<double>(std::fabs(expected[index] - actual[index])));
    }
    const auto expected_best = std::max_element(expected.begin(), expected.end());
    const auto actual_best = std::max_element(actual.begin(), actual.end());
    if (expected_best - expected.begin() != actual_best - actual.begin()) {
        std::cerr << "lfm2 split: expected " << (expected_best - expected.begin()) << " ("
                  << *expected_best << ") actual " << (actual_best - actual.begin()) << " ("
                  << *actual_best << ") max_abs " << max_abs << "\n";
    }
    CHECK(expected_best - expected.begin() == actual_best - actual.begin());
    CHECK(max_abs <= 0.2);
}

void test_hybrid_mamba3_split() {
    const std::string path =
        test_model_dir() + "/mamba3-mimo-187m/mamba3-mimo-187m-f32.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP hybrid mamba3 split: model not found at " << path << "\n";
        return;
    }
    OpenCLDeviceInfo device;
    try {
        device = select_opencl_device(std::nullopt);
    } catch (...) {
        std::cout << "SKIP hybrid mamba3 split: OpenCL is not available\n";
        return;
    }
    const std::string kv_dtype = device.half_storage ? "f16" : "f32";
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const int64_t gpu_layers = spec.block_count / 2;
    LlamaWeights full = load_llama_weights(model, spec, false);
    LlamaCpu reference(full, 64, nullptr, 8, kv_dtype, true);
    const std::vector<int32_t> prompt = {1, 400, 500};
    const std::vector<float> expected = reference.forward(prompt, 0, LogitRows::last);
    HybridOptions options;
    options.context_length = 64;
    options.gpu_layers = gpu_layers;
    options.kv_dtype = kv_dtype;
    HybridModel hybrid(model, spec, options);
    hybrid.reset();
    const std::vector<float> hidden = hybrid.gpu().forward_hidden(prompt, 0);
    bool hidden_finite = true;
    for (float value : hidden) {
        if (!std::isfinite(value)) hidden_finite = false;
    }
    CHECK(hidden_finite);
    hybrid.reset();
    const std::vector<float> actual = hybrid.forward(prompt, 0, LogitRows::last);
    CHECK(actual.size() == expected.size());
    double max_abs = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
        max_abs = std::max(max_abs,
                           static_cast<double>(std::fabs(expected[index] - actual[index])));
    }
    const auto expected_best = std::max_element(expected.begin(), expected.end());
    const auto actual_best = std::max_element(actual.begin(), actual.end());
    if (expected_best - expected.begin() != actual_best - actual.begin()) {
        std::cerr << "mamba3 split: expected " << (expected_best - expected.begin())
                  << " (" << *expected_best << ") actual " << (actual_best - actual.begin())
                  << " (" << *actual_best << ") max_abs " << max_abs << "\n";
    }
    CHECK(expected_best - expected.begin() == actual_best - actual.begin());
    CHECK(max_abs <= 0.2);
}

void test_mmap_tensor_view() {
    const std::string path = test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP mmap tensor view: model not found at " << path << "\n";
        return;
    }
    GgufModel model(path, std::nullopt, false);
    model.open();
    bool saw_valid = false;
    bool all_views_ok = true;
    uint64_t compared = 0;
    for (const auto & info : model.tensors()) {
        const TensorView view = model.tensor_view(info.name);
        if (!view.valid()) {
            continue;
        }
        saw_valid = true;
        if (view.size != info.nbytes || view.owner == nullptr) {
            all_views_ok = false;
        }
        // Compare a few tensors with the owning copy to prove the view maps
        // the right byte range.
        if (compared < 4 && info.nbytes > 0) {
            const std::vector<uint8_t> bytes = model.tensor_bytes(info.name);
            const uint64_t preview = std::min<uint64_t>(info.nbytes, 64);
            if (bytes.size() != info.nbytes ||
                std::memcmp(view.data, bytes.data(), static_cast<size_t>(preview)) != 0) {
                all_views_ok = false;
            }
            ++compared;
        }
    }
#if defined(__unix__) || defined(__APPLE__)
    const char * disable = std::getenv("IH_NO_MMAP");
    if (disable == nullptr || *disable == '\0' || std::strcmp(disable, "0") == 0) {
        CHECK(saw_valid);
    }
#endif
    CHECK(all_views_ok);
    const ArchitectureSpec spec = resolve_architecture(model);
    const LlamaWeights weights = load_llama_weights(model, spec, true);
    CHECK(weights.quantized);
    CHECK(weights.token_embd.quantized());
    CHECK(weights.token_embd.quantized_size() > 0);
#if defined(__unix__) || defined(__APPLE__)
    if (disable == nullptr || *disable == '\0' || std::strcmp(disable, "0") == 0) {
        CHECK(weights.token_embd.mapped != nullptr);
    }
#endif
}

void test_opencl_memory_preflight() {
    const std::string path = test_model_dir() + "/SmolLM2-135M-Instruct-Q8_0.gguf";
    if (!file_exists(path)) {
        std::cout << "SKIP OpenCL preflight: model not found at " << path << "\n";
        return;
    }
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const OpenCLMemoryEstimate f32 =
        estimate_opencl_memory(model, spec, 128, KvType::f32, 128);
    const OpenCLMemoryEstimate f16 =
        estimate_opencl_memory(model, spec, 128, KvType::f16, 128);
    const OpenCLMemoryEstimate q8 =
        estimate_opencl_memory(model, spec, 128, KvType::q8_0, 128);
    CHECK(f32.weights_bytes == model.tensor_bytes_total());
    CHECK(f32.kv_bytes > 0);
    CHECK(f32.scratch_bytes > 0);
    CHECK(f32.total_bytes > f32.weights_bytes + f32.kv_bytes);
    CHECK(f16.kv_bytes * 2 == f32.kv_bytes);
    CHECK(q8.kv_bytes < f16.kv_bytes);
    const OpenCLMemoryEstimate linear =
        estimate_opencl_memory(model, spec, 4096, KvType::f16, 128);
    const OpenCLMemoryEstimate paged_no_evict =
        estimate_opencl_memory(model, spec, 4096, KvType::f16, 128, true, true, true, 64);
    const OpenCLMemoryEstimate paged_evict = estimate_opencl_memory(
        model, spec, 4096, KvType::f16, 128, true, true, true, 64, 4, 128);
    CHECK(paged_no_evict.kv_bytes == linear.kv_bytes);
    CHECK(paged_evict.kv_bytes < linear.kv_bytes);
    CHECK(paged_evict.kv_bytes > 0);
}

void test_model_download() {
    const std::vector<CatalogEntry> catalog = model_catalog_entries();
    CHECK(catalog.size() >= 6);
    bool found_smollm2 = false;
    for (const CatalogEntry & entry : catalog) {
        CHECK(!entry.alias.empty());
        CHECK(!entry.file.empty());
        CHECK(entry.sha256.size() == 64);
        if (entry.alias == "smollm2-135m") {
            found_smollm2 = true;
            CHECK(entry.file == "SmolLM2-135M-Instruct-Q8_0.gguf");
            CHECK(entry.sha256 ==
                  "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83");
        }
    }
    CHECK(found_smollm2);
    CHECK(huggingface_url("/org/repo/", "/main/", "/model.gguf") ==
          "https://huggingface.co/org/repo/resolve/main/model.gguf");
    CHECK(url_basename("https://example.com/a/b.gguf?token=1#fragment") == "b.gguf");
    CHECK(model_directory_from("/tmp/models", "/xdg", "/home/user") == "/tmp/models");
    CHECK(model_directory_from("", "/xdg", "/home/user") == "/xdg/ihengine/models");
    CHECK(model_directory_from("", "", "/home/user") ==
          "/home/user/.local/share/ihengine/models");
    CHECK(model_directory_from("", "", "") == "models");

    ModelDownloadOptions missing;
    CHECK_THROWS(run_model_download(missing), UsageError);
    ModelDownloadOptions unknown;
    unknown.alias = "does-not-exist";
    CHECK_THROWS(run_model_download(unknown), UsageError);
    ModelDownloadOptions bad_url;
    bad_url.url = "ftp://example.com/model.gguf";
    CHECK_THROWS(run_model_download(bad_url), UsageError);

    {
        StdoutCapture capture;
        print_model_catalog(true);
        const Json parsed = Json::parse(capture.str());
        CHECK(parsed.is_array());
        CHECK(parsed.array_items().size() == catalog.size());
        CHECK(capture.str().find("\"alias\"") != std::string::npos);
        CHECK(capture.str().find("\"sha256\"") != std::string::npos);
    }

    if (!executable_in_path("curl") && !executable_in_path("wget")) {
        std::cout << "SKIP model download E2E: curl/wget not found\n";
        return;
    }
    // Never let a developer proxy intercept the loopback fixture.
    setenv("NO_PROXY", "127.0.0.1,localhost", 1);
    setenv("no_proxy", "127.0.0.1,localhost", 1);

    std::string body = "GGUF";
    body.append(4, '\0');
    body += "download-fixture";
    const std::string expected_sha = Sha256::hex(body);
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("ihengine-download-test-" + std::to_string(static_cast<long long>(::getpid())));
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);

    {
        LocalHttpServer server;
        std::string error;
        if (!server.start(body, error)) {
            std::cout << "SKIP model download E2E: " << error << "\n";
        } else {
            ModelDownloadOptions options;
            options.url =
                "http://127.0.0.1:" + std::to_string(server.port()) + "/fixture.gguf";
            options.output_dir = directory.string();
            options.sha256 = expected_sha;
            options.print_path = true;
            {
                StdoutCapture capture;
                CHECK(run_model_download(options) == 0);
                CHECK(capture.str() == directory.string() + "/fixture.gguf\n");
            }
            CHECK(server.served());
            const std::filesystem::path destination = directory / "fixture.gguf";
            CHECK(std::filesystem::exists(destination));
            CHECK(!std::filesystem::exists(directory / "fixture.gguf.part"));
            CHECK(sha256_file_hex(destination.string()) == expected_sha);

            // A second call must reuse the existing file and print the path.
            StdoutCapture existing;
            CHECK(run_model_download(options) == 0);
            CHECK(existing.str() == directory.string() + "/fixture.gguf\n");
        }
    }
    std::filesystem::remove_all(directory);
}

void check_layer_hiddens(const std::string & path, const char * backend) {
    GgufModel model(path, std::nullopt, false);
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    if (spec.block_count < 2) {
        std::cout << "SKIP layer hiddens (" << backend << "): too few layers\n";
        return;
    }
    const GgufTokenizer tokenizer = GgufTokenizer::from_gguf(model.metadata());
    const std::vector<int32_t> prompt = tokenizer.encode("Hello world, this is a longer test prompt for the draft encoder.", true, true);
    const int64_t last_input = spec.block_count;
    const size_t row = static_cast<size_t>(spec.embedding_length);
    const size_t expected_size = prompt.size() * row;

    LlamaWeights weights;
    std::unique_ptr<LlamaCpu> cpu;
    std::unique_ptr<OpenCLModel> gpu;
    if (std::string(backend) == "cpu") {
        weights = load_llama_weights(model, spec, true);
        cpu = std::make_unique<LlamaCpu>(weights, 512);
    } else {
        OpenCLDeviceInfo device;
        try {
            device = select_opencl_device(std::nullopt);
        } catch (...) {
            std::cout << "SKIP layer hiddens (opencl): OpenCL is not available\n";
            return;
        }
        const KvType kv_type = device.half_storage ? KvType::f16 : KvType::f32;
        gpu = std::make_unique<OpenCLModel>(
            model, spec, 512, std::nullopt, false, true, true, true, true, false,
            false, false, true, true, false, 4, kv_type, true, true, false, 256, 0,
            0, true);
    }

    auto last_hidden = [&]() {
        if (cpu) return cpu->forward_layer_hiddens(prompt, {last_input});
        return gpu->forward_layer_hiddens(prompt, {last_input});
    };
    auto expected_hidden = [&]() {
        if (cpu) return cpu->forward_embedding_hidden(prompt);
        return gpu->forward_embedding_hidden(prompt);
    };
    auto reset = [&]() {
        if (cpu) cpu->reset();
        else gpu->reset();
    };

    if (gpu) {
        const std::vector<int32_t> warm = {prompt.front()};
        (void)gpu->forward(warm, 0, OpenCLModel::LogitRows::none);
        gpu->reset();
    }
    const std::vector<float> captured_last = last_hidden();
    reset();
    const std::vector<float> expected = expected_hidden();
    CHECK(captured_last.size() == expected_size);
    CHECK(expected.size() == expected_size);
    double max_abs = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
        max_abs = std::max(max_abs, static_cast<double>(
                                        std::fabs(captured_last[index] - expected[index])));
    }
    CHECK(max_abs < 1e-4);

    reset();
    const std::vector<float> ordered = [&]() {
        if (cpu) return cpu->forward_layer_hiddens(prompt, {last_input, 0});
        return gpu->forward_layer_hiddens(prompt, {last_input, 0});
    }();
    CHECK(ordered.size() == 2 * expected_size);
    max_abs = 0.0;
    for (size_t index = 0; index < expected.size(); ++index) {
        max_abs = std::max(max_abs, static_cast<double>(
                                        std::fabs(ordered[index] - expected[index])));
    }
    CHECK(max_abs < 1e-4);
    bool first_finite = true;
    for (size_t index = expected_size; index < ordered.size(); ++index) {
        if (!std::isfinite(ordered[index])) {
            first_finite = false;
            break;
        }
    }
    CHECK(first_finite);
    std::cout << "layer hiddens (" << backend << "): " << spec.block_count
              << " layers, max_abs=" << max_abs << "\n";
}

void test_layer_hiddens() {
    if (!file_exists(lfm2_model_path())) {
        std::cout << "SKIP layer hiddens: model not found at " << lfm2_model_path()
                  << "\n";
        return;
    }
    check_layer_hiddens(lfm2_model_path(), "cpu");
    check_layer_hiddens(lfm2_model_path(), "opencl");
}

void test_dspark_draft() {
    const char * target_path = std::getenv("IH_TEST_DSPARK_TARGET");
    const char * draft_path = std::getenv("IH_TEST_DSPARK_DRAFT");
    if (!target_path || !draft_path || !file_exists(target_path) ||
        !file_exists(draft_path)) {
        std::cout << "SKIP DSpark draft: configure IH_TEST_DSPARK_TARGET and "
                     "IH_TEST_DSPARK_DRAFT\n";
        return;
    }
    GgufModel target_model(target_path, std::nullopt, false);
    target_model.open();
    const ArchitectureSpec target_spec = resolve_architecture(target_model);
    GgufModel draft_model(draft_path, std::nullopt, false);
    draft_model.open();
    const ArchitectureSpec draft_spec = resolve_architecture(draft_model);
    CHECK(draft_spec.architecture == "dflash");
    CHECK(!draft_spec.dflash_target_layers.empty());

    LlamaWeights target_weights = load_llama_weights(target_model, target_spec, true);
    LlamaCpu target(target_weights, 128);
    const GgufTokenizer tokenizer = GgufTokenizer::from_gguf(target_model.metadata());
    const std::vector<int32_t> prompt = tokenizer.encode("Hello", true, true);
    std::vector<float> target_hidden;
    const std::vector<float> logits = target.forward_capture(
        prompt, 0, draft_spec.dflash_target_layers, LogitRows::last, &target_hidden);
    CHECK(logits.size() == static_cast<size_t>(target_spec.vocab_size));
    const size_t row = static_cast<size_t>(target_spec.embedding_length);
    CHECK(target_hidden.size() ==
          prompt.size() * draft_spec.dflash_target_layers.size() * row);

    std::vector<float> features(prompt.size() * draft_spec.dflash_target_layers.size() * row);
    for (size_t layer = 0; layer < draft_spec.dflash_target_layers.size(); ++layer) {
        for (size_t token = 0; token < prompt.size(); ++token) {
            std::memcpy(features.data() + (token * draft_spec.dflash_target_layers.size() + layer) * row,
                        target_hidden.data() + (layer * prompt.size() + token) * row,
                        row * sizeof(float));
        }
    }

    DSparkDraft draft(draft_model, draft_spec, target_weights, 128);
    CHECK(draft.blockSize() == draft_spec.dflash_block_size);
    draft.inject(features, static_cast<int64_t>(prompt.size()));
    CHECK(draft.cached() == static_cast<int64_t>(prompt.size()));
    const int32_t anchor = [&]() {
        int32_t best = 0;
        for (size_t index = 1; index < logits.size(); ++index)
            if (logits[index] > logits[static_cast<size_t>(best)]) best = int32_t(index);
        return best;
    }();
    const auto proposals = draft.draft(anchor, 4);
    CHECK(proposals.size() == 4);
    for (const int32_t token : proposals)
        CHECK(token >= 0 && token < target_spec.vocab_size);
    draft.truncate(static_cast<int64_t>(prompt.size()));
    CHECK(draft.cached() == static_cast<int64_t>(prompt.size()));
    std::cout << "DSpark draft: block=" << draft.blockSize()
              << " proposals=" << proposals.size() << " nbytes=" << draft.nbytes()
              << "\n";
}

} // namespace

int main() {
    // Defined in corpus.hpp; included here to keep the fixture order explicit.
    test_sha256();
    test_json();
    test_half_and_dequant();
    test_cpu_matrix_quantized();
    test_smollm3_layouts();
    test_intel_sg8_requirements();
    test_smollm3_rewind();
    test_kv_cache();
    test_kv_cache_f16();
    test_kv_cache_snapshot();
    test_session_crypto();
    test_kv_cache_quantized();
    test_kv_cache_swa();
    test_kv_paged();
    test_gguf_reader();
    test_gguf_split_shards();
    test_plan();
    test_tokenizer_against_reference();
    test_spm_tokenizer();
    test_gemma3_architecture();
    test_lfm2_architecture();
    test_mamba3_architecture();
    test_chat_templates();
    test_chat_template_renderer();
    test_chat_template_macros_includes();
    test_sampler_penalties_and_bias();
    test_sampler_filters();
    test_stop_controller();
    test_generation_session_stop_string();
    test_generation_session_greedy();
    test_generation_greedy_request();
    test_generation_session_start_position();
    test_generation_session_chunking();
    test_generation_session_tokenwise_prefill();
    test_generation_session_stop_token();
    test_generation_session_history_prefix();
    test_generation_session_seed();
    test_logprobs();
    test_generation_session_logprobs();
    test_json_parser();
    test_tool_calls();
    test_json_prefix_grammar();
    test_json_schema_grammar();
    test_gbnf_grammar();
    test_tool_schema_grammar();
    test_agent_tools();
    test_cpu_last_logits();
    test_batch_cpu_sequences();
    test_cpu_kv_quantized_roundtrip();
    test_cpu_swa_kv();
    test_cpu_paged_kv();
    test_streaming_layers();
    test_batch_scheduler();
    test_batch_scheduler_advanced();
    test_opencl_batch_sequences();
    test_opencl_batch_quality();
    test_opencl_batch_moe();
    test_lfm2moe_metadata();
    test_smallthinker_metadata();
    test_hybrid_layer_split();
    test_hybrid_moe_split();
    test_hybrid_lfm2_split();
    test_hybrid_mamba3_split();
    test_layer_hiddens();
    test_dspark_draft();
    test_mmap_tensor_view();
    test_opencl_memory_preflight();
    test_memory_plan();
    test_model_download();
    test_hetero_scheduler();
    std::cout << (failures == 0 ? "OK" : "FAILED") << ": " << (checks - failures) << "/"
              << checks << " checks passed\n";
    return failures == 0 ? 0 : 1;
}
