#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "architecture.hpp"
#include "gguf.hpp"
#include "json.hpp"

namespace ih {

class CpuWorkerPool;

// Runtime CPU dispatch state. The effective thread count honours
// IH_CPU_THREADS; the default is the OpenMP maximum. AVX2/FMA dispatch can be
// forced off with IH_CPU_NO_AVX2. IH_CPU_PAIR_MATMUL=0 keeps the independent
// gate/up calls and IH_CPU_ROW_PAIR=0 keeps the single-row GEMV as
// same-binary controls for measurements.
int cpu_threads();
int cpu_threads_default();
bool cpu_has_avx2();

enum class CpuMatrixType {
    f32,
    q3_k,
    q4_k,
    q6_k,
    q8_0,
    q5_0,
    q5_1,
    q4_0,
    q4_1,
};

// A CPU matrix that keeps either float32 values or the original GGUF
// quantized blocks. The quantized form avoids the 4x expansion of the M1
// reference and is what lets a 7B/8B model fit in host RAM.
struct CpuMatrix {
    CpuMatrixType type = CpuMatrixType::f32;
    int64_t rows = 0;
    int64_t cols = 0;
    uint64_t row_bytes = 0;
    std::vector<float> f32;
    std::vector<uint8_t> bytes;
    // Quantized weights can point directly into the GGUF mmap. The owner keeps
    // the mapping alive for as long as this matrix is used.
    const uint8_t * mapped = nullptr;
    uint64_t mapped_size = 0;
    std::shared_ptr<const MappedFile> mapped_owner;

    bool empty() const { return rows == 0 || cols == 0; }
    bool quantized() const { return !bytes.empty() || mapped != nullptr; }
    const uint8_t * quantized_data() const {
        return mapped != nullptr ? mapped : bytes.data();
    }
    uint64_t quantized_size() const {
        return mapped != nullptr ? mapped_size : bytes.size();
    }
    uint64_t nbytes() const;
    void matmul(const float * input, int64_t tokens, float * out) const;
    // Compute this matrix and `other` for the same activation rows, sharing
    // the quantised activation blocks. Returns false when the pair needs the
    // independent path (different shapes, types, or unsupported ISA).
    bool matmul_pair(const CpuMatrix & other, const float * input, int64_t tokens,
                     float * out, float * other_out) const;
    void matmul_with_pool(const float * input, int64_t tokens, float * out,
                          CpuWorkerPool & pool) const;
    void row_to_float(int64_t row, float * out) const;
};

struct LayerWeights {
    std::vector<float> attn_norm;
    CpuMatrix wq;
    CpuMatrix wk;
    CpuMatrix wv;
    std::vector<float> bq;
    std::vector<float> bk;
    std::vector<float> bv;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    CpuMatrix wo;
    std::vector<float> post_attention_norm;
    std::vector<float> post_ffw_norm;
    std::vector<float> ffn_norm;
    CpuMatrix w_gate;
    CpuMatrix w_up;
    CpuMatrix w_down;
    // MoE FFN: router [expert_count, n_embd] and one matrix per selected expert.
    CpuMatrix router;
    std::vector<CpuMatrix> gate_exps;
    std::vector<CpuMatrix> up_exps;
    std::vector<CpuMatrix> down_exps;
    int64_t expert_count = 0;
    int64_t expert_used = 0;
    std::vector<float> router_bias;
    bool moe_norm_weights = true;
    // LFM2 short convolution layers (head_count_kv == 0).
    CpuMatrix shortconv_in;
    CpuMatrix shortconv_out;
    std::vector<float> shortconv_taps;
    // Mamba-3 MIMO mixer.
    CpuMatrix mamba_in;
    CpuMatrix mamba_out;
    CpuMatrix mamba_fc1;
    CpuMatrix mamba_fc2;
    std::vector<float> mamba_norm;
    std::vector<float> mamba_norm2;
    std::vector<float> mamba_dt_bias;
    std::vector<float> mamba_B_bias;
    std::vector<float> mamba_C_bias;
    std::vector<float> mamba_B_norm;
    std::vector<float> mamba_C_norm;
    std::vector<float> mamba_mimo_x;
    std::vector<float> mamba_mimo_z;
    std::vector<float> mamba_mimo_o;
    std::vector<float> mamba_D;

    uint64_t nbytes() const;
};

// Full float32 copy of the model. This is the auditable M1 reference path, not
// a performance backend: the 1B model needs roughly 6 GB of host RAM.
struct LlamaWeights {
    ArchitectureSpec architecture;
    CpuMatrix token_embd;
    CpuMatrix output_storage;
    std::vector<float> output_norm;
    std::vector<float> rope_freqs;
    bool rope_freqs_present = false;
    std::vector<LayerWeights> layers;
    std::map<std::string, std::string> tensor_types;
    uint64_t source_bytes = 0;
    double load_seconds = 0.0;
    bool output_tied = true;
    bool quantized = false;
    uint64_t nbytes = 0;

    const CpuMatrix & output_weights() const {
        return output_tied ? token_embd : output_storage;
    }
    Json describe() const;
};

LlamaWeights load_llama_weights(const GgufModel & model, const ArchitectureSpec & spec,
                                bool quantized = false);

// y[row] = dot(W[row, :], x) for a row-major [rows, cols] matrix.
void matvec(const std::vector<float> & matrix, int64_t rows, int64_t cols,
            const std::vector<float> & vector, std::vector<float> & out);

// Y[t, row] = dot(W[row, :], X[t, :]). Weights are read once per row, which is
// the only sensible ordering for a quantized-model-sized matrix.
void matmul(const std::vector<float> & matrix, int64_t rows, int64_t cols,
            const std::vector<float> & input, int64_t tokens, std::vector<float> & out);

// Matrix dispatch used by the CPU graph; the dimensions come from `matrix`.
void matmul(const CpuMatrix & matrix, const std::vector<float> & input, int64_t tokens,
            std::vector<float> & out);

// Control hook for numerical gates: disable the Q4_K x Q8_K activation
// quantization and force the exact float dot path. Production defaults to
// enabled; tests that compare independent accumulations can disable it.
void set_cpu_q4k_q8k(bool enabled);
bool cpu_q4k_q8k_enabled();

} // namespace ih
