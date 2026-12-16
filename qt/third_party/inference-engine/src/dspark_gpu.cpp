#include "dspark.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "dequant.hpp"
#include "opencl_kernel_source.hpp"
#include "opencl_runtime.hpp"

namespace ih {
namespace {

constexpr int64_t kMaxInjectTokens = 64;

bool quantized_type_name(const std::string &name) {
    return name == "Q3_K" || name == "Q4_K" || name == "Q6_K" ||
           name == "Q8_0" || name == "Q5_0" || name == "Q5_1" ||
           name == "Q4_0" || name == "Q4_1" || name == "Q2_K";
}

}  // namespace

struct DSparkGpu::Impl {
    struct Tensor {
        void *buffer = nullptr;
        std::string type;
        int64_t rows = 0;
        int64_t cols = 0;
        uint64_t bytes = 0;
    };

    struct Layer {
        Tensor wq;
        Tensor wk;
        Tensor wv;
        Tensor wo;
        Tensor gate;
        Tensor up;
        Tensor down;
        Tensor attn_norm;
        Tensor ffn_norm;
        Tensor q_norm;
        Tensor k_norm;
        void *keys = nullptr;
        void *values = nullptr;
    };

    OpenCLRuntime runtime{select_opencl_device(std::nullopt), false};
    bool sg8 = false;
    ArchitectureSpec spec;
    int64_t n_embd = 0;
    int64_t n_heads = 0;
    int64_t n_kv = 0;
    int64_t head_dim = 0;
    int64_t q_dim = 0;
    int64_t kv_dim = 0;
    int64_t n_ff = 0;
    int64_t n_in = 0;
    int64_t vocab = 0;
    int64_t rank = 0;
    int64_t mask_token = -1;
    int64_t context = 0;
    int64_t block_size = 0;
    std::vector<int64_t> target_layers;
    const LlamaWeights *target = nullptr;
    std::vector<Layer> layers;

    Tensor fc;
    Tensor enc_norm;
    Tensor out_norm;
    Tensor markov_w2;
    Tensor target_out;
    Tensor rope_factors;
    std::vector<float> rope_ones;

    Tensor markov_w1;

    void *features = nullptr;
    void *g = nullptr;
    void *x = nullptr;
    void *norm = nullptr;
    void *q = nullptr;
    void *k = nullptr;
    void *v = nullptr;
    void *attention = nullptr;
    void *projected = nullptr;
    void *gate = nullptr;
    void *up = nullptr;
    void *activated = nullptr;
    void *logits = nullptr;
    void *markov = nullptr;
    void *bias = nullptr;
    void *prev_token = nullptr;
    void *markov_tokens = nullptr;
    void *inject_keys = nullptr;
    void *inject_values = nullptr;
    uint64_t buffer_bytes = 0;

    Tensor upload_matrix(const GgufModel &model, const std::string &name,
                         int64_t rows, int64_t cols) {
        const TensorInfo &info = model.tensor(name);
        if (info.shape.size() != 2 ||
            static_cast<int64_t>(info.shape[0]) != cols ||
            static_cast<int64_t>(info.shape[1]) != rows) {
            throw std::runtime_error(name + " has an unexpected shape");
        }
        Tensor tensor;
        tensor.type = info.type_name;
        tensor.rows = rows;
        tensor.cols = cols;
        if (quantized_type_name(info.type_name)) {
            const TensorView view = model.tensor_view(name);
            if (!view.valid()) {
                const auto bytes = model.tensor_bytes(name);
                tensor.buffer = runtime.create_buffer(bytes.data(), bytes.size());
                tensor.bytes = bytes.size();
            } else {
                tensor.buffer = runtime.create_buffer_host(view.data, view.size);
                tensor.bytes = view.size;
            }
        } else {
            const auto values = dequantize_tensor(model.tensor_bytes(name),
                                                  info.type_name, info.shape);
            if (values.size() != static_cast<size_t>(rows * cols)) {
                throw std::runtime_error(name + " has an unexpected size");
            }
            tensor.buffer =
                runtime.create_buffer(values.data(), values.size() * sizeof(float));
            tensor.bytes = values.size() * sizeof(float);
        }
        buffer_bytes += tensor.bytes;
        return tensor;
    }

    Tensor upload_vector(const GgufModel &model, const std::string &name,
                         int64_t size, bool optional = false) {
        if (!model.has_tensor(name)) {
            if (optional) return {};
            throw std::runtime_error("missing tensor " + name);
        }
        const TensorInfo &info = model.tensor(name);
        const auto values = dequantize_tensor(model.tensor_bytes(name),
                                              info.type_name, info.shape);
        if (static_cast<int64_t>(values.size()) != size) {
            if (optional) return {};
            throw std::runtime_error(name + " has an unexpected size");
        }
        Tensor tensor;
        tensor.type = "F32";
        tensor.rows = 1;
        tensor.cols = size;
        tensor.bytes = values.size() * sizeof(float);
        tensor.buffer = runtime.create_buffer(values.data(), tensor.bytes);
        buffer_bytes += tensor.bytes;
        return tensor;
    }

    void matmul(const Tensor &weights, void *input, void *output, int64_t tokens) {
        if (tokens <= 0) return;
        if (weights.type == "F32") {
            runtime.run(runtime.kernel("matvec_f32_batch_vec"),
                        {static_cast<size_t>(weights.rows),
                         static_cast<size_t>(tokens)},
                        {},
                        {KernelArg::buffer_arg(weights.buffer),
                         KernelArg::buffer_arg(input),
                         KernelArg::buffer_arg(output),
                         KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                         KernelArg::int_arg(0)});
            return;
        }
        if (weights.type != "Q4_K" && weights.type != "Q6_K") {
            throw std::runtime_error("DSpark GPU does not implement " + weights.type);
        }
        if (tokens == 1) {
            runtime.run(runtime.kernel(weights.type == "Q4_K"
                                           ? "matvec_q4k_decode_vec"
                                           : "matvec_q6k_decode_vec"),
                        {static_cast<size_t>(weights.rows)}, {},
                        {KernelArg::buffer_arg(weights.buffer),
                         KernelArg::buffer_arg(input),
                         KernelArg::buffer_arg(output),
                         KernelArg::int_arg(static_cast<int32_t>(weights.cols))});
            return;
        }
        if (sg8 && tokens == 8) {
            const std::string kernel =
                weights.type == "Q4_K"
                    ? "matvec_q4k_decode_sg8_batch_t8_r2"
                    : "matvec_q6k_decode_sg8_batch_t8_r2";
            const size_t work_rows =
                (static_cast<size_t>(weights.rows) + 1) / 2;
            runtime.run(runtime.kernel(kernel), {work_rows * 8}, {8},
                        {KernelArg::buffer_arg(weights.buffer),
                         KernelArg::buffer_arg(input),
                         KernelArg::buffer_arg(output),
                         KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                         KernelArg::int_arg(static_cast<int32_t>(weights.rows)),
                         KernelArg::int_arg(0), KernelArg::int_arg(0), KernelArg::int_arg(0)});
            return;
        }
        if (sg8 && tokens == 4) {
            const int row_group = weights.type == "Q4_K" ? 4 : 2;
            const std::string kernel =
                weights.type == "Q4_K" ? "matvec_q4k_decode_sg8_batch_t4_r4"
                                       : "matvec_q6k_decode_sg8_batch_t4_r2";
            const size_t work_rows =
                (static_cast<size_t>(weights.rows) +
                 static_cast<size_t>(row_group) - 1) /
                static_cast<size_t>(row_group);
            runtime.run(runtime.kernel(kernel), {work_rows * 8}, {8},
                        {KernelArg::buffer_arg(weights.buffer),
                         KernelArg::buffer_arg(input),
                         KernelArg::buffer_arg(output),
                         KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                         KernelArg::int_arg(static_cast<int32_t>(weights.rows)),
                         KernelArg::int_arg(0), KernelArg::int_arg(0), KernelArg::int_arg(0)});
            return;
        }
        runtime.run(runtime.kernel(weights.type == "Q4_K" ? "matvec_q4k_batch"
                                                          : "matvec_q6k_batch"),
                    {static_cast<size_t>(weights.rows),
                     static_cast<size_t>(tokens)},
                    {},
                    {KernelArg::buffer_arg(weights.buffer),
                     KernelArg::buffer_arg(input),
                     KernelArg::buffer_arg(output),
                     KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                     KernelArg::int_arg(0)});
    }

    void rmsnorm(const Tensor &weight, void *input, void *output, int64_t rows,
                 int64_t cols) {
        runtime.run(runtime.kernel("rmsnorm_f32"),
                    {static_cast<size_t>(rows)}, {},
                    {KernelArg::buffer_arg(input),
                     KernelArg::buffer_arg(weight.buffer),
                     KernelArg::buffer_arg(output),
                     KernelArg::float_arg(static_cast<float>(spec.rms_epsilon)),
                     KernelArg::int_arg(static_cast<int32_t>(cols))});
    }

    void add_rmsnorm(const Tensor &weight, void *a, void *b, void *out_x,
                     void *out_norm, int64_t rows) {
        runtime.run(runtime.kernel("add_rmsnorm_f32"),
                    {static_cast<size_t>(rows)}, {},
                    {KernelArg::buffer_arg(a), KernelArg::buffer_arg(b),
                     KernelArg::buffer_arg(weight.buffer),
                     KernelArg::buffer_arg(out_x), KernelArg::buffer_arg(out_norm),
                     KernelArg::float_arg(static_cast<float>(spec.rms_epsilon)),
                     KernelArg::int_arg(static_cast<int32_t>(n_embd))});
    }

    void rope(void *values, int64_t tokens, int64_t heads, int64_t start) {
        runtime.run(runtime.kernel("rope_f32_batch_neox"),
                    {static_cast<size_t>(spec.rope_dimension_count / 2),
                     static_cast<size_t>(heads), static_cast<size_t>(tokens)},
                    {},
                    {KernelArg::buffer_arg(values),
                     KernelArg::buffer_arg(rope_factors.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(start)),
                     KernelArg::int_arg(static_cast<int32_t>(heads)),
                     KernelArg::int_arg(static_cast<int32_t>(head_dim)),
                     KernelArg::int_arg(
                         static_cast<int32_t>(spec.rope_dimension_count)),
                     KernelArg::float_arg(static_cast<float>(spec.rope_freq_base)),
                     KernelArg::float_arg(1.0f)});
    }

    void copy_offset(void *src, void *dst, int64_t src_offset, int64_t dst_offset,
                     int64_t count) {
        runtime.run(runtime.kernel("copy_offset_f32"),
                    {static_cast<size_t>(count)}, {},
                    {KernelArg::buffer_arg(src), KernelArg::buffer_arg(dst),
                     KernelArg::int_arg(static_cast<int32_t>(src_offset)),
                     KernelArg::int_arg(static_cast<int32_t>(dst_offset)),
                     KernelArg::int_arg(static_cast<int32_t>(count))});
    }

};

DSparkGpu::DSparkGpu(const GgufModel &draft, const ArchitectureSpec &spec,
                     const GgufModel &target_model,
                     const ArchitectureSpec &target_spec,
                     const LlamaWeights &target_weights, int64_t context_length,
                     const std::optional<std::string> &device_filter)
    : impl_(std::make_unique<Impl>()), context_(context_length),
      block_size_(spec.dflash_block_size), target_layers_(spec.dflash_target_layers) {
    Impl &p = *impl_;
    if (spec.architecture != "dflash")
        throw std::runtime_error("DSparkGpu requires a dflash model");
    if (block_size_ <= 0 || target_layers_.empty())
        throw std::runtime_error("DSpark draft metadata is incomplete");
    if (!p.runtime.device().half_storage)
        throw std::runtime_error("DSpark GPU requires half storage support");
    p.spec = spec;
    p.n_embd = spec.embedding_length;
    p.n_heads = spec.q_heads_for(0);
    p.n_kv = spec.kv_heads_for(0);
    p.head_dim = spec.key_length;
    p.q_dim = p.n_heads * p.head_dim;
    p.kv_dim = p.n_kv * p.head_dim;
    p.n_ff = spec.feed_forward_length;
    p.n_in = static_cast<int64_t>(target_layers_.size()) * p.n_embd;
    p.vocab = spec.vocab_size;
    p.rank = spec.markov_rank;
    p.mask_token = spec.mask_token_id;
    if (p.mask_token < 0) {
        const auto &metadata = draft.metadata();
        const auto found = metadata.find("tokenizer.ggml.mask_token_id");
        if (found != metadata.end() && found->second.is_integer())
            p.mask_token = found->second.as_int("tokenizer.ggml.mask_token_id");
    }
    if (p.mask_token < 0 || p.mask_token >= p.vocab)
        throw std::runtime_error("DSpark draft has no valid mask token");
    if (target_spec.embedding_length != p.n_embd ||
        target_spec.vocab_size != p.vocab)
        throw std::runtime_error("DSpark target and draft dimensions differ");
    p.context = context_;
    p.block_size = block_size_;
    p.target_layers = target_layers_;
    p.target = &target_weights;

    const KernelBuildInfo build = p.runtime.build(
        kLlamaOpsSource,
        p.runtime.device().half_storage ? "-DENABLE_FP16" : "");
    if (!build.build_log.empty() && build.build_log.find("error") != std::string::npos)
        throw std::runtime_error("DSpark GPU kernel build failed");
    const auto &subgroups = p.runtime.device().subgroup_sizes;
    p.sg8 = std::find(subgroups.begin(), subgroups.end(), 8u) != subgroups.end() &&
            p.runtime.device().extensions.find("cl_khr_subgroups") !=
                std::string::npos;
    (void)device_filter;

    p.fc = p.upload_matrix(draft, "fc.weight", p.n_embd, p.n_in);
    p.enc_norm = p.upload_vector(draft, "enc.output_norm.weight", p.n_embd);
    p.out_norm = p.upload_vector(draft, "output_norm.weight", p.n_embd);
    p.markov_w2 = p.upload_matrix(draft, "markov_w2.weight", p.vocab, p.rank);
    {
        const TensorInfo &info = draft.tensor("markov_w1.weight");
        const auto values = dequantize_tensor(draft.tensor_bytes("markov_w1.weight"),
                                              info.type_name, info.shape);
        if (values.size() != static_cast<size_t>(p.vocab * p.rank))
            throw std::runtime_error("markov_w1 has an unexpected size");
        p.markov_w1.type = "F32";
        p.markov_w1.rows = p.vocab;
        p.markov_w1.cols = p.rank;
        p.markov_w1.bytes = values.size() * sizeof(float);
        p.markov_w1.buffer =
            p.runtime.create_buffer(values.data(), p.markov_w1.bytes);
        p.buffer_bytes += p.markov_w1.bytes;
    }

    const std::string output_name =
        target_weights.output_tied ? "token_embd.weight" : "output.weight";
    p.target_out = p.upload_matrix(target_model, output_name, p.vocab, p.n_embd);

    for (int64_t index = 0; index < spec.block_count; ++index) {
        const std::string prefix = "blk." + std::to_string(index) + ".";
        Impl::Layer layer;
        layer.attn_norm = p.upload_vector(draft, prefix + "attn_norm.weight", p.n_embd);
        layer.ffn_norm = p.upload_vector(draft, prefix + "ffn_norm.weight", p.n_embd);
        layer.q_norm = p.upload_vector(draft, prefix + "attn_q_norm.weight", p.head_dim);
        layer.k_norm = p.upload_vector(draft, prefix + "attn_k_norm.weight", p.head_dim);
        layer.wq = p.upload_matrix(draft, prefix + "attn_q.weight", p.q_dim, p.n_embd);
        layer.wk = p.upload_matrix(draft, prefix + "attn_k.weight", p.kv_dim, p.n_embd);
        layer.wv = p.upload_matrix(draft, prefix + "attn_v.weight", p.kv_dim, p.n_embd);
        layer.wo = p.upload_matrix(draft, prefix + "attn_output.weight", p.n_embd, p.q_dim);
        layer.gate = p.upload_matrix(draft, prefix + "ffn_gate.weight", p.n_ff, p.n_embd);
        layer.up = p.upload_matrix(draft, prefix + "ffn_up.weight", p.n_ff, p.n_embd);
        layer.down = p.upload_matrix(draft, prefix + "ffn_down.weight", p.n_embd, p.n_ff);
        layer.keys = p.runtime.create_empty_buffer(
            static_cast<size_t>(context_ * p.kv_dim) * sizeof(float));
        layer.values = p.runtime.create_empty_buffer(
            static_cast<size_t>(context_ * p.kv_dim) * sizeof(float));
        p.buffer_bytes += static_cast<uint64_t>(context_ * p.kv_dim) * 2 * sizeof(float);
        p.layers.push_back(std::move(layer));
    }

    p.rope_ones.assign(static_cast<size_t>(spec.rope_dimension_count / 2), 1.0f);
    p.rope_factors.type = "F32";
    p.rope_factors.cols = static_cast<int64_t>(p.rope_ones.size());
    p.rope_factors.buffer = p.runtime.create_buffer(
        p.rope_ones.data(), p.rope_ones.size() * sizeof(float));
    p.buffer_bytes += p.rope_ones.size() * sizeof(float);

    const size_t draft_batch = static_cast<size_t>(block_size_);
    auto alloc = [&](size_t bytes) {
        p.buffer_bytes += bytes;
        return p.runtime.create_empty_buffer(bytes);
    };
    p.features = alloc(static_cast<size_t>(kMaxInjectTokens * p.n_in) * sizeof(float));
    p.g = alloc(static_cast<size_t>(kMaxInjectTokens * p.n_embd) * sizeof(float));
    p.x = alloc(draft_batch * static_cast<size_t>(p.n_embd) * sizeof(float));
    p.norm = alloc(static_cast<size_t>(std::max<int64_t>(kMaxInjectTokens, block_size_)) *
                   p.n_embd * sizeof(float));
    p.q = alloc(draft_batch * static_cast<size_t>(p.q_dim) * sizeof(float));
    p.k = alloc(draft_batch * static_cast<size_t>(p.kv_dim) * sizeof(float));
    p.v = alloc(draft_batch * static_cast<size_t>(p.kv_dim) * sizeof(float));
    p.attention = alloc(draft_batch * static_cast<size_t>(p.q_dim) * sizeof(float));
    p.projected = alloc(draft_batch * static_cast<size_t>(p.n_embd) * sizeof(float));
    p.gate = alloc(draft_batch * static_cast<size_t>(p.n_ff) * sizeof(float));
    p.up = alloc(draft_batch * static_cast<size_t>(p.n_ff) * sizeof(float));
    p.activated = alloc(draft_batch * static_cast<size_t>(p.n_ff) * sizeof(float));
    p.logits = alloc(draft_batch * static_cast<size_t>(p.vocab) * sizeof(float));
    p.markov = alloc(static_cast<size_t>(p.rank) * sizeof(float));
    p.bias = alloc(static_cast<size_t>(p.vocab) * sizeof(float));
    p.prev_token = alloc(sizeof(int32_t));
    p.markov_tokens = alloc(draft_batch * sizeof(int32_t));
    p.inject_keys = alloc(static_cast<size_t>(kMaxInjectTokens * p.kv_dim) * sizeof(float));
    p.inject_values = alloc(static_cast<size_t>(kMaxInjectTokens * p.kv_dim) * sizeof(float));

    if (p.runtime.device().global_memory_bytes > 0 &&
        p.buffer_bytes > p.runtime.device().global_memory_bytes) {
        throw std::runtime_error("DSpark GPU buffers exceed device memory");
    }
}

DSparkGpu::~DSparkGpu() = default;

void DSparkGpu::reset() { cached_ = 0; }

uint64_t DSparkGpu::nbytes() const {
    return impl_->buffer_bytes;
}

void DSparkGpu::truncate(int64_t length) {
    cached_ = std::max<int64_t>(0, std::min(length, context_));
}

void DSparkGpu::inject(const std::vector<float> &features, int64_t count) {
    Impl &p = *impl_;
    if (count <= 0) return;
    if (count > kMaxInjectTokens)
        throw std::runtime_error("DSpark GPU injection chunk is too large");
    if (static_cast<int64_t>(features.size()) != count * p.n_in)
        throw std::runtime_error("DSpark GPU inject received the wrong feature count");
    if (cached_ + count > context_)
        throw std::runtime_error("DSpark GPU context overflow");
    p.runtime.write_buffer(p.features, features.data(),
                           features.size() * sizeof(float));
    p.matmul(p.fc, p.features, p.g, count);
    p.rmsnorm(p.enc_norm, p.g, p.g, count, p.n_embd);
    const int64_t start = cached_;
    for (auto &layer : p.layers) {
        p.matmul(layer.wk, p.g, p.inject_keys, count);
        p.matmul(layer.wv, p.g, p.inject_values, count);
        p.rmsnorm(layer.k_norm, p.inject_keys, p.inject_keys, count * p.n_kv, p.head_dim);
        p.rope(p.inject_keys, count, p.n_kv, start);
        p.copy_offset(p.inject_keys, layer.keys, 0, start * p.kv_dim,
                      count * p.kv_dim);
        p.copy_offset(p.inject_values, layer.values, 0, start * p.kv_dim,
                      count * p.kv_dim);
    }
    cached_ += count;
}

std::vector<int32_t> DSparkGpu::draft(int32_t anchor, int64_t max_tokens) {
    Impl &p = *impl_;
    const int64_t available = context_ - cached_;
    const int64_t count =
        std::max<int64_t>(1, std::min({max_tokens, block_size_, available}));
    if (count <= 0) return {};
    const int64_t start = cached_;
    std::vector<int32_t> tokens(static_cast<size_t>(count), p.mask_token);
    tokens[0] = anchor;
    std::vector<float> embeddings(static_cast<size_t>(count * p.n_embd));
    std::vector<float> row(static_cast<size_t>(p.n_embd));
    for (int64_t token = 0; token < count; ++token) {
        p.target->token_embd.row_to_float(tokens[static_cast<size_t>(token)],
                                          row.data());
        std::memcpy(embeddings.data() + token * p.n_embd, row.data(),
                    static_cast<size_t>(p.n_embd) * sizeof(float));
    }
    p.runtime.write_buffer(p.x, embeddings.data(),
                           embeddings.size() * sizeof(float));

    if (!p.layers.empty())
        p.rmsnorm(p.layers[0].attn_norm, p.x, p.norm, count, p.n_embd);
    for (size_t layer_index = 0; layer_index < p.layers.size(); ++layer_index) {
        auto &layer = p.layers[layer_index];
        p.matmul(layer.wq, p.norm, p.q, count);
        p.matmul(layer.wk, p.norm, p.k, count);
        p.matmul(layer.wv, p.norm, p.v, count);
        p.rmsnorm(layer.q_norm, p.q, p.q, count * p.n_heads, p.head_dim);
        p.rmsnorm(layer.k_norm, p.k, p.k, count * p.n_kv, p.head_dim);
        p.rope(p.q, count, p.n_heads, start);
        p.rope(p.k, count, p.n_kv, start);
        p.runtime.run(p.runtime.kernel("dspark_attention_f32"),
                      {static_cast<size_t>(count), static_cast<size_t>(p.n_heads)},
                      {},
                      {KernelArg::buffer_arg(p.q),
                       KernelArg::buffer_arg(layer.keys),
                       KernelArg::buffer_arg(layer.values),
                       KernelArg::buffer_arg(p.k), KernelArg::buffer_arg(p.v),
                       KernelArg::buffer_arg(p.attention),
                       KernelArg::int_arg(static_cast<int32_t>(start)),
                       KernelArg::int_arg(static_cast<int32_t>(count)),
                       KernelArg::int_arg(static_cast<int32_t>(p.n_heads)),
                       KernelArg::int_arg(static_cast<int32_t>(p.n_kv)),
                       KernelArg::int_arg(static_cast<int32_t>(p.head_dim)),
                       KernelArg::float_arg(
                           1.0f / std::sqrt(static_cast<float>(p.head_dim)))});
        p.matmul(layer.wo, p.attention, p.projected, count);
        p.add_rmsnorm(layer.ffn_norm, p.x, p.projected, p.x, p.norm, count);
        p.matmul(layer.gate, p.norm, p.gate, count);
        p.matmul(layer.up, p.norm, p.up, count);
        p.runtime.run(p.runtime.kernel("silu_mul_f32"),
                      {static_cast<size_t>(count * p.n_ff)}, {},
                      {KernelArg::buffer_arg(p.gate), KernelArg::buffer_arg(p.up),
                       KernelArg::buffer_arg(p.activated),
                       KernelArg::int_arg(static_cast<int32_t>(count * p.n_ff))});
        p.matmul(layer.down, p.activated, p.projected, count);
        const auto &next_norm =
            layer_index + 1 < p.layers.size() ? p.layers[layer_index + 1].attn_norm
                                              : p.out_norm;
        p.add_rmsnorm(next_norm, p.x, p.projected, p.x, p.norm, count);
    }
    p.matmul(p.target_out, p.norm, p.logits, count);

    p.runtime.write_buffer(p.prev_token, &anchor, sizeof(anchor));
    for (int64_t index = 0; index < count; ++index) {
        p.runtime.run(p.runtime.kernel("dspark_gather_row_f32"),
                      {static_cast<size_t>(p.rank)}, {},
                      {KernelArg::buffer_arg(p.markov_w1.buffer),
                       KernelArg::buffer_arg(p.prev_token),
                       KernelArg::buffer_arg(p.markov),
                       KernelArg::int_arg(0),
                       KernelArg::int_arg(static_cast<int32_t>(p.rank))});
        p.matmul(p.markov_w2, p.markov, p.bias, 1);
        p.runtime.run(p.runtime.kernel("dspark_argmax_bias_f32"),
                      {256}, {256},
                      {KernelArg::buffer_arg(p.logits),
                       KernelArg::buffer_arg(p.bias),
                       KernelArg::int_arg(static_cast<int32_t>(index * p.vocab)),
                       KernelArg::int_arg(static_cast<int32_t>(p.vocab)),
                       KernelArg::buffer_arg(p.prev_token),
                       KernelArg::buffer_arg(p.markov_tokens),
                       KernelArg::int_arg(static_cast<int32_t>(index))});
    }
    std::vector<int32_t> result(static_cast<size_t>(count));
    p.runtime.read_buffer(p.markov_tokens, result.data(),
                          result.size() * sizeof(int32_t));
    return result;
}

}  // namespace ih
