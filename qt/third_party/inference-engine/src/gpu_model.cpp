#include "gpu_model.hpp"

#include "plan.hpp"
#include "smollm3_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <limits>
#include <numeric>
#include <sys/utsname.h>

#include "cpu_pool.hpp"
#include "dequant.hpp"
#include "errors.hpp"
#include "generation.hpp"
#include "source_provenance.hpp"
#include "opencl_kernel_source.hpp"
#include "sha256.hpp"
#include "util.hpp"

namespace ih {
namespace {

void moe_probabilities(float * row, int64_t experts, int64_t gating_func) {
    if (gating_func == 2) {
        for (int64_t expert = 0; expert < experts; ++expert) {
            row[expert] = 1.0f / (1.0f + std::exp(-row[expert]));
        }
        return;
    }
    float maximum = row[0];
    for (int64_t expert = 1; expert < experts; ++expert) {
        maximum = std::max(maximum, row[expert]);
    }
    float total = 0.0f;
    for (int64_t expert = 0; expert < experts; ++expert) {
        row[expert] = std::exp(row[expert] - maximum);
        total += row[expert];
    }
    for (int64_t expert = 0; expert < experts; ++expert) {
        row[expert] /= total;
    }
}

std::vector<int32_t> moe_topk_order(const float * row,
                                    const std::vector<float> & bias, int64_t experts,
                                    int64_t used) {
    std::vector<int32_t> order(static_cast<size_t>(experts));
    std::iota(order.begin(), order.end(), 0);
    auto score = [&](int32_t expert) {
        return row[expert] + (bias.empty() ? 0.0f : bias[static_cast<size_t>(expert)]);
    };
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(used),
                      order.end(), [&](int32_t left, int32_t right) {
                          const float left_score = score(left);
                          const float right_score = score(right);
                          if (left_score != right_score) return left_score > right_score;
                          return left < right;
                      });
    return order;
}

std::string read_first_match(const std::string & path, const std::string & prefix) {
    std::ifstream input(path);
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind(prefix, 0) == 0) {
            return line.substr(prefix.size());
        }
    }
    return "unknown";
}

std::string host_cpu_name() {
    return read_first_match("/proc/cpuinfo", "model name\t: ");
}

std::string kernel_release() {
    utsname info{};
    return uname(&info) == 0 ? std::string(info.release) : "unknown";
}

std::string executable_path() {
    std::error_code error;
    const auto path = std::filesystem::read_symlink("/proc/self/exe", error);
    return error ? std::string("unknown") : path.string();
}

const std::string & executable_sha256() {
    static const std::string digest = [] {
        try {
            return sha256_file_hex(executable_path());
        } catch (...) {
            return std::string("unavailable");
        }
    }();
    return digest;
}

uint64_t prefix_weights_bytes(const GgufModel & model, const ArchitectureSpec & spec) {
    uint64_t total = model.tensor("token_embd.weight").nbytes;
    if (model.has_tensor("rope_freqs.weight")) {
        total += model.tensor("rope_freqs.weight").nbytes;
    }
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix =
            "blk." + std::to_string(spec.layer_offset + layer) + ".";
        for (const TensorInfo & info : model.tensors()) {
            if (info.name.rfind(prefix, 0) == 0) {
                total += info.nbytes;
            }
        }
    }
    return total;
}

const char * const kStreamRoleNames[7] = {
    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
    "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"};

uint64_t streamed_tensor_bytes(const TensorInfo & info, bool half_storage) {
    if (info.type_name == "F16" && !half_storage) {
        return info.n_elements() * 4ull;
    }
    return info.nbytes;
}

uint64_t streaming_device_bytes(const GgufModel & model, const ArchitectureSpec & spec,
                                int64_t resident_layers, bool half_storage) {
    uint64_t total = architecture_weights_bytes(
        model, slice_architecture(spec, 0, std::max<int64_t>(0, resident_layers)));
    std::array<uint64_t, 7> staging_bytes{};
    for (int64_t layer = resident_layers; layer < spec.block_count; ++layer) {
        const std::string prefix =
            "blk." + std::to_string(spec.layer_offset + layer) + ".";
        for (const TensorInfo & info : model.tensors()) {
            if (info.name.rfind(prefix, 0) != 0) continue;
            bool role = false;
            for (int index = 0; index < 7; ++index) {
                if (info.name == prefix + kStreamRoleNames[index]) {
                    staging_bytes[static_cast<size_t>(index)] =
                        std::max(staging_bytes[static_cast<size_t>(index)],
                                 streamed_tensor_bytes(info, half_storage));
                    role = true;
                    break;
                }
            }
            if (!role) total += info.nbytes;
        }
    }
    for (uint64_t bytes : staging_bytes) total += bytes;
    return total;
}

bool is_quantized_weight_type(const std::string & type) {
    return type == "Q2_K" || type == "Q3_K" || type == "Q4_K" || type == "Q5_K" ||
           type == "Q6_K" || type == "Q8_0" || type == "Q5_0" || type == "Q4_0" ||
           type == "Q4_1" || type == "Q5_1";
}

const char * fused_kernel_suffix(const std::string & type) {
    if (type == "Q4_K") return "q4k";
    if (type == "Q6_K") return "q6k";
    if (type == "Q8_0") return "q8_0";
    if (type == "Q5_0") return "q5_0";
    if (type == "Q4_0") return "q4_0";
    if (type == "Q4_1") return "q4_1";
    if (type == "Q5_1") return "q5_1";
    return nullptr;
}

} // namespace

OpenCLModel::OpenCLModel(const GgufModel & model, const ArchitectureSpec & spec,
                         int64_t context_length,
                         const std::optional<std::string> & device_filter, bool profiling,
                         bool tiled_q6k, bool tiled_q4k, bool fuse_ops, bool small_opt, bool fuse_kv,
                         bool vec_decode, bool decode_sg, bool q6k_vec, bool q4k_vec,
                         bool moe_intel, int moe_reuse, KvType kv_type, bool swa_kv,
                         bool flash_attn, bool paged, int64_t kv_block_size,
                         int64_t kv_sinks, int64_t kv_recent, bool prefix_only,
                         int64_t resident_layers)
    : model_(model),
      spec_(spec),
      context_length_(context_length),
      tiled_q6k_(tiled_q6k),
      tiled_q4k_(tiled_q4k),
      vec_decode_(vec_decode),
      decode_sg_(decode_sg),
      q6k_vec_(q6k_vec),
      q4k_vec_(q4k_vec),
      moe_intel_(moe_intel),
      moe_reuse_(moe_reuse),
      kv_type_(kv_type),
      swa_kv_(swa_kv),
      flash_attn_(flash_attn),
      paged_(paged),
      prefix_only_(prefix_only),
      stream_weights_(resident_layers >= 0),
      resident_layers_(resident_layers),
      kv_block_size_(std::max<int64_t>(1, kv_block_size)),
      kv_sinks_(std::max<int64_t>(0, kv_sinks)),
      kv_recent_(std::max<int64_t>(0, kv_recent)),
      fuse_ops_(fuse_ops),
      small_opt_(small_opt),
      fuse_kv_(fuse_kv && fuse_ops),
      runtime_(select_opencl_device(device_filter), profiling) {
    if (context_length_ <= 0 || context_length_ > spec_.context_length) {
        throw PlanError("OpenCL context_length must be in [1, " +
                        std::to_string(spec_.context_length) + "]");
    }
    if (kv_type_ == KvType::f16 && !runtime_.device().half_storage) {
        throw UnsupportedOperationError(
            "OpenCL KV f16 requires half storage; use --kv-type f32 on this device");
    }
    if (stream_weights_) {
        if (resident_layers_ < 0 || resident_layers_ >= spec_.block_count) {
            throw UnsupportedOperationError(
                "streaming requires resident_layers in [0, block_count - 1]");
        }
        if (prefix_only_) {
            throw UnsupportedOperationError(
                "weight streaming and prefix-only offload are mutually exclusive");
        }
        if (spec_.expert_count > 0 || spec_.architecture == "mamba3" ||
            spec_.shortconv_l_cache > 0) {
            throw UnsupportedOperationError(
                "weight streaming currently supports dense transformer layers only");
        }
    }
    // The subgroup GEMV needs an eight-lane subgroup. Fall back to the vector
    // kernel (or scalar) on devices that do not advertise it.
    const auto & subgroup_sizes = runtime_.device().subgroup_sizes;
    moe_sg8_ = std::find(subgroup_sizes.begin(), subgroup_sizes.end(), 8u) !=
                   subgroup_sizes.end() &&
               runtime_.device().extensions.find("cl_khr_subgroups") != std::string::npos;
    attn_sg32_ =
        std::find(subgroup_sizes.begin(), subgroup_sizes.end(), 32u) !=
            subgroup_sizes.end() &&
        runtime_.device().extensions.find("cl_khr_subgroups") != std::string::npos;
    if (!moe_sg8_) {
        // The Intel expert kernels assume a 16-lane sub-group as well.
        moe_intel_ = false;
    }
    if (decode_sg_) {
        if (!moe_sg8_) {
            decode_sg_ = false;
        }
    }
    // Keep an in-binary control for numerical and throughput comparisons.
    const char * fast = std::getenv("IH_OPENCL_SMOLLM3");
    const char * ilp = std::getenv("IH_DECODE_SG8_ILP");
    smollm3_fast_ = spec_.architecture == "smollm3" && model.alignment() >= 4 && decode_sg_ &&
                    runtime_.device().supports_intel_sg8_blocks() &&
                    !(fast && fast[0] == '0') && !(ilp && ilp[0] == '1');
    max_batch_ = std::min<int64_t>(context_length_, kMaxOpenClBatch);
    {
        const uint64_t weights_override =
            stream_weights_
                ? streaming_device_bytes(model, spec_, resident_layers_,
                                         runtime_.device().half_storage)
                : (prefix_only_ ? prefix_weights_bytes(model, spec_) : 0);
        const OpenCLMemoryEstimate estimate = estimate_opencl_memory(
            model, spec_, context_length_, kv_type_, max_batch_, swa_kv_, flash_attn_,
            paged_, kv_block_size_, kv_sinks_, kv_recent_, weights_override);
        memory_estimated_bytes_ = estimate.total_bytes;
        device_memory_bytes_ = runtime_.device().global_memory_bytes;
        if (device_memory_bytes_ > 0 && memory_estimated_bytes_ > device_memory_bytes_) {
            throw UnsupportedOperationError(
                "OpenCL preflight: need " +
                std::to_string(memory_estimated_bytes_) + " bytes (weights " +
                std::to_string(estimate.weights_bytes) + ", KV " +
                std::to_string(estimate.kv_bytes) + ", scratch " +
                std::to_string(estimate.scratch_bytes) +
                ") but the device exposes " + std::to_string(device_memory_bytes_) +
                "; reduce --context, use --kv-type f16/q8_0, or --backend cpu");
        }
    }
    if (spec_.architecture == "mamba3" &&
        (spec_.mamba_d_state != 128 || spec_.mamba_headdim != 64 ||
         spec_.mamba_mimo_rank != 4 || spec_.mamba_ngroups != 1 ||
         spec_.mamba_num_angles() != 32)) {
        throw UnsupportedOperationError(
            "OpenCL mamba3 currently requires d_state=128, headdim=64, rank=4, "
            "ngroups=1 and 32 rotary angles");
    }
    for (int64_t layer = 0; layer < spec_.block_count; ++layer) {
        const int64_t n_heads = spec_.head_count[static_cast<size_t>(layer)];
        const int64_t n_kv = spec_.head_count_kv[static_cast<size_t>(layer)];
        if (spec_.value_length != spec_.key_length) {
            throw UnsupportedOperationError(
                "OpenCL attention assumes key_length == value_length");
        }
        max_q_dim_ = std::max(max_q_dim_, n_heads * spec_.key_length);
        max_kv_dim_ = std::max(max_kv_dim_, n_kv * spec_.value_length);
        max_heads_ = std::max(max_heads_, n_heads);
        max_kv_heads_ = std::max(max_kv_heads_, n_kv);
    }

    const std::string options = runtime_.device().half_storage ? "-DENABLE_FP16" : "";
    KernelBuildInfo build;
    try {
        build = runtime_.build(kLlamaOpsSource, smollm3_fast_ ? options + " -DIH_SMOLLM3_INTEL"
                                                             : options);
    } catch (const DeviceUnavailableError & error) {
        if (!smollm3_fast_) throw;
        // Some ICDs advertise the extensions but reject the block intrinsics.
        // Retry the portable OpenCL source and report the effective path.
        smollm3_fast_ = false;
        build = runtime_.build(kLlamaOpsSource, options);
        build.build_log = std::string(error.what()) + "\n" + build.build_log;
    }
    build_seconds_ = build.build_seconds;
    build_log_ = build.build_log;
    if (!runtime_.device().half_storage) {
        throw UnsupportedOperationError(
            "the GGUF uses quantized tensors (Q4_K/Q6_K/Q8_0) and the device does not "
            "advertise cl_khr_fp16; set IH_OPENCL_HALF_STORAGE=1 to try half loads "
            "(vload_half) without the extension");
    }

    // Packed matrices require the bounded SG8 prefill path for every batch.
    // Keep staging buffers, host-pointer mode and explicit kernel overrides intact.
    const auto enabled = [](const char * name, bool fallback) {
        const char * value = std::getenv(name);
        return value && *value ? *value != '0' : fallback;
    };
    const bool packable = smollm3_fast_ && !stream_weights_ && !prefix_only_ &&
                          max_batch_ % 4 == 0 && !enabled("IH_OPENCL_HOST_PTR", false);
    pack_q6_ = packable && enabled("IH_OPENCL_PACK_Q6", false) &&
               enabled("IH_LAST_ROW_GEMV", true) && enabled("IH_DECODE_SG16", true) &&
               std::find(subgroup_sizes.begin(), subgroup_sizes.end(), 16u) != subgroup_sizes.end();
    interleave_q4_ = packable && fuse_ops_ && enabled("IH_OPENCL_INTERLEAVE_Q4", false) &&
                     enabled("IH_OPENCL_SWIGLU_QUAD", true);
    token_embd_ = upload("token_embd.weight", true);
    if (token_embd_.type != "F32" && token_embd_.type != "F16" &&
        token_embd_.type != "BF16" && token_embd_.type != "Q6_K" &&
        token_embd_.type != "Q5_K" && token_embd_.type != "Q4_K" &&
        token_embd_.type != "Q8_0" && token_embd_.type != "Q5_0" &&
        token_embd_.type != "Q4_0" && token_embd_.type != "Q4_1" &&
        token_embd_.type != "Q5_1" && token_embd_.type != "Q3_K" &&
        token_embd_.type != "Q2_K") {
        throw UnsupportedOperationError(
            "OpenCL embedding kernel requires a float or quantized token_embd, got " +
            token_embd_.type);
    }
    const int64_t embedding_block =
        (token_embd_.type == "F32" || token_embd_.type == "F16" ||
         token_embd_.type == "BF16")
            ? 1
        : (token_embd_.type == "Q8_0" || token_embd_.type == "Q5_0" ||
           token_embd_.type == "Q4_0" || token_embd_.type == "Q4_1" ||
           token_embd_.type == "Q5_1")
            ? 32
            : 256;
    if (spec_.embedding_length % embedding_block != 0) {
        throw UnsupportedOperationError(
            "OpenCL embedding kernel requires n_embd multiple of " +
            std::to_string(embedding_block) + " for " + token_embd_.type);
    }
    if (!prefix_only_) {
        output_norm_ = upload((spec_.architecture == "lfm2" || spec_.architecture == "lfm2moe") ? "token_embd_norm.weight"
                                                           : "output_norm.weight",
                              false);
    }
    const int64_t rope_pairs = spec_.rope_dimension_count / 2;
    if (model_.has_tensor("rope_freqs.weight")) {
        rope_factors_ = upload("rope_freqs.weight", false);
        if (rope_factors_.cols < rope_pairs) {
            throw UnsupportedOperationError("rope_freqs.weight has fewer entries than "
                                            "rope_dimension_count/2");
        }
        const std::vector<uint8_t> bytes = model_.tensor_bytes("rope_freqs.weight");
        for (int64_t index = 0; index < rope_pairs; ++index) {
            float value = 0.0f;
            std::memcpy(&value, bytes.data() + static_cast<size_t>(index) * sizeof(float),
                        sizeof(float));
            if (!std::isfinite(value) || value == 0.0f) {
                throw UnsupportedOperationError(
                    "rope_freqs.weight contains non-finite or zero frequency factors");
            }
        }
    }
    if (!prefix_only_) {
        if (model_.has_tensor("output.weight")) {
            output_weight_ = upload("output.weight", true);
            output_tied_ = false;
        } else {
            output_weight_ = token_embd_;
            output_tied_ = true;
        }
    }

    layers_.resize(static_cast<size_t>(spec_.block_count));
    if (stream_weights_) {
        for (int64_t layer = resident_layers_; layer < spec_.block_count; ++layer) {
            const std::string prefix =
                "blk." + std::to_string(spec_.layer_offset + layer) + ".";
            for (const TensorInfo & info : model_.tensors()) {
                if (info.name.rfind(prefix, 0) != 0) continue;
                for (int role = 0; role < 7; ++role) {
                    if (info.name == prefix + kStreamRoleNames[role]) {
                        stream_buffer_bytes_[static_cast<size_t>(role)] =
                            std::max(stream_buffer_bytes_[static_cast<size_t>(role)],
                                     streamed_tensor_bytes(
                                         info, runtime_.device().half_storage));
                        break;
                    }
                }
            }
        }
        for (int role = 0; role < 7; ++role) {
            const uint64_t bytes = stream_buffer_bytes_[static_cast<size_t>(role)];
            if (bytes > 0) {
                stream_buffers_[static_cast<size_t>(role)] =
                    runtime_.create_empty_buffer(static_cast<size_t>(bytes));
                weights_bytes_ += bytes;
            }
        }
    }
    for (int64_t index = 0; index < spec_.block_count; ++index) {
        const std::string prefix =
            "blk." + std::to_string(spec_.layer_offset + index) + ".";
        Layer & layer = layers_[static_cast<size_t>(index)];
        const bool stream_layer = stream_weights_ && index >= resident_layers_;
        if (spec_.architecture == "mamba3") {
            const int64_t nheads = spec_.mamba_nheads;
            const int64_t rank = spec_.mamba_mimo_rank;
            const int64_t d_state = spec_.mamba_d_state;
            const int64_t headdim = spec_.mamba_headdim;
            layer.mamba_norm = upload(prefix + "norm.weight", false);
            layer.mamba_norm2 = upload(prefix + "norm2.weight", false);
            layer.mamba_in = upload(prefix + "mixer.in_proj.weight", true);
            layer.mamba_out = upload(prefix + "mixer.out_proj.weight", true);
            layer.mamba_fc1 = upload(prefix + "mlp.fc1.weight", true);
            layer.mamba_fc2 = upload(prefix + "mlp.fc2.weight", true);
            layer.mamba_mimo_x = upload(prefix + "mixer.mimo_x", false);
            layer.mamba_mimo_z = upload(prefix + "mixer.mimo_z", false);
            layer.mamba_mimo_o = upload(prefix + "mixer.mimo_o", false);
            layer.mamba_B_bias = upload(prefix + "mixer.B_bias", false);
            layer.mamba_C_bias = upload(prefix + "mixer.C_bias", false);
            layer.mamba_B_norm = upload(prefix + "mixer.B_norm.weight", false);
            layer.mamba_C_norm = upload(prefix + "mixer.C_norm.weight", false);
            layer.mamba_dt_bias = upload(prefix + "mixer.dt_bias", false);
            layer.mamba_D = upload(prefix + "mixer.D", false);
            layer.mamba_angle = runtime_.create_empty_buffer(
                static_cast<size_t>(nheads * spec_.mamba_num_angles()) * sizeof(float));
            layer.mamba_ssm = runtime_.create_empty_buffer(
                static_cast<size_t>(nheads * headdim * d_state) * sizeof(float));
            layer.mamba_kv = runtime_.create_empty_buffer(
                static_cast<size_t>(nheads * rank * (d_state + headdim)) * sizeof(float));
            layer.kv_bytes = 0;
            continue;
        }
        layer.attn_norm = upload(prefix + "attn_norm.weight", false);
        layer.n_heads = spec_.head_count[static_cast<size_t>(index)];
        layer.n_kv = spec_.head_count_kv[static_cast<size_t>(index)];
        layer.q_dim = layer.n_heads * spec_.key_length;
        layer.kv_dim = layer.n_kv * spec_.value_length;
        layer.is_shortconv = spec_.is_shortconv(index);
        if (layer.is_shortconv) {
            layer.shortconv_in = upload(prefix + "shortconv.in_proj.weight", true);
            layer.shortconv_out = upload(prefix + "shortconv.out_proj.weight", true);
            layer.shortconv_taps = upload(prefix + "shortconv.conv.weight", false);
            const uint64_t state_bytes =
                static_cast<uint64_t>((spec_.shortconv_l_cache - 1) *
                                      spec_.embedding_length) *
                sizeof(float);
            layer.shortconv_state.buffer = runtime_.create_empty_buffer(state_bytes);
            layer.shortconv_state.cols = spec_.embedding_length;
        } else {
        layer.wq = upload(prefix + "attn_q.weight", true, stream_layer, StreamRole::q);
        layer.wk = upload(prefix + "attn_k.weight", true, stream_layer, StreamRole::k);
        layer.wv = upload(prefix + "attn_v.weight", true, stream_layer, StreamRole::v);
        if (model_.has_tensor(prefix + "attn_q.bias")) {
            layer.bq = upload(prefix + "attn_q.bias", false);
            if (layer.bq.cols != layer.q_dim) {
                throw UnsupportedOperationError(prefix + "attn_q.bias has an unexpected size");
            }
        }
        if (model_.has_tensor(prefix + "attn_k.bias")) {
            layer.bk = upload(prefix + "attn_k.bias", false);
            if (layer.bk.cols != layer.kv_dim) {
                throw UnsupportedOperationError(prefix + "attn_k.bias has an unexpected size");
            }
        }
        if (model_.has_tensor(prefix + "attn_v.bias")) {
            layer.bv = upload(prefix + "attn_v.bias", false);
            if (layer.bv.cols != layer.kv_dim) {
                throw UnsupportedOperationError(prefix + "attn_v.bias has an unexpected size");
            }
        }
        if (model_.has_tensor(prefix + "attn_q_norm.weight")) {
            layer.q_norm = upload(prefix + "attn_q_norm.weight", false);
            if (layer.q_norm.cols == layer.q_dim) {
                layer.full_q_norm = true;
            } else if (layer.q_norm.cols != spec_.key_length) {
                throw UnsupportedOperationError(prefix + "attn_q_norm.weight has an unexpected size");
            }
        }
        if (model_.has_tensor(prefix + "attn_k_norm.weight")) {
            layer.k_norm = upload(prefix + "attn_k_norm.weight", false);
            if (layer.k_norm.cols == layer.kv_dim) {
                layer.full_k_norm = true;
            } else if (layer.k_norm.cols != spec_.key_length) {
                throw UnsupportedOperationError(prefix + "attn_k_norm.weight has an unexpected size");
            }
        }
        layer.wo = upload(prefix + "attn_output.weight", true, stream_layer,
                          StreamRole::o);
        }
        if (model_.has_tensor(prefix + "post_attention_norm.weight")) {
            layer.post_attention_norm = upload(prefix + "post_attention_norm.weight", false);
        }
        if (model_.has_tensor(prefix + "post_ffw_norm.weight")) {
            layer.post_ffw_norm = upload(prefix + "post_ffw_norm.weight", false);
        }
        layer.ffn_norm = upload(prefix + "ffn_norm.weight", false);
        if (spec_.is_moe_layer(index)) {
            layer.experts = spec_.expert_count;
            layer.expert_used = spec_.expert_used_count;
            layer.router = upload(prefix + "ffn_gate_inp.weight", true);
            if (model_.has_tensor(prefix + "exp_probs_b.bias")) {
                layer.router_bias = upload(prefix + "exp_probs_b.bias", false);
                if (layer.router_bias.cols != layer.experts) {
                    throw UnsupportedOperationError(prefix +
                                                    "exp_probs_b.bias has an unexpected size");
                }
                const std::vector<uint8_t> bytes =
                    model_.tensor_bytes(prefix + "exp_probs_b.bias");
                layer.router_bias_host.resize(static_cast<size_t>(layer.experts));
                if (bytes.size() < layer.router_bias_host.size() * sizeof(float)) {
                    throw UnsupportedOperationError(prefix +
                                                    "exp_probs_b.bias is truncated");
                }
                std::memcpy(layer.router_bias_host.data(), bytes.data(),
                            layer.router_bias_host.size() * sizeof(float));
            }
            if (model_.has_tensor(prefix + "ffn_gate_exps.weight")) {
                layer.gate_exps = upload(prefix + "ffn_gate_exps.weight", true);
                layer.up_exps = upload(prefix + "ffn_up_exps.weight", true);
                layer.down_exps = upload(prefix + "ffn_down_exps.weight", true);
            } else if (model_.has_tensor(prefix + "ffn_gate.0.weight")) {
                layer.gate_exps = upload_experts(prefix, "ffn_gate", layer.experts, true);
                layer.up_exps = upload_experts(prefix, "ffn_up", layer.experts, true);
                layer.down_exps = upload_experts(prefix, "ffn_down", layer.experts, true);
            } else {
                throw UnsupportedOperationError(
                    prefix + " has no expert tensors (expected ffn_gate_exps or ffn_gate.0)");
            }
            const int64_t n_embd = spec_.embedding_length;
            const int64_t n_ff = spec_.expert_feed_forward_length > 0
                                     ? spec_.expert_feed_forward_length
                                     : spec_.feed_forward_length;
            if (layer.router.rows != layer.experts || layer.router.cols != n_embd ||
                layer.gate_exps.rows != n_ff || layer.gate_exps.cols != n_embd ||
                layer.up_exps.rows != n_ff || layer.up_exps.cols != n_embd ||
                layer.down_exps.rows != n_embd || layer.down_exps.cols != n_ff ||
                layer.gate_exps.experts != layer.experts ||
                layer.up_exps.experts != layer.experts ||
                layer.down_exps.experts != layer.experts) {
                throw UnsupportedOperationError(prefix + " expert tensor shapes do not match "
                                                "the granitemoe configuration");
            }
        } else {
            if (!interleave_q4_ || !upload_interleaved_ffn(layer, prefix)) {
                layer.gate = upload(prefix + "ffn_gate.weight", true, stream_layer, StreamRole::gate);
                layer.up = upload(prefix + "ffn_up.weight", true, stream_layer, StreamRole::up);
            }
            layer.down =
                upload(prefix + "ffn_down.weight", true, stream_layer, StreamRole::down);
        }
        const size_t kv_row_bytes =
            static_cast<size_t>(kv_dim_bytes(layer.kv_dim, kv_type_));
        const bool swa_layer =
            swa_kv_ && spec_.is_swa(index) && spec_.sliding_window > 0;
        const bool paged_layer = paged_ && !swa_layer && layer.kv_dim > 0;
        layer.paged = paged_layer;
        layer.block_size = paged_layer ? kv_block_size_ : 0;
        layer.sinks = kv_sinks_;
        layer.recent = kv_recent_;
        if (paged_layer) {
            const int64_t block = kv_block_size_;
            const int64_t logical_blocks =
                (context_length_ + block - 1) / block;
            const int64_t chunk_blocks = (max_batch_ + block - 1) / block;
            const int64_t physical_blocks =
                kv_recent_ > 0
                    ? ((kv_sinks_ + kv_recent_ + block - 1) / block) + chunk_blocks + 2
                    : logical_blocks;
            layer.physical_blocks = physical_blocks;
            layer.kv_capacity = physical_blocks * block;
            layer.block_table.assign(static_cast<size_t>(logical_blocks), -1);
            if (kv_recent_ == 0) {
                for (int64_t block_index = 0;
                     block_index < std::min(logical_blocks, physical_blocks);
                     ++block_index) {
                    layer.block_table[static_cast<size_t>(block_index)] =
                        static_cast<int32_t>(block_index);
                }
            } else {
                const int64_t sink_blocks =
                    (kv_sinks_ + block - 1) / block;
                for (int64_t physical = sink_blocks; physical < physical_blocks;
                     ++physical) {
                    layer.free_blocks.push_back(static_cast<int32_t>(physical));
                }
            }
            layer.block_table_buffer = runtime_.create_empty_buffer(
                static_cast<size_t>(logical_blocks) * sizeof(int32_t));
            runtime_.write_buffer(layer.block_table_buffer, layer.block_table.data(),
                                  layer.block_table.size() * sizeof(int32_t));
        } else {
            layer.kv_capacity = swa_layer
                                    ? std::min<int64_t>(context_length_,
                                                        spec_.sliding_window)
                                    : context_length_;
        }
        layer.kv_bytes = 2ull * static_cast<uint64_t>(layer.kv_capacity) * kv_row_bytes;
        if (layer.kv_dim > 0) {
            layer.k_cache = runtime_.create_empty_buffer(
                static_cast<size_t>(layer.kv_capacity) * kv_row_bytes);
            layer.v_cache = runtime_.create_empty_buffer(
                static_cast<size_t>(layer.kv_capacity) * kv_row_bytes);
        }
        kv_bytes_ += layer.kv_bytes;
    }

    const int64_t n_embd = spec_.embedding_length;
    const int64_t n_ff = spec_.feed_forward_length;
    const int64_t moe_ff = spec_.expert_feed_forward_length > 0
                               ? spec_.expert_feed_forward_length
                               : n_ff;
    const int64_t vocab = spec_.vocab_size;
    auto scratch = [&](int64_t elements) {
        return runtime_.create_empty_buffer(static_cast<size_t>(elements) * sizeof(float));
    };
    x_.buffer = scratch(max_batch_ * n_embd);
    norm_.buffer = scratch(max_batch_ * n_embd);
    output_row_.buffer = scratch(n_embd);
    shortconv_scratch_.buffer = scratch(max_batch_ * 3 * n_embd);
    if (spec_.architecture == "mamba3") {
        mamba_bcx_.buffer = scratch(max_batch_ * spec_.mamba_d_in_proj());
        mamba_mixer_.buffer = scratch(max_batch_ * spec_.mamba_d_inner);
        mamba_fc1_.buffer = scratch(max_batch_ * 2 * spec_.mamba_ffn_inner);
        mamba_activated_.buffer = scratch(max_batch_ * spec_.mamba_ffn_inner);
    }
    q_.buffer = scratch(max_batch_ * std::max<int64_t>(1, max_q_dim_));
    k_.buffer = scratch(max_batch_ * std::max<int64_t>(1, max_kv_dim_));
    v_.buffer = scratch(max_batch_ * std::max<int64_t>(1, max_kv_dim_));
    attention_.buffer = scratch(max_batch_ * max_q_dim_);
    const int64_t ffn_scratch = std::max(n_ff, moe_ff);
    projected_.buffer = scratch(max_batch_ * std::max(n_embd, ffn_scratch));
    gate_.buffer = scratch(max_batch_ * ffn_scratch);
    up_.buffer = scratch(max_batch_ * ffn_scratch);
    activated_.buffer = scratch(max_batch_ * ffn_scratch);
    scores_.buffer =
        flash_attn_ ? nullptr : scratch(max_batch_ * max_heads_ * context_length_);
    if (!prefix_only_) {
        logits_.buffer = scratch(max_batch_ * vocab);
    }
    if (spec_.expert_count > 0) {
        router_logits_.buffer = scratch(max_batch_ * spec_.expert_count);
        moe_out_.buffer = scratch(max_batch_ * n_embd);
        expert_gate_.buffer = scratch(max_batch_ * moe_ff);
        expert_up_.buffer = scratch(max_batch_ * moe_ff);
        expert_act_.buffer = scratch(max_batch_ * moe_ff);
        expert_down_.buffer = scratch(max_batch_ * n_embd);
        const size_t grouped_slots = static_cast<size_t>(max_batch_) * 8;
        moe_route_tokens_.buffer =
            runtime_.create_empty_buffer(grouped_slots * sizeof(int32_t));
        moe_route_weights_.buffer = scratch(grouped_slots);
        moe_expert_offsets_.buffer = runtime_.create_empty_buffer(
            static_cast<size_t>(spec_.expert_count + 1) * sizeof(int32_t));
        // Worst case one block per assignment when experts have very uneven
        // token lists; a few extra KiB are cheaper than an overflow.
        const size_t grouped_blocks = grouped_slots;
        moe_block_experts_.buffer =
            runtime_.create_empty_buffer(grouped_blocks * sizeof(int32_t));
        moe_block_offsets_.buffer =
            runtime_.create_empty_buffer(grouped_blocks * sizeof(int32_t));
        moe_t8_block_experts_.buffer =
            runtime_.create_empty_buffer(grouped_blocks * sizeof(int32_t));
        moe_t8_block_offsets_.buffer =
            runtime_.create_empty_buffer(grouped_blocks * sizeof(int32_t));
        moe_token_slots_.buffer =
            runtime_.create_empty_buffer(grouped_slots * sizeof(int32_t));
        moe_token_weights_.buffer = scratch(grouped_slots);
        if (std::getenv("GENESYS_OPENCL_MOE_T8_SPLIT") != nullptr) {
            moe_grouped_gate_.buffer = scratch(grouped_slots * moe_ff);
            moe_grouped_up_.buffer = scratch(grouped_slots * moe_ff);
        }
        moe_grouped_act_.buffer = scratch(grouped_slots * moe_ff);
        moe_grouped_partial_.buffer = scratch(grouped_slots * n_embd);
        expert_ids_.buffer =
            runtime_.create_empty_buffer(static_cast<size_t>(max_batch_) * sizeof(int32_t));
        expert_weights_.buffer = scratch(max_batch_);
        const size_t routing_entries = static_cast<size_t>(max_batch_) *
            static_cast<size_t>(std::max<int64_t>(1, spec_.expert_count));
        route_ids_.buffer =
            runtime_.create_empty_buffer(routing_entries * sizeof(int32_t));
        route_weights_.buffer = scratch(routing_entries);
        const size_t slot_entries = static_cast<size_t>(max_batch_) * 32;
        slot_ids_.buffer =
            runtime_.create_empty_buffer(slot_entries * sizeof(int32_t));
        slot_weights_.buffer = scratch(slot_entries);
    }
    token_ids_.buffer = runtime_.create_empty_buffer(
        static_cast<size_t>(max_batch_) * sizeof(int32_t));
    if (rope_factors_.buffer == nullptr) {
        std::vector<float> ones(static_cast<size_t>(rope_pairs), 1.0f);
        rope_factors_.buffer = runtime_.create_buffer(ones.data(), ones.size() * sizeof(float));
        rope_factors_.rows = 1;
        rope_factors_.cols = rope_pairs;
        rope_factors_.type = "F32";
    }
    if (std::getenv("IH_HET_MOE") != nullptr && spec_.expert_count > 0) {
        hybrid_moe_ = true;
        load_cpu_experts();
    }
    if (!hybrid_moe_ && !stream_weights_) {
        // The device owns the weights now; do not keep the whole GGUF resident.
        model_.drop_mapping_pages();
    }
}

OpenCLModel::~OpenCLModel() = default;

uint64_t OpenCLModel::kernel_calls() const { return runtime_.kernel_calls(); }
uint64_t OpenCLModel::kernel_finishes() const { return runtime_.finish_count(); }
uint64_t OpenCLModel::bytes_written() const { return runtime_.bytes_written(); }
uint64_t OpenCLModel::bytes_read() const { return runtime_.bytes_read(); }
uint64_t OpenCLModel::buffer_count() const { return runtime_.buffer_count(); }
uint64_t OpenCLModel::write_calls() const { return runtime_.write_calls(); }
uint64_t OpenCLModel::read_calls() const { return runtime_.read_calls(); }

bool OpenCLModel::upload_interleaved_ffn(Layer & layer, const std::string & prefix) {
    const auto gate_name = prefix + "ffn_gate.weight";
    const auto up_name = prefix + "ffn_up.weight";
    const auto & gate = model_.tensor(gate_name);
    const auto & up = model_.tensor(up_name);
    if (gate.type_name != "Q4_K" || up.type_name != gate.type_name ||
        gate.shape.size() != 2 || gate.shape != up.shape || gate.shape[0] % 256 ||
        gate.shape[1] % 2 || gate.nbytes > runtime_.device().max_alloc_bytes / 2) return false;
    const auto g = model_.tensor_view(gate_name);
    const auto u = model_.tensor_view(up_name);
    if (!g.valid() || !u.valid() || g.size != u.size ||
        g.size != gate.shape[1] * (gate.shape[0] / 256) * 144) return false;
    const auto packed = smollm3::interleave_q4(g.data, u.data, gate.shape[1], gate.shape[0] / 256);
    Tensor & tensor = layer.gate;
    try {
        tensor.buffer = runtime_.create_buffer(packed.data(), packed.size());
    } catch (const DeviceUnavailableError &) {
        // Two separate allocations may still fit on this driver.
        return false;
    }
    tensor.matrix = true;
    tensor.type = gate.type_name;
    tensor.cols = gate.shape[0];
    tensor.rows = gate.shape[1];
    tensor.bytes = gate.nbytes;
    tensor.layout = 1;
    layer.up = tensor;
    layer.up.layout = 2;
    weights_bytes_ += packed.size();
    interleaved_q4_bytes_ += packed.size();
    model_.drop_tensor_pages(gate_name);
    model_.drop_tensor_pages(up_name);
    return true;
}

OpenCLModel::Tensor OpenCLModel::upload(const std::string & name, bool matrix,
                                       bool stream, StreamRole stream_role) {
    const TensorInfo & info = model_.tensor(name);
    Tensor tensor;
    tensor.type = info.type_name;
    tensor.matrix = matrix;
    tensor.bytes = info.nbytes;
    if (matrix) {
        if (info.shape.size() < 2) {
            throw UnsupportedOperationError("tensor " + name + " is not a matrix");
        }
        tensor.cols = static_cast<int64_t>(info.shape[0]);
        tensor.rows = static_cast<int64_t>(info.shape[1]);
        tensor.experts = info.shape.size() >= 3 ? static_cast<int64_t>(info.shape[2]) : 1;
        const bool native_f16 =
            tensor.type == "F16" && runtime_.device().half_storage;
        if (stream && matrix && tensor.type == "F16" && !native_f16) {
            throw UnsupportedOperationError(
                "weight streaming for F16 requires cl_khr_fp16 on this device");
        }
        if (tensor.type == "F16" || tensor.type == "BF16") {
            if (!(matrix && (tensor.type == "BF16" || native_f16))) {
                // Auxiliary tensors are small, and F16 matrices on devices
                // without cl_khr_fp16 need a readable representation. Make the
                // expansion explicit instead of silently misreading the bytes.
                if (tensor.type == "F16" && matrix) {
                    std::cerr << "IH_OPENCL: device lacks cl_khr_fp16; converting "
                              << name << " from F16 to F32\n";
                }
                const std::vector<uint8_t> bytes = model_.tensor_bytes(name);
                const std::vector<float> values =
                    dequantize_tensor(bytes, tensor.type, info.shape);
                tensor.type = "F32";
                tensor.bytes = values.size() * sizeof(float);
                tensor.buffer = runtime_.create_buffer(values.data(), tensor.bytes);
                weights_bytes_ += tensor.bytes;
                model_.drop_tensor_pages(name);
                return tensor;
            }
        }
        if (tensor.type != "F32" && tensor.type != "F16" && tensor.type != "BF16" &&
            !is_quantized_weight_type(tensor.type)) {
            throw UnsupportedOperationError("OpenCL matvec does not support tensor type " +
                                            tensor.type + " (" + name + ")");
        }
        if (is_quantized_weight_type(tensor.type)) {
            const int64_t block =
                (tensor.type == "Q8_0" || tensor.type == "Q5_0" || tensor.type == "Q4_0" ||
                 tensor.type == "Q4_1" || tensor.type == "Q5_1")
                    ? 32
                    : 256;
            if (tensor.cols % block != 0) {
                throw UnsupportedOperationError(
                    "OpenCL quantized matvec requires cols multiple of " +
                    std::to_string(block) + " for " + tensor.type + ", got " +
                    std::to_string(tensor.cols) + " for " + name);
            }
        }
    } else {
        int64_t elements = 1;
        for (uint64_t dim : info.shape) {
            elements *= static_cast<int64_t>(dim);
        }
        tensor.cols = elements;
        tensor.rows = 1;
        if (tensor.type == "F16" || tensor.type == "BF16") {
            const std::vector<uint8_t> bytes = model_.tensor_bytes(name);
            const std::vector<float> values =
                dequantize_tensor(bytes, tensor.type, info.shape);
            tensor.type = "F32";
            tensor.bytes = values.size() * sizeof(float);
            tensor.buffer = runtime_.create_buffer(values.data(), tensor.bytes);
            weights_bytes_ += tensor.bytes;
            model_.drop_tensor_pages(name);
            return tensor;
        }
        if (tensor.type != "F32") {
            throw UnsupportedOperationError("OpenCL auxiliary tensor expects F32, got " +
                                            tensor.type + " for " + name);
        }
    }
    if (stream && matrix) {
        const size_t role = static_cast<size_t>(stream_role);
        if (role >= stream_buffers_.size() || stream_buffers_[role] == nullptr) {
            throw UnsupportedOperationError("missing staging buffer for " + name);
        }
        const TensorView view = model_.tensor_view(name);
        if (view.valid()) {
            tensor.host_data = view.data;
            tensor.host_size = view.size;
            tensor.host_owner = view.owner;
        } else {
            tensor.host_bytes = model_.tensor_bytes(name);
            tensor.host_data = tensor.host_bytes.data();
            tensor.host_size = tensor.host_bytes.size();
        }
        if (tensor.host_size > stream_buffer_bytes_[role]) {
            throw UnsupportedOperationError("staging buffer is too small for " + name);
        }
        tensor.buffer = stream_buffers_[role];
        tensor.streamed = true;
        streamed_source_bytes_ += tensor.host_size;
        return tensor;
    }
    const TensorView view = model_.tensor_view(name);
    if (view.valid()) {
        // Attention V may be consumed by a mixed QKV kernel which reads GGUF.
        if (pack_q6_ && matrix && tensor.type == "Q6_K" && view.size % (32 * 210) == 0 &&
            (name == "token_embd.weight" || name == "output.weight" ||
             stream_role == StreamRole::down)) {
            const auto packed = smollm3::pack_q6(view.data, view.size);
            tensor.buffer = runtime_.create_buffer(packed.data(), packed.size());
            tensor.layout = 1;
            packed_q6_bytes_ += packed.size();
            weights_bytes_ += packed.size();
            model_.drop_tensor_pages(name);
            return tensor;
        }
        const char * host_ptr = std::getenv("IH_OPENCL_HOST_PTR");
        const bool use_host_ptr =
            host_ptr != nullptr && host_ptr[0] != '\0' && host_ptr[0] != '0';
        if (use_host_ptr) {
            try {
                tensor.buffer =
                    runtime_.create_buffer_host(view.data, static_cast<size_t>(view.size));
                tensor.host_owner = view.owner;
                weights_bytes_ += view.size;
                return tensor;
            } catch (const DeviceUnavailableError &) {
                // Explicit fallback: the driver may reject USE_HOST_PTR even
                // when the extension is advertised.
            }
        }
        tensor.buffer = runtime_.create_buffer(view.data, static_cast<size_t>(view.size));
        weights_bytes_ += view.size;
    } else {
        const std::vector<uint8_t> bytes = model_.tensor_bytes(name);
        tensor.buffer = runtime_.create_buffer(bytes.data(), bytes.size());
        weights_bytes_ += bytes.size();
    }
    model_.drop_tensor_pages(name);
    return tensor;
}

void OpenCLModel::stage_layer(Layer & layer) {
    auto stage = [&](Tensor & tensor) {
        if (tensor.streamed && tensor.buffer != nullptr && tensor.host_data != nullptr &&
            tensor.host_size > 0) {
            runtime_.write_buffer(tensor.buffer, tensor.host_data,
                                  static_cast<size_t>(tensor.host_size));
        }
    };
    stage(layer.wq);
    stage(layer.wk);
    stage(layer.wv);
    stage(layer.wo);
    stage(layer.gate);
    stage(layer.up);
    stage(layer.down);
}

// Legacy Mixtral GGUFs store one tensor per expert (`ffn_gate.N.weight`). The
// expert kernels expect the stacked layout, so concatenate the per-expert
// bytes into one buffer in expert order while loading (one expert at a time).
OpenCLModel::Tensor OpenCLModel::upload_experts(const std::string & prefix,
                                                const std::string & stem,
                                                int64_t experts, bool matrix) {
    if (!matrix || experts <= 0) {
        throw UnsupportedOperationError("expert tensor " + prefix + stem +
                                        " must be a matrix with at least one expert");
    }
    const std::string first_name = prefix + stem + ".0.weight";
    const TensorInfo & first = model_.tensor(first_name);
    if (first.shape.size() != 2) {
        throw UnsupportedOperationError("expert tensor " + first_name + " is not a matrix");
    }
    Tensor tensor;
    tensor.type = first.type_name;
    tensor.matrix = true;
    tensor.cols = static_cast<int64_t>(first.shape[0]);
    tensor.rows = static_cast<int64_t>(first.shape[1]);
    tensor.experts = experts;
    if (tensor.type != "F32" && tensor.type != "Q4_K" && tensor.type != "Q6_K" &&
        tensor.type != "Q8_0" && tensor.type != "Q5_0" && tensor.type != "Q4_0" &&
        tensor.type != "Q4_1" && tensor.type != "Q5_1" && tensor.type != "Q3_K" &&
        tensor.type != "Q2_K") {
        throw UnsupportedOperationError("OpenCL matvec does not support expert type " +
                                        tensor.type + " (" + first_name + ")");
    }
    if (tensor.type != "F32") {
        const int64_t block =
            (tensor.type == "Q8_0" || tensor.type == "Q5_0" || tensor.type == "Q4_0" ||
             tensor.type == "Q4_1" || tensor.type == "Q5_1")
                ? 32
                : 256;
        if (tensor.cols % block != 0) {
            throw UnsupportedOperationError(
                "OpenCL quantized expert matvec requires cols multiple of " +
                std::to_string(block) + " for " + tensor.type + ", got " +
                std::to_string(tensor.cols) + " for " + first_name);
        }
    }
    const size_t per_expert = static_cast<size_t>(first.nbytes);
    const size_t total = per_expert * static_cast<size_t>(experts);
    tensor.bytes = total;
    tensor.buffer = runtime_.create_empty_buffer(total);
    for (int64_t expert = 0; expert < experts; ++expert) {
        const std::string name =
            prefix + stem + "." + std::to_string(expert) + ".weight";
        const TensorView view = model_.tensor_view(name);
        if (view.valid()) {
            if (view.size != per_expert) {
                throw UnsupportedOperationError("expert tensor " + name +
                                                " has a different size from " + first_name);
            }
            runtime_.write_buffer(tensor.buffer, view.data, static_cast<size_t>(view.size),
                                  static_cast<size_t>(expert) * per_expert);
            model_.drop_tensor_pages(name);
            continue;
        }
        const std::vector<uint8_t> bytes = model_.tensor_bytes(name);
        if (bytes.size() != per_expert) {
            throw UnsupportedOperationError("expert tensor " + name +
                                            " has a different size from " + first_name);
        }
        runtime_.write_buffer(tensor.buffer, bytes.data(), bytes.size(),
                              static_cast<size_t>(expert) * per_expert);
        model_.drop_tensor_pages(name);
    }
    weights_bytes_ += total;
    return tensor;
}

namespace {

bool cpu_type_from_name(const std::string & name, CpuMatrixType & type) {
    if (name == "Q3_K") { type = CpuMatrixType::q3_k; return true; }
    if (name == "Q4_K") { type = CpuMatrixType::q4_k; return true; }
    if (name == "Q6_K") { type = CpuMatrixType::q6_k; return true; }
    if (name == "Q8_0") { type = CpuMatrixType::q8_0; return true; }
    if (name == "Q5_0") { type = CpuMatrixType::q5_0; return true; }
    if (name == "Q5_1") { type = CpuMatrixType::q5_1; return true; }
    if (name == "Q4_0") { type = CpuMatrixType::q4_0; return true; }
    if (name == "Q4_1") { type = CpuMatrixType::q4_1; return true; }
    return false;
}

CpuMatrix cpu_matrix_from_expert(const TensorInfo & info, const uint8_t * data,
                                 uint64_t size, std::shared_ptr<const MappedFile> owner,
                                 int64_t rows, int64_t cols) {
    CpuMatrix matrix;
    matrix.rows = rows;
    matrix.cols = cols;
    CpuMatrixType type = CpuMatrixType::f32;
    if (!cpu_type_from_name(info.type_name, type)) {
        throw UnsupportedOperationError(
            "hybrid CPU experts require a quantized type, got " + info.type_name);
    }
    matrix.type = type;
    matrix.mapped = data;
    matrix.mapped_size = size;
    matrix.mapped_owner = std::move(owner);
    if (rows <= 0 || size % static_cast<uint64_t>(rows) != 0) {
        throw UnsupportedOperationError("hybrid CPU expert has an unaligned row layout");
    }
    matrix.row_bytes = size / static_cast<uint64_t>(rows);
    return matrix;
}

CpuMatrix cpu_matrix_from_expert(const TensorInfo & info, const TensorView & view,
                                 int64_t rows, int64_t cols) {
    return cpu_matrix_from_expert(info, view.data, view.size, view.owner, rows, cols);
}

CpuMatrix cpu_matrix_from_expert(const TensorInfo & info,
                                 const std::vector<uint8_t> & bytes,
                                 int64_t rows, int64_t cols) {
    CpuMatrix matrix =
        cpu_matrix_from_expert(info, bytes.data(), bytes.size(), nullptr, rows, cols);
    // The caller's vector is temporary in the fallback path; keep our own copy
    // instead of pointing at it.
    matrix.mapped = nullptr;
    matrix.mapped_size = 0;
    matrix.mapped_owner = nullptr;
    matrix.bytes = bytes;
    return matrix;
}

} // namespace

void OpenCLModel::load_cpu_experts() {
    const int64_t n_embd = spec_.embedding_length;
    const int64_t n_ff = spec_.expert_feed_forward_length > 0
                             ? spec_.expert_feed_forward_length
                             : spec_.feed_forward_length;
    uint64_t budget_mb = 8192;
    if (const char * value = std::getenv("IH_HET_CPU_BUDGET_MB")) {
        budget_mb = std::strtoull(value, nullptr, 10);
        if (budget_mb == 0) budget_mb = 8192;
    }
    const uint64_t budget_bytes = budget_mb * 1024ull * 1024ull;

    uint64_t total = 0;
    for (int64_t layer = 0; layer < spec_.block_count; ++layer) {
        const std::string prefix =
            "blk." + std::to_string(spec_.layer_offset + layer) + ".";
        for (const char * stem : {"ffn_gate", "ffn_up", "ffn_down"}) {
            const std::string stacked = prefix + stem + "_exps.weight";
            if (model_.has_tensor(stacked)) {
                total += model_.tensor(stacked).nbytes;
            } else {
                for (int64_t expert = 0; expert < spec_.expert_count; ++expert) {
                    total += model_.tensor(prefix + stem + "." + std::to_string(expert) +
                                           ".weight")
                                 .nbytes;
                }
            }
        }
    }
    if (total > budget_bytes) {
        std::cerr << "IH_HET_MOE: CPU expert copy " << (total / (1024ull * 1024ull))
                  << " MiB exceeds IH_HET_CPU_BUDGET_MB=" << budget_mb
                  << "; hybrid MoE disabled\n";
        hybrid_moe_ = false;
        return;
    }

    het_cpu_bytes_ = total;
    cpu_experts_.clear();
    cpu_experts_.resize(layers_.size());
    het_x_.assign(static_cast<size_t>(n_embd), 0.0f);
    het_gate_.assign(static_cast<size_t>(n_ff), 0.0f);
    het_up_.assign(static_cast<size_t>(n_ff), 0.0f);
    het_act_.assign(static_cast<size_t>(n_ff), 0.0f);
    het_down_.assign(static_cast<size_t>(n_embd), 0.0f);
    het_combined_.assign(static_cast<size_t>(n_embd), 0.0f);

    for (int64_t layer = 0; layer < spec_.block_count; ++layer) {
        const std::string prefix =
            "blk." + std::to_string(spec_.layer_offset + layer) + ".";
        auto load_stack = [&](const char * stem, int64_t rows, int64_t cols,
                              std::vector<CpuMatrix> & out) {
            const std::string stacked = prefix + stem + "_exps.weight";
            if (model_.has_tensor(stacked)) {
                const TensorInfo & info = model_.tensor(stacked);
                if (info.shape.size() != 3) {
                    throw UnsupportedOperationError(stacked + " is not a stacked expert tensor");
                }
                const int64_t experts = static_cast<int64_t>(info.shape[2]);
                const TensorView view = model_.tensor_view(stacked);
                if (view.valid()) {
                    const uint64_t per_expert = view.size / static_cast<uint64_t>(experts);
                    out.clear();
                    out.reserve(static_cast<size_t>(experts));
                    for (int64_t expert = 0; expert < experts; ++expert) {
                        out.push_back(cpu_matrix_from_expert(
                            info, view.data + expert * per_expert, per_expert, view.owner,
                            rows, cols));
                    }
                } else {
                    const std::vector<uint8_t> bytes = model_.tensor_bytes(stacked);
                    const size_t per_expert = bytes.size() / static_cast<size_t>(experts);
                    out.clear();
                    out.reserve(static_cast<size_t>(experts));
                    for (int64_t expert = 0; expert < experts; ++expert) {
                        std::vector<uint8_t> slice(
                            bytes.begin() + static_cast<std::ptrdiff_t>(expert * per_expert),
                            bytes.begin() +
                                static_cast<std::ptrdiff_t>((expert + 1) * per_expert));
                        out.push_back(cpu_matrix_from_expert(info, slice, rows, cols));
                    }
                }
            } else {
                out.clear();
                out.reserve(static_cast<size_t>(spec_.expert_count));
                for (int64_t expert = 0; expert < spec_.expert_count; ++expert) {
                    const std::string name =
                        prefix + stem + "." + std::to_string(expert) + ".weight";
                    const TensorView view = model_.tensor_view(name);
                    if (view.valid()) {
                        out.push_back(cpu_matrix_from_expert(model_.tensor(name), view, rows,
                                                             cols));
                    } else {
                        out.push_back(cpu_matrix_from_expert(
                            model_.tensor(name), model_.tensor_bytes(name), rows, cols));
                    }
                }
            }
        };
        load_stack("ffn_gate", n_ff, n_embd, cpu_experts_[static_cast<size_t>(layer)].gate);
        load_stack("ffn_up", n_ff, n_embd, cpu_experts_[static_cast<size_t>(layer)].up);
        load_stack("ffn_down", n_embd, n_ff, cpu_experts_[static_cast<size_t>(layer)].down);
    }
    std::cerr << "IH_HET_MOE: loaded " << (total / (1024ull * 1024ull))
              << " MiB of CPU experts (budget " << budget_mb << " MiB)\n";
    // OpenMP already keeps a persistent team; the condvar pool is an
    // experiment and must be requested explicitly (it was slower in H1).
    const char * pool_env = std::getenv("IH_HET_POOL");
    het_pool_ = pool_env != nullptr && std::atoi(pool_env) != 0;
    if (het_pool_) {
        int workers = 4;
        if (const char * value = std::getenv("IH_HET_POOL_THREADS")) {
            workers = std::atoi(value);
        }
        if (workers <= 0) workers = 4;
        cpu_pool_ = std::make_unique<CpuWorkerPool>(workers);
        std::cerr << "IH_HET_MOE: CPU worker pool " << workers << " threads\n";
    }
}

void OpenCLModel::run_cpu_expert(int64_t layer, uint32_t expert,
                                 const std::vector<float> & x, float weight,
                                 std::vector<float> & out) {
    const CpuExpertLayer & weights = cpu_experts_.at(static_cast<size_t>(layer));
    if (expert >= weights.gate.size() || expert >= weights.up.size() ||
        expert >= weights.down.size()) {
        throw UnsupportedOperationError("hybrid CPU expert " + std::to_string(expert) +
                                        " is not loaded");
    }
    const CpuMatrix & gate = weights.gate[expert];
    const CpuMatrix & up = weights.up[expert];
    const CpuMatrix & down = weights.down[expert];
    auto matvec = [&](const CpuMatrix & matrix, const float * input, float * output) {
        if (cpu_pool_) {
            matrix.matmul_with_pool(input, 1, output, *cpu_pool_);
        } else {
            matrix.matmul(input, 1, output);
        }
    };
    matvec(gate, x.data(), het_gate_.data());
    matvec(up, x.data(), het_up_.data());
    const int64_t n_ff = gate.rows;
    for (int64_t i = 0; i < n_ff; ++i) {
        const float value = het_gate_[static_cast<size_t>(i)];
        het_act_[static_cast<size_t>(i)] =
            (value / (1.0f + std::exp(-value))) * het_up_[static_cast<size_t>(i)];
    }
    matvec(down, het_act_.data(), het_down_.data());
    const int64_t n_embd = down.rows;
    for (int64_t i = 0; i < n_embd; ++i) {
        out[static_cast<size_t>(i)] += weight * het_down_[static_cast<size_t>(i)];
    }
}

void OpenCLModel::run(const std::string & kernel, const std::vector<size_t> & global,
                      const std::vector<KernelArg> & args) {
    run(kernel, global, {}, args);
}

void OpenCLModel::run(const std::string & kernel, const std::vector<size_t> & global,
                      const std::vector<size_t> & local,
                      const std::vector<KernelArg> & args) {
    const RunStats stats = runtime_.run(runtime_.kernel(kernel), global, local, args);
    kernel_wall_seconds_ += stats.wall_seconds;
    kernel_device_seconds_ += stats.device_seconds;
}

int sg8_workgroup_size(int64_t rows) {
    const char * value = std::getenv("IH_OPENCL_SG8_WG");
    int local = value != nullptr ? std::atoi(value) : 8;
    if (local < 8) local = 8;
    local = (local / 8) * 8;
    if (local > 256) local = 256;
    if (rows * 8 < local) local = 8;
    return local;
}

void OpenCLModel::run_matmul(const Tensor & weights, void * input, void * output,
                             int64_t tokens, int32_t input_row) {
    if (tokens <= 0) {
        throw UnsupportedOperationError("matmul requires at least one token");
    }
    // Last-logits projection asks for one row at input_row > 0. The decode
    // kernels assume row zero, so copy the row to a scratch buffer and use the
    // single-row GEMV instead of the general batch kernel. IH_LAST_ROW_GEMV=0
    // keeps the previous path as a same-binary control.
    const char * last_row_env = std::getenv("IH_LAST_ROW_GEMV");
    const bool last_row_gemv = !(last_row_env != nullptr && last_row_env[0] == '0');
    if ((last_row_gemv || weights.layout) && tokens == 1 && input_row > 0 &&
        weights.cols <= spec_.embedding_length) {
        const int32_t offset = static_cast<int32_t>(input_row * weights.cols);
        run("copy_row_f32", {static_cast<size_t>(weights.cols)},
            {KernelArg::buffer_arg(input), KernelArg::buffer_arg(output_row_.buffer),
             KernelArg::int_arg(offset),
             KernelArg::int_arg(static_cast<int32_t>(weights.cols))});
        input = output_row_.buffer;
        input_row = 0;
    }
    if (weights.type == "F32") {
        if (tokens == 1 && input_row == 0) {
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
                KernelArg::buffer_arg(output),
                KernelArg::int_arg(static_cast<int32_t>(weights.cols))};
            run("matvec_f32_vec", {static_cast<size_t>(weights.rows)}, args);
        } else {
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
                KernelArg::buffer_arg(output),
                KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                KernelArg::int_arg(input_row)};
            run("matvec_f32_batch_vec",
                {static_cast<size_t>(weights.rows), static_cast<size_t>(tokens)}, args);
        }
        return;
    }
    // Q2_K uses a scalar row dot for decode and an eight-token prefill tile.
    if (weights.type == "Q2_K") {
        if (tokens == 1 && input_row == 0) {
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
                KernelArg::buffer_arg(output),
                KernelArg::int_arg(static_cast<int32_t>(weights.cols))};
            if (moe_sg8_) {
                run("matvec_q2k_decode_sg8",
                    {static_cast<size_t>(weights.rows * 8)}, {8}, args);
            } else {
                run("matvec_q2k_decode_vec", {static_cast<size_t>(weights.rows)}, args);
            }
        } else {
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
                KernelArg::buffer_arg(output),
                KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                KernelArg::int_arg(input_row),
                KernelArg::int_arg(static_cast<int32_t>(tokens))};
            if (moe_sg8_) {
                run("matvec_q2k_batch_t4_sg8",
                    {static_cast<size_t>(weights.rows * 8),
                     static_cast<size_t>((tokens + 3) / 4)},
                    {8, 1}, args);
            } else {
                run("matvec_q2k_batch_t8_vec",
                    {static_cast<size_t>(weights.rows),
                     static_cast<size_t>((tokens + 7) / 8)},
                    args);
            }
        }
        return;
    }
    // Q3_K has its own vectorised decode and an eight-token prefill tile.
    if (weights.type == "Q3_K") {
        if (tokens == 1 && input_row == 0) {
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
                KernelArg::buffer_arg(output),
                KernelArg::int_arg(static_cast<int32_t>(weights.cols))};
            run("matvec_q3k_decode_vec", {static_cast<size_t>(weights.rows)}, args);
        } else {
            const std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
                KernelArg::buffer_arg(output),
                KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                KernelArg::int_arg(input_row),
                KernelArg::int_arg(static_cast<int32_t>(tokens))};
            run("matvec_q3k_batch_t8_vec",
                {static_cast<size_t>(weights.rows),
                 static_cast<size_t>((tokens + 7) / 8)},
                args);
        }
        return;
    }
    if (weights.type == "F16" || weights.type == "BF16") {
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
            KernelArg::buffer_arg(output),
            KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
            KernelArg::int_arg(input_row)};
        run(weights.type == "F16" ? "matvec_f16_batch" : "matvec_bf16_batch",
            {static_cast<size_t>(weights.rows), static_cast<size_t>(tokens)}, args);
        return;
    }
    // The t4 tail reads and writes four rows. Very small, unaligned contexts
    // can end before the padded row, so use the bounded batch kernels there.
    if (decode_sg_ && tokens > 1 && input_row == 0 &&
        (tokens == 2 || ((tokens + 3) / 4) * 4 <= max_batch_) &&
        (weights.type == "Q4_K" || weights.type == "Q6_K" || weights.type == "Q8_0")) {
        const char * suffix = weights.type == "Q4_K" ? "q4k"
                               : weights.type == "Q6_K" ? "q6k"
                                                        : "q8_0";
        const int local_size = sg8_workgroup_size(weights.rows);
        const size_t total = static_cast<size_t>(weights.rows * 8);
        const size_t global_size =
            ((total + static_cast<size_t>(local_size) - 1) /
             static_cast<size_t>(local_size)) *
            static_cast<size_t>(local_size);
        if (tokens == 2) {
            std::vector<KernelArg> args = {
                KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
                KernelArg::buffer_arg(output),
                KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                KernelArg::int_arg(static_cast<int32_t>(weights.rows))};
            if (weights.type != "Q8_0") args.push_back(KernelArg::int_arg(weights.layout));
            run(std::string("matvec_") + suffix + "_decode_sg8_batch_t2",
                {global_size}, {static_cast<size_t>(local_size)}, args);
        } else {
            // Prefill reuses the decode-batch kernels: with eight or more
            // tokens the Q4_K/Q6_K path halves weight reads with the t8 tile
            // (two rows per subgroup), then finishes the tail with the t4 tile.
            // IH_PREFILL_SG8_T8=0 keeps the previous t4-only path as a
            // same-binary control.
            const char * t8_env = std::getenv("IH_PREFILL_SG8_T8");
            const bool t8_enabled = !(t8_env != nullptr && t8_env[0] == '0');
            int32_t offset = 0;
            if (t8_enabled && tokens >= 8 &&
                (weights.type == "Q4_K" || weights.type == "Q6_K")) {
                const std::string t8_kernel =
                    std::string("matvec_") + suffix + "_decode_sg8_batch_t8_r2";
                const size_t work_rows =
                    (static_cast<size_t>(weights.rows) + 1) / 2;
                const size_t row_total = work_rows * 8;
                const size_t row_global =
                    ((row_total + static_cast<size_t>(local_size) - 1) /
                     static_cast<size_t>(local_size)) *
                    static_cast<size_t>(local_size);
                // Submit complete eight-token tiles together. The tail still
                // uses the same four-token kernel and its original offsets.
                const int32_t tiles = smollm3_fast_ ? static_cast<int32_t>(tokens / 8) : 1;
                for (; offset + 8 <= tokens; offset += tiles * 8) {
                    std::vector<KernelArg> args = {
                        KernelArg::buffer_arg(weights.buffer),
                        KernelArg::buffer_arg(input), KernelArg::buffer_arg(output),
                        KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                        KernelArg::int_arg(static_cast<int32_t>(weights.rows)),
                        KernelArg::int_arg(offset), KernelArg::int_arg(offset)};
                    args.push_back(KernelArg::int_arg(weights.layout));
                    if (tiles > 1) {
                        run(t8_kernel, {row_global, static_cast<size_t>(tiles)},
                            {static_cast<size_t>(local_size), 1}, args);
                    } else {
                        run(t8_kernel, {row_global}, {static_cast<size_t>(local_size)}, args);
                    }
                }
            }
            if (offset < tokens) {
                const int row_group = weights.type == "Q4_K" ? 4
                                      : weights.type == "Q6_K" ? 2
                                                                : 1;
                const std::string kernel =
                    std::string("matvec_") + suffix + "_decode_sg8_batch_t4" +
                    (row_group == 4 ? "_r4" : (row_group == 2 ? "_r2" : ""));
                const size_t work_rows =
                    (static_cast<size_t>(weights.rows) +
                     static_cast<size_t>(row_group) - 1) /
                    static_cast<size_t>(row_group);
                const size_t row_total = work_rows * 8;
                const size_t row_global =
                    ((row_total + static_cast<size_t>(local_size) - 1) /
                     static_cast<size_t>(local_size)) *
                    static_cast<size_t>(local_size);
                for (; offset < tokens; offset += 4) {
                    std::vector<KernelArg> args = {
                        KernelArg::buffer_arg(weights.buffer),
                        KernelArg::buffer_arg(input), KernelArg::buffer_arg(output),
                        KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                        KernelArg::int_arg(static_cast<int32_t>(weights.rows)),
                        KernelArg::int_arg(offset), KernelArg::int_arg(offset)};
                    if (weights.type != "Q8_0") args.push_back(KernelArg::int_arg(weights.layout));
                    run(kernel, {row_global}, {static_cast<size_t>(local_size)}, args);
                }
            }
        }
        return;
    }
    if ((vec_decode_ || decode_sg_) && tokens == 1 && input_row == 0 &&
        (weights.type == "Q4_K" || weights.type == "Q6_K" || weights.type == "Q8_0")) {
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
            KernelArg::buffer_arg(output),
            KernelArg::int_arg(static_cast<int32_t>(weights.cols))};
        const char * suffix = weights.type == "Q4_K" ? "q4k"
                              : weights.type == "Q6_K" ? "q6k"
                                                       : "q8_0";
        if (decode_sg_) {
            std::vector<KernelArg> sg_args = args;
            sg_args.push_back(KernelArg::int_arg(static_cast<int32_t>(weights.rows)));
            const bool k_quant = weights.type == "Q4_K" || weights.type == "Q6_K";
            // The ILP kernels keep one accumulator per sub-block. Measured
            // ~3.5 % slower than the single-accumulator SG8 kernel on the UHD
            // 620, so they are opt-in only: IH_DECODE_SG8_ILP=1.
            const char * ilp_env = std::getenv("IH_DECODE_SG8_ILP");
            const bool ilp = !weights.layout && k_quant && ilp_env != nullptr && ilp_env[0] == '1';
            if (smollm3_fast_ && !ilp && weights.type == "Q4_K" && weights.rows % 2 == 0) {
                run("matvec_q4k_pair_sg8", {static_cast<size_t>(weights.rows / 2) * 8},
                    {8}, args);
                return;
            }
            // SG16 is the Q6_K decode default when the device can pin a
            // sixteen-lane subgroup. IH_DECODE_SG16=0 keeps the SG8 kernel as a
            // same-binary control. The required-size attribute is mandatory:
            // without it the subgroup width is not guaranteed. A Q4_K SG16
            // variant was measured ~21 % slower and was not kept.
            const char * sg16_env = std::getenv("IH_DECODE_SG16");
            bool sg16 = weights.type == "Q6_K" && !ilp &&
                        (weights.layout || !(sg16_env != nullptr && sg16_env[0] == '0'));
            if (sg16) {
                const auto & info = runtime_.device();
                const auto & sizes = info.subgroup_sizes;
                const bool has16 =
                    std::find(sizes.begin(), sizes.end(), 16u) != sizes.end() &&
                    info.extensions.find("cl_intel_required_subgroup_size") !=
                        std::string::npos;
                sg16 = has16;
            }
            if (sg16) {
                int local_size = 16;
                if (const char * wg = std::getenv("IH_DECODE_SG16_WG")) {
                    local_size = std::atoi(wg);
                    if (local_size < 16) local_size = 16;
                    local_size = (local_size / 16) * 16;
                    if (local_size > 256) local_size = 256;
                }
                if (weights.rows * 16 < static_cast<int64_t>(local_size)) {
                    local_size = 16;
                }
                const size_t total = static_cast<size_t>(weights.rows * 16);
                const size_t global_size =
                    ((total + static_cast<size_t>(local_size) - 1) /
                     static_cast<size_t>(local_size)) *
                    static_cast<size_t>(local_size);
                if (smollm3_fast_) sg_args.push_back(KernelArg::int_arg(weights.layout));
                run(smollm3_fast_ ? "matvec_q6k_block_sg16" : "matvec_q6k_decode_sg16",
                    {global_size}, {static_cast<size_t>(local_size)}, sg_args);
            } else {
                const int local_size = sg8_workgroup_size(weights.rows);
                const size_t total = static_cast<size_t>(weights.rows * 8);
                const size_t global_size =
                    ((total + static_cast<size_t>(local_size) - 1) /
                     static_cast<size_t>(local_size)) *
                    static_cast<size_t>(local_size);
                run(std::string("matvec_") + suffix + "_decode_sg8" +
                        (ilp ? "_ilp" : ""),
                    {global_size}, {static_cast<size_t>(local_size)}, sg_args);
            }
        } else {
            run(std::string("matvec_") + suffix + "_decode_vec",
                {static_cast<size_t>(weights.rows)}, args);
        }
        return;
    }
    if (weights.type == "Q6_K" && tiled_q6k_ && tokens > 1) {
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
            KernelArg::buffer_arg(output),
            KernelArg::int_arg(static_cast<int32_t>(weights.cols)), KernelArg::int_arg(input_row),
            KernelArg::int_arg(static_cast<int32_t>(tokens))};
        run(q6k_vec_ ? "matvec_q6k_batch_t8_vec" : "matvec_q6k_batch_t8",
            {static_cast<size_t>(weights.rows),
             static_cast<size_t>((tokens + 7) / 8)},
            args);
        return;
    }
    if (weights.type == "Q4_K" && tiled_q4k_ && tokens > 1) {
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
            KernelArg::buffer_arg(output),
            KernelArg::int_arg(static_cast<int32_t>(weights.cols)), KernelArg::int_arg(input_row),
            KernelArg::int_arg(static_cast<int32_t>(tokens))};
        run(q4k_vec_ ? "matvec_q4k_batch_t8_vec" : "matvec_q4k_batch_t8",
            {static_cast<size_t>(weights.rows),
             static_cast<size_t>((tokens + 7) / 8)},
            args);
        return;
    }
    if ((weights.type == "Q8_0" || weights.type == "Q5_0" || weights.type == "Q4_0" ||
         weights.type == "Q4_1" || weights.type == "Q5_1") &&
        tokens > 1) {
        const std::vector<KernelArg> args = {
            KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
            KernelArg::buffer_arg(output),
            KernelArg::int_arg(static_cast<int32_t>(weights.cols)), KernelArg::int_arg(input_row),
            KernelArg::int_arg(static_cast<int32_t>(tokens))};
        const std::string tiled_kernel = weights.type == "Q8_0"   ? "matvec_q8_0_batch_t8"
                                         : weights.type == "Q5_0" ? "matvec_q5_0_batch_t8"
                                         : weights.type == "Q4_0" ? "matvec_q4_0_batch_t8"
                                         : weights.type == "Q4_1" ? "matvec_q4_1_batch_t8"
                                                                  : "matvec_q5_1_batch_t8";
        run(tiled_kernel,
            {static_cast<size_t>(weights.rows),
             static_cast<size_t>((tokens + 7) / 8)},
            args);
        return;
    }
    const std::vector<KernelArg> args = {
        KernelArg::buffer_arg(weights.buffer), KernelArg::buffer_arg(input),
        KernelArg::buffer_arg(output), KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
        KernelArg::int_arg(input_row)};
    const std::string kernel = weights.type == "Q4_K"   ? "matvec_q4k_batch"
                               : weights.type == "Q5_K" ? "matvec_q5k_batch"
                               : weights.type == "Q6_K" ? "matvec_q6k_batch"
                               : weights.type == "Q8_0" ? "matvec_q8_0_batch"
                               : weights.type == "Q5_0" ? "matvec_q5_0_batch"
                               : weights.type == "Q4_0" ? "matvec_q4_0_batch"
                               : weights.type == "Q4_1" ? "matvec_q4_1_batch"
                                                        : "matvec_q5_1_batch";
    run(kernel, {static_cast<size_t>(weights.rows), static_cast<size_t>(tokens)}, args);
}

bool OpenCLModel::run_qkv(const Tensor & wq, const Tensor & wk, const Tensor & wv,
                          void * input, void * q, void * k, void * v, int64_t tokens) {
    const bool k_quant = wq.type == "Q3_K" || wq.type == "Q4_K" || wq.type == "Q6_K" || wq.type == "Q5_K";
    if (!fuse_ops_ || tokens <= 1 || k_quant ||
        wq.type != wk.type || wq.type != wv.type ||
        wq.cols != wk.cols || wq.cols != wv.cols || wk.rows != wv.rows) {
        return false;
    }
    const char * suffix = fused_kernel_suffix(wq.type);
    if (suffix == nullptr) {
        return false;
    }
    const std::vector<KernelArg> args = {
        KernelArg::buffer_arg(wq.buffer), KernelArg::buffer_arg(wk.buffer),
        KernelArg::buffer_arg(wv.buffer), KernelArg::buffer_arg(input),
        KernelArg::buffer_arg(q), KernelArg::buffer_arg(k), KernelArg::buffer_arg(v),
        KernelArg::int_arg(static_cast<int32_t>(wq.cols)),
        KernelArg::int_arg(static_cast<int32_t>(wq.rows)),
        KernelArg::int_arg(static_cast<int32_t>(wk.rows)), KernelArg::int_arg(0),
        KernelArg::int_arg(static_cast<int32_t>(tokens))};
    run(std::string("matvec_qkv_") + suffix + "_batch_t8",
        {static_cast<size_t>(wq.rows + wk.rows + wv.rows),
         static_cast<size_t>((tokens + 7) / 8)},
        args);
    ++fused_qkv_dispatches_;
    return true;
}

bool OpenCLModel::run_swiglu(const Tensor & gate, const Tensor & up, void * input,
                             void * output, int64_t tokens) {
    if (smollm3_fast_ && fuse_ops_ && tokens == 1 && gate.type == "Q4_K" &&
        up.type == gate.type && gate.cols == up.cols && gate.rows == up.rows) {
        const char * quad_env = std::getenv("IH_OPENCL_SWIGLU_QUAD");
        const bool quad = gate.layout || (gate.rows >= 2 &&
                              !(quad_env != nullptr && quad_env[0] == '0'));
        if (quad) {
            run("swiglu_q4k_quad_sg8", {static_cast<size_t>((gate.rows + 1) / 2) * 8}, {8},
                {KernelArg::buffer_arg(gate.buffer), KernelArg::buffer_arg(up.buffer),
                 KernelArg::buffer_arg(input), KernelArg::buffer_arg(output),
                 KernelArg::int_arg(static_cast<int32_t>(gate.cols)),
                 KernelArg::int_arg(static_cast<int32_t>(gate.rows)), KernelArg::int_arg(gate.layout)});
        } else {
            run("swiglu_q4k_pair_sg8", {static_cast<size_t>(gate.rows) * 8}, {8},
                {KernelArg::buffer_arg(gate.buffer), KernelArg::buffer_arg(up.buffer),
                 KernelArg::buffer_arg(input), KernelArg::buffer_arg(output),
                 KernelArg::int_arg(static_cast<int32_t>(gate.cols))});
        }
        ++fused_swiglu_dispatches_;
        return true;
    }
    const bool k_quant = gate.type == "Q3_K" || gate.type == "Q4_K" || gate.type == "Q6_K" || gate.type == "Q5_K";
    if (!fuse_ops_ || tokens <= 1 || k_quant ||
        gate.type != up.type || gate.cols != up.cols || gate.rows != up.rows) {
        return false;
    }
    const char * suffix = fused_kernel_suffix(gate.type);
    if (suffix == nullptr) {
        return false;
    }
    const std::vector<KernelArg> args = {
        KernelArg::buffer_arg(gate.buffer), KernelArg::buffer_arg(up.buffer),
        KernelArg::buffer_arg(input), KernelArg::buffer_arg(output),
        KernelArg::int_arg(static_cast<int32_t>(gate.cols)),
        KernelArg::int_arg(static_cast<int32_t>(gate.rows)), KernelArg::int_arg(0),
        KernelArg::int_arg(static_cast<int32_t>(tokens))};
    run(std::string("matvec_swiglu_") + suffix + "_batch_t8",
        {static_cast<size_t>(gate.rows), static_cast<size_t>((tokens + 7) / 8)}, args);
    ++fused_swiglu_dispatches_;
    return true;
}

void OpenCLModel::run_attention(int64_t layer_index, int64_t tokens, int64_t start, void * q,
                                void * scores, void * output, void * key_cache,
                                void * value_cache) {
    Layer & layer = layers_[static_cast<size_t>(layer_index)];
    void * k_cache = key_cache != nullptr ? key_cache : layer.k_cache;
    void * v_cache = value_cache != nullptr ? value_cache : layer.v_cache;
    const int64_t sequence = start + tokens;
    const float scale = spec_.attention_scale > 0.0
                            ? static_cast<float>(spec_.attention_scale)
                            : 1.0f / std::sqrt(static_cast<float>(spec_.key_length));
    const int32_t sliding_window =
        spec_.is_swa(layer_index) ? static_cast<int32_t>(spec_.sliding_window) : 0;
    const bool quant =
        kv_type_ == KvType::q8_0 || kv_type_ == KvType::q4_0;
    const std::string suffix =
        quant ? "_quant" : (kv_type_ == KvType::f16 ? "_f16" : "_f32");
    const int kv_type_id = kv_type_ == KvType::q8_0 ? 1 : 2;
    const char * attn_low_env = std::getenv("IH_OPENCL_ATTN_LOW");
    const bool smollm3_attn =
        smollm3_fast_ && attn_sg32_ && spec_.key_length == 128 &&
        kv_type_ == KvType::f32 && !layer.paged && !sliding_window &&
        sequence <= layer.kv_capacity;
    if (smollm3_attn &&
        (sequence > 128 || spec_.key_length > 128 ||
         !(attn_low_env != nullptr && attn_low_env[0] == '0'))) {
        const size_t width = tokens == 1 ? 128 : 32;
        run(tokens == 1 ? "attention_decode_f32_128" : "attention_prefill_f32_128",
            {static_cast<size_t>(tokens) * width, static_cast<size_t>(layer.n_heads)},
            {width, 1},
            {KernelArg::buffer_arg(q), KernelArg::buffer_arg(k_cache),
             KernelArg::buffer_arg(v_cache), KernelArg::buffer_arg(output),
             KernelArg::int_arg(static_cast<int32_t>(start)),
             KernelArg::int_arg(static_cast<int32_t>(layer.n_heads)),
             KernelArg::int_arg(static_cast<int32_t>(layer.n_kv)), KernelArg::float_arg(scale)});
        return;
    }
    if (flash_attn_ && (sequence > 128 || spec_.key_length > 128)) {
        std::vector<KernelArg> args = {
            KernelArg::buffer_arg(q), KernelArg::buffer_arg(k_cache),
            KernelArg::buffer_arg(v_cache), KernelArg::buffer_arg(output),
            KernelArg::int_arg(static_cast<int32_t>(start)),
            KernelArg::int_arg(static_cast<int32_t>(layer.n_heads)),
            KernelArg::int_arg(static_cast<int32_t>(layer.n_kv)),
            KernelArg::int_arg(static_cast<int32_t>(spec_.key_length)),
            KernelArg::float_arg(scale),
            KernelArg::int_arg(sliding_window),
            KernelArg::int_arg(static_cast<int32_t>(layer.kv_capacity))};
        if (quant) args.push_back(KernelArg::int_arg(kv_type_id));
        args.push_back(KernelArg::buffer_arg(layer.block_table_buffer));
        args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.block_size)));
        args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.sinks)));
        args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.recent)));
        const bool sg32_attention =
            attn_sg32_ && spec_.key_length <= 128 &&
            spec_.key_length % 32 == 0;
        const std::string flash_name =
            quant ? (sg32_attention ? "attention_flash_quant_sg"
                                    : "attention_flash_quant")
                  : (kv_type_ == KvType::f16
                         ? (sg32_attention ? "attention_flash_f16_sg"
                                           : "attention_flash_f16")
                         : (sg32_attention ? "attention_flash_f32_sg"
                                           : "attention_flash_f32"));
        run(flash_name,
            {static_cast<size_t>(tokens * spec_.key_length),
             static_cast<size_t>(layer.n_heads)},
            {static_cast<size_t>(spec_.key_length), 1}, args);
        return;
    }
    if (small_opt_ && sequence <= 128 &&
        (spec_.key_length == 64 || spec_.key_length == 128)) {
        std::vector<KernelArg> args = {
            KernelArg::buffer_arg(q), KernelArg::buffer_arg(k_cache),
            KernelArg::buffer_arg(v_cache), KernelArg::buffer_arg(output),
            KernelArg::int_arg(static_cast<int32_t>(start)),
            KernelArg::int_arg(static_cast<int32_t>(layer.n_heads)),
            KernelArg::int_arg(static_cast<int32_t>(layer.n_kv)),
            KernelArg::int_arg(static_cast<int32_t>(spec_.key_length)),
            KernelArg::float_arg(scale),
            KernelArg::int_arg(static_cast<int32_t>(sequence)),
            KernelArg::int_arg(sliding_window)};
        if (quant) args.push_back(KernelArg::int_arg(kv_type_id));
        args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.kv_capacity)));
        args.push_back(KernelArg::buffer_arg(layer.block_table_buffer));
        args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.block_size)));
        args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.sinks)));
        args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.recent)));
        run("attention_fused" + suffix,
            {static_cast<size_t>(tokens * spec_.key_length),
             static_cast<size_t>(layer.n_heads)},
            {static_cast<size_t>(spec_.key_length), 1}, args);
        return;
    }
    std::vector<KernelArg> score_args = {
        KernelArg::buffer_arg(q), KernelArg::buffer_arg(k_cache),
        KernelArg::buffer_arg(scores), KernelArg::int_arg(static_cast<int32_t>(start)),
        KernelArg::int_arg(static_cast<int32_t>(layer.n_heads)),
        KernelArg::int_arg(static_cast<int32_t>(layer.n_kv)),
        KernelArg::int_arg(static_cast<int32_t>(spec_.key_length)),
        KernelArg::float_arg(scale),
        KernelArg::int_arg(sliding_window)};
    if (quant) score_args.push_back(KernelArg::int_arg(kv_type_id));
    score_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.kv_capacity)));
    score_args.push_back(KernelArg::buffer_arg(layer.block_table_buffer));
    score_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.block_size)));
    score_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.sinks)));
    score_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.recent)));
    run("attention_scores" + suffix,
        {static_cast<size_t>(tokens), static_cast<size_t>(layer.n_heads),
         static_cast<size_t>(sequence)},
        score_args);
    run("softmax_f32", {static_cast<size_t>(tokens), static_cast<size_t>(layer.n_heads)},
        {KernelArg::buffer_arg(scores), KernelArg::int_arg(static_cast<int32_t>(sequence))});
    std::vector<KernelArg> out_args = {
        KernelArg::buffer_arg(scores), KernelArg::buffer_arg(v_cache),
        KernelArg::buffer_arg(output), KernelArg::int_arg(static_cast<int32_t>(sequence)),
        KernelArg::int_arg(static_cast<int32_t>(layer.n_heads)),
        KernelArg::int_arg(static_cast<int32_t>(layer.n_kv)),
        KernelArg::int_arg(static_cast<int32_t>(spec_.key_length))};
    if (quant) out_args.push_back(KernelArg::int_arg(kv_type_id));
    out_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.kv_capacity)));
    out_args.push_back(KernelArg::buffer_arg(layer.block_table_buffer));
    out_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.block_size)));
    out_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.sinks)));
    out_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.recent)));
    run("attention_out" + suffix,
        {static_cast<size_t>(spec_.key_length), static_cast<size_t>(layer.n_heads),
         static_cast<size_t>(tokens)},
        out_args);
}

void OpenCLModel::advance_positions(int64_t start, int64_t count) {
    if (!batch_.active) {
        position_ = start + count;
        return;
    }
    int64_t next = position_;
    for (int64_t token = 0; token < count; ++token) {
        const int64_t sequence = batch_.sequences[static_cast<size_t>(token)];
        const int64_t position = batch_.positions[static_cast<size_t>(token)];
        if (sequence >= 0 &&
            sequence < static_cast<int64_t>(batch_.sequence_positions.size())) {
            int64_t & current = batch_.sequence_positions[static_cast<size_t>(sequence)];
            current = std::max(current, position + 1);
        }
        next = std::max(next, position + 1);
    }
    position_ = next;
}

int64_t OpenCLModel::sequence_position(int64_t sequence) const {
    if (sequence < 0 ||
        sequence >= static_cast<int64_t>(batch_.sequence_positions.size())) {
        throw UsageError("sequence out of range");
    }
    return batch_.sequence_positions[static_cast<size_t>(sequence)];
}

std::vector<float> OpenCLModel::forward_batch(const std::vector<int32_t> & tokens,
                                              const std::vector<int64_t> & sequences,
                                              const std::vector<int64_t> & positions,
                                              int64_t * output_rows, LogitRows rows) {
    const int64_t count = static_cast<int64_t>(tokens.size());
    if (count <= 0) {
        throw UnsupportedOperationError("batch forward requires at least one token");
    }
    if (static_cast<int64_t>(sequences.size()) != count ||
        static_cast<int64_t>(positions.size()) != count) {
        throw UsageError("batch forward requires one sequence and position per token");
    }
    if (batch_.active) {
        throw UnsupportedOperationError("nested batch forward is not supported");
    }
    if (spec_.architecture == "mamba3" || spec_.architecture == "lfm2") {
        throw UnsupportedOperationError(
            "OpenCL batch decode does not support Mamba3/dense-LFM2 state yet");
    }
    if (paged_) {
        throw UnsupportedOperationError(
            "OpenCL batch decode currently requires a linear KV cache");
    }
    if (count > max_batch_) {
        throw UnsupportedOperationError(
            "OpenCL batch " + std::to_string(count) + " exceeds the allocated batch " +
            std::to_string(max_batch_));
    }
    int64_t max_sequence = -1;
    std::vector<int64_t> seen;
    for (int64_t token = 0; token < count; ++token) {
        const int32_t id = tokens[static_cast<size_t>(token)];
        if (id < 0 || id >= spec_.vocab_size) {
            throw UnsupportedOperationError("token id outside the vocabulary");
        }
        const int64_t sequence = sequences[static_cast<size_t>(token)];
        const int64_t position = positions[static_cast<size_t>(token)];
        if (sequence < 0) throw UsageError("sequence must be non-negative");
        if (position < 0 || position >= context_length_) {
            throw UnsupportedOperationError("batch position exceeds the OpenCL context");
        }
        max_sequence = std::max(max_sequence, sequence);
    }
    seen.assign(static_cast<size_t>(max_sequence + 1), -1);
    for (int64_t token = 0; token < count; ++token) {
        const int64_t sequence = sequences[static_cast<size_t>(token)];
        const int64_t position = positions[static_cast<size_t>(token)];
        int64_t & previous = seen[static_cast<size_t>(sequence)];
        if (position <= previous) {
            throw UsageError(
                "batch positions must strictly increase per sequence in input order");
        }
        previous = position;
    }

    const size_t sequence_count = static_cast<size_t>(max_sequence + 1);
    if (batch_.k_cache.size() < sequence_count) {
        batch_.k_cache.resize(sequence_count);
        batch_.v_cache.resize(sequence_count);
    }
    for (size_t sequence = 0; sequence < sequence_count; ++sequence) {
        if (!batch_.k_cache[sequence].empty()) continue;
        batch_.k_cache[sequence].resize(layers_.size());
        batch_.v_cache[sequence].resize(layers_.size());
        for (size_t layer_index = 0; layer_index < layers_.size(); ++layer_index) {
            Layer & layer = layers_[layer_index];
            if (layer.kv_dim <= 0 || layer.kv_capacity <= 0) continue;
            const size_t row_bytes =
                static_cast<size_t>(kv_dim_bytes(layer.kv_dim, kv_type_));
            const size_t bytes = static_cast<size_t>(layer.kv_capacity) * row_bytes;
            batch_.k_cache[sequence][layer_index] = runtime_.create_empty_buffer(bytes);
            batch_.v_cache[sequence][layer_index] = runtime_.create_empty_buffer(bytes);
            kv_bytes_ += 2ull * static_cast<uint64_t>(bytes);
        }
    }
    if (batch_.sequence_positions.size() < sequence_count) {
        batch_.sequence_positions.resize(sequence_count, 0);
    }
    if (batch_.conv_state.size() < sequence_count) {
        batch_.conv_state.resize(sequence_count);
    }
    for (size_t sequence = 0; sequence < sequence_count; ++sequence) {
        if (!batch_.conv_state[sequence].empty()) continue;
        batch_.conv_state[sequence].resize(layers_.size(), nullptr);
        for (size_t layer_index = 0; layer_index < layers_.size(); ++layer_index) {
            if (!layers_[layer_index].is_shortconv) continue;
            const size_t bytes = static_cast<size_t>(
                (spec_.shortconv_l_cache - 1) * spec_.embedding_length) *
                sizeof(float);
            void * state = runtime_.create_empty_buffer(bytes);
            batch_.conv_state[sequence][layer_index] = state;
            std::vector<float> zeros(bytes / sizeof(float), 0.0f);
            runtime_.write_buffer(state, zeros.data(), bytes);
        }
    }

    batch_.runs.clear();
    for (int64_t token = 0; token < count; ++token) {
        const int64_t sequence = sequences[static_cast<size_t>(token)];
        const int64_t position = positions[static_cast<size_t>(token)];
        if (batch_.runs.empty()) {
            batch_.runs.push_back(BatchRun{token, 1, sequence, position});
            continue;
        }
        BatchRun & last = batch_.runs.back();
        if (last.sequence == sequence && last.position + last.length == position) {
            ++last.length;
        } else {
            batch_.runs.push_back(BatchRun{token, 1, sequence, position});
        }
    }

    batch_.views.assign(layers_.size(), BatchViews());
    std::vector<void *> created;
    auto release_views = [&]() {
        for (void * buffer : created) runtime_.release_buffer(buffer);
        created.clear();
        batch_.views.clear();
        batch_.runs.clear();
        batch_.active = false;
        batch_.positions.clear();
        batch_.sequences.clear();
    };
    try {
        for (size_t layer_index = 0; layer_index < layers_.size(); ++layer_index) {
            const Layer & layer = layers_[layer_index];
            BatchViews & views = batch_.views[layer_index];
            views.run_q.resize(batch_.runs.size());
            views.run_k.resize(batch_.runs.size());
            views.run_v.resize(batch_.runs.size());
            views.run_out.resize(batch_.runs.size());
            if (layer.is_shortconv) {
                views.run_conv_in.resize(batch_.runs.size());
                views.run_conv_out.resize(batch_.runs.size());
            }
            const size_t q_row = static_cast<size_t>(layer.q_dim) * sizeof(float);
            const size_t kv_row = static_cast<size_t>(layer.kv_dim) * sizeof(float);
            for (size_t run_index = 0; run_index < batch_.runs.size(); ++run_index) {
                const BatchRun & run = batch_.runs[run_index];
                const size_t origin = static_cast<size_t>(run.first_token);
                const size_t length = static_cast<size_t>(run.length);
                views.run_q[run_index] = runtime_.create_sub_buffer(
                    q_.buffer, origin * q_row, length * q_row);
                if (layer.kv_dim > 0) {
                    views.run_k[run_index] = runtime_.create_sub_buffer(
                        k_.buffer, origin * kv_row, length * kv_row);
                    views.run_v[run_index] = runtime_.create_sub_buffer(
                        v_.buffer, origin * kv_row, length * kv_row);
                    created.push_back(views.run_k[run_index]);
                    created.push_back(views.run_v[run_index]);
                }
                views.run_out[run_index] = runtime_.create_sub_buffer(
                    attention_.buffer, origin * q_row, length * q_row);
                created.push_back(views.run_q[run_index]);
                created.push_back(views.run_out[run_index]);
                if (layer.is_shortconv) {
                    const size_t conv_row =
                        static_cast<size_t>(3 * spec_.embedding_length) * sizeof(float);
                    const size_t embd_row =
                        static_cast<size_t>(spec_.embedding_length) * sizeof(float);
                    views.run_conv_in[run_index] = runtime_.create_sub_buffer(
                        shortconv_scratch_.buffer, origin * conv_row, length * conv_row);
                    views.run_conv_out[run_index] = runtime_.create_sub_buffer(
                        attention_.buffer, origin * embd_row, length * embd_row);
                    created.push_back(views.run_conv_in[run_index]);
                    created.push_back(views.run_conv_out[run_index]);
                }
            }
        }
    } catch (...) {
        release_views();
        throw;
    }

    batch_.positions.assign(positions.begin(), positions.end());
    batch_.sequences.assign(sequences.begin(), sequences.end());
    batch_.active = true;
    std::vector<float> result;
    try {
        result = forward(tokens, std::nullopt, rows, nullptr);
    } catch (...) {
        release_views();
        throw;
    }
    release_views();
    if (output_rows != nullptr) {
        *output_rows = rows == LogitRows::all ? count
                       : rows == LogitRows::last ? 1
                                                 : 0;
    }
    return result;
}

void OpenCLModel::dump_hidden(const std::string & stage, int64_t tokens) {
    if (hidden_dump_prefix_.empty()) {
        return;
    }
    const size_t elements = static_cast<size_t>(tokens * spec_.embedding_length);
    std::vector<float> values(elements);
    runtime_.read_buffer(x_.buffer, values.data(), values.size() * sizeof(float));
    std::ofstream out(hidden_dump_prefix_ + "." + stage + ".f32", std::ios::binary);
    if (!out) {
        throw Error("cannot open hidden dump '" + hidden_dump_prefix_ + "." + stage + ".f32'",
                    ExitCode::failure, "hidden_dump");
    }
    out.write(reinterpret_cast<const char *>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
}

void OpenCLModel::ensure_paged_blocks(Layer & layer, int64_t start, int64_t count) {
    if (!layer.paged) return;
    const int64_t block = layer.block_size;
    const int64_t logical_blocks = static_cast<int64_t>(layer.block_table.size());
    const int64_t sink_blocks = (layer.sinks + block - 1) / block;
    bool changed = false;
    if (layer.recent > 0) {
        // Keep every block the per-token block-aligned window can reference.
        // The kernel recomputes this window with the same formula.
        const int64_t recent_blocks =
            ((layer.sinks + layer.recent + block - 1) / block) + 1 - sink_blocks;
        const int64_t current_block = start / block;
        const int64_t first_recent =
            std::max<int64_t>(sink_blocks, current_block - recent_blocks + 1);
        const int64_t window_start = first_recent * block;
        while (!layer.recent_order.empty()) {
            const int32_t logical = layer.recent_order.front();
            const int64_t block_end = (static_cast<int64_t>(logical) + 1) * block - 1;
            if (block_end >= window_start) break;
            layer.recent_order.pop_front();
            const int32_t physical = layer.block_table[static_cast<size_t>(logical)];
            layer.block_table[static_cast<size_t>(logical)] = -1;
            if (physical >= 0) layer.free_blocks.push_back(physical);
            changed = true;
        }
    }
    for (int64_t position = start; position < start + count; ++position) {
        const int64_t logical = position / block;
        if (logical < 0 || logical >= logical_blocks) {
            throw PlanError("paged KV logical block outside the table");
        }
        if (layer.block_table[static_cast<size_t>(logical)] >= 0) continue;
        int64_t physical = -1;
        if (layer.sinks > 0 && logical < sink_blocks) {
            physical = layer.next_sink_block++;
            if (physical >= sink_blocks) throw PlanError("sink block pool exhausted");
        } else if (layer.recent > 0) {
            if (layer.free_blocks.empty()) {
                throw PlanError("paged KV pool exhausted; reduce max_batch");
            }
            physical = layer.free_blocks.back();
            layer.free_blocks.pop_back();
            layer.recent_order.push_back(static_cast<int32_t>(logical));
        } else {
            physical = logical;
            if (physical >= layer.physical_blocks) {
                throw PlanError("paged block outside the physical pool");
            }
        }
        layer.block_table[static_cast<size_t>(logical)] = static_cast<int32_t>(physical);
        changed = true;
    }
    if (changed) {
        runtime_.write_buffer(layer.block_table_buffer, layer.block_table.data(),
                              layer.block_table.size() * sizeof(int32_t));
    }
}

void OpenCLModel::reset_paged_table(Layer & layer) {
    if (!layer.paged) return;
    std::fill(layer.block_table.begin(), layer.block_table.end(), -1);
    layer.next_sink_block = 0;
    layer.recent_order.clear();
    layer.free_blocks.clear();
    if (layer.recent == 0) {
        const int64_t limit =
            std::min<int64_t>(static_cast<int64_t>(layer.block_table.size()),
                              layer.physical_blocks);
        for (int64_t block = 0; block < limit; ++block) {
            layer.block_table[static_cast<size_t>(block)] = static_cast<int32_t>(block);
        }
    } else {
        const int64_t sink_blocks =
            (layer.sinks + layer.block_size - 1) / layer.block_size;
        for (int64_t physical = sink_blocks; physical < layer.physical_blocks;
             ++physical) {
            layer.free_blocks.push_back(static_cast<int32_t>(physical));
        }
    }
    runtime_.write_buffer(layer.block_table_buffer, layer.block_table.data(),
                          layer.block_table.size() * sizeof(int32_t));
}

std::vector<uint8_t> OpenCLModel::export_session_state() {
    std::vector<uint8_t> out;
    auto append = [&](const void * data, size_t bytes) {
        const uint8_t * bytes_ptr = static_cast<const uint8_t *>(data);
        out.insert(out.end(), bytes_ptr, bytes_ptr + bytes);
    };
    append(&position_, sizeof(position_));
    for (Layer & layer : layers_) {
        if (layer.kv_dim > 0 && layer.kv_capacity > 0 && layer.k_cache != nullptr) {
            const size_t row = static_cast<size_t>(
                kv_dim_bytes(layer.kv_dim, kv_type_));
            const size_t bytes = static_cast<size_t>(layer.kv_capacity) * row;
            std::vector<uint8_t> buffer(bytes);
            runtime_.read_buffer(layer.k_cache, buffer.data(), bytes);
            append(buffer.data(), bytes);
            runtime_.read_buffer(layer.v_cache, buffer.data(), bytes);
            append(buffer.data(), bytes);
        }
        if (layer.paged) {
            const int64_t next_sink = layer.next_sink_block;
            append(&next_sink, sizeof(next_sink));
            const uint32_t block_count =
                static_cast<uint32_t>(layer.block_table.size());
            append(&block_count, sizeof(block_count));
            append(layer.block_table.data(), layer.block_table.size() * sizeof(int32_t));
            const uint32_t recent_count =
                static_cast<uint32_t>(layer.recent_order.size());
            append(&recent_count, sizeof(recent_count));
            for (int32_t logical : layer.recent_order) {
                append(&logical, sizeof(logical));
            }
            const uint32_t free_count =
                static_cast<uint32_t>(layer.free_blocks.size());
            append(&free_count, sizeof(free_count));
            append(layer.free_blocks.data(), layer.free_blocks.size() * sizeof(int32_t));
        }
        if (layer.is_shortconv && layer.shortconv_state.buffer != nullptr) {
            const size_t bytes = static_cast<size_t>(
                (spec_.shortconv_l_cache - 1) * spec_.embedding_length) * sizeof(float);
            std::vector<uint8_t> buffer(bytes);
            runtime_.read_buffer(layer.shortconv_state.buffer, buffer.data(), bytes);
            append(buffer.data(), bytes);
        }
        if (layer.mamba_angle != nullptr) {
            const size_t angle = static_cast<size_t>(
                spec_.mamba_nheads * spec_.mamba_num_angles()) * sizeof(float);
            const size_t ssm = static_cast<size_t>(
                spec_.mamba_nheads * spec_.mamba_headdim * spec_.mamba_d_state) *
                sizeof(float);
            const size_t kv = static_cast<size_t>(
                spec_.mamba_nheads * spec_.mamba_mimo_rank *
                (spec_.mamba_d_state + spec_.mamba_headdim)) * sizeof(float);
            std::vector<uint8_t> buffer(angle);
            runtime_.read_buffer(layer.mamba_angle, buffer.data(), angle);
            append(buffer.data(), angle);
            buffer.resize(ssm);
            runtime_.read_buffer(layer.mamba_ssm, buffer.data(), ssm);
            append(buffer.data(), ssm);
            buffer.resize(kv);
            runtime_.read_buffer(layer.mamba_kv, buffer.data(), kv);
            append(buffer.data(), kv);
        }
    }
    return out;
}

void OpenCLModel::import_session_state(const std::vector<uint8_t> & state) {
    size_t offset = 0;
    auto consume = [&](void * data, size_t bytes) {
        if (offset + bytes > state.size()) {
            throw UnsupportedOperationError("truncated session snapshot");
        }
        std::memcpy(data, state.data() + offset, bytes);
        offset += bytes;
    };
    consume(&position_, sizeof(position_));
    std::vector<uint8_t> buffer;
    for (Layer & layer : layers_) {
        if (layer.kv_dim > 0 && layer.kv_capacity > 0 && layer.k_cache != nullptr) {
            const size_t row = static_cast<size_t>(
                kv_dim_bytes(layer.kv_dim, kv_type_));
            const size_t bytes = static_cast<size_t>(layer.kv_capacity) * row;
            buffer.resize(bytes);
            consume(buffer.data(), bytes);
            runtime_.write_buffer(layer.k_cache, buffer.data(), bytes);
            consume(buffer.data(), bytes);
            runtime_.write_buffer(layer.v_cache, buffer.data(), bytes);
        }
        if (layer.paged) {
            int64_t next_sink = 0;
            consume(&next_sink, sizeof(next_sink));
            uint32_t block_count = 0;
            consume(&block_count, sizeof(block_count));
            if (block_count != layer.block_table.size()) {
                throw UnsupportedOperationError(
                    "session snapshot paged block table size mismatch");
            }
            consume(layer.block_table.data(),
                    layer.block_table.size() * sizeof(int32_t));
            uint32_t recent_count = 0;
            consume(&recent_count, sizeof(recent_count));
            if (recent_count > 1u << 20) {
                throw UnsupportedOperationError("invalid paged recent count");
            }
            layer.recent_order.clear();
            for (uint32_t index = 0; index < recent_count; ++index) {
                int32_t logical = 0;
                consume(&logical, sizeof(logical));
                layer.recent_order.push_back(logical);
            }
            uint32_t free_count = 0;
            consume(&free_count, sizeof(free_count));
            if (free_count > 1u << 20) {
                throw UnsupportedOperationError("invalid paged free block count");
            }
            layer.free_blocks.resize(free_count);
            consume(layer.free_blocks.data(),
                    layer.free_blocks.size() * sizeof(int32_t));
            layer.next_sink_block = next_sink;
            runtime_.write_buffer(layer.block_table_buffer, layer.block_table.data(),
                                  layer.block_table.size() * sizeof(int32_t));
        }
        if (layer.is_shortconv && layer.shortconv_state.buffer != nullptr) {
            const size_t bytes = static_cast<size_t>(
                (spec_.shortconv_l_cache - 1) * spec_.embedding_length) * sizeof(float);
            buffer.resize(bytes);
            consume(buffer.data(), bytes);
            runtime_.write_buffer(layer.shortconv_state.buffer, buffer.data(), bytes);
        }
        if (layer.mamba_angle != nullptr) {
            const size_t angle = static_cast<size_t>(
                spec_.mamba_nheads * spec_.mamba_num_angles()) * sizeof(float);
            const size_t ssm = static_cast<size_t>(
                spec_.mamba_nheads * spec_.mamba_headdim * spec_.mamba_d_state) *
                sizeof(float);
            const size_t kv = static_cast<size_t>(
                spec_.mamba_nheads * spec_.mamba_mimo_rank *
                (spec_.mamba_d_state + spec_.mamba_headdim)) * sizeof(float);
            buffer.resize(angle);
            consume(buffer.data(), angle);
            runtime_.write_buffer(layer.mamba_angle, buffer.data(), angle);
            buffer.resize(ssm);
            consume(buffer.data(), ssm);
            runtime_.write_buffer(layer.mamba_ssm, buffer.data(), ssm);
            buffer.resize(kv);
            consume(buffer.data(), kv);
            runtime_.write_buffer(layer.mamba_kv, buffer.data(), kv);
        }
    }
    if (offset != state.size()) {
        throw UnsupportedOperationError("session snapshot has trailing bytes");
    }
}

void OpenCLModel::reset_batch_sequence(int64_t sequence) {
    if (sequence < 0) return;
    if (sequence < static_cast<int64_t>(batch_.sequence_positions.size())) {
        batch_.sequence_positions[static_cast<size_t>(sequence)] = 0;
    }
    if (spec_.shortconv_l_cache <= 0) return;
    if (sequence >= static_cast<int64_t>(batch_.conv_state.size())) return;
    const size_t elements = static_cast<size_t>(
        (spec_.shortconv_l_cache - 1) * spec_.embedding_length);
    if (elements == 0) return;
    std::vector<float> zeros(elements, 0.0f);
    for (void * state : batch_.conv_state[static_cast<size_t>(sequence)]) {
        if (state != nullptr) {
            runtime_.write_buffer(state, zeros.data(), zeros.size() * sizeof(float));
        }
    }
}

bool OpenCLModel::rewind_dense(int64_t length) {
    if ((spec_.architecture != "smollm3" && spec_.architecture != "llama") ||
        spec_.shortconv_l_cache || paged_ || batch_.active || length < 0 ||
        length > position_) return false;
    for (const Layer & layer : layers_) {
        if (layer.kv_capacity < context_length_) return false;
    }
    // Attention is causal and forward writes each new K/V before reading it.
    // Slots beyond the retained prefix therefore never need to be cleared.
    position_ = length;
    return true;
}

void OpenCLModel::reset() {
    position_ = 0;
    markers_.clear();
    batch_.active = false;
    batch_.positions.clear();
    batch_.sequences.clear();
    std::fill(batch_.sequence_positions.begin(), batch_.sequence_positions.end(), 0);
    if (spec_.shortconv_l_cache > 0) {
        std::vector<float> zeros(static_cast<size_t>(
                                     (spec_.shortconv_l_cache - 1) * spec_.embedding_length),
                                 0.0f);
        for (auto & per_sequence : batch_.conv_state) {
            for (void * state : per_sequence) {
                if (state != nullptr) {
                    runtime_.write_buffer(state, zeros.data(),
                                          zeros.size() * sizeof(float));
                }
            }
        }
    }
    for (Layer & layer : layers_) reset_paged_table(layer);
    std::vector<float> zeros;
    if (spec_.architecture == "mamba3") {
        const size_t angle = static_cast<size_t>(spec_.mamba_nheads *
                                                 spec_.mamba_num_angles());
        const size_t ssm = static_cast<size_t>(spec_.mamba_nheads *
                                              spec_.mamba_headdim *
                                              spec_.mamba_d_state);
        const size_t kv = static_cast<size_t>(spec_.mamba_nheads *
                                             spec_.mamba_mimo_rank *
                                             (spec_.mamba_d_state + spec_.mamba_headdim));
        for (Layer & layer : layers_) {
            zeros.assign(angle, 0.0f);
            runtime_.write_buffer(layer.mamba_angle, zeros.data(),
                                  zeros.size() * sizeof(float));
            zeros.assign(ssm, 0.0f);
            runtime_.write_buffer(layer.mamba_ssm, zeros.data(),
                                  zeros.size() * sizeof(float));
            zeros.assign(kv, 0.0f);
            runtime_.write_buffer(layer.mamba_kv, zeros.data(),
                                  zeros.size() * sizeof(float));
        }
    }
    for (Layer & layer : layers_) {
        if (!layer.is_shortconv) {
            continue;
        }
        const size_t count = static_cast<size_t>(
            (spec_.shortconv_l_cache - 1) * spec_.embedding_length);
        zeros.assign(count, 0.0f);
        runtime_.write_buffer(layer.shortconv_state.buffer, zeros.data(),
                              zeros.size() * sizeof(float));
    }
}

void OpenCLModel::marker(const std::string & name, std::optional<int32_t> token) {
    Marker entry;
    entry.name = name;
    entry.host_ns = monotonic_ns() - runtime_.host_origin_ns();
    entry.launch_index = static_cast<int64_t>(runtime_.launches().size());
    entry.position = position_;
    entry.token = token;
    markers_.push_back(std::move(entry));
}

std::vector<float> OpenCLModel::forward_mamba3(const std::vector<int32_t> & tokens,
                                               int64_t start, LogitRows rows,
                                               int32_t * greedy_token) {
    const int64_t count = static_cast<int64_t>(tokens.size());
    const int64_t n_embd = spec_.embedding_length;
    const int64_t d_inner = spec_.mamba_d_inner;
    const int64_t d_in_proj = spec_.mamba_d_in_proj();
    const int64_t ffn_inner = spec_.mamba_ffn_inner;
    const int64_t nheads = spec_.mamba_nheads;
    const int64_t vocab = spec_.vocab_size;
    if (token_embd_.type != "F32") {
        throw UnsupportedOperationError("OpenCL mamba3 currently requires F32 weights");
    }
    runtime_.write_buffer(token_ids_.buffer, tokens.data(),
                          tokens.size() * sizeof(int32_t));
    run("embedding_f32",
        {static_cast<size_t>(count), static_cast<size_t>(n_embd)},
        {KernelArg::buffer_arg(token_embd_.buffer),
         KernelArg::buffer_arg(token_ids_.buffer), KernelArg::buffer_arg(x_.buffer),
         KernelArg::int_arg(static_cast<int32_t>(n_embd))});

    for (int64_t layer_index = 0; layer_index < spec_.block_count; ++layer_index) {
        Layer & layer = layers_[static_cast<size_t>(layer_index)];
        stage_layer(layer);
        run("rmsnorm_f32", {static_cast<size_t>(count)},
            {KernelArg::buffer_arg(x_.buffer),
             KernelArg::buffer_arg(layer.mamba_norm.buffer),
             KernelArg::buffer_arg(norm_.buffer),
             KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
             KernelArg::int_arg(static_cast<int32_t>(n_embd))});
        run_matmul(layer.mamba_in, norm_.buffer, mamba_bcx_.buffer, count);
        run("mamba3_layer", {static_cast<size_t>(nheads * 64)}, {64},
            {KernelArg::buffer_arg(mamba_bcx_.buffer),
             KernelArg::buffer_arg(layer.mamba_mimo_x.buffer),
             KernelArg::buffer_arg(layer.mamba_mimo_z.buffer),
             KernelArg::buffer_arg(layer.mamba_mimo_o.buffer),
             KernelArg::buffer_arg(layer.mamba_B_bias.buffer),
             KernelArg::buffer_arg(layer.mamba_C_bias.buffer),
             KernelArg::buffer_arg(layer.mamba_B_norm.buffer),
             KernelArg::buffer_arg(layer.mamba_C_norm.buffer),
             KernelArg::buffer_arg(layer.mamba_dt_bias.buffer),
             KernelArg::buffer_arg(layer.mamba_D.buffer),
             KernelArg::buffer_arg(layer.mamba_angle),
             KernelArg::buffer_arg(layer.mamba_ssm),
             KernelArg::buffer_arg(layer.mamba_kv),
             KernelArg::buffer_arg(mamba_mixer_.buffer),
             KernelArg::int_arg(static_cast<int32_t>(count)),
             KernelArg::int_arg(static_cast<int32_t>(d_inner)),
             KernelArg::int_arg(static_cast<int32_t>(d_in_proj)),
             KernelArg::int_arg(static_cast<int32_t>(nheads)),
             KernelArg::float_arg(static_cast<float>(spec_.mamba_A_floor)),
             KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon))});
        run_matmul(layer.mamba_out, mamba_mixer_.buffer, projected_.buffer, count);
        run("add_f32", {static_cast<size_t>(count * n_embd)},
            {KernelArg::buffer_arg(x_.buffer), KernelArg::buffer_arg(projected_.buffer),
             KernelArg::buffer_arg(x_.buffer),
             KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
        run("rmsnorm_f32", {static_cast<size_t>(count)},
            {KernelArg::buffer_arg(x_.buffer),
             KernelArg::buffer_arg(layer.mamba_norm2.buffer),
             KernelArg::buffer_arg(norm_.buffer),
             KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
             KernelArg::int_arg(static_cast<int32_t>(n_embd))});
        run_matmul(layer.mamba_fc1, norm_.buffer, mamba_fc1_.buffer, count);
        run("mamba3_gate_silu", {static_cast<size_t>(count * ffn_inner)},
            {KernelArg::buffer_arg(mamba_fc1_.buffer),
             KernelArg::buffer_arg(mamba_activated_.buffer),
             KernelArg::int_arg(static_cast<int32_t>(count * ffn_inner)),
             KernelArg::int_arg(static_cast<int32_t>(ffn_inner))});
        run_matmul(layer.mamba_fc2, mamba_activated_.buffer, projected_.buffer, count);
        run("add_f32", {static_cast<size_t>(count * n_embd)},
            {KernelArg::buffer_arg(x_.buffer), KernelArg::buffer_arg(projected_.buffer),
             KernelArg::buffer_arg(x_.buffer),
             KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
    }

    if (output_hidden_) {
        std::vector<float> hidden(static_cast<size_t>(count * n_embd));
        runtime_.read_buffer(x_.buffer, hidden.data(), hidden.size() * sizeof(float));
        advance_positions(start, count);
        return hidden;
    }
    run("rmsnorm_f32", {static_cast<size_t>(count)},
        {KernelArg::buffer_arg(x_.buffer), KernelArg::buffer_arg(output_norm_.buffer),
         KernelArg::buffer_arg(norm_.buffer),
         KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
         KernelArg::int_arg(static_cast<int32_t>(n_embd))});
    if (rows == LogitRows::none) {
        advance_positions(start, count);
        return {};
    }
    const int64_t output_rows = rows == LogitRows::last ? 1 : count;
    run_matmul(output_weight_, norm_.buffer, logits_.buffer, output_rows,
               static_cast<int32_t>(count - output_rows));
    if (greedy_token) {
        read_greedy(greedy_token, static_cast<size_t>(output_rows));
        advance_positions(start, count);
        return {};
    }
    std::vector<float> logits(static_cast<size_t>(output_rows * vocab));
    runtime_.read_buffer(logits_.buffer, logits.data(), logits.size() * sizeof(float));
    advance_positions(start, count);
    return logits;
}

std::vector<float> OpenCLModel::forward(const std::vector<int32_t> & tokens,
                                        std::optional<int64_t> start_pos, LogitRows rows, int32_t * greedy_token) {
    return forward_impl(tokens, start_pos, rows, greedy_token, 1);
}

std::vector<int32_t> OpenCLModel::forward_greedy(const std::vector<int32_t> & tokens,
                                                  int64_t start, LogitRows rows) {
    if (rows == LogitRows::none) throw PlanError("GPU argmax requires projected rows");
    std::vector<int32_t> ids(rows == LogitRows::last ? 1 : tokens.size());
    forward_impl(tokens, start, rows, ids.data(), ids.size());
    return ids;
}

void OpenCLModel::read_greedy(int32_t * tokens, size_t rows) {
    constexpr int32_t groups = 32;
    constexpr size_t local = 64;
    const auto vocab = static_cast<int32_t>(spec_.vocab_size);
    if (!greedy_candidates_) {
        greedy_candidates_ = runtime_.create_empty_buffer(max_batch_ * groups * sizeof(int32_t));
    }
    run("greedy_candidates", {groups * local, rows}, {local, 1},
        {KernelArg::buffer_arg(logits_.buffer), KernelArg::int_arg(vocab),
         KernelArg::buffer_arg(greedy_candidates_)});
    // The input IDs are dead by this point. The in-order queue lets us reuse
    // this allocation for the winning IDs before a single blocking read.
    run("greedy_winner", {rows},
        {KernelArg::buffer_arg(logits_.buffer), KernelArg::buffer_arg(greedy_candidates_),
         KernelArg::int_arg(groups), KernelArg::int_arg(vocab),
         KernelArg::buffer_arg(token_ids_.buffer)});
    runtime_.read_buffer(token_ids_.buffer, tokens, rows * sizeof(int32_t));
}

std::vector<float> OpenCLModel::forward_impl(const std::vector<int32_t> & tokens,
                                             std::optional<int64_t> start_pos, LogitRows rows,
                                             int32_t * greedy_token, size_t capacity) {
    if (greedy_token && rows == LogitRows::all && tokens.size() > capacity)
        throw PlanError("GPU argmax exceeds output capacity");
    if (tokens.empty()) {
        throw UnsupportedOperationError("forward requires at least one token");
    }
    const int64_t start = start_pos.value_or(position_);
    const int64_t count = static_cast<int64_t>(tokens.size());
    if (batch_.active) {
        if (static_cast<int64_t>(batch_.positions.size()) != count) {
            throw UnsupportedOperationError("batch state does not match the token count");
        }
        for (int64_t token = 0; token < count; ++token) {
            const int64_t position = batch_.positions[static_cast<size_t>(token)];
            if (position < 0 || position >= context_length_) {
                throw UnsupportedOperationError("batch position exceeds the OpenCL context");
            }
        }
    } else if (start < 0 || start + count > context_length_) {
        throw UnsupportedOperationError("token positions exceed the OpenCL context");
    }
    if (count > max_batch_) {
        throw UnsupportedOperationError("OpenCL prefill batch " + std::to_string(count) +
                                        " exceeds the allocated batch " +
                                        std::to_string(max_batch_));
    }
    for (int32_t token : tokens) {
        if (token < 0 || token >= spec_.vocab_size) {
            throw UnsupportedOperationError("token id outside the vocabulary");
        }
    }
    if (spec_.architecture == "mamba3") {
        return forward_mamba3(tokens, start, rows, greedy_token);
    }
    const int64_t n_embd = spec_.embedding_length;
    const int64_t n_ff = spec_.feed_forward_length;
    const bool gemma3 = spec_.architecture == "gemma3";
    const int64_t moe_ff = spec_.expert_feed_forward_length > 0
                               ? spec_.expert_feed_forward_length
                               : n_ff;
    const int64_t vocab = spec_.vocab_size;
    const int64_t pairs = spec_.rope_dimension_count / 2;

    runtime_.write_buffer(token_ids_.buffer, tokens.data(), tokens.size() * sizeof(int32_t));
    const bool scalar_embedding = token_embd_.type == "F32" || token_embd_.type == "F16" ||
                                  token_embd_.type == "BF16";
    const std::string embedding_kernel =
        token_embd_.type == "F32"    ? "embedding_f32"
        : token_embd_.type == "F16"  ? "embedding_f16_f32"
        : token_embd_.type == "BF16" ? "embedding_bf16_f32"
        : token_embd_.type == "Q2_K" ? "embedding_q2k_f32"
        : token_embd_.type == "Q3_K" ? "embedding_q3k_f32"
        : token_embd_.type == "Q4_K" ? "embedding_q4k_f32"
        : token_embd_.type == "Q5_K" ? "embedding_q5k_f32"
        : token_embd_.type == "Q6_K" ? "embedding_q6k_f32"
        : token_embd_.type == "Q8_0" ? "embedding_q8_0_f32"
        : token_embd_.type == "Q5_0" ? "embedding_q5_0_f32"
        : token_embd_.type == "Q4_0" ? "embedding_q4_0_f32"
        : token_embd_.type == "Q4_1" ? "embedding_q4_1_f32"
                                     : "embedding_q5_1_f32";
    const int64_t embedding_block =
        (token_embd_.type == "Q8_0" || token_embd_.type == "Q5_0" ||
         token_embd_.type == "Q4_0" || token_embd_.type == "Q4_1" ||
         token_embd_.type == "Q5_1")
            ? 32
            : 256;
    std::vector<KernelArg> embedding_args = {
        KernelArg::buffer_arg(token_embd_.buffer), KernelArg::buffer_arg(token_ids_.buffer),
        KernelArg::buffer_arg(x_.buffer), KernelArg::int_arg(static_cast<int32_t>(n_embd))};
    if (token_embd_.type == "Q6_K") {
        embedding_args.push_back(KernelArg::int_arg(token_embd_.layout));
    }
    run(embedding_kernel,
        {static_cast<size_t>(count),
         static_cast<size_t>(scalar_embedding ? n_embd : n_embd / embedding_block)},
        embedding_args);
    if (spec_.embedding_scale != 0.0 && spec_.embedding_scale != 1.0) {
        run("scale_f32", {static_cast<size_t>(count * n_embd)},
            {KernelArg::buffer_arg(x_.buffer),
             KernelArg::float_arg(static_cast<float>(spec_.embedding_scale)),
             KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
    }
    dump_hidden("embedding", count);

    run("rmsnorm_f32", {static_cast<size_t>(count)},
        {KernelArg::buffer_arg(x_.buffer),
         KernelArg::buffer_arg(layers_[0].attn_norm.buffer),
         KernelArg::buffer_arg(norm_.buffer),
         KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
         KernelArg::int_arg(static_cast<int32_t>(n_embd))});

    for (int64_t layer_index = 0; layer_index < spec_.block_count; ++layer_index) {
        Layer & layer = layers_[static_cast<size_t>(layer_index)];
        if (!capture_layers_.empty() && !batch_.active) {
            const int64_t absolute = spec_.layer_offset + layer_index;
            if (std::find(capture_layers_.begin(), capture_layers_.end(), absolute) !=
                capture_layers_.end()) {
                std::vector<float> hidden(static_cast<size_t>(count * n_embd));
                runtime_.read_buffer(x_.buffer, hidden.data(),
                                     hidden.size() * sizeof(float));
                captured_layers_.emplace_back(absolute, std::move(hidden));
            }
        }
        stage_layer(layer);
        if (spec_.pre_attention_router && layer.experts > 0) {
            if (count == 1) {
                run("matvec_f32_vec", {static_cast<size_t>(layer.experts)},
                    {KernelArg::buffer_arg(layer.router.buffer),
                     KernelArg::buffer_arg(x_.buffer),
                     KernelArg::buffer_arg(router_logits_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(layer.router.cols))});
            } else {
                run("matvec_f32_batch_vec",
                    {static_cast<size_t>(layer.experts), static_cast<size_t>(count)},
                    {KernelArg::buffer_arg(layer.router.buffer),
                     KernelArg::buffer_arg(x_.buffer),
                     KernelArg::buffer_arg(router_logits_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(layer.router.cols)),
                     KernelArg::int_arg(0)});
            }
        }
        if (layer.is_shortconv) {
            // The fused Q4_K shortconv decode kernel is opt-in until it has a
            // regression test against the generic path: LFM2.5-230M emits pad
            // tokens with the fused kernel on Gen9. The generic shortconv path
            // is correct and still runs on the GPU.
            const bool conv_fused =
                std::getenv("IH_ENABLE_FUSED_SHORTCONV") != nullptr &&
                !batch_.active && count == 1 &&
                layer.shortconv_in.type == "Q4_K" &&
                spec_.embedding_length % 256 == 0 &&
                spec_.shortconv_l_cache >= 2 && spec_.shortconv_l_cache <= 16;
            if (conv_fused) {
                run("lfm2_shortconv_in_decode_q4k",
                    {static_cast<size_t>(n_embd * 8)}, {8},
                    {KernelArg::buffer_arg(layer.shortconv_in.buffer),
                     KernelArg::buffer_arg(norm_.buffer),
                     KernelArg::buffer_arg(layer.shortconv_taps.buffer),
                     KernelArg::buffer_arg(layer.shortconv_state.buffer),
                     KernelArg::buffer_arg(attention_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(n_embd)),
                     KernelArg::int_arg(static_cast<int32_t>(spec_.shortconv_l_cache))});
            } else {
            run_matmul(layer.shortconv_in, norm_.buffer, shortconv_scratch_.buffer, count);
            if (batch_.active) {
                const BatchViews & views =
                    batch_.views[static_cast<size_t>(layer_index)];
                for (size_t run_index = 0; run_index < batch_.runs.size(); ++run_index) {
                    const BatchRun & segment = batch_.runs[run_index];
                    run("lfm2_shortconv", {static_cast<size_t>(n_embd)},
                        {KernelArg::buffer_arg(views.run_conv_in[run_index]),
                         KernelArg::buffer_arg(layer.shortconv_taps.buffer),
                         KernelArg::buffer_arg(
                             batch_.conv_state[static_cast<size_t>(segment.sequence)]
                                              [static_cast<size_t>(layer_index)]),
                         KernelArg::buffer_arg(views.run_conv_out[run_index]),
                         KernelArg::int_arg(static_cast<int32_t>(segment.length)),
                         KernelArg::int_arg(static_cast<int32_t>(n_embd)),
                         KernelArg::int_arg(
                             static_cast<int32_t>(spec_.shortconv_l_cache))});
                }
            } else {
                run("lfm2_shortconv", {static_cast<size_t>(n_embd)},
                    {KernelArg::buffer_arg(shortconv_scratch_.buffer),
                     KernelArg::buffer_arg(layer.shortconv_taps.buffer),
                     KernelArg::buffer_arg(layer.shortconv_state.buffer),
                     KernelArg::buffer_arg(attention_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(count)),
                     KernelArg::int_arg(static_cast<int32_t>(n_embd)),
                     KernelArg::int_arg(static_cast<int32_t>(spec_.shortconv_l_cache))});
            }
            }
            run_matmul(layer.shortconv_out, attention_.buffer, projected_.buffer, count);
        } else {
        const bool qkv_fused =
            moe_sg8_ && !batch_.active && count == 1 && spec_.embedding_length % 256 == 0 &&
            layer.wq.type == "Q4_K" && layer.wk.type == "Q4_K" &&
            (layer.wv.type == "Q6_K" || layer.wv.type == "Q4_K");
        bool qkv_done = false;
        if (qkv_fused) {
            const bool paired = smollm3_fast_ && layer.wv.type == "Q4_K" &&
                                layer.q_dim % 2 == 0 && layer.kv_dim % 2 == 0;
            const char * split_env = std::getenv("IH_OPENCL_QKV_SPLIT");
            const bool split = smollm3_fast_ && layer.wv.type == "Q6_K" &&
                               layer.q_dim % 2 == 0 && layer.kv_dim % 2 == 0 &&
                               !(split_env != nullptr && split_env[0] == '0');
            if (split) {
                const size_t rows =
                    static_cast<size_t>(layer.q_dim + layer.kv_dim);
                run("qk_q4k_pair_sg8", {rows * 4}, {8},
                    {KernelArg::buffer_arg(layer.wq.buffer),
                     KernelArg::buffer_arg(layer.wk.buffer),
                     KernelArg::buffer_arg(norm_.buffer),
                     KernelArg::buffer_arg(q_.buffer),
                     KernelArg::buffer_arg(k_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(n_embd)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.q_dim)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.kv_dim))});
                run_matmul(layer.wv, norm_.buffer, v_.buffer, count);
            } else {
                std::vector<KernelArg> args = {
                    KernelArg::buffer_arg(layer.wq.buffer), KernelArg::buffer_arg(layer.wk.buffer),
                    KernelArg::buffer_arg(layer.wv.buffer), KernelArg::buffer_arg(norm_.buffer),
                    KernelArg::buffer_arg(q_.buffer), KernelArg::buffer_arg(k_.buffer),
                    KernelArg::buffer_arg(v_.buffer), KernelArg::int_arg(static_cast<int32_t>(n_embd)),
                    KernelArg::int_arg(static_cast<int32_t>(layer.q_dim)),
                    KernelArg::int_arg(static_cast<int32_t>(layer.kv_dim))};
                if (!paired) args.push_back(KernelArg::int_arg(layer.wv.type == "Q6_K" ? 1 : 0));
                const size_t rows = static_cast<size_t>(layer.q_dim + 2 * layer.kv_dim);
                run(paired ? "qkv_q4k_pair_sg8" : "matvec_qkv_q4k_q6k_decode_sg8",
                    {rows * (paired ? 4 : 8)}, {8}, args);
            }
            ++fused_qkv_dispatches_;
            qkv_done = true;
        }
        if (!qkv_done &&
            !run_qkv(layer.wq, layer.wk, layer.wv, norm_.buffer, q_.buffer, k_.buffer,
                     v_.buffer, count)) {
            run_matmul(layer.wq, norm_.buffer, q_.buffer, count);
            run_matmul(layer.wk, norm_.buffer, k_.buffer, count);
            run_matmul(layer.wv, norm_.buffer, v_.buffer, count);
        }
        auto add_bias = [&](const Tensor & bias, void * values, int64_t dim) {
            if (bias.buffer == nullptr) {
                return;
            }
            run("add_bias_f32", {static_cast<size_t>(count * dim)},
                {KernelArg::buffer_arg(values), KernelArg::buffer_arg(bias.buffer),
                 KernelArg::int_arg(static_cast<int32_t>(dim)),
                 KernelArg::int_arg(static_cast<int32_t>(count * dim))});
        };
        add_bias(layer.bq, q_.buffer, layer.q_dim);
        add_bias(layer.bk, k_.buffer, layer.kv_dim);
        add_bias(layer.bv, v_.buffer, layer.kv_dim);
        const bool qk_swa = spec_.is_swa(layer_index);
        const bool qk_fused =
            !batch_.active && count == 1 && layer.q_norm.buffer != nullptr &&
            layer.k_norm.buffer != nullptr && !layer.full_q_norm &&
            !layer.full_k_norm && spec_.layer_has_rope(layer_index) &&
            spec_.rope_dimension_count == spec_.key_length &&
            spec_.key_length % 16 == 0;
        if (qk_fused) {
            run("qk_norm_rope_f32",
                {static_cast<size_t>(std::max(layer.n_heads, layer.n_kv)) * 8}, {8},
                {KernelArg::buffer_arg(q_.buffer),
                 KernelArg::buffer_arg(k_.buffer),
                 KernelArg::buffer_arg(layer.q_norm.buffer),
                 KernelArg::buffer_arg(layer.k_norm.buffer),
                 KernelArg::buffer_arg(rope_factors_.buffer),
                 KernelArg::int_arg(static_cast<int32_t>(layer.n_heads)),
                 KernelArg::int_arg(static_cast<int32_t>(layer.n_kv)),
                 KernelArg::int_arg(static_cast<int32_t>(spec_.key_length)),
                 KernelArg::int_arg(static_cast<int32_t>(spec_.rope_dimension_count)),
                 KernelArg::int_arg(static_cast<int32_t>(start)),
                 KernelArg::float_arg(qk_swa ? static_cast<float>(spec_.rope_freq_base_swa)
                                             : static_cast<float>(spec_.rope_freq_base)),
                 KernelArg::float_arg(qk_swa ? 1.0f
                                             : static_cast<float>(spec_.rope_scale)),
                 KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon))});
        }
        if (!qk_fused && layer.q_norm.buffer != nullptr) {
            if (layer.full_q_norm) {
                run("rmsnorm_f32_wg", {static_cast<size_t>(count * 128)}, {128},
                    {KernelArg::buffer_arg(q_.buffer), KernelArg::buffer_arg(layer.q_norm.buffer),
                     KernelArg::buffer_arg(q_.buffer),
                     KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.q_dim))});
            } else {
                run("rmsnorm_f32_wg", {static_cast<size_t>(count * layer.n_heads * 128)},
                    {128},
                    {KernelArg::buffer_arg(q_.buffer), KernelArg::buffer_arg(layer.q_norm.buffer),
                     KernelArg::buffer_arg(q_.buffer),
                     KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                     KernelArg::int_arg(static_cast<int32_t>(spec_.key_length))});
            }
        }
        if (!qk_fused && layer.k_norm.buffer != nullptr) {
            if (layer.full_k_norm) {
                run("rmsnorm_f32_wg", {static_cast<size_t>(count * 128)}, {128},
                    {KernelArg::buffer_arg(k_.buffer), KernelArg::buffer_arg(layer.k_norm.buffer),
                     KernelArg::buffer_arg(k_.buffer),
                     KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.kv_dim))});
            } else {
                run("rmsnorm_f32_wg", {static_cast<size_t>(count * layer.n_kv * 128)},
                    {128},
                    {KernelArg::buffer_arg(k_.buffer), KernelArg::buffer_arg(layer.k_norm.buffer),
                     KernelArg::buffer_arg(k_.buffer),
                     KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                     KernelArg::int_arg(static_cast<int32_t>(spec_.key_length))});
            }
        }

        if (!qk_fused && spec_.layer_has_rope(layer_index)) {
        const bool neox_rope = spec_.architecture == "qwen2" ||
                               spec_.architecture == "qwen3" ||
                               spec_.architecture == "qwen3moe" ||
                               spec_.architecture == "olmoe" ||
                               spec_.architecture == "gemma3" ||
                               (spec_.architecture == "lfm2" || spec_.architecture == "lfm2moe" || spec_.architecture == "smallthinker");
        const bool swa_layer = spec_.is_swa(layer_index);
        const float rope_base = swa_layer
                                    ? static_cast<float>(spec_.rope_freq_base_swa)
                                    : static_cast<float>(spec_.rope_freq_base);
        const float rope_pos_scale =
            swa_layer ? 1.0f : static_cast<float>(spec_.rope_scale);
        const std::string rope_kernel =
            neox_rope ? "rope_f32_batch_neox" : "rope_f32_batch";
        if (batch_.active) {
            const BatchViews & views = batch_.views[static_cast<size_t>(layer_index)];
            for (size_t run_index = 0; run_index < batch_.runs.size(); ++run_index) {
                const BatchRun & segment = batch_.runs[run_index];
                run(rope_kernel, {static_cast<size_t>(pairs),
                                  static_cast<size_t>(layer.n_heads),
                                  static_cast<size_t>(segment.length)},
                    {KernelArg::buffer_arg(views.run_q[run_index]),
                     KernelArg::buffer_arg(rope_factors_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(segment.position)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.n_heads)),
                     KernelArg::int_arg(static_cast<int32_t>(spec_.key_length)),
                     KernelArg::int_arg(static_cast<int32_t>(spec_.rope_dimension_count)),
                     KernelArg::float_arg(rope_base),
                     KernelArg::float_arg(rope_pos_scale)});
                run(rope_kernel, {static_cast<size_t>(pairs),
                                  static_cast<size_t>(layer.n_kv),
                                  static_cast<size_t>(segment.length)},
                    {KernelArg::buffer_arg(views.run_k[run_index]),
                     KernelArg::buffer_arg(rope_factors_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(segment.position)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.n_kv)),
                     KernelArg::int_arg(static_cast<int32_t>(spec_.key_length)),
                     KernelArg::int_arg(static_cast<int32_t>(spec_.rope_dimension_count)),
                     KernelArg::float_arg(rope_base),
                     KernelArg::float_arg(rope_pos_scale)});
            }
        } else {
        run(rope_kernel,
            {static_cast<size_t>(pairs), static_cast<size_t>(layer.n_heads),
             static_cast<size_t>(count)},
            {KernelArg::buffer_arg(q_.buffer), KernelArg::buffer_arg(rope_factors_.buffer),
             KernelArg::int_arg(static_cast<int32_t>(start)),
             KernelArg::int_arg(static_cast<int32_t>(layer.n_heads)),
             KernelArg::int_arg(static_cast<int32_t>(spec_.key_length)),
             KernelArg::int_arg(static_cast<int32_t>(spec_.rope_dimension_count)),
             KernelArg::float_arg(rope_base),
             KernelArg::float_arg(rope_pos_scale)});
        run(rope_kernel,
            {static_cast<size_t>(pairs), static_cast<size_t>(layer.n_kv),
             static_cast<size_t>(count)},
            {KernelArg::buffer_arg(k_.buffer), KernelArg::buffer_arg(rope_factors_.buffer),
             KernelArg::int_arg(static_cast<int32_t>(start)),
             KernelArg::int_arg(static_cast<int32_t>(layer.n_kv)),
             KernelArg::int_arg(static_cast<int32_t>(spec_.key_length)),
             KernelArg::int_arg(static_cast<int32_t>(spec_.rope_dimension_count)),
             KernelArg::float_arg(rope_base),
             KernelArg::float_arg(rope_pos_scale)});
        }
        }

        const bool quant_kv =
            kv_type_ == KvType::q8_0 || kv_type_ == KvType::q4_0;
        const int kv_type_id = kv_type_ == KvType::q8_0 ? 1 : 2;
        if (!batch_.active) ensure_paged_blocks(layer, start, count);
        const std::string kv_suffix =
            quant_kv ? "_quant" : (kv_type_ == KvType::f16 ? "_f16" : "_f32");
        auto write_kv = [&](void * src_k, void * src_v, void * k_cache, void * v_cache,
                            int32_t start_position, int64_t token_count) {
            if (fuse_kv_ && !quant_kv) {
                run("kv_write_pair" + kv_suffix,
                    {static_cast<size_t>(layer.kv_dim),
                     static_cast<size_t>(token_count)},
                    {KernelArg::buffer_arg(src_k), KernelArg::buffer_arg(src_v),
                     KernelArg::buffer_arg(k_cache), KernelArg::buffer_arg(v_cache),
                     KernelArg::int_arg(start_position),
                     KernelArg::int_arg(static_cast<int32_t>(layer.kv_dim)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.kv_capacity)),
                     KernelArg::buffer_arg(layer.block_table_buffer),
                     KernelArg::int_arg(static_cast<int32_t>(layer.block_size)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.sinks)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.recent))});
                return;
            }
            std::vector<KernelArg> key_args = {
                KernelArg::buffer_arg(src_k), KernelArg::buffer_arg(k_cache),
                KernelArg::int_arg(start_position),
                KernelArg::int_arg(static_cast<int32_t>(layer.kv_dim))};
            std::vector<KernelArg> value_args = {
                KernelArg::buffer_arg(src_v), KernelArg::buffer_arg(v_cache),
                KernelArg::int_arg(start_position),
                KernelArg::int_arg(static_cast<int32_t>(layer.kv_dim))};
            if (quant_kv) {
                key_args.push_back(KernelArg::int_arg(kv_type_id));
                value_args.push_back(KernelArg::int_arg(kv_type_id));
            }
            key_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.kv_capacity)));
            value_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.kv_capacity)));
            key_args.push_back(KernelArg::buffer_arg(layer.block_table_buffer));
            value_args.push_back(KernelArg::buffer_arg(layer.block_table_buffer));
            key_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.block_size)));
            value_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.block_size)));
            key_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.sinks)));
            value_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.sinks)));
            key_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.recent)));
            value_args.push_back(KernelArg::int_arg(static_cast<int32_t>(layer.recent)));
            run("kv_write" + kv_suffix,
                {static_cast<size_t>(token_count),
                 static_cast<size_t>(layer.kv_dim)},
                key_args);
            run("kv_write" + kv_suffix,
                {static_cast<size_t>(token_count),
                 static_cast<size_t>(layer.kv_dim)},
                value_args);
        };

        if (batch_.active) {
            const BatchViews & views = batch_.views[static_cast<size_t>(layer_index)];
            for (size_t run_index = 0; run_index < batch_.runs.size(); ++run_index) {
                const BatchRun & segment = batch_.runs[run_index];
                const size_t sequence = static_cast<size_t>(segment.sequence);
                void * k_cache = batch_.k_cache[sequence][layer_index];
                void * v_cache = batch_.v_cache[sequence][layer_index];
                write_kv(views.run_k[run_index], views.run_v[run_index], k_cache,
                         v_cache, static_cast<int32_t>(segment.position), segment.length);
                run_attention(layer_index, segment.length, segment.position,
                              views.run_q[run_index], scores_.buffer,
                              views.run_out[run_index], k_cache, v_cache);
            }
        } else {
            write_kv(k_.buffer, v_.buffer, layer.k_cache, layer.v_cache,
                     static_cast<int32_t>(start), count);
            run_attention(layer_index, count, start, q_.buffer, scores_.buffer,
                          attention_.buffer);
        }
        run_matmul(layer.wo, attention_.buffer, projected_.buffer, count);
        }
        if (spec_.residual_scale != 1.0) {
            run("scale_f32", {static_cast<size_t>(count * n_embd)},
                {KernelArg::buffer_arg(projected_.buffer),
                 KernelArg::float_arg(static_cast<float>(spec_.residual_scale)),
                 KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
        }
        if (gemma3) {
            // Gemma 3 applies an RMSNorm to the attention output *before* the
            // residual add, then a separate RMSNorm to the FFN input.
            if (layer.post_attention_norm.buffer != nullptr) {
                run("rmsnorm_f32", {static_cast<size_t>(count)},
                    {KernelArg::buffer_arg(projected_.buffer),
                     KernelArg::buffer_arg(layer.post_attention_norm.buffer),
                     KernelArg::buffer_arg(projected_.buffer),
                     KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                     KernelArg::int_arg(static_cast<int32_t>(n_embd))});
            }
            run("add_f32", {static_cast<size_t>(count * n_embd)},
                {KernelArg::buffer_arg(x_.buffer), KernelArg::buffer_arg(projected_.buffer),
                 KernelArg::buffer_arg(x_.buffer),
                 KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
            run("rmsnorm_f32", {static_cast<size_t>(count)},
                {KernelArg::buffer_arg(x_.buffer),
                 KernelArg::buffer_arg(layer.ffn_norm.buffer),
                 KernelArg::buffer_arg(norm_.buffer),
                 KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                 KernelArg::int_arg(static_cast<int32_t>(n_embd))});
        } else if (small_opt_) {
            run("add_rmsnorm_f32_wg",
                {static_cast<size_t>(count * 128)}, {128},
                {KernelArg::buffer_arg(x_.buffer), KernelArg::buffer_arg(projected_.buffer),
                 KernelArg::buffer_arg(layer.ffn_norm.buffer), KernelArg::buffer_arg(x_.buffer),
                 KernelArg::buffer_arg(norm_.buffer),
                 KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                 KernelArg::int_arg(static_cast<int32_t>(n_embd))});
        } else {
            run("add_rmsnorm_f32", {static_cast<size_t>(count)},
                {KernelArg::buffer_arg(x_.buffer), KernelArg::buffer_arg(projected_.buffer),
                 KernelArg::buffer_arg(layer.ffn_norm.buffer), KernelArg::buffer_arg(x_.buffer),
                 KernelArg::buffer_arg(norm_.buffer),
                 KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                 KernelArg::int_arg(static_cast<int32_t>(n_embd))});
        }
        void * ffn_out = projected_.buffer;
        const std::string moe_activation =
            spec_.moe_relu ? "relu_mul_f32" : "silu_mul_f32";
        if (layer.experts > 0) {
            const bool slot_decode =
                count <= 2 && !moe_intel_ &&
                (!batch_.active ||
                 std::all_of(batch_.runs.begin(), batch_.runs.end(),
                             [](const BatchRun & run) { return run.length == 1; }));
            if (slot_decode) {
                if (!spec_.pre_attention_router) {
                    run("matvec_f32_batch_vec",
                        {static_cast<size_t>(layer.experts), static_cast<size_t>(count)},
                        {KernelArg::buffer_arg(layer.router.buffer),
                         KernelArg::buffer_arg(norm_.buffer),
                         KernelArg::buffer_arg(router_logits_.buffer),
                         KernelArg::int_arg(static_cast<int32_t>(layer.router.cols)),
                         KernelArg::int_arg(0)});
                }
                run("moe_topk_f32", {static_cast<size_t>(count)},
                    {KernelArg::buffer_arg(router_logits_.buffer),
                     KernelArg::buffer_arg(slot_ids_.buffer),
                     KernelArg::buffer_arg(slot_weights_.buffer),
                     KernelArg::buffer_arg(layer.router_bias.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(layer.experts)),
                     KernelArg::int_arg(static_cast<int32_t>(layer.expert_used)),
                     KernelArg::int_arg(32),
                     KernelArg::int_arg(spec_.moe_norm_weights ? 1 : 0),
                     KernelArg::int_arg(static_cast<int32_t>(spec_.expert_gating_func)),
                     KernelArg::int_arg(layer.router_bias.buffer != nullptr ? 1 : 0)});
                run("zero_f32", {static_cast<size_t>(count * n_embd)},
                    {KernelArg::buffer_arg(moe_out_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
                auto slot_block_bytes = [](const Tensor & tensor) -> int64_t {
                    return tensor.type == "Q6_K"   ? 210
                           : tensor.type == "Q4_K" ? 144
                           : tensor.type == "Q3_K" ? 110
                           : tensor.type == "Q2_K" ? 84
                                                   : 0;
                };
                auto slot_stride_of = [&](const Tensor & tensor) -> int64_t {
                    const int64_t block = slot_block_bytes(tensor);
                    if (block == 0) {
                        throw UnsupportedOperationError("MoE expert type " +
                                                        tensor.type +
                                                        " is not supported");
                    }
                    return tensor.rows * (tensor.cols / 256) * block;
                };
                auto slot_batch_kernel = [this](const Tensor & tensor) {
                    if (tensor.type == "Q4_K") {
                        return std::string("matvec_q4k_expert_batch");
                    }
                    if (tensor.type == "Q6_K") {
                        return std::string("matvec_q6k_expert_batch");
                    }
                    if (tensor.type == "Q3_K") {
                        if (!moe_sg8_) return std::string("matvec_q3k_expert_batch");
                        const char * shared = std::getenv("IH_Q3K_SHARED");
                        const bool use_shared =
                            shared == nullptr || std::atoi(shared) != 0;
                        return std::string(use_shared
                                               ? "matvec_q3k_expert_batch_sg8_shared"
                                               : "matvec_q3k_expert_batch_sg8");
                    }
                    if (tensor.type == "Q2_K") {
                        if (!moe_sg8_) {
                            throw UnsupportedOperationError(
                                "Q2_K experts require an eight-lane subgroup device");
                        }
                        return std::string("matvec_q2k_expert_batch_sg8");
                    }
                    throw UnsupportedOperationError("MoE expert type " +
                                                    tensor.type + " is not supported");
                };
                const int64_t gate_block = slot_stride_of(layer.gate_exps);
                const int64_t up_block = slot_stride_of(layer.up_exps);
                const int64_t down_block = slot_stride_of(layer.down_exps);
                const std::string gate_kernel = slot_batch_kernel(layer.gate_exps);
                const std::string up_kernel = slot_batch_kernel(layer.up_exps);
                const std::string down_kernel = slot_batch_kernel(layer.down_exps);
                const size_t slot_stride = 32;
                const size_t topk = static_cast<size_t>(layer.expert_used);
                for (int64_t token = 0; token < count; ++token) {
                    const size_t slot_base =
                        static_cast<size_t>(token) * slot_stride;
                    const bool single = count == 1;
                    void * ids_view = slot_ids_.buffer;
                    void * weights_view = slot_weights_.buffer;
                    void * x_view = norm_.buffer;
                    void * out_view = moe_out_.buffer;
                    if (!single) {
                        ids_view = runtime_.create_sub_buffer(
                            slot_ids_.buffer, slot_base * sizeof(int32_t),
                            topk * sizeof(int32_t));
                        weights_view = runtime_.create_sub_buffer(
                            slot_weights_.buffer, slot_base * sizeof(float),
                            topk * sizeof(float));
                        x_view = runtime_.create_sub_buffer(
                            norm_.buffer,
                            static_cast<size_t>(token) *
                                static_cast<size_t>(n_embd) * sizeof(float),
                            static_cast<size_t>(n_embd) * sizeof(float));
                        out_view = runtime_.create_sub_buffer(
                            moe_out_.buffer,
                            static_cast<size_t>(token) *
                                static_cast<size_t>(n_embd) * sizeof(float),
                            static_cast<size_t>(n_embd) * sizeof(float));
                    }
                    if (layer.gate_exps.type == "Q4_K" &&
                        layer.up_exps.type == "Q4_K") {
                        run("matvec_q4k_expert_gate_up_act",
                            {static_cast<size_t>(layer.gate_exps.rows * 8), topk},
                            {8, 1},
                            {KernelArg::buffer_arg(layer.gate_exps.buffer),
                             KernelArg::buffer_arg(layer.up_exps.buffer),
                             KernelArg::buffer_arg(x_view),
                             KernelArg::buffer_arg(expert_act_.buffer),
                             KernelArg::int_arg(
                                 static_cast<int32_t>(layer.gate_exps.cols)),
                             KernelArg::buffer_arg(ids_view),
                             KernelArg::int_arg(static_cast<int32_t>(gate_block)),
                             KernelArg::int_arg(static_cast<int32_t>(up_block)),
                             KernelArg::int_arg(0),
                             KernelArg::int_arg(spec_.moe_relu ? 1 : 0)});
                    } else {
                        run(gate_kernel,
                            {static_cast<size_t>(layer.gate_exps.rows * 8), topk},
                            {8, 1},
                            {KernelArg::buffer_arg(layer.gate_exps.buffer),
                             KernelArg::buffer_arg(x_view),
                             KernelArg::buffer_arg(expert_gate_.buffer),
                             KernelArg::int_arg(
                                 static_cast<int32_t>(layer.gate_exps.cols)),
                             KernelArg::buffer_arg(ids_view),
                             KernelArg::int_arg(static_cast<int32_t>(gate_block)),
                             KernelArg::int_arg(0)});
                        run(up_kernel,
                            {static_cast<size_t>(layer.up_exps.rows * 8), topk},
                            {8, 1},
                            {KernelArg::buffer_arg(layer.up_exps.buffer),
                             KernelArg::buffer_arg(x_view),
                             KernelArg::buffer_arg(expert_up_.buffer),
                             KernelArg::int_arg(
                                 static_cast<int32_t>(layer.up_exps.cols)),
                             KernelArg::buffer_arg(ids_view),
                             KernelArg::int_arg(static_cast<int32_t>(up_block)),
                             KernelArg::int_arg(0)});
                        run(moe_activation,
                            {static_cast<size_t>(topk) *
                             static_cast<size_t>(moe_ff)},
                            {KernelArg::buffer_arg(expert_gate_.buffer),
                             KernelArg::buffer_arg(expert_up_.buffer),
                             KernelArg::buffer_arg(expert_act_.buffer),
                             KernelArg::int_arg(static_cast<int32_t>(topk * moe_ff))});
                    }
                    if ((layer.down_exps.type == "Q6_K" ||
                         layer.down_exps.type == "Q4_K") &&
                        moe_ff % 256 == 0) {
                        const std::string down_sum_kernel =
                            layer.down_exps.type == "Q6_K"
                                ? "matvec_q6k_expert_down_sum"
                                : "matvec_q4k_expert_down_sum";
                        run(down_sum_kernel, {static_cast<size_t>(n_embd * 8)}, {8},
                            {KernelArg::buffer_arg(layer.down_exps.buffer),
                             KernelArg::buffer_arg(ids_view),
                             KernelArg::buffer_arg(expert_act_.buffer),
                             KernelArg::buffer_arg(weights_view),
                             KernelArg::buffer_arg(out_view),
                             KernelArg::int_arg(static_cast<int32_t>(moe_ff)),
                             KernelArg::int_arg(static_cast<int32_t>(down_block)),
                             KernelArg::int_arg(static_cast<int32_t>(topk)),
                             KernelArg::int_arg(static_cast<int32_t>(n_embd))});
                    } else {
                        run(down_kernel,
                            {static_cast<size_t>(layer.down_exps.rows * 8), topk},
                            {8, 1},
                            {KernelArg::buffer_arg(layer.down_exps.buffer),
                             KernelArg::buffer_arg(expert_act_.buffer),
                             KernelArg::buffer_arg(expert_down_.buffer),
                             KernelArg::int_arg(
                                 static_cast<int32_t>(layer.down_exps.cols)),
                             KernelArg::buffer_arg(ids_view),
                             KernelArg::int_arg(static_cast<int32_t>(down_block)),
                             KernelArg::int_arg(static_cast<int32_t>(moe_ff))});
                        run("moe_weighted_sum_f32", {static_cast<size_t>(n_embd)},
                            {KernelArg::buffer_arg(out_view),
                             KernelArg::buffer_arg(expert_down_.buffer),
                             KernelArg::buffer_arg(weights_view),
                             KernelArg::int_arg(static_cast<int32_t>(topk)),
                             KernelArg::int_arg(static_cast<int32_t>(n_embd))});
                    }
                    if (!single) {
                        runtime_.release_buffer(ids_view);
                        runtime_.release_buffer(weights_view);
                        runtime_.release_buffer(x_view);
                        runtime_.release_buffer(out_view);
                    }
                }
                if (spec_.residual_scale != 1.0) {
                    run("scale_f32", {static_cast<size_t>(count * n_embd)},
                        {KernelArg::buffer_arg(moe_out_.buffer),
                         KernelArg::float_arg(static_cast<float>(spec_.residual_scale)),
                         KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
                }
                ffn_out = moe_out_.buffer;
            } else if (count == 1 && !moe_intel_) {
            if (!spec_.pre_attention_router) {
            run("matvec_f32_vec", {static_cast<size_t>(layer.experts)},
                {KernelArg::buffer_arg(layer.router.buffer),
                 KernelArg::buffer_arg(norm_.buffer),
                 KernelArg::buffer_arg(router_logits_.buffer),
                 KernelArg::int_arg(static_cast<int32_t>(layer.router.cols))});
            }
            std::vector<float> logits(static_cast<size_t>(layer.experts));
            runtime_.read_buffer(router_logits_.buffer, logits.data(),
                                 logits.size() * sizeof(float));
            moe_probabilities(logits.data(), layer.experts,
                              spec_.expert_gating_func);
            const size_t used = static_cast<size_t>(layer.expert_used);
            const std::vector<int32_t> order =
                moe_topk_order(logits.data(), layer.router_bias_host, layer.experts,
                               static_cast<int64_t>(used));
            if (std::getenv("IH_MOE_DUMP_ROUTE") != nullptr) {
                std::cerr << "MOE_TOP layer=" << layer_index << ":";
                for (size_t index = 0; index < used; ++index) {
                    std::cerr << " " << order[index];
                }
                std::cerr << "\n";
            }
            // Granite renormalises the selected top-k; OLMoE keeps the raw
            // softmax probabilities (norm_w=false in llama.cpp).
            float weight_sum = 1.0f;
            if (spec_.moe_norm_weights) {
                weight_sum = 0.0f;
                for (size_t index = 0; index < used; ++index) {
                    weight_sum += logits[static_cast<size_t>(order[index])];
                }
                if (weight_sum <= 0.0f) weight_sum = 1.0f;
            }
            auto expert_stride = [](const Tensor & tensor) -> int64_t {
                const int64_t block_bytes = tensor.type == "Q6_K"   ? 210
                                            : tensor.type == "Q4_K" ? 144
                                            : tensor.type == "Q3_K" ? 110
                                            : tensor.type == "Q2_K" ? 84
                                                                    : 0;
                if (block_bytes == 0) {
                    throw UnsupportedOperationError("MoE expert type " + tensor.type +
                                                    " is not supported");
                }
                return tensor.rows * (tensor.cols / 256) * block_bytes;
            };
            const int64_t gate_block = expert_stride(layer.gate_exps);
            const int64_t up_block = expert_stride(layer.up_exps);
            const int64_t down_block = expert_stride(layer.down_exps);
            auto expert_batch_kernel = [this](const Tensor & tensor) {
                if (tensor.type == "Q4_K") return std::string("matvec_q4k_expert_batch");
                if (tensor.type == "Q6_K") return std::string("matvec_q6k_expert_batch");
                if (tensor.type == "Q3_K") {
                    if (!moe_sg8_) return std::string("matvec_q3k_expert_batch");
                    const char * shared = std::getenv("IH_Q3K_SHARED");
                    const bool use_shared = shared == nullptr || std::atoi(shared) != 0;
                    return std::string(use_shared
                                           ? "matvec_q3k_expert_batch_sg8_shared"
                                           : "matvec_q3k_expert_batch_sg8");
                }
                if (tensor.type == "Q2_K") {
                    if (!moe_sg8_) {
                        throw UnsupportedOperationError(
                            "Q2_K experts require an eight-lane subgroup device");
                    }
                    return std::string("matvec_q2k_expert_batch_sg8");
                }
                throw UnsupportedOperationError("MoE expert type " + tensor.type +
                                                " is not supported");
            };
            const std::string gate_kernel = expert_batch_kernel(layer.gate_exps);
            const std::string up_kernel = expert_batch_kernel(layer.up_exps);
            const std::string down_kernel = expert_batch_kernel(layer.down_exps);
            std::vector<int32_t> expert_ids(used);
            std::vector<float> expert_weights(used);
            for (size_t index = 0; index < used; ++index) {
                expert_ids[index] = order[index];
                expert_weights[index] =
                    logits[static_cast<size_t>(order[index])] / weight_sum;
            }
            auto run_gpu_experts_raw = [&](size_t gpu_used) {
                run(gate_kernel, {static_cast<size_t>(layer.gate_exps.rows * 8),
                                  static_cast<size_t>(gpu_used)},
                    {8, 1},
                    {KernelArg::buffer_arg(layer.gate_exps.buffer),
                     KernelArg::buffer_arg(norm_.buffer),
                     KernelArg::buffer_arg(expert_gate_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(layer.gate_exps.cols)),
                     KernelArg::buffer_arg(expert_ids_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(gate_block)),
                     KernelArg::int_arg(0)});
                run(up_kernel,
                    {static_cast<size_t>(layer.up_exps.rows * 8),
                     static_cast<size_t>(gpu_used)},
                    {8, 1},
                    {KernelArg::buffer_arg(layer.up_exps.buffer),
                     KernelArg::buffer_arg(norm_.buffer),
                     KernelArg::buffer_arg(expert_up_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(layer.up_exps.cols)),
                     KernelArg::buffer_arg(expert_ids_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(up_block)),
                     KernelArg::int_arg(0)});
                run(moe_activation, {static_cast<size_t>(gpu_used * moe_ff)},
                    {KernelArg::buffer_arg(expert_gate_.buffer),
                     KernelArg::buffer_arg(expert_up_.buffer),
                     KernelArg::buffer_arg(expert_act_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(gpu_used * moe_ff))});
                run(down_kernel, {static_cast<size_t>(layer.down_exps.rows * 8),
                                  static_cast<size_t>(gpu_used)},
                    {8, 1},
                    {KernelArg::buffer_arg(layer.down_exps.buffer),
                     KernelArg::buffer_arg(expert_act_.buffer),
                     KernelArg::buffer_arg(expert_down_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(layer.down_exps.cols)),
                     KernelArg::buffer_arg(expert_ids_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(down_block)),
                     KernelArg::int_arg(static_cast<int32_t>(moe_ff))});
            };
            if (hybrid_moe_ && !cpu_experts_.empty() && used > 1) {
                const size_t cpu_count = used / 2;
                const size_t gpu_count = used - cpu_count;
                runtime_.read_buffer(norm_.buffer, het_x_.data(),
                                     static_cast<size_t>(n_embd) * sizeof(float));
                runtime_.write_buffer(expert_ids_.buffer, expert_ids.data(),
                                      gpu_count * sizeof(int32_t));
                run_gpu_experts_raw(gpu_count);
                std::fill(het_combined_.begin(), het_combined_.end(), 0.0f);
                for (size_t index = gpu_count; index < used; ++index) {
                    run_cpu_expert(layer_index, static_cast<uint32_t>(expert_ids[index]),
                                   het_x_, expert_weights[index], het_combined_);
                }
                // The CPU partial is already weighted: store it in the first
                // CPU slot and neutralise the remaining CPU slots. The GPU
                // slot(s) keep their router weights, so the final reduction
                // stays on device.
                runtime_.write_buffer(
                    expert_down_.buffer, het_combined_.data(),
                    static_cast<size_t>(n_embd) * sizeof(float),
                    static_cast<size_t>(gpu_count) * static_cast<size_t>(n_embd) *
                        sizeof(float));
                expert_weights[gpu_count] = 1.0f;
                for (size_t index = gpu_count + 1; index < used; ++index) {
                    expert_weights[index] = 0.0f;
                }
                runtime_.write_buffer(expert_weights_.buffer, expert_weights.data(),
                                      used * sizeof(float));
                run("moe_weighted_sum_f32", {static_cast<size_t>(n_embd)},
                    {KernelArg::buffer_arg(moe_out_.buffer),
                     KernelArg::buffer_arg(expert_down_.buffer),
                     KernelArg::buffer_arg(expert_weights_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(used)),
                     KernelArg::int_arg(static_cast<int32_t>(n_embd))});
            } else {
                runtime_.write_buffer(expert_ids_.buffer, expert_ids.data(),
                                      used * sizeof(int32_t));
                runtime_.write_buffer(expert_weights_.buffer, expert_weights.data(),
                                      used * sizeof(float));
                run_gpu_experts_raw(used);
                run("moe_weighted_sum_f32", {static_cast<size_t>(n_embd)},
                    {KernelArg::buffer_arg(moe_out_.buffer),
                     KernelArg::buffer_arg(expert_down_.buffer),
                     KernelArg::buffer_arg(expert_weights_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(used)),
                     KernelArg::int_arg(static_cast<int32_t>(n_embd))});
            }
            if (spec_.residual_scale != 1.0) {
                run("scale_f32", {static_cast<size_t>(n_embd)},
                    {KernelArg::buffer_arg(moe_out_.buffer),
                     KernelArg::float_arg(static_cast<float>(spec_.residual_scale)),
                     KernelArg::int_arg(static_cast<int32_t>(n_embd))});
            }
            } else {
                if (!spec_.pre_attention_router) {
                    run("matvec_f32_batch_vec",
                        {static_cast<size_t>(layer.experts), static_cast<size_t>(count)},
                        {KernelArg::buffer_arg(layer.router.buffer),
                         KernelArg::buffer_arg(norm_.buffer),
                         KernelArg::buffer_arg(router_logits_.buffer),
                         KernelArg::int_arg(static_cast<int32_t>(layer.router.cols)),
                         KernelArg::int_arg(0)});
                }
                std::vector<float> router(count * layer.experts);
                runtime_.read_buffer(router_logits_.buffer, router.data(),
                                     router.size() * sizeof(float));
                std::vector<std::vector<int32_t>> tokens_by_expert(
                    static_cast<size_t>(layer.experts));
                std::vector<std::vector<float>> weights_by_expert(
                    static_cast<size_t>(layer.experts));
                for (int64_t token = 0; token < count; ++token) {
                    float * row = router.data() + token * layer.experts;
                    moe_probabilities(row, layer.experts, spec_.expert_gating_func);
                    const size_t used = static_cast<size_t>(layer.expert_used);
                    const std::vector<int32_t> order =
                        moe_topk_order(row, layer.router_bias_host, layer.experts,
                                       static_cast<int64_t>(used));
                    float weight_sum = 1.0f;
                    if (spec_.moe_norm_weights) {
                        weight_sum = 0.0f;
                        for (size_t index = 0; index < used; ++index) {
                            weight_sum += row[order[index]];
                        }
                        if (weight_sum <= 0.0f) weight_sum = 1.0f;
                    }
                    for (size_t index = 0; index < used; ++index) {
                        const int32_t expert = order[index];
                        tokens_by_expert[static_cast<size_t>(expert)].push_back(
                            static_cast<int32_t>(token));
                        weights_by_expert[static_cast<size_t>(expert)].push_back(
                            row[expert] / weight_sum);
                    }
                }
                auto expert_stride = [](const Tensor & tensor) -> int64_t {
                    const int64_t block_bytes = tensor.type == "Q6_K"   ? 210
                                                : tensor.type == "Q4_K" ? 144
                                                : tensor.type == "Q3_K" ? 110
                                                : tensor.type == "Q2_K" ? 84
                                                                        : 0;
                    if (block_bytes == 0) {
                        throw UnsupportedOperationError("MoE expert type " + tensor.type +
                                                        " is not supported");
                    }
                    return tensor.rows * (tensor.cols / 256) * block_bytes;
                };
                const int64_t gate_block = expert_stride(layer.gate_exps);
                const int64_t up_block = expert_stride(layer.up_exps);
                const int64_t down_block = expert_stride(layer.down_exps);
                auto expert_tokens_kernel = [this](const Tensor & tensor) {
                    if (tensor.type == "Q4_K") {
                        return std::string("matvec_q4k_expert_tokens");
                    }
                    if (tensor.type == "Q6_K") {
                        return std::string("matvec_q6k_expert_tokens");
                    }
                    if (tensor.type == "Q3_K") {
                        return std::string("matvec_q3k_expert_tokens_t4");
                    }
                    if (tensor.type == "Q2_K") {
                        if (!moe_sg8_) {
                            throw UnsupportedOperationError(
                                "Q2_K experts require an eight-lane subgroup device");
                        }
                        return std::string("matvec_q2k_expert_tokens_t4");
                    }
                    throw UnsupportedOperationError("MoE expert type " + tensor.type +
                                                    " is not supported");
                };
                const std::string gate_kernel = expert_tokens_kernel(layer.gate_exps);
                const std::string up_kernel = expert_tokens_kernel(layer.up_exps);
                const std::string down_kernel = expert_tokens_kernel(layer.down_exps);
                const char * grouped_env =
                    std::getenv("GENESYS_OPENCL_MOE_GROUPED");
                const bool grouped_allowed =
                    !(grouped_env != nullptr && grouped_env[0] == '0');
                const bool grouped_prefill =
                    grouped_allowed && !moe_intel_ && layer.expert_used <= 8 &&
                    count >= 3 && spec_.expert_count > 0 &&
                    layer.gate_exps.type == "Q4_K" &&
                    layer.up_exps.type == "Q4_K" &&
                    (layer.down_exps.type == "Q4_K" ||
                     layer.down_exps.type == "Q6_K");
                const char * t8_env = std::getenv("GENESYS_OPENCL_MOE_T8");
                const char * split_env =
                    std::getenv("GENESYS_OPENCL_MOE_T8_SPLIT");
                const bool use_t8 = grouped_prefill && t8_env != nullptr &&
                                    t8_env[0] == '1';
                const bool use_t8_split = grouped_prefill &&
                                          split_env != nullptr &&
                                          split_env[0] == '1';
                const bool build_t8 = use_t8 || use_t8_split;
                bool grouped_done = false;
                if (grouped_prefill) {
                    const int64_t topk = layer.expert_used;
                    const int64_t total = count * topk;
                    const size_t capacity =
                        static_cast<size_t>(max_batch_) * 8;
                    if (total > 0 && static_cast<size_t>(total) <= capacity) {
                        std::vector<int32_t> route_tokens(
                            static_cast<size_t>(total), 0);
                        std::vector<float> route_weights(
                            static_cast<size_t>(total), 0.0f);
                        std::vector<int32_t> expert_offsets(
                            static_cast<size_t>(layer.experts) + 1, 0);
                        std::vector<int32_t> token_slots(
                            static_cast<size_t>(total), 0);
                        std::vector<float> token_weights(
                            static_cast<size_t>(total), 0.0f);
                        std::vector<int32_t> token_cursor(
                            static_cast<size_t>(count), 0);
                        std::vector<int32_t> block_experts;
                        std::vector<int32_t> block_offsets;
                        std::vector<int32_t> t8_block_experts;
                        std::vector<int32_t> t8_block_offsets;
                        int64_t cursor = 0;
                        for (int64_t expert = 0; expert < layer.experts; ++expert) {
                            expert_offsets[static_cast<size_t>(expert)] =
                                static_cast<int32_t>(cursor);
                            const auto & token_list =
                                tokens_by_expert[static_cast<size_t>(expert)];
                            const auto & weight_list =
                                weights_by_expert[static_cast<size_t>(expert)];
                            for (int64_t base_slot = 0;
                                 base_slot < static_cast<int64_t>(token_list.size());
                                 base_slot += 4) {
                                block_experts.push_back(static_cast<int32_t>(expert));
                                block_offsets.push_back(static_cast<int32_t>(base_slot));
                            }
                            if (build_t8) {
                                for (int64_t base_slot = 0;
                                     base_slot < static_cast<int64_t>(token_list.size());
                                     base_slot += 8) {
                                    t8_block_experts.push_back(
                                        static_cast<int32_t>(expert));
                                    t8_block_offsets.push_back(
                                        static_cast<int32_t>(base_slot));
                                }
                            }
                            for (size_t index = 0; index < token_list.size(); ++index) {
                                const int32_t token = token_list[index];
                                route_tokens[static_cast<size_t>(cursor)] = token;
                                route_weights[static_cast<size_t>(cursor)] =
                                    weight_list[index];
                                const int64_t position =
                                    int64_t(token) * topk +
                                    token_cursor[static_cast<size_t>(token)]++;
                                if (position >= 0 && position < total) {
                                    token_slots[static_cast<size_t>(position)] =
                                        static_cast<int32_t>(cursor);
                                    token_weights[static_cast<size_t>(position)] =
                                        weight_list[index];
                                }
                                ++cursor;
                            }
                        }
                        expert_offsets[static_cast<size_t>(layer.experts)] =
                            static_cast<int32_t>(cursor);
                        const size_t num_blocks = block_experts.size();
                        if (num_blocks > 0 && cursor == total) {
                            runtime_.write_buffer(
                                moe_route_tokens_.buffer, route_tokens.data(),
                                route_tokens.size() * sizeof(int32_t));
                            runtime_.write_buffer(
                                moe_route_weights_.buffer, route_weights.data(),
                                route_weights.size() * sizeof(float));
                            runtime_.write_buffer(
                                moe_expert_offsets_.buffer, expert_offsets.data(),
                                expert_offsets.size() * sizeof(int32_t));
                            runtime_.write_buffer(
                                moe_block_experts_.buffer, block_experts.data(),
                                block_experts.size() * sizeof(int32_t));
                            runtime_.write_buffer(
                                moe_block_offsets_.buffer, block_offsets.data(),
                                block_offsets.size() * sizeof(int32_t));
                            if (build_t8) {
                                runtime_.write_buffer(
                                    moe_t8_block_experts_.buffer,
                                    t8_block_experts.data(),
                                    t8_block_experts.size() * sizeof(int32_t));
                                runtime_.write_buffer(
                                    moe_t8_block_offsets_.buffer,
                                    t8_block_offsets.data(),
                                    t8_block_offsets.size() * sizeof(int32_t));
                            }
                            runtime_.write_buffer(
                                moe_token_slots_.buffer, token_slots.data(),
                                token_slots.size() * sizeof(int32_t));
                            runtime_.write_buffer(
                                moe_token_weights_.buffer, token_weights.data(),
                                token_weights.size() * sizeof(float));
                            if (use_t8_split) {
                                auto projection = [&](void * weights, void * output,
                                                      int64_t stride) {
                                    run("moe_grouped_tokens_q4k_t8",
                                        {static_cast<size_t>(
                                             layer.gate_exps.rows * 8),
                                         t8_block_experts.size()},
                                        {8, 1},
                                        {KernelArg::buffer_arg(weights),
                                         KernelArg::buffer_arg(norm_.buffer),
                                         KernelArg::buffer_arg(output),
                                         KernelArg::int_arg(static_cast<int32_t>(
                                             layer.gate_exps.cols)),
                                         KernelArg::buffer_arg(
                                             moe_route_tokens_.buffer),
                                         KernelArg::buffer_arg(
                                             moe_expert_offsets_.buffer),
                                         KernelArg::buffer_arg(
                                             moe_t8_block_experts_.buffer),
                                         KernelArg::buffer_arg(
                                             moe_t8_block_offsets_.buffer),
                                         KernelArg::int_arg(static_cast<int32_t>(
                                             stride)),
                                         KernelArg::int_arg(static_cast<int32_t>(
                                             n_embd))});
                                };
                                projection(layer.gate_exps.buffer,
                                           moe_grouped_gate_.buffer, gate_block);
                                projection(layer.up_exps.buffer,
                                           moe_grouped_up_.buffer, up_block);
                                const size_t activation_count =
                                    static_cast<size_t>(total) *
                                    static_cast<size_t>(moe_ff);
                                run(moe_activation,
                                    {activation_count},
                                    {KernelArg::buffer_arg(moe_grouped_gate_.buffer),
                                     KernelArg::buffer_arg(moe_grouped_up_.buffer),
                                     KernelArg::buffer_arg(moe_grouped_act_.buffer),
                                     KernelArg::int_arg(static_cast<int32_t>(
                                         activation_count))});
                            } else {
                                run(use_t8 ? "moe_grouped_gate_up_act_q4k_t8"
                                           : "moe_grouped_gate_up_act_q4k",
                                    {static_cast<size_t>(
                                         layer.gate_exps.rows * 8),
                                     use_t8 ? t8_block_experts.size() : num_blocks},
                                    {8, 1},
                                    {KernelArg::buffer_arg(layer.gate_exps.buffer),
                                     KernelArg::buffer_arg(layer.up_exps.buffer),
                                     KernelArg::buffer_arg(norm_.buffer),
                                     KernelArg::buffer_arg(moe_grouped_act_.buffer),
                                     KernelArg::int_arg(static_cast<int32_t>(
                                         layer.gate_exps.cols)),
                                     KernelArg::buffer_arg(moe_route_tokens_.buffer),
                                     KernelArg::buffer_arg(moe_expert_offsets_.buffer),
                                     KernelArg::buffer_arg(
                                         use_t8 ? moe_t8_block_experts_.buffer
                                                : moe_block_experts_.buffer),
                                     KernelArg::buffer_arg(
                                         use_t8 ? moe_t8_block_offsets_.buffer
                                                : moe_block_offsets_.buffer),
                                     KernelArg::int_arg(static_cast<int32_t>(
                                         gate_block)),
                                     KernelArg::int_arg(static_cast<int32_t>(
                                         up_block)),
                                     KernelArg::int_arg(static_cast<int32_t>(n_embd)),
                                     KernelArg::int_arg(spec_.moe_relu ? 1 : 0)});
                            }
                            const std::string grouped_down =
                                layer.down_exps.type == "Q6_K"
                                    ? "moe_grouped_down_q6k"
                                    : "moe_grouped_down_q4k";
                            run(grouped_down,
                                {static_cast<size_t>(layer.down_exps.rows * 8),
                                 num_blocks},
                                {8, 1},
                                {KernelArg::buffer_arg(layer.down_exps.buffer),
                                 KernelArg::buffer_arg(moe_grouped_act_.buffer),
                                 KernelArg::buffer_arg(moe_grouped_partial_.buffer),
                                 KernelArg::int_arg(static_cast<int32_t>(
                                     layer.down_exps.cols)),
                                 KernelArg::buffer_arg(moe_expert_offsets_.buffer),
                                 KernelArg::buffer_arg(moe_block_experts_.buffer),
                                 KernelArg::buffer_arg(moe_block_offsets_.buffer),
                                 KernelArg::int_arg(static_cast<int32_t>(down_block)),
                                 KernelArg::int_arg(static_cast<int32_t>(moe_ff))});
                            run("moe_grouped_reduce_f32",
                                {static_cast<size_t>(n_embd),
                                 static_cast<size_t>(count)},
                                {},
                                {KernelArg::buffer_arg(moe_out_.buffer),
                                 KernelArg::buffer_arg(moe_grouped_partial_.buffer),
                                 KernelArg::buffer_arg(moe_token_slots_.buffer),
                                 KernelArg::buffer_arg(moe_token_weights_.buffer),
                                 KernelArg::int_arg(static_cast<int32_t>(topk)),
                                 KernelArg::int_arg(static_cast<int32_t>(n_embd))});
                            grouped_done = true;
                        } else {
                            // The grouped route could not be built; use the
                            // per-expert fallback below.
                        }
                    }
                }
                    if (!grouped_done) {
                run("zero_f32", {static_cast<size_t>(count * n_embd)},
                    {KernelArg::buffer_arg(moe_out_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
                std::vector<int32_t> route_ids;
                std::vector<float> route_weights;
                if (!moe_intel_) {
                    const size_t stride = static_cast<size_t>(max_batch_);
                    route_ids.assign(static_cast<size_t>(layer.experts) * stride, 0);
                    route_weights.assign(static_cast<size_t>(layer.experts) * stride,
                                         0.0f);
                    for (int64_t expert = 0; expert < layer.experts; ++expert) {
                        const auto & token_list =
                            tokens_by_expert[static_cast<size_t>(expert)];
                        const auto & weight_list =
                            weights_by_expert[static_cast<size_t>(expert)];
                        const size_t base = static_cast<size_t>(expert) * stride;
                        std::copy(token_list.begin(), token_list.end(),
                                  route_ids.begin() + static_cast<std::ptrdiff_t>(base));
                        std::copy(weight_list.begin(), weight_list.end(),
                                  route_weights.begin() +
                                      static_cast<std::ptrdiff_t>(base));
                    }
                    runtime_.write_buffer(route_ids_.buffer, route_ids.data(),
                                          route_ids.size() * sizeof(int32_t));
                    runtime_.write_buffer(route_weights_.buffer, route_weights.data(),
                                          route_weights.size() * sizeof(float));
                }
                for (int64_t expert = 0; expert < layer.experts; ++expert) {
                    const auto & token_list = tokens_by_expert[static_cast<size_t>(expert)];
                    const auto & weight_list = weights_by_expert[static_cast<size_t>(expert)];
                    const int64_t n = static_cast<int64_t>(token_list.size());
                    if (n <= 0) continue;
                    if (moe_intel_ && (layer.gate_exps.type == "Q3_K" ||
                                       layer.up_exps.type == "Q3_K" ||
                                       layer.down_exps.type == "Q3_K" ||
                                       layer.gate_exps.type == "Q2_K" ||
                                       layer.up_exps.type == "Q2_K" ||
                                       layer.down_exps.type == "Q2_K")) {
                        throw UnsupportedOperationError(
                            "--moe-intel does not support Q2_K/Q3_K expert tensors");
                    }
                    if (moe_intel_) {
                        const std::string gate_intel = layer.gate_exps.type == "Q4_K"
                                                           ? "matvec_q4k_expert_intel"
                                                           : "matvec_q6k_expert_intel";
                        const std::string up_intel = layer.up_exps.type == "Q4_K"
                                                         ? "matvec_q4k_expert_intel"
                                                         : "matvec_q6k_expert_intel";
                        const std::string down_intel = layer.down_exps.type == "Q4_K"
                                                           ? "matvec_q4k_expert_intel"
                                                           : "matvec_q6k_expert_intel";
                        for (int64_t slot = 0; slot < n; ++slot) {
                            const int32_t token = token_list[static_cast<size_t>(slot)];
                            const float token_weight = weight_list[static_cast<size_t>(slot)];
                            const int32_t x_offset = token * static_cast<int32_t>(n_embd);
                            run(gate_intel,
                                {static_cast<size_t>(((layer.gate_exps.rows + 3) / 4) * 16)},
                                {16},
                                {KernelArg::buffer_arg(layer.gate_exps.buffer),
                                 KernelArg::buffer_arg(norm_.buffer),
                                 KernelArg::buffer_arg(gate_.buffer),
                                 KernelArg::int_arg(static_cast<int32_t>(layer.gate_exps.cols)),
                                 KernelArg::int_arg(static_cast<int32_t>(expert * gate_block)),
                                 KernelArg::int_arg(x_offset),
                                 KernelArg::int_arg(static_cast<int32_t>(layer.gate_exps.rows))});
                            run(up_intel,
                                {static_cast<size_t>(((layer.up_exps.rows + 3) / 4) * 16)},
                                {16},
                                {KernelArg::buffer_arg(layer.up_exps.buffer),
                                 KernelArg::buffer_arg(norm_.buffer),
                                 KernelArg::buffer_arg(up_.buffer),
                                 KernelArg::int_arg(static_cast<int32_t>(layer.up_exps.cols)),
                                 KernelArg::int_arg(static_cast<int32_t>(expert * up_block)),
                                 KernelArg::int_arg(x_offset),
                                 KernelArg::int_arg(static_cast<int32_t>(layer.up_exps.rows))});
                            run(moe_activation, {static_cast<size_t>(moe_ff)},
                                {KernelArg::buffer_arg(gate_.buffer),
                                 KernelArg::buffer_arg(up_.buffer),
                                 KernelArg::buffer_arg(activated_.buffer),
                                 KernelArg::int_arg(static_cast<int32_t>(moe_ff))});
                            run(down_intel,
                                {static_cast<size_t>(((layer.down_exps.rows + 1) / 2) * 32)},
                                {32},
                                {KernelArg::buffer_arg(layer.down_exps.buffer),
                                 KernelArg::buffer_arg(activated_.buffer),
                                 KernelArg::buffer_arg(projected_.buffer),
                                 KernelArg::int_arg(static_cast<int32_t>(layer.down_exps.cols)),
                                 KernelArg::int_arg(static_cast<int32_t>(expert * down_block)),
                                 KernelArg::int_arg(0),
                                 KernelArg::int_arg(static_cast<int32_t>(layer.down_exps.rows))});
                            runtime_.write_buffer(expert_ids_.buffer, &token, sizeof(token));
                            runtime_.write_buffer(expert_weights_.buffer, &token_weight,
                                                  sizeof(token_weight));
                            run("moe_scatter_weighted_f32",
                                {static_cast<size_t>(n_embd), 1},
                                {KernelArg::buffer_arg(moe_out_.buffer),
                                 KernelArg::buffer_arg(projected_.buffer),
                                 KernelArg::buffer_arg(expert_weights_.buffer),
                                 KernelArg::buffer_arg(expert_ids_.buffer),
                                 KernelArg::int_arg(1),
                                 KernelArg::int_arg(static_cast<int32_t>(n_embd))});
                        }
                    } else {
                    const size_t routing_base =
                        static_cast<size_t>(expert) * static_cast<size_t>(max_batch_);
                    void * ids_view = runtime_.create_sub_buffer(
                        route_ids_.buffer, routing_base * sizeof(int32_t),
                        static_cast<size_t>(n) * sizeof(int32_t));
                    void * weights_view = runtime_.create_sub_buffer(
                        route_weights_.buffer, routing_base * sizeof(float),
                        static_cast<size_t>(n) * sizeof(float));
                    auto launch_expert_tokens = [&](const std::string & base,
                                                    const Tensor & weights,
                                                    void * input, void * output,
                                                    int64_t weight_block, int64_t x_stride,
                                                    int32_t x_by_token) {
                        std::vector<KernelArg> args = {
                            KernelArg::buffer_arg(weights.buffer),
                            KernelArg::buffer_arg(input),
                            KernelArg::buffer_arg(output),
                            KernelArg::int_arg(static_cast<int32_t>(weights.cols)),
                            KernelArg::int_arg(static_cast<int32_t>(expert * weight_block)),
                            KernelArg::buffer_arg(ids_view),
                            KernelArg::int_arg(static_cast<int32_t>(x_stride)),
                            KernelArg::int_arg(x_by_token)};
                        if (weights.type == "Q3_K") {
                            args.push_back(KernelArg::int_arg(static_cast<int32_t>(n)));
                            if (moe_sg8_) {
                                const char * shared_env = std::getenv("IH_Q3K_SHARED");
                                const bool use_shared =
                                    shared_env == nullptr || std::atoi(shared_env) != 0;
                                const char * kernel =
                                    use_shared
                                        ? "matvec_q3k_expert_tokens_t4_sg8_shared"
                                        : "matvec_q3k_expert_tokens_t4_sg8";
                                run(kernel,
                                    {static_cast<size_t>(weights.rows * 8),
                                     static_cast<size_t>((n + 3) / 4)},
                                    {8, 1}, args);
                            } else {
                                run("matvec_q3k_expert_tokens_t4",
                                    {static_cast<size_t>(weights.rows),
                                     static_cast<size_t>((n + 3) / 4)},
                                    args);
                            }
                            return;
                        }
                        if (weights.type == "Q2_K") {
                            args.push_back(KernelArg::int_arg(static_cast<int32_t>(n)));
                            run("matvec_q2k_expert_tokens_t4_sg8",
                                {static_cast<size_t>(weights.rows * 8),
                                 static_cast<size_t>((n + 3) / 4)},
                                {8, 1}, args);
                            return;
                        }
                        if (!moe_sg8_) {
                            // Eight lanes per row, up to eight tokens per
                            // workgroup column; the weight block is decoded
                            // once and reused across the token tile.
                            args.push_back(
                                KernelArg::int_arg(static_cast<int32_t>(n)));
                            run(base + "_multi",
                                {static_cast<size_t>(weights.rows * 8),
                                 static_cast<size_t>((n + 7) / 8)},
                                {8, 1}, args);
                            return;
                        }
                        const int reuse = moe_reuse_ >= 8 ? 8 : (moe_reuse_ >= 4 ? 4 : 1);
                        const std::string suffix =
                            reuse == 8 ? "_t8" : (reuse == 4 ? "_t4" : "");
                        std::vector<size_t> global{
                            static_cast<size_t>(weights.rows * 8),
                            static_cast<size_t>((n + reuse - 1) / reuse)};
                        if (reuse > 1) {
                            args.push_back(KernelArg::int_arg(static_cast<int32_t>(n)));
                        }
                        run(base + suffix, global, {8, 1}, args);
                    };
                    launch_expert_tokens(gate_kernel, layer.gate_exps, norm_.buffer,
                                         expert_gate_.buffer, gate_block, n_embd, 1);
                    launch_expert_tokens(up_kernel, layer.up_exps, norm_.buffer,
                                         expert_up_.buffer, up_block, n_embd, 1);
                    run(moe_activation, {static_cast<size_t>(n * moe_ff)},
                        {KernelArg::buffer_arg(expert_gate_.buffer),
                         KernelArg::buffer_arg(expert_up_.buffer),
                         KernelArg::buffer_arg(expert_act_.buffer),
                         KernelArg::int_arg(static_cast<int32_t>(n * moe_ff))});
                    launch_expert_tokens(down_kernel, layer.down_exps, expert_act_.buffer,
                                         expert_down_.buffer, down_block, moe_ff, 0);
                    run("moe_scatter_weighted_f32",
                        {static_cast<size_t>(n_embd), static_cast<size_t>(n)},
                        {KernelArg::buffer_arg(moe_out_.buffer),
                         KernelArg::buffer_arg(expert_down_.buffer),
                         KernelArg::buffer_arg(weights_view),
                         KernelArg::buffer_arg(ids_view),
                         KernelArg::int_arg(static_cast<int32_t>(n)),
                         KernelArg::int_arg(static_cast<int32_t>(n_embd))});
                    runtime_.release_buffer(ids_view);
                    runtime_.release_buffer(weights_view);
                    }
                }
                }
                if (spec_.residual_scale != 1.0) {
                    run("scale_f32", {static_cast<size_t>(count * n_embd)},
                        {KernelArg::buffer_arg(moe_out_.buffer),
                         KernelArg::float_arg(static_cast<float>(spec_.residual_scale)),
                         KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
                }
            }
            ffn_out = moe_out_.buffer;
        } else {
            if (gemma3) {
                run_matmul(layer.gate, norm_.buffer, gate_.buffer, count);
                run_matmul(layer.up, norm_.buffer, up_.buffer, count);
                run("gelu_mul_f32", {static_cast<size_t>(count * n_ff)},
                    {KernelArg::buffer_arg(gate_.buffer), KernelArg::buffer_arg(up_.buffer),
                     KernelArg::buffer_arg(activated_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(count * n_ff))});
            } else if (!run_swiglu(layer.gate, layer.up, norm_.buffer, activated_.buffer, count)) {
                run_matmul(layer.gate, norm_.buffer, gate_.buffer, count);
                run_matmul(layer.up, norm_.buffer, up_.buffer, count);
                run("silu_mul_f32", {static_cast<size_t>(count * n_ff)},
                    {KernelArg::buffer_arg(gate_.buffer), KernelArg::buffer_arg(up_.buffer),
                     KernelArg::buffer_arg(activated_.buffer),
                     KernelArg::int_arg(static_cast<int32_t>(count * n_ff))});
            }
            run_matmul(layer.down, activated_.buffer, projected_.buffer, count);
        }
        const Tensor & next_norm =
            layer_index + 1 < spec_.block_count
                ? layers_[static_cast<size_t>(layer_index + 1)].attn_norm
                : output_norm_;
        if (gemma3) {
            if (layer.post_ffw_norm.buffer != nullptr) {
                run("rmsnorm_f32", {static_cast<size_t>(count)},
                    {KernelArg::buffer_arg(ffn_out),
                     KernelArg::buffer_arg(layer.post_ffw_norm.buffer),
                     KernelArg::buffer_arg(ffn_out),
                     KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                     KernelArg::int_arg(static_cast<int32_t>(n_embd))});
            }
            run("add_f32", {static_cast<size_t>(count * n_embd)},
                {KernelArg::buffer_arg(x_.buffer), KernelArg::buffer_arg(ffn_out),
                 KernelArg::buffer_arg(x_.buffer),
                 KernelArg::int_arg(static_cast<int32_t>(count * n_embd))});
            run("rmsnorm_f32", {static_cast<size_t>(count)},
                {KernelArg::buffer_arg(x_.buffer),
                 KernelArg::buffer_arg(next_norm.buffer),
                 KernelArg::buffer_arg(norm_.buffer),
                 KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                 KernelArg::int_arg(static_cast<int32_t>(n_embd))});
        } else if (small_opt_) {
            run("add_rmsnorm_f32_wg",
                {static_cast<size_t>(count * 128)}, {128},
                {KernelArg::buffer_arg(x_.buffer), KernelArg::buffer_arg(ffn_out),
                 KernelArg::buffer_arg(next_norm.buffer), KernelArg::buffer_arg(x_.buffer),
                 KernelArg::buffer_arg(norm_.buffer),
                 KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                 KernelArg::int_arg(static_cast<int32_t>(n_embd))});
        } else {
            run("add_rmsnorm_f32", {static_cast<size_t>(count)},
                {KernelArg::buffer_arg(x_.buffer), KernelArg::buffer_arg(ffn_out),
                 KernelArg::buffer_arg(next_norm.buffer), KernelArg::buffer_arg(x_.buffer),
                 KernelArg::buffer_arg(norm_.buffer),
                 KernelArg::float_arg(static_cast<float>(spec_.rms_epsilon)),
                 KernelArg::int_arg(static_cast<int32_t>(n_embd))});
        }
        if (!hidden_dump_prefix_.empty()) {
            std::ostringstream stage;
            stage << "layer" << std::setw(2) << std::setfill('0') << layer_index;
            dump_hidden(stage.str(), count);
        }
    }

    if (!capture_layers_.empty() && !batch_.active) {
        const int64_t final_layer = spec_.layer_offset + spec_.block_count;
        if (std::find(capture_layers_.begin(), capture_layers_.end(), final_layer) !=
            capture_layers_.end()) {
            std::vector<float> hidden(static_cast<size_t>(count * n_embd));
            runtime_.read_buffer(x_.buffer, hidden.data(),
                                 hidden.size() * sizeof(float));
            captured_layers_.emplace_back(final_layer, std::move(hidden));
        }
    }

    if (output_hidden_) {
        std::vector<float> hidden(static_cast<size_t>(count * n_embd));
        runtime_.read_buffer(x_.buffer, hidden.data(), hidden.size() * sizeof(float));
        advance_positions(start, count);
        return hidden;
    }
    if (rows == LogitRows::none) {
        advance_positions(start, count);
        return {};
    }
    const int64_t output_rows = rows == LogitRows::last ? 1 : count;
    run_matmul(output_weight_, norm_.buffer, logits_.buffer, output_rows,
               static_cast<int32_t>(count - output_rows));
    if (spec_.logit_scale != 0.0 && spec_.logit_scale != 1.0) {
        run("scale_f32", {static_cast<size_t>(output_rows * vocab)},
            {KernelArg::buffer_arg(logits_.buffer),
             KernelArg::float_arg(static_cast<float>(spec_.logit_scale)),
             KernelArg::int_arg(static_cast<int32_t>(output_rows * vocab))});
    }
    if (spec_.final_logit_softcapping > 0.0) {
        run("softcap_f32", {static_cast<size_t>(output_rows * vocab)},
            {KernelArg::buffer_arg(logits_.buffer),
             KernelArg::float_arg(static_cast<float>(spec_.final_logit_softcapping)),
             KernelArg::int_arg(static_cast<int32_t>(output_rows * vocab))});
    }

    if (greedy_token) {
        read_greedy(greedy_token, static_cast<size_t>(output_rows));
        advance_positions(start, count);
        return {};
    }
    std::vector<float> logits(static_cast<size_t>(output_rows * vocab));
    runtime_.read_buffer(logits_.buffer, logits.data(), logits.size() * sizeof(float));
    advance_positions(start, count);
    return logits;
}

std::vector<float> OpenCLModel::forward_embedding_hidden(
    const std::vector<int32_t> & tokens) {
    output_hidden_ = true;
    try {
        std::vector<float> hidden = forward(tokens, 0, LogitRows::none);
        output_hidden_ = false;
        return hidden;
    } catch (...) {
        output_hidden_ = false;
        throw;
    }
}

std::vector<float> OpenCLModel::forward_layer_hiddens(
    const std::vector<int32_t> & tokens, const std::vector<int64_t> & layers) {
    std::vector<float> hiddens;
    const auto logits = forward_capture(tokens, 0, layers, LogitRows::none, &hiddens);
    (void)logits;
    return hiddens;
}

std::vector<float> OpenCLModel::forward_capture(
    const std::vector<int32_t> & tokens, int64_t start,
    const std::vector<int64_t> & layers, LogitRows rows,
    std::vector<float> * hiddens) {
    hiddens->clear();
    if (layers.empty()) return forward(tokens, start, rows);
    capture_layers_ = layers;
    captured_layers_.clear();
    std::vector<float> logits;
    try {
        logits = forward(tokens, start, rows);
    } catch (...) {
        capture_layers_.clear();
        captured_layers_.clear();
        throw;
    }
    capture_layers_.clear();
    const int64_t n_embd = spec_.embedding_length;
    const int64_t count = static_cast<int64_t>(tokens.size());
    hiddens->reserve(layers.size() * static_cast<size_t>(count * n_embd));
    for (const int64_t layer : layers) {
        auto found = std::find_if(
            captured_layers_.begin(), captured_layers_.end(),
            [layer](const auto &entry) { return entry.first == layer; });
        if (found == captured_layers_.end()) {
            throw UnsupportedOperationError("layer " + std::to_string(layer) +
                                            " was not produced by the OpenCL forward pass");
        }
        hiddens->insert(hiddens->end(), found->second.begin(), found->second.end());
    }
    captured_layers_.clear();
    return logits;
}

std::vector<float> OpenCLModel::forward_hidden(const std::vector<int32_t> & tokens,
                                               int64_t start_pos) {
    if (!prefix_only_) {
        throw UnsupportedOperationError(
            "forward_hidden requires an OpenCL model constructed with prefix_only=true");
    }
    output_hidden_ = true;
    try {
        std::vector<float> hidden = forward(tokens, start_pos, LogitRows::none);
        output_hidden_ = false;
        return hidden;
    } catch (...) {
        output_hidden_ = false;
        throw;
    }
}

GenerationResult OpenCLModel::generate(const std::vector<int32_t> & prompt_tokens,
                                       int64_t max_new_tokens,
                                       const std::vector<int32_t> & stop_ids,
                                       bool keep_prompt_logits, bool last_logits,
                                       bool gpu_greedy, const SamplerParams & sampler,
                                       const std::vector<std::string> & stop_strings,
                                       const std::function<std::string(int32_t)> & token_text,
                                       bool logprobs, int64_t top_logprobs,
                                       const std::function<void(std::vector<float> &, const std::vector<int32_t> &)> &
                                           logits_filter,
                                       const std::function<std::string(const std::vector<int32_t> &)> &
                                           stop_condition) {
    if (gpu_greedy && keep_prompt_logits) {
        throw PlanError("GPU greedy mode returns token IDs only");
    }

    GenerationConfig config;
    config.context_length = context_length_;
    config.vocab_size = spec_.vocab_size;
    config.max_batch = max_batch_;
    config.tokenwise_prefill = spec_.expert_count > 0;
    config.tokenwise_prefill_limit = 8;
    config.prompt_logits_over_batch = false;
    config.use_greedy_token = gpu_greedy;
    config.emit_stop_token = true;
    config.token_text = token_text;
    config.reseed_per_request = true;

    GenerationSession session(
        config,
        [this](const std::vector<int32_t> & tokens, int64_t start, ih::LogitRows rows,
               int32_t * greedy_token) {
            const OpenCLModel::LogitRows gpu_rows =
                rows == ih::LogitRows::all
                    ? OpenCLModel::LogitRows::all
                    : (rows == ih::LogitRows::none ? OpenCLModel::LogitRows::none
                                                   : OpenCLModel::LogitRows::last);
            return forward(tokens, start, gpu_rows, greedy_token);
        });

    GenerationRequest request;
    request.prompt_tokens = prompt_tokens;
    request.max_new_tokens = max_new_tokens;
    request.stop_ids = stop_ids;
    request.stop_strings = stop_strings;
    request.sampler = sampler;
    request.logprobs = logprobs;
    request.top_logprobs = top_logprobs;
    request.logits_filter = logits_filter;
    request.stop_condition = stop_condition;
    request.keep_prompt_logits = keep_prompt_logits;
    request.prompt_rows =
        (gpu_greedy || last_logits) ? ih::LogitRows::last : ih::LogitRows::all;
    request.include_logits = keep_prompt_logits;
    request.include_top_k = true;
    request.top_k = 8;
    request.hooks.prefill_start = [this](int64_t) {
        reset();
        marker("prefill_start");
    };
    request.hooks.prefill_end = [this](double) { marker("prefill_end"); };
    request.hooks.decode_forward_start = [this](int32_t token, int64_t) {
        marker("decode_start", token);
    };
    request.hooks.decode_forward_end = [this](int32_t token, int64_t, double) {
        marker("decode_end", token);
    };
    request.hooks.generation_end = [this](double, int64_t, const std::string &) {
        marker("generation_end");
    };

    marker("request_start");
    GenerationResult result = session.generate(request);
    result.kv_bytes = kv_bytes_;
    result.weights = Json::object();
    result.weights["dtype"] = "quantized_resident_on_device";
    result.weights["gguf_bytes"] = weights_bytes_;
    result.weights["layers"] = spec_.block_count;
    result.weights["output_tied"] = output_tied_;
    return result;
}

Json OpenCLModel::backend_json() const {
    Json out = Json::object();
    out["name"] = "opencl_gen9_reference";
    out["device"] = device().name;
    out["driver_version"] = device().driver_version;
    out["device_version"] = device().version;
    out["fp16"] = device().fp16;
    out["half_storage"] = device().half_storage;
    out["half_storage_forced"] = device().half_storage_forced;
    out["profiling"] = profiling_enabled();
    out["q6k_variant"] = tiled_q6k_ ? (q6k_vec_ ? "tiled_t8_vec" : "tiled_t8") : "baseline";
    out["q4k_variant"] = tiled_q4k_ ? (q4k_vec_ ? "tiled_t8_vec" : "tiled_t8") : "baseline";
    out["decode_variant"] = decode_sg_ ? "sg8" : (vec_decode_ ? "vec4" : "scalar");
    out["smollm3_fast"] = smollm3_fast_;
    out["packed_q6_bytes"] = packed_q6_bytes_;
    out["interleaved_q4_bytes"] = interleaved_q4_bytes_;
    out["expert_count"] = spec_.expert_count;
    out["expert_used_count"] = spec_.expert_used_count;
    out["moe"] = spec_.expert_count > 0 ? "granitemoe" : "off";
    out["moe_accum"] = moe_intel_ ? "intel_reference" : "vec";
    out["moe_tokens"] = moe_sg8_ ? moe_reuse_ : 1;
    out["moe_subgroup8"] = moe_sg8_;
    out["moe_fallback"] = !moe_sg8_;
    out["hybrid_moe"] = hybrid_moe_;
    out["het_cpu_expert_bytes"] = het_cpu_bytes_;
    out["het_pool"] = het_pool_;
    out["het_pool_threads"] = cpu_pool_ ? cpu_pool_->workers() : 0;
    out["fusion"] = fuse_ops_ ? "qkv+swiglu" : "off";
    out["fused_kv_write"] = fuse_kv_;
    out["weights_upload_seconds"] = runtime_.upload_seconds();
    out["weights_write_seconds"] = runtime_.write_seconds();
    out["kv_dtype"] = kv_type_name(kv_type_);
    out["swa_kv"] = swa_kv_;
    out["flash_attn"] = flash_attn_;
    out["paged"] = paged_;
    if (paged_) {
        out["kv_block_size"] = kv_block_size_;
        out["kv_sinks"] = kv_sinks_;
        out["kv_recent"] = kv_recent_;
    }
    out["stream_weights"] = stream_weights_;
    if (stream_weights_) {
        out["resident_layers"] = resident_layers_;
        out["streamed_source_bytes"] = streamed_source_bytes_;
    }
    out["memory_estimated_bytes"] = memory_estimated_bytes_;
    out["device_memory_bytes"] = device_memory_bytes_;
    out["gpu_greedy"] = greedy_candidates_ != nullptr;
    out["small_ops"] = small_opt_ ? "rmsnorm_wg+attention_fused" : "off";
    out["fused_qkv_dispatches"] = fused_qkv_dispatches_;
    out["fused_swiglu_dispatches"] = fused_swiglu_dispatches_;
    out["build_seconds"] = build_seconds_;
    out["build_log"] = build_log_;
    out["execution_verified"] = true;
    out["fallback"] = nullptr;
    out["weights"] = "quantized_resident_on_device";
    out["kernel_calls"] = kernel_calls();
    out["kernel_finishes"] = kernel_finishes();
    out["kernel_wall_seconds"] = kernel_wall_seconds_;
    out["kernel_device_seconds"] = kernel_device_seconds_;
    out["bytes_written"] = bytes_written();
    out["bytes_read"] = bytes_read();
    out["engine_version"] = IH_ENGINE_VERSION;
    out["build_type"] = IH_BUILD_TYPE;
    out["source_sha256"] = IH_SOURCE_HASH;
    out["binary_path"] = executable_path();
    out["binary_sha256"] = executable_sha256();
    out["build_timestamp"] = std::string(__DATE__) + " " + __TIME__;
    out["compiler"] = __VERSION__;
    out["host_cpu"] = host_cpu_name();
    out["kernel_release"] = kernel_release();
    out["device_vendor_id"] = static_cast<uint64_t>(device().vendor_id);
    out["device_compute_units"] = static_cast<uint64_t>(device().compute_units);
    out["device_max_clock_mhz"] = static_cast<uint64_t>(device().max_clock_mhz);
    out["device_global_memory_bytes"] = device().global_memory_bytes;
    out["device_local_memory_bytes"] = device().local_memory_bytes;
    out["device_subgroup_sizes"] = json_int_array(std::vector<int64_t>(
        device().subgroup_sizes.begin(), device().subgroup_sizes.end()));
    out["device_pci_bdf"] = device().pci_bdf ? Json(*device().pci_bdf) : Json(nullptr);
    out["device_render_node"] = device().render_node ? Json(*device().render_node)
                                                      : Json(nullptr);
    return out;
}

} // namespace ih
