#include "plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>

#include <unistd.h>

#include "errors.hpp"
#include "sha256.hpp"
#include "util.hpp"

namespace ih {
namespace {

const std::vector<std::string> kOperators = {
    "embedding",       "rms_norm",       "matvec_qkv",          "rope",
    "kv_write",        "causal_attention", "matvec_attn_output", "residual_add",
    "rms_norm",        "matvec_ffn_gate_up", "silu_mul",        "matvec_ffn_down",
    "residual_add",    "rms_norm_final", "logits"};

const std::vector<std::string> kSupportedTensorTypes = {
    "F32", "F16", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q5_0", "Q4_0", "Q8_0",
    "I8",  "I16", "I32",  "I64", "F64",  "BF16"};

int64_t validate_int(const std::string & name, int64_t value, int64_t minimum,
                     std::optional<int64_t> maximum) {
    if (value < minimum) {
        throw PlanError(name + " must be >= " + std::to_string(minimum) + ", got " +
                        std::to_string(value));
    }
    if (maximum && value > *maximum) {
        throw PlanError(name + " must be <= " + std::to_string(*maximum) + ", got " +
                        std::to_string(value));
    }
    return value;
}

uint64_t kv_bytes_per_token_for(const ArchitectureSpec & spec, KvType type) {
    uint64_t total = 0;
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const int64_t dim = spec.head_count_kv[static_cast<size_t>(layer)] * spec.key_length;
        total += 2ull * static_cast<uint64_t>(kv_dim_bytes(dim, type));
    }
    return total;
}

uint64_t kv_bytes_for_context(const ArchitectureSpec & spec, int64_t context, KvType type,
                              bool swa_aware) {
    uint64_t total = 0;
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const int64_t dim = spec.head_count_kv[static_cast<size_t>(layer)] * spec.key_length;
        int64_t capacity = context;
        if (swa_aware && spec.is_swa(layer) && spec.sliding_window > 0) {
            capacity = std::min<int64_t>(context, spec.sliding_window);
        }
        total += 2ull * static_cast<uint64_t>(capacity) *
                 static_cast<uint64_t>(kv_dim_bytes(dim, type));
    }
    return total;
}

uint64_t kv_bytes_for_spec(const ArchitectureSpec & spec, int64_t context, KvType type,
                           bool swa_aware, bool paged, int64_t block_size,
                           int64_t sinks, int64_t recent, bool opencl, int64_t batch) {
    if (!paged) {
        return kv_bytes_for_context(spec, context, type, swa_aware);
    }
    const int64_t block = std::max<int64_t>(1, block_size);
    uint64_t total = 0;
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const int64_t dim = spec.head_count_kv[static_cast<size_t>(layer)] * spec.key_length;
        int64_t capacity = context;
        if (swa_aware && spec.is_swa(layer) && spec.sliding_window > 0) {
            capacity = std::min<int64_t>(context, spec.sliding_window);
        } else if (recent > 0) {
            const int64_t extra =
                opencl ? (std::max<int64_t>(1, batch) + block - 1) / block + 2 : 1;
            capacity = (((sinks + recent + block - 1) / block) + extra) * block;
        } else {
            capacity = ((context + block - 1) / block) * block;
        }
        total += 2ull * static_cast<uint64_t>(capacity) *
                 static_cast<uint64_t>(kv_dim_bytes(dim, type));
    }
    return total;
}

uint64_t activation_bytes(const ArchitectureSpec & spec, int64_t context_length) {
    const uint64_t batch =
        static_cast<uint64_t>(std::min<int64_t>(128, std::max<int64_t>(1, context_length)));
    return batch * static_cast<uint64_t>(spec.embedding_length + spec.feed_forward_length) *
           4ull * 4ull;
}

uint64_t logits_bytes(const ArchitectureSpec & spec, int64_t context_length, bool full_logits) {
    const uint64_t vocab = static_cast<uint64_t>(spec.vocab_size) * 4ull;
    return full_logits ? vocab * static_cast<uint64_t>(std::max<int64_t>(1, context_length))
                       : vocab;
}

uint64_t default_gpu_budget(uint64_t global_bytes) {
    if (const char * configured = std::getenv("IH_AUTO_GPU_BUDGET_MB");
        configured != nullptr && *configured != '\0') {
        try {
            const uint64_t megabytes = std::stoull(configured);
            if (megabytes > 0) return megabytes * 1024ull * 1024ull;
        } catch (...) {
            // Ignore malformed overrides and fall back to the conservative cap.
        }
    }
    const uint64_t ninety_percent = global_bytes / 10ull * 8ull;
    return std::min<uint64_t>(ninety_percent, 4ull * 1024ull * 1024ull * 1024ull);
}

} // namespace

uint64_t opencl_auto_gpu_budget(uint64_t global_bytes) {
    return default_gpu_budget(global_bytes);
}

uint64_t host_available_memory_bytes() {
    std::ifstream input("/proc/meminfo");
    std::string key;
    std::string unit;
    uint64_t value = 0;
    while (input >> key) {
        if (key == "MemAvailable:") {
            if (input >> value >> unit) return value * 1024ull;
            break;
        }
        std::string rest;
        std::getline(input, rest);
    }
    const long pages = ::sysconf(_SC_AVPHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
    return 0;
}

uint64_t estimate_weights_bytes(const GgufModel & model, bool quantized) {
    if (quantized) return model.tensor_bytes_total();
    uint64_t total = 0;
    for (const TensorInfo & tensor : model.tensors()) {
        total += tensor.n_elements() * 4ull;
    }
    return total;
}

uint64_t architecture_weights_bytes(const GgufModel & model,
                                    const ArchitectureSpec & spec) {
    uint64_t total = 0;
    auto add = [&](const std::string & name) {
        if (model.has_tensor(name)) total += model.tensor(name).nbytes;
    };
    add("token_embd.weight");
    add("output_norm.weight");
    add("token_embd_norm.weight");
    add("output.weight");
    add("rope_freqs.weight");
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

uint64_t streaming_weights_bytes(const GgufModel & model, const ArchitectureSpec & spec,
                                 int64_t resident_layers) {
    static const char * const kRoles[7] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"};
    uint64_t total = architecture_weights_bytes(
        model, slice_architecture(spec, 0, std::max<int64_t>(0, resident_layers)));
    std::array<uint64_t, 7> staging{};
    for (int64_t layer = resident_layers; layer < spec.block_count; ++layer) {
        const std::string prefix =
            "blk." + std::to_string(spec.layer_offset + layer) + ".";
        for (const TensorInfo & info : model.tensors()) {
            if (info.name.rfind(prefix, 0) != 0) continue;
            bool role = false;
            for (int index = 0; index < 7; ++index) {
                if (info.name == prefix + kRoles[index]) {
                    staging[static_cast<size_t>(index)] =
                        std::max(staging[static_cast<size_t>(index)], info.nbytes);
                    role = true;
                    break;
                }
            }
            if (!role) total += info.nbytes;
        }
    }
    for (uint64_t bytes : staging) total += bytes;
    return total;
}

ContextSelection select_context(const ArchitectureSpec & spec, uint64_t weights_bytes,
                                int64_t minimum_context, int64_t generation_tokens,
                                uint64_t available_bytes, KvType kv_type, bool full_logits,
                                uint64_t extra_per_token, bool swa_aware, bool paged,
                                int64_t kv_block_size, int64_t kv_sinks, int64_t kv_recent) {
    ContextSelection selection;
    selection.weights_bytes = weights_bytes;
    selection.available_bytes = available_bytes;
    selection.margin_bytes = 512ull * 1024ull * 1024ull;
    const int64_t minimum = std::max<int64_t>(1, minimum_context);
    const int64_t maximum = spec.context_length;
    if (minimum > maximum) {
        selection.reason = "minimum context " + std::to_string(minimum) +
                           " exceeds the model context " + std::to_string(maximum);
        return selection;
    }
    if (available_bytes == 0) {
        selection.reason = "available memory is unknown";
        return selection;
    }
    const uint64_t budget =
        available_bytes > selection.margin_bytes ? available_bytes - selection.margin_bytes
                                                 : available_bytes / 2ull;
    const int64_t step = maximum >= 4096 ? 256 : 64;
    int64_t candidate = maximum;
    while (candidate >= minimum) {
        uint64_t kv = 0;
        if (paged) {
            const int64_t block = std::max<int64_t>(1, kv_block_size);
            for (int64_t layer = 0; layer < spec.block_count; ++layer) {
                int64_t capacity = candidate;
                if (spec.is_swa(layer) && spec.sliding_window > 0) {
                    capacity = std::min<int64_t>(candidate, spec.sliding_window);
                } else if (kv_recent > 0) {
                    capacity = (((kv_sinks + kv_recent + block - 1) / block) + 1) * block;
                } else {
                    capacity = ((candidate + block - 1) / block) * block;
                }
                const int64_t dim =
                    spec.head_count_kv[static_cast<size_t>(layer)] * spec.key_length;
                kv += 2ull * static_cast<uint64_t>(capacity) *
                      static_cast<uint64_t>(kv_dim_bytes(dim, kv_type));
            }
        } else {
            kv = kv_bytes_for_context(spec, candidate, kv_type, swa_aware);
        }
        const uint64_t logits = logits_bytes(spec, candidate, full_logits);
        const uint64_t activations = activation_bytes(spec, candidate);
        const uint64_t extra = extra_per_token * static_cast<uint64_t>(candidate);
        const uint64_t total = weights_bytes + kv + logits + activations + extra;
        if (total <= budget) {
            selection.context_length = candidate;
            selection.kv_bytes = kv;
            selection.logits_bytes = logits;
            selection.activation_bytes = activations;
            selection.total_bytes = total;
            selection.reason = "context " + std::to_string(candidate) + " fits in " +
                               std::to_string(budget) + " bytes (requested minimum " +
                               std::to_string(minimum) + ", generation " +
                               std::to_string(generation_tokens) + ")";
            return selection;
        }
        candidate -= step;
    }
    uint64_t kv = 0;
    if (paged) {
        const int64_t block = std::max<int64_t>(1, kv_block_size);
        for (int64_t layer = 0; layer < spec.block_count; ++layer) {
            int64_t capacity = minimum;
            if (spec.is_swa(layer) && spec.sliding_window > 0) {
                capacity = std::min<int64_t>(minimum, spec.sliding_window);
            } else if (kv_recent > 0) {
                capacity = (((kv_sinks + kv_recent + block - 1) / block) + 1) * block;
            } else {
                capacity = ((minimum + block - 1) / block) * block;
            }
            const int64_t dim =
                spec.head_count_kv[static_cast<size_t>(layer)] * spec.key_length;
            kv += 2ull * static_cast<uint64_t>(capacity) *
                  static_cast<uint64_t>(kv_dim_bytes(dim, kv_type));
        }
    } else {
        kv = kv_bytes_for_context(spec, minimum, kv_type, swa_aware);
    }
    const uint64_t logits = logits_bytes(spec, minimum, full_logits);
    const uint64_t activations = activation_bytes(spec, minimum);
    selection.kv_bytes = kv;
    selection.logits_bytes = logits;
    selection.activation_bytes = activations;
    selection.total_bytes = weights_bytes + kv + logits + activations +
                            extra_per_token * static_cast<uint64_t>(minimum);
    selection.reason = "even the minimum context " + std::to_string(minimum) +
                       " needs " + std::to_string(selection.total_bytes) + " bytes, budget " +
                       std::to_string(budget) + "; use --cpu-quantized, a smaller " +
                       "context or a smaller model";
    return selection;
}

OpenCLMemoryEstimate estimate_opencl_memory(const GgufModel & model,
                                            const ArchitectureSpec & spec,
                                            int64_t context_length, KvType kv_type,
                                            int64_t max_batch, bool swa_aware,
                                            bool flash_attn, bool paged,
                                            int64_t kv_block_size, int64_t kv_sinks,
                                            int64_t kv_recent,
                                            uint64_t weights_bytes_override) {
    OpenCLMemoryEstimate estimate;
    estimate.weights_bytes = weights_bytes_override > 0 ? weights_bytes_override
                                                        : model.tensor_bytes_total();
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const int64_t dim =
            spec.head_count_kv[static_cast<size_t>(layer)] * spec.key_length;
        int64_t capacity = context_length;
        if (swa_aware && spec.is_swa(layer) && spec.sliding_window > 0) {
            capacity = std::min<int64_t>(context_length, spec.sliding_window);
        } else if (paged) {
            const int64_t block = std::max<int64_t>(1, kv_block_size);
            const int64_t chunk_blocks = (max_batch + block - 1) / block;
            capacity = kv_recent > 0
                           ? (((kv_sinks + kv_recent + block - 1) / block) +
                              chunk_blocks + 2) * block
                           : ((context_length + block - 1) / block) * block;
        }
        estimate.kv_bytes += 2ull * static_cast<uint64_t>(capacity) *
                             static_cast<uint64_t>(kv_dim_bytes(dim, kv_type));
    }
    const uint64_t batch =
        static_cast<uint64_t>(std::min<int64_t>(std::max<int64_t>(1, max_batch),
                                                std::max<int64_t>(1, context_length)));
    int64_t max_heads = 1;
    int64_t max_q_dim = 0;
    int64_t max_kv_dim = 0;
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        max_heads = std::max(max_heads, spec.head_count[static_cast<size_t>(layer)]);
        max_q_dim = std::max(max_q_dim, spec.head_count[static_cast<size_t>(layer)] *
                                            spec.key_length);
        max_kv_dim = std::max(max_kv_dim, spec.head_count_kv[static_cast<size_t>(layer)] *
                                              spec.value_length);
    }
    const uint64_t scores =
        flash_attn ? 0ull
                   : batch * static_cast<uint64_t>(max_heads) *
                         static_cast<uint64_t>(context_length) * 4ull;
    const uint64_t logits = batch * static_cast<uint64_t>(spec.vocab_size) * 4ull;
    const uint64_t projections =
        batch * static_cast<uint64_t>(max_q_dim + 2 * max_kv_dim) * 4ull;
    const uint64_t activations =
        batch * static_cast<uint64_t>(spec.embedding_length + spec.feed_forward_length) *
        4ull * 8ull;
    estimate.scratch_bytes = scores + logits + projections + activations;
    estimate.total_bytes = estimate.weights_bytes + estimate.kv_bytes +
                           estimate.scratch_bytes + 256ull * 1024ull * 1024ull;
    return estimate;
}

BackendSelection select_backend(const ArchitectureSpec & spec,
                                uint64_t quantized_weights_bytes,
                                uint64_t f32_weights_bytes, int64_t context_length,
                                int64_t generation_tokens, const std::string & requested,
                                bool cpu_quantized_requested, bool opencl_available,
                                uint64_t opencl_global_bytes, uint64_t host_available_bytes,
                                bool full_logits, KvType kv_type) {
    BackendSelection selection;
    const int64_t context = std::max<int64_t>(1, context_length);
    const uint64_t kv = kv_bytes_per_token_for(spec, kv_type) * static_cast<uint64_t>(context);
    const uint64_t logits = logits_bytes(spec, context, full_logits);
    const uint64_t activations = activation_bytes(spec, context);

    if (requested == "cpu") {
        selection.backend = "cpu";
        selection.cpu_quantized = cpu_quantized_requested;
        selection.budget_bytes = host_available_bytes;
        selection.estimated_bytes = (selection.cpu_quantized ? quantized_weights_bytes
                                                             : f32_weights_bytes) +
                                    kv + logits + activations;
        selection.reason = selection.cpu_quantized
                               ? "requested cpu with quantized GGUF blocks"
                               : "requested cpu float32 reference";
        return selection;
    }
    if (requested == "opencl_gen9") {
        selection.backend = "opencl_gen9";
        selection.budget_bytes = opencl_global_bytes;
        selection.estimated_bytes = quantized_weights_bytes + kv + logits + activations;
        selection.reason = opencl_available ? "requested opencl_gen9"
                                           : "requested opencl_gen9 but no device was found";
        return selection;
    }
    if (requested != "auto") {
        throw PlanError("unknown backend '" + requested +
                        "'; available: [auto, cpu, opencl_gen9]");
    }

    const uint64_t gpu_budget = default_gpu_budget(opencl_global_bytes);
    const uint64_t gpu_estimate = quantized_weights_bytes + kv + logits + activations;
    if (opencl_available && gpu_estimate <= gpu_budget) {
        selection.backend = "opencl_gen9";
        selection.estimated_bytes = gpu_estimate;
        selection.budget_bytes = gpu_budget;
        selection.reason = "weights (" + std::to_string(quantized_weights_bytes) +
                           " bytes) + KV + logits fit in the conservative GPU budget";
        return selection;
    }

    selection.backend = "cpu";
    selection.budget_bytes = host_available_bytes;
    const uint64_t f32_estimate = f32_weights_bytes + kv + logits + activations;
    if (!cpu_quantized_requested && f32_estimate <= host_available_bytes) {
        selection.cpu_quantized = false;
        selection.estimated_bytes = f32_estimate;
        selection.reason = opencl_available
                               ? "GPU budget exceeded and float32 CPU fits"
                               : "OpenCL unavailable and float32 CPU fits";
        return selection;
    }
    selection.cpu_quantized = true;
    selection.estimated_bytes = quantized_weights_bytes + kv + logits + activations;
    selection.reason = opencl_available
                           ? "GPU budget exceeded; quantized CPU keeps the model in RAM"
                           : "OpenCL unavailable; quantized CPU keeps the model in RAM";
    return selection;
}

uint64_t ExecutionPlan::total_memory_bytes_estimated() const {
    return weights_bytes + kv_bytes_total + logits_bytes_estimated + activation_bytes_estimated;
}

Json ExecutionPlan::as_json() const {
    Json out = Json::object();
    out["schema_version"] = "intelhd-engine-plan/1";
    out["kind"] = "execution_plan";
    out["created_at"] = created_at;
    out["model_path"] = model_path;
    out["model_sha256"] = model_sha256 ? Json(*model_sha256) : Json(nullptr);
    out["artifact_hash"] = artifact_hash;
    out["architecture"] = architecture.as_json();
    out["backend"] = backend;
    out["device"] = device ? Json(*device) : Json(nullptr);
    out["context_length"] = context_length;
    out["batch_size"] = batch_size;
    out["ubatch_size"] = ubatch_size;
    out["prompt_tokens"] = prompt_tokens;
    out["generation_tokens"] = generation_tokens;
    out["kv_dtype"] = kv_dtype;
    out["kv_paged"] = kv_paged;
    if (kv_paged) {
        out["kv_block_size"] = kv_block_size;
        out["kv_sinks"] = kv_sinks;
        out["kv_recent"] = kv_recent;
    }
    out["kv_bytes_per_token"] = kv_bytes_per_token;
    out["kv_bytes_total"] = kv_bytes_total;
    Json memory = Json::object();
    memory["weights_bytes"] = weights_bytes;
    memory["kv_bytes"] = kv_bytes_total;
    memory["logits_bytes"] = logits_bytes_estimated;
    memory["activations_bytes"] = activation_bytes_estimated;
    memory["total_bytes"] = total_memory_bytes_estimated();
    memory["measured"] = false;
    memory["note"] =
        "projection from tensor descriptors and declared dtypes; not PSS/RSS/VRAM";
    out["memory_estimated"] = memory;
    Json types = Json::object();
    for (const auto & entry : tensor_type_counts) {
        types[entry.first] = entry.second;
    }
    out["tensor_types"] = types;
    out["unsupported_tensor_types"] = json_string_array(unsupported_tensor_types);
    Json operators = Json::object();
    operators["prefill"] = json_string_array(kOperators);
    operators["decode"] = json_string_array(kOperators);
    operators["fallback_policy"] = "unsupported_raises";
    out["operators"] = operators;
    if (offload) {
        Json value = Json::object();
        value["gpu_layers"] = offload->gpu_layers;
        value["cpu_layers"] = offload->cpu_layers;
        value["gpu_weights_bytes"] = offload->gpu_weights_bytes;
        value["gpu_kv_bytes"] = offload->gpu_kv_bytes;
        value["gpu_estimate_bytes"] = offload->gpu_estimate_bytes;
        value["cpu_weights_bytes"] = offload->cpu_weights_bytes;
        value["cpu_kv_bytes"] = offload->cpu_kv_bytes;
        value["cpu_estimate_bytes"] = offload->cpu_estimate_bytes;
        value["gpu_budget_bytes"] = offload->gpu_budget_bytes;
        value["host_available_bytes"] = offload->host_available_bytes;
        value["gpu_fits"] = offload->gpu_fits;
        value["host_fits"] = offload->host_fits;
        out["offload"] = value;
    }
    if (stream) {
        Json value = Json::object();
        value["resident_layers"] = stream->resident_layers;
        value["streamed_layers"] = stream->streamed_layers;
        value["resident_weights_bytes"] = stream->resident_weights_bytes;
        value["staging_bytes"] = stream->staging_bytes;
        value["device_estimate_bytes"] = stream->device_estimate_bytes;
        value["gpu_budget_bytes"] = stream->gpu_budget_bytes;
        value["fits"] = stream->fits;
        out["stream"] = value;
    }
    out["notes"] = json_string_array(notes);
    return out;
}

ExecutionPlan make_plan(const GgufModel & model, const ArchitectureSpec & spec,
                        const std::string & backend, int64_t context_length,
                        std::optional<int64_t> batch_size, std::optional<int64_t> ubatch_size,
                        std::optional<int64_t> prompt_tokens, int64_t generation_tokens,
                        const std::string & kv_dtype, std::optional<std::string> device,
                        bool swa_aware, bool paged, int64_t kv_block_size, int64_t kv_sinks,
                        int64_t kv_recent, int64_t gpu_layers, uint64_t gpu_budget_bytes,
                        uint64_t host_available_bytes, int64_t stream_layers) {
    if (backend != "cpu" && backend != "opencl_gen9") {
        throw PlanError("unknown backend '" + backend + "'; available: [cpu, opencl_gen9]");
    }
    if (gpu_layers < 0 || gpu_layers >= spec.block_count) {
        throw PlanError("gpu_layers must be in [1, block_count - 1]");
    }
    if (gpu_layers > 0 && backend != "opencl_gen9") {
        throw PlanError("gpu_layers requires the opencl_gen9 backend");
    }
    if (stream_layers >= spec.block_count) {
        throw PlanError("stream_layers must be smaller than block_count");
    }
    if (stream_layers >= 0 && gpu_layers > 0) {
        throw PlanError("gpu_layers and stream_layers are mutually exclusive");
    }
    if (stream_layers >= 0 && backend != "opencl_gen9") {
        throw PlanError("stream_layers requires the opencl_gen9 backend");
    }
    const KvType kv_type = kv_type_from_string(kv_dtype);

    ExecutionPlan plan;
    plan.architecture = spec;
    plan.backend = backend;
    plan.device = device;
    plan.kv_dtype = kv_dtype;
    plan.context_length =
        validate_int("context_length", context_length, 1, spec.context_length);
    const int64_t default_batch =
        plan.backend == "opencl_gen9" ? kMaxOpenClBatch : 128;
    const int64_t batch = validate_int(
        "batch_size",
        batch_size.value_or(std::min<int64_t>(default_batch, plan.context_length)), 1,
        plan.context_length);
    plan.batch_size = batch;
    plan.ubatch_size = validate_int(
        "ubatch_size", ubatch_size.value_or(batch), 1, batch);
    plan.generation_tokens = validate_int("generation_tokens", generation_tokens, 0, std::nullopt);
    if (plan.generation_tokens >= plan.context_length) {
        throw PlanError("generation_tokens=" + std::to_string(plan.generation_tokens) +
                        " leaves no room for a prompt in context_length=" +
                        std::to_string(plan.context_length));
    }
    plan.prompt_tokens = validate_int(
        "prompt_tokens",
        prompt_tokens.value_or(std::min<int64_t>(default_batch,
                                                plan.context_length - plan.generation_tokens)),
        1, plan.context_length);
    if (plan.prompt_tokens + plan.generation_tokens > plan.context_length) {
        throw PlanError("prompt_tokens + generation_tokens = " +
                        std::to_string(plan.prompt_tokens + plan.generation_tokens) +
                        " exceeds context_length " + std::to_string(plan.context_length));
    }
    if (backend == "opencl_gen9" && !device) {
        throw PlanError(
            "opencl_gen9 plan requires the probed device name; run `ihengine gpu` first");
    }

    plan.kv_bytes_per_token = kv_bytes_per_token_for(spec, kv_type);
    plan.kv_paged = paged;
    plan.kv_block_size = paged ? std::max<int64_t>(1, kv_block_size) : 0;
    plan.kv_sinks = paged ? std::max<int64_t>(0, kv_sinks) : 0;
    plan.kv_recent = paged ? std::max<int64_t>(0, kv_recent) : 0;
    swa_aware = swa_aware && spec.sliding_window > 0;
    plan.kv_bytes_total =
        kv_bytes_for_context(spec, plan.context_length, kv_type, swa_aware);
    if (paged) {
        plan.kv_bytes_total = kv_bytes_for_spec(
            spec, plan.context_length, kv_type, swa_aware, true, plan.kv_block_size,
            plan.kv_sinks, plan.kv_recent, backend == "opencl_gen9", plan.batch_size);
        plan.notes.push_back(
            "paged KV: logical blocks map to a physical pool; eviction keeps sinks + recent");
    }
    plan.weights_bytes = model.tensor_bytes_total();
    if (gpu_layers > 0) {
        const ArchitectureSpec gpu_spec = slice_architecture(spec, 0, gpu_layers);
        const ArchitectureSpec cpu_spec =
            slice_architecture(spec, gpu_layers, spec.block_count);
        const uint64_t gpu_weights = architecture_weights_bytes(model, gpu_spec);
        const uint64_t cpu_weights = architecture_weights_bytes(model, cpu_spec);
        const uint64_t gpu_kv = kv_bytes_for_spec(
            gpu_spec, plan.context_length, kv_type, swa_aware, paged, plan.kv_block_size,
            plan.kv_sinks, plan.kv_recent, true, plan.batch_size);
        const uint64_t cpu_kv = kv_bytes_for_spec(
            cpu_spec, plan.context_length, kv_type, swa_aware, paged, plan.kv_block_size,
            plan.kv_sinks, plan.kv_recent, false, plan.batch_size);
        OffloadPlan offload;
        offload.gpu_layers = gpu_layers;
        offload.cpu_layers = spec.block_count - gpu_layers;
        offload.gpu_weights_bytes = gpu_weights;
        offload.gpu_kv_bytes = gpu_kv;
        offload.cpu_weights_bytes = cpu_weights;
        offload.cpu_kv_bytes = cpu_kv;
        offload.gpu_budget_bytes = gpu_budget_bytes;
        offload.host_available_bytes = host_available_bytes;
        offload.gpu_estimate_bytes =
            estimate_opencl_memory(model, gpu_spec, plan.context_length, kv_type,
                                   plan.batch_size, swa_aware, true, paged,
                                   plan.kv_block_size, plan.kv_sinks, plan.kv_recent,
                                   gpu_weights)
                .total_bytes;
        offload.cpu_estimate_bytes =
            estimate_opencl_memory(model, cpu_spec, plan.context_length, kv_type,
                                   plan.batch_size, swa_aware, true, paged,
                                   plan.kv_block_size, plan.kv_sinks, plan.kv_recent,
                                   cpu_weights)
                .total_bytes;
        offload.gpu_fits = gpu_budget_bytes > 0 &&
                           offload.gpu_estimate_bytes <= gpu_budget_bytes;
        offload.host_fits = host_available_bytes > 0 &&
                            offload.cpu_estimate_bytes <= host_available_bytes;
        plan.offload = offload;
        plan.weights_bytes = gpu_weights + cpu_weights;
        plan.kv_bytes_total = gpu_kv + cpu_kv;
        plan.backend = "hybrid";
    }
    if (stream_layers >= 0) {
        if (spec.expert_count > 0 || spec.architecture == "mamba3" ||
            spec.shortconv_l_cache > 0) {
            throw PlanError("weight streaming currently supports dense transformer layers only");
        }
        const uint64_t resident = architecture_weights_bytes(
            model, slice_architecture(spec, 0, stream_layers));
        const uint64_t device = streaming_weights_bytes(model, spec, stream_layers);
        StreamPlan stream;
        stream.resident_layers = stream_layers;
        stream.streamed_layers = spec.block_count - stream_layers;
        stream.resident_weights_bytes = resident;
        stream.staging_bytes = device - resident;
        stream.gpu_budget_bytes = gpu_budget_bytes;
        stream.device_estimate_bytes =
            estimate_opencl_memory(model, spec, plan.context_length, kv_type,
                                   plan.batch_size, swa_aware, true, paged,
                                   plan.kv_block_size, plan.kv_sinks, plan.kv_recent,
                                   device)
                .total_bytes;
        stream.fits = gpu_budget_bytes > 0 &&
                      stream.device_estimate_bytes <= gpu_budget_bytes;
        plan.stream = stream;
        plan.weights_bytes = device;
    }
    plan.logits_bytes_estimated = static_cast<uint64_t>(spec.vocab_size) * 4;
    plan.activation_bytes_estimated =
        static_cast<uint64_t>(plan.batch_size) *
        static_cast<uint64_t>(spec.embedding_length + spec.feed_forward_length) * 4 * 4;
    plan.tensor_type_counts = model.tensor_types();
    for (const auto & entry : plan.tensor_type_counts) {
        if (std::find(kSupportedTensorTypes.begin(), kSupportedTensorTypes.end(), entry.first) ==
            kSupportedTensorTypes.end()) {
            plan.unsupported_tensor_types.push_back(entry.first);
        }
    }
    plan.notes = {
        "plan is a declaration and a memory projection; measured PSS/RSS is reported only by a run",
        "weights are shared host memory on this integrated GPU; no dedicated VRAM is assumed",
        "logits and activation sizes are projections, not measured peaks"};
    if (plan.offload) {
        plan.notes.push_back(
            "persistent layer split: " + std::to_string(plan.offload->gpu_layers) +
            " GPU layers + " + std::to_string(plan.offload->cpu_layers) + " CPU layers");
    }
    if (plan.stream) {
        plan.notes.push_back(
            "weight streaming: " + std::to_string(plan.stream->resident_layers) +
            " resident layers + " + std::to_string(plan.stream->streamed_layers) +
            " streamed layers");
    }
    if (swa_aware) {
        plan.notes.push_back(
            "KV total uses per-layer capacity: min(context, sliding_window) for local "
            "layers; kv_bytes_per_token keeps the full-context marginal cost");
    }
    if (spec.context_length > plan.context_length) {
        plan.notes.push_back("plan uses context_length=" + std::to_string(plan.context_length) +
                             " although the GGUF declares " +
                             std::to_string(spec.context_length));
    }

    plan.model_path = model.path();
    if (!model.shards().empty() && model.shards()[0].sha256) {
        plan.model_sha256 = model.shards()[0].sha256;
    }
    Json artifacts = Json::array();
    for (const auto & shard : model.shards()) {
        Json artifact = Json::object();
        artifact["path"] = shard.path;
        artifact["size_bytes"] = shard.size_bytes;
        artifact["sha256"] = shard.sha256 ? Json(*shard.sha256) : Json(nullptr);
        artifacts.push_back(artifact);
    }
    plan.artifact_hash = "sha256:" + Sha256::hex(artifacts.canonical());
    plan.created_at = utc_now_iso();
    return plan;
}

} // namespace ih
