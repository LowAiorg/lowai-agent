#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "architecture.hpp"
#include "gguf.hpp"
#include "json.hpp"
#include "kv_cache.hpp"

namespace ih {

// Maximum prompt chunk resident in the OpenCL activation scratch buffers.
inline constexpr int64_t kMaxOpenClBatch = 256;

struct OffloadPlan {
    int64_t gpu_layers = 0;
    int64_t cpu_layers = 0;
    uint64_t gpu_weights_bytes = 0;
    uint64_t gpu_kv_bytes = 0;
    uint64_t gpu_estimate_bytes = 0;
    uint64_t cpu_weights_bytes = 0;
    uint64_t cpu_kv_bytes = 0;
    uint64_t cpu_estimate_bytes = 0;
    uint64_t gpu_budget_bytes = 0;
    uint64_t host_available_bytes = 0;
    bool gpu_fits = false;
    bool host_fits = false;
};

struct StreamPlan {
    int64_t resident_layers = 0;
    int64_t streamed_layers = 0;
    uint64_t resident_weights_bytes = 0;
    uint64_t staging_bytes = 0;
    uint64_t device_estimate_bytes = 0;
    uint64_t gpu_budget_bytes = 0;
    bool fits = false;
};

struct ExecutionPlan {
    std::string model_path;
    std::optional<std::string> model_sha256;
    std::string artifact_hash;
    ArchitectureSpec architecture;
    std::string backend;
    std::optional<std::string> device;
    int64_t context_length = 0;
    int64_t batch_size = 0;
    int64_t ubatch_size = 0;
    int64_t prompt_tokens = 0;
    int64_t generation_tokens = 0;
    std::string kv_dtype;
    bool kv_paged = false;
    int64_t kv_block_size = 0;
    int64_t kv_sinks = 0;
    int64_t kv_recent = 0;
    uint64_t kv_bytes_per_token = 0;
    uint64_t kv_bytes_total = 0;
    uint64_t weights_bytes = 0;
    uint64_t logits_bytes_estimated = 0;
    uint64_t activation_bytes_estimated = 0;
    std::map<std::string, int64_t> tensor_type_counts;
    std::vector<std::string> unsupported_tensor_types;
    std::vector<std::string> notes;
    std::optional<OffloadPlan> offload;
    std::optional<StreamPlan> stream;
    std::string created_at;

    uint64_t total_memory_bytes_estimated() const;
    Json as_json() const;
};

ExecutionPlan make_plan(const GgufModel & model, const ArchitectureSpec & spec,
                        const std::string & backend, int64_t context_length,
                        std::optional<int64_t> batch_size, std::optional<int64_t> ubatch_size,
                        std::optional<int64_t> prompt_tokens, int64_t generation_tokens,
                        const std::string & kv_dtype, std::optional<std::string> device,
                        bool swa_aware = true, bool paged = false,
                        int64_t kv_block_size = 256, int64_t kv_sinks = 0,
                        int64_t kv_recent = 0, int64_t gpu_layers = 0,
                        uint64_t gpu_budget_bytes = 0,
                        uint64_t host_available_bytes = 0,
                        int64_t stream_layers = -1);

// Host memory available to a new process, from /proc/meminfo or sysconf.
uint64_t host_available_memory_bytes();

// Projection of the weights in RAM: GGUF bytes for the quantized CPU/OpenCL
// paths, or 4 bytes per tensor element for the float32 reference path.
uint64_t estimate_weights_bytes(const GgufModel & model, bool quantized);
// Sums the tensors of a sliced architecture (token_embd, output, rope and
// blk.N.* for layers [layer_offset, layer_offset + block_count)).
uint64_t architecture_weights_bytes(const GgufModel & model, const ArchitectureSpec & spec);
// Resident weights + per-role staging buffers for `--stream-layers N`.
uint64_t streaming_weights_bytes(const GgufModel & model, const ArchitectureSpec & spec,
                                 int64_t resident_layers);

struct ContextSelection {
    int64_t context_length = 0;
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t logits_bytes = 0;
    uint64_t activation_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t available_bytes = 0;
    uint64_t margin_bytes = 0;
    std::string reason;
};

// Chooses the largest context (multiple of 64/256) whose projection fits in
// `available_bytes` minus a safety margin. Returns context_length == 0 when
// even `minimum_context` does not fit.
ContextSelection select_context(const ArchitectureSpec & spec, uint64_t weights_bytes,
                                int64_t minimum_context, int64_t generation_tokens,
                                uint64_t available_bytes, KvType kv_type, bool full_logits,
                                uint64_t extra_per_token = 0, bool swa_aware = false,
                                bool paged = false, int64_t kv_block_size = 256,
                                int64_t kv_sinks = 0, int64_t kv_recent = 0);

struct OpenCLMemoryEstimate {
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t total_bytes = 0;
};

// Conservative OpenCL preflight: weights + KV + the scratch buffers the graph
// allocates at this context (including the quadratic attention scores).
// Conservative GPU budget used by --backend auto: min(80 % VRAM, 4 GiB), or
// IH_AUTO_GPU_BUDGET_MB when set.
uint64_t opencl_auto_gpu_budget(uint64_t global_bytes);

OpenCLMemoryEstimate estimate_opencl_memory(const GgufModel & model,
                                            const ArchitectureSpec & spec,
                                            int64_t context_length, KvType kv_type,
                                            int64_t max_batch, bool swa_aware = true,
                                            bool flash_attn = true, bool paged = false,
                                            int64_t kv_block_size = 256,
                                            int64_t kv_sinks = 0, int64_t kv_recent = 0,
                                            uint64_t weights_bytes_override = 0);

struct BackendSelection {
    std::string backend;
    bool cpu_quantized = false;
    uint64_t estimated_bytes = 0;
    uint64_t budget_bytes = 0;
    std::string reason;
};

// Resolves `auto`, `cpu` and `opencl_gen9`. The GPU budget is conservative on
// unified-memory hosts (min(80 % of device memory, 4 GiB)) and can be raised
// with IH_AUTO_GPU_BUDGET_MB.
BackendSelection select_backend(const ArchitectureSpec & spec, uint64_t quantized_weights_bytes,
                                uint64_t f32_weights_bytes, int64_t context_length,
                                int64_t generation_tokens, const std::string & requested,
                                bool cpu_quantized_requested, bool opencl_available,
                                uint64_t opencl_global_bytes, uint64_t host_available_bytes,
                                bool full_logits, KvType kv_type = KvType::f32);

} // namespace ih
