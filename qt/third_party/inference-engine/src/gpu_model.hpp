#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "architecture.hpp"
#include "cpu.hpp"
#include "gguf.hpp"
#include "json.hpp"
#include "opencl_runtime.hpp"
#include "trace.hpp"

namespace ih {

class CpuWorkerPool;

// Full Llama prefill/decode on the UHD 620. Quantized weights stay resident as
// their GGUF bytes; activations and KV are float32. This is a correctness path
// composed from the M2 operators, not an optimized throughput backend.
class OpenCLModel {
public:
    OpenCLModel(const GgufModel & model, const ArchitectureSpec & spec, int64_t context_length,
                const std::optional<std::string> & device_filter = std::nullopt,
                bool profiling = true, bool tiled_q6k = true, bool tiled_q4k = true,
                bool fuse_ops = true, bool small_opt = true, bool fuse_kv = false,
                bool vec_decode = true, bool decode_sg = false, bool q6k_vec = true,
                bool q4k_vec = true, bool moe_intel = false, int moe_reuse = 4,
                KvType kv_type = KvType::f32, bool swa_kv = true,
                bool flash_attn = true, bool paged = false,
                int64_t kv_block_size = 256, int64_t kv_sinks = 0,
                int64_t kv_recent = 0, bool prefix_only = false,
                int64_t resident_layers = -1);
    ~OpenCLModel();

    OpenCLModel(const OpenCLModel &) = delete;
    OpenCLModel & operator=(const OpenCLModel &) = delete;

    void reset();
    // Drop a divergent suffix without copying the resident linear KV cache.
    bool rewind_dense(int64_t length);
    // Clears the per-sequence shortconv state of a batched slot. Call with the
    // model mutex held. KV is left in place: the next prefill overwrites it and
    // attention never reads beyond the current position. Dense models without
    // shortconv have no per-sequence state and this is a no-op.
    void reset_batch_sequence(int64_t sequence);
    // Session snapshot: KV, shortconv/Mamba state and absolute position.
    // The layout is private to the same model instance; restore it on the same
    // architecture/context. Paged KV is not snapshot-compatible yet.
    std::vector<uint8_t> export_session_state();
    void import_session_state(const std::vector<uint8_t> & state);
    // Diagnostic-only: write float32 activations per stage (embedding, layerNN).
    // The path is inert unless a prefix is set; it is not used by campaigns.
    void set_hidden_dump(const std::string & prefix) { hidden_dump_prefix_ = prefix; }
    enum class LogitRows { all, last, none };
    // With greedy_token, project one row and return its winning ID through the pointer.
    // Intermediate blocks (none) only advance KV and leave the ID untouched.
    std::vector<float> forward(const std::vector<int32_t> & tokens,
                               std::optional<int64_t> start_pos = std::nullopt,
                               LogitRows rows = LogitRows::all, int32_t * greedy_token = nullptr);
    // One greedy ID for every projected row, in input order.
    std::vector<int32_t> forward_greedy(const std::vector<int32_t> & tokens, int64_t start,
                                        LogitRows rows);
    // G2.2: batched decode with per-sequence KV. One token per sequence per
    // call; matmuls run for the whole batch, rope/kv/attention per token
    // against its own sequence cache. Dense Llama/Qwen/Gemma only.
    // `rows` selects the logits rows: `all` for the batched decode step, `last`
    // for a single-sequence prefill and `none` for intermediate prefill chunks.
    std::vector<float> forward_batch(const std::vector<int32_t> & tokens,
                                     const std::vector<int64_t> & sequences,
                                     const std::vector<int64_t> & positions,
                                     int64_t * output_rows = nullptr,
                                     LogitRows rows = LogitRows::all);
    int64_t sequence_position(int64_t sequence) const;
    // Prefix of a persistent layer split: runs the embedding + assigned layers
    // and returns the residual hidden state [tokens][embedding_length].
    std::vector<float> forward_hidden(const std::vector<int32_t> & tokens, int64_t start_pos);
    // Full forward without the output projection; returns [tokens][n_embd].
    std::vector<float> forward_embedding_hidden(const std::vector<int32_t> & tokens);
    // Hidden state after each requested layer (absolute layer ids), returned as
    // [requested_layer][token][n_embd] in the order given.
    std::vector<float> forward_layer_hiddens(
        const std::vector<int32_t> & tokens, const std::vector<int64_t> & layers);
    // Combined projection + layer capture for speculative verification: returns
    // the selected logit rows and fills `hiddens` as [layer][token][n_embd].
    std::vector<float> forward_capture(const std::vector<int32_t> & tokens,
                                       int64_t start,
                                       const std::vector<int64_t> & layers,
                                       LogitRows rows,
                                       std::vector<float> * hiddens);
    GenerationResult generate(
        const std::vector<int32_t> & prompt_tokens, int64_t max_new_tokens,
        const std::vector<int32_t> & stop_ids = {}, bool keep_prompt_logits = false,
        bool last_logits = false, bool gpu_greedy = false,
        const SamplerParams & sampler = SamplerParams(),
        const std::vector<std::string> & stop_strings = {},
        const std::function<std::string(int32_t)> & token_text = {},
        bool logprobs = false, int64_t top_logprobs = 0,
        const std::function<void(std::vector<float> &, const std::vector<int32_t> &)> &
            logits_filter = {},
        const std::function<std::string(const std::vector<int32_t> &)> & stop_condition = {});

    struct Marker {
        std::string name;
        int64_t host_ns = 0;
        int64_t launch_index = 0;
        int64_t position = 0;
        std::optional<int32_t> token;
    };

    int64_t position() const { return position_; }
    int64_t max_batch() const { return max_batch_; }
    bool stream_weights() const { return stream_weights_; }
    int64_t resident_layers() const { return resident_layers_; }
    uint64_t streamed_source_bytes() const { return streamed_source_bytes_; }
    void marker(const std::string & name, std::optional<int32_t> token = std::nullopt);
    const std::vector<Marker> & markers() const { return markers_; }
    const std::vector<KernelLaunch> & launches() const { return runtime_.launches(); }
    bool profiling_enabled() const { return runtime_.profiling_enabled(); }
    bool tiled_q6k() const { return tiled_q6k_; }
    bool tiled_q4k() const { return tiled_q4k_; }
    bool vec_decode() const { return vec_decode_; }
    bool decode_sg() const { return decode_sg_; }
    bool smollm3_fast() const { return smollm3_fast_; }
    bool packed_q6() const { return packed_q6_bytes_ != 0; }
    bool interleaved_q4() const { return interleaved_q4_bytes_ != 0; }
    bool q6k_vec() const { return q6k_vec_; }
    bool q4k_vec() const { return q4k_vec_; }
    bool moe_intel() const { return moe_intel_; }
    int moe_reuse() const { return moe_reuse_; }
    KvType kv_type() const { return kv_type_; }
    bool flash_attn() const { return flash_attn_; }
    bool paged() const { return paged_; }
    bool moe() const { return spec_.expert_count > 0; }
    bool fuse_ops() const { return fuse_ops_; }
    bool small_opt() const { return small_opt_; }
    int64_t fused_qkv_dispatches() const { return fused_qkv_dispatches_; }
    int64_t fused_swiglu_dispatches() const { return fused_swiglu_dispatches_; }
    int64_t host_origin_ns() const { return runtime_.host_origin_ns(); }
    uint64_t kv_bytes() const { return kv_bytes_; }
    uint64_t weights_bytes() const { return weights_bytes_; }
    uint64_t kernel_calls() const;
    uint64_t kernel_finishes() const;
    uint64_t bytes_written() const;
    uint64_t bytes_read() const;
    uint64_t buffer_count() const;
    uint64_t write_calls() const;
    uint64_t read_calls() const;
    double kernel_wall_seconds() const { return kernel_wall_seconds_; }
    double kernel_device_seconds() const { return kernel_device_seconds_; }
    double build_seconds() const { return build_seconds_; }
    const std::string & build_log() const { return build_log_; }
    const OpenCLDeviceInfo & device() const { return runtime_.device(); }
    Json backend_json() const;

private:
    struct Tensor {
        void * buffer = nullptr;
        std::string type;
        int64_t rows = 0;
        int64_t cols = 0;
        int64_t experts = 1;
        uint64_t bytes = 0;
        bool matrix = false;
        // Zero = GGUF. Q6_K view 1 is tiled. For interleaved Q4_K,
        // views 1 and 2 share a buffer for gate and up respectively.
        int32_t layout = 0;
        // Streamed layers keep the host bytes and share a per-role staging
        // buffer; stage_layer() refreshes the buffer before each layer.
        bool streamed = false;
        const uint8_t * host_data = nullptr;
        uint64_t host_size = 0;
        std::shared_ptr<const MappedFile> host_owner;
        std::vector<uint8_t> host_bytes;
    };

    // CPU copy of the expert matrices for the hybrid decode experiment. It is
    // only populated when IH_HET_MOE is enabled; defaults are unchanged.
    struct CpuExpertLayer {
        std::vector<CpuMatrix> gate;
        std::vector<CpuMatrix> up;
        std::vector<CpuMatrix> down;
    };

    struct Layer {
        Tensor attn_norm;
        Tensor wq;
        Tensor wk;
        Tensor wv;
        Tensor bq;
        Tensor bk;
        Tensor bv;
        Tensor q_norm;
        Tensor k_norm;
        Tensor wo;
        Tensor shortconv_in;
        Tensor shortconv_out;
        Tensor shortconv_taps;
        Tensor shortconv_state;
        bool is_shortconv = false;
        Tensor mamba_in;
        Tensor mamba_out;
        Tensor mamba_fc1;
        Tensor mamba_fc2;
        Tensor mamba_mimo_x;
        Tensor mamba_mimo_z;
        Tensor mamba_mimo_o;
        Tensor mamba_B_bias;
        Tensor mamba_C_bias;
        Tensor mamba_B_norm;
        Tensor mamba_C_norm;
        Tensor mamba_dt_bias;
        Tensor mamba_D;
        Tensor mamba_norm;
        Tensor mamba_norm2;
        void * mamba_angle = nullptr;
        void * mamba_ssm = nullptr;
        void * mamba_kv = nullptr;
        Tensor post_attention_norm;
        Tensor post_ffw_norm;
        Tensor ffn_norm;
        Tensor gate;
        Tensor up;
        Tensor down;
        Tensor router;
        Tensor router_bias;
        std::vector<float> router_bias_host;
        Tensor gate_exps;
        Tensor up_exps;
        Tensor down_exps;
        int64_t experts = 0;
        int64_t expert_used = 0;
        void * k_cache = nullptr;
        int64_t kv_capacity = 0;
        bool paged = false;
        int64_t block_size = 0;
        int64_t physical_blocks = 0;
        int64_t sinks = 0;
        int64_t recent = 0;
        int64_t next_sink_block = 0;
        std::vector<int32_t> block_table;
        std::deque<int32_t> recent_order;
        std::vector<int32_t> free_blocks;
        void * block_table_buffer = nullptr;
        void * v_cache = nullptr;
        uint64_t kv_bytes = 0;
        int64_t q_dim = 0;
        int64_t kv_dim = 0;
        int64_t n_heads = 0;
        int64_t n_kv = 0;
        bool full_q_norm = false;
        bool full_k_norm = false;
    };

    enum class StreamRole { q, k, v, o, gate, up, down };
    Tensor upload(const std::string & name, bool matrix, bool stream = false,
                  StreamRole stream_role = StreamRole::q);
    bool upload_interleaved_ffn(Layer & layer, const std::string & prefix);
    Tensor upload_experts(const std::string & prefix, const std::string & stem,
                          int64_t experts, bool matrix);
    void stage_layer(Layer & layer);
    void load_cpu_experts();
    void run_cpu_expert(int64_t layer, uint32_t expert, const std::vector<float> & x,
                        float weight, std::vector<float> & out);
    void run(const std::string & kernel, const std::vector<size_t> & global,
             const std::vector<KernelArg> & args);
    void run(const std::string & kernel, const std::vector<size_t> & global,
             const std::vector<size_t> & local, const std::vector<KernelArg> & args);
    void run_matmul(const Tensor & weights, void * input, void * output, int64_t tokens,
                    int32_t input_row = 0);
    // Fused dispatches when Q/K/V (or gate/up) share quantisation. Return false
    // when the tensors cannot share a kernel and the caller must fall back.
    bool run_qkv(const Tensor & wq, const Tensor & wk, const Tensor & wv, void * input,
                 void * q, void * k, void * v, int64_t tokens);
    bool run_swiglu(const Tensor & gate, const Tensor & up, void * input, void * output,
                    int64_t tokens);
    void run_attention(int64_t layer, int64_t tokens, int64_t start, void * q, void * scores,
                       void * output, void * key_cache = nullptr, void * value_cache = nullptr);
    void advance_positions(int64_t start, int64_t count);
    void read_greedy(int32_t * tokens, size_t rows);
    std::vector<float> forward_impl(const std::vector<int32_t> & tokens,
                                    std::optional<int64_t> start, LogitRows rows,
                                    int32_t * greedy_token, size_t capacity);
    std::vector<float> forward_mamba3(const std::vector<int32_t> & tokens, int64_t start,
                                      LogitRows rows, int32_t * greedy_token);
    void dump_hidden(const std::string & stage, int64_t tokens);
    void ensure_paged_blocks(Layer & layer, int64_t start, int64_t count);
    void reset_paged_table(Layer & layer);

    const GgufModel & model_;
    ArchitectureSpec spec_;
    int64_t context_length_ = 0;
    int64_t max_batch_ = 0;
    int64_t max_q_dim_ = 0;
    int64_t max_kv_dim_ = 0;
    int64_t max_heads_ = 0;
    int64_t max_kv_heads_ = 0;
    int64_t position_ = 0;
    // G2.2 batch state. Active only while forward_batch() runs.
    struct BatchViews {
        std::vector<void *> run_q;
        std::vector<void *> run_k;
        std::vector<void *> run_v;
        std::vector<void *> run_out;
        std::vector<void *> run_conv_in;
        std::vector<void *> run_conv_out;
    };
    struct BatchRun {
        int64_t first_token = 0;
        int64_t length = 0;
        int64_t sequence = 0;
        int64_t position = 0;
    };
    struct BatchState {
        bool active = false;
        std::vector<int32_t> positions;
        std::vector<int64_t> sequences;
        std::vector<BatchRun> runs;
        std::vector<std::vector<void *>> k_cache;  // [sequence][layer]
        std::vector<std::vector<void *>> v_cache;  // [sequence][layer]
        std::vector<std::vector<void *>> conv_state;  // [sequence][layer]
        std::vector<BatchViews> views;             // [layer]
        std::vector<int64_t> sequence_positions;
    };
    BatchState batch_;
    bool tiled_q6k_ = true;
    bool tiled_q4k_ = true;
    bool vec_decode_ = true;
    bool decode_sg_ = false;
    bool smollm3_fast_ = false;
    bool pack_q6_ = false;
    bool interleave_q4_ = false;
    uint64_t packed_q6_bytes_ = 0;
    uint64_t interleaved_q4_bytes_ = 0;
    bool moe_sg8_ = false;
    bool attn_sg32_ = false;
    bool q6k_vec_ = true;
    bool q4k_vec_ = true;
    bool moe_intel_ = false;
    int moe_reuse_ = 4;
    KvType kv_type_ = KvType::f32;
    bool swa_kv_ = true;
    bool flash_attn_ = true;
    bool paged_ = false;
    bool prefix_only_ = false;
    bool output_hidden_ = false;
    std::vector<int64_t> capture_layers_;
    std::vector<std::pair<int64_t, std::vector<float>>> captured_layers_;
    bool stream_weights_ = false;
    int64_t resident_layers_ = -1;
    std::array<void *, 7> stream_buffers_{};
    std::array<uint64_t, 7> stream_buffer_bytes_{};
    uint64_t streamed_source_bytes_ = 0;
    int64_t kv_block_size_ = 256;
    int64_t kv_sinks_ = 0;
    int64_t kv_recent_ = 0;
    bool fuse_ops_ = true;
    bool small_opt_ = true;
    bool fuse_kv_ = false;
    int64_t fused_qkv_dispatches_ = 0;
    int64_t fused_swiglu_dispatches_ = 0;
    uint64_t kv_bytes_ = 0;
    uint64_t memory_estimated_bytes_ = 0;
    uint64_t device_memory_bytes_ = 0;
    uint64_t weights_bytes_ = 0;
    double build_seconds_ = 0.0;
    std::string build_log_;
    std::string hidden_dump_prefix_;
    double kernel_wall_seconds_ = 0.0;
    double kernel_device_seconds_ = 0.0;

    OpenCLRuntime runtime_;
    Tensor token_embd_;
    Tensor output_norm_;
    Tensor output_weight_;
    bool output_tied_ = true;
    std::vector<Layer> layers_;
    bool hybrid_moe_ = false;
    bool het_pool_ = false;
    uint64_t het_cpu_bytes_ = 0;
    std::vector<CpuExpertLayer> cpu_experts_;
    std::unique_ptr<CpuWorkerPool> cpu_pool_;
    std::vector<float> het_x_;
    std::vector<float> het_gate_;
    std::vector<float> het_up_;
    std::vector<float> het_act_;
    std::vector<float> het_down_;
    std::vector<float> het_combined_;
    std::vector<Marker> markers_;

    Tensor x_;
    Tensor norm_;
    Tensor output_row_;
    Tensor shortconv_scratch_;
    Tensor mamba_bcx_;
    Tensor mamba_mixer_;
    Tensor mamba_fc1_;
    Tensor mamba_activated_;
    Tensor q_;
    Tensor k_;
    Tensor v_;
    Tensor attention_;
    Tensor projected_;
    Tensor gate_;
    Tensor up_;
    Tensor activated_;
    Tensor scores_;
    Tensor logits_;
    Tensor router_logits_;
    Tensor moe_out_;
    Tensor expert_gate_;
    Tensor expert_up_;
    Tensor expert_act_;
    Tensor expert_down_;
    Tensor expert_ids_;
    Tensor expert_weights_;
    // Grouped MoE prefill: one flat assignment list ordered by expert plus a
    // token-ordered index for the final weighted reduction.
    Tensor moe_route_tokens_;
    Tensor moe_route_weights_;
    Tensor moe_expert_offsets_;
    Tensor moe_block_experts_;
    Tensor moe_block_offsets_;
    Tensor moe_t8_block_experts_;
    Tensor moe_t8_block_offsets_;
    Tensor moe_token_slots_;
    Tensor moe_token_weights_;
    Tensor moe_grouped_gate_;
    Tensor moe_grouped_up_;
    Tensor moe_grouped_act_;
    Tensor moe_grouped_partial_;
    // Compact per-layer routing table: all expert token lists in one buffer so
    // the host writes once per layer instead of once per active expert.
    Tensor route_ids_;
    Tensor route_weights_;
    // Device-side top-k routing for batch decode (no router host readback).
    Tensor slot_ids_;
    Tensor slot_weights_;
    void * greedy_candidates_ = nullptr;
    Tensor token_ids_;
    Tensor rope_factors_;
};

} // namespace ih
