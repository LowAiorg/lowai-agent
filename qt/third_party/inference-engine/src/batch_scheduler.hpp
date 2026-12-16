#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cpu.hpp"
#include "sampler.hpp"

namespace ih {

// Continuous batching scheduler for the local server. Each admitted request
// owns one KV slot; decode steps run one token per active request through a
// single forward_batch call so the weights are read once for the whole batch.
// The caller's thread blocks in run() and drains per-request events, so HTTP
// writers, grammar filters and hooks stay on the connection thread.
class BatchScheduler {
public:
    struct Request {
        std::vector<int32_t> prompt;
        // Tokens already in the KV before prompt (repetition-penalty context).
        std::vector<int32_t> history_prefix;
        int64_t max_new_tokens = 0;
        SamplerParams sampler;
        std::vector<int32_t> stop_ids;
        std::vector<std::string> stop_strings;
        // Required for stop strings and streamed text; the server always sets it.
        std::function<std::string(int32_t)> token_text;
        // G3 filters: grammar/tool masks, extra stop conditions and logprobs.
        std::function<void(std::vector<float> &, const std::vector<int32_t> &)> logits_filter;
        std::function<std::string(const std::vector<int32_t> &)> stop_condition;
        bool logprobs = false;
        int64_t top_logprobs = 0;
        // Empty disables the KV prefix cache. The scheduler keeps one pinned
        // slot per session and reuses the common token prefix across turns.
        std::string session_id;
        // Admission priority: 3 runs before 0. Active requests still receive
        // one token per step (no preemption on Gen9).
        int32_t priority = 0;
        // Polled between prefill chunks and decode steps. Used by the server to
        // cancel a job when the client disconnects (poll on the socket fd).
        std::function<bool()> cancel_check;
    };

    using ForwardBatch = std::function<std::vector<float>(
        const std::vector<int32_t> & tokens, const std::vector<int64_t> & sequences,
        const std::vector<int64_t> & positions, int64_t * output_rows,
        LogitRows rows)>;
    using TextCallback = std::function<void(const std::string &)>;
    using TokenCallback = std::function<void(int32_t, int64_t)>;

    struct Event {
        enum class Kind { token, text, done, error } kind = Kind::done;
        int32_t token = 0;
        int64_t position = 0;
        double seconds = 0.0;
        std::string text;
        bool has_logprob = false;
        float logprob = 0.0f;
        std::vector<TokenLogprob> top_logprobs;
    };

    struct Stats {
        uint64_t requests = 0;
        uint64_t decode_steps = 0;
        uint64_t batched_tokens = 0;
        int64_t max_batch = 0;
        int64_t prefix_hits = 0;
        int64_t prefix_tokens = 0;
        int64_t pinned_sessions = 0;
        uint64_t cancelled = 0;
    };

    // `prefix_must_extend` is set for models with per-sequence recurrent state
    // (shortconv): a cached prefix is only reused when it is exactly a prefix
    // of the new prompt. `reset_sequence` clears that state on a full prefill;
    // it is called with the model mutex held.
    BatchScheduler(int64_t max_sequences, int64_t max_sessions,
                   int64_t max_batch_tokens, int64_t context, int64_t vocab,
                   ForwardBatch forward, std::mutex & model_mutex,
                   bool prefix_must_extend = false,
                   std::function<void(int64_t)> reset_sequence = {});
    ~BatchScheduler();

    BatchScheduler(const BatchScheduler &) = delete;
    BatchScheduler & operator=(const BatchScheduler &) = delete;

    int64_t max_sequences() const { return max_sequences_; }
    Stats stats() const;

    // Blocks until the request finishes, invoking `on_text`/`on_token` from the
    // caller's thread. Cancellation is signalled through Request::cancel_check.
    void run(const Request & request, GenerationResult & result,
             const TextCallback & on_text, const TokenCallback & on_token);

    void stop();

private:
    struct Job;
    struct SessionState {
        int64_t slot = -1;
        std::vector<int32_t> tokens;
        uint64_t last_used = 0;
    };

    void loop();
    void prefill(const std::shared_ptr<Job> & job);
    void decode_step(const std::vector<std::shared_ptr<Job>> & jobs);
    void finish(const std::shared_ptr<Job> & job, const std::string & finish_reason,
                const std::string & stop_reason, bool flush_text = true);
    void fail(const std::shared_ptr<Job> & job, const std::string & error);
    void abort_job(const std::shared_ptr<Job> & job, const std::string & reason);
    void push_event(const std::shared_ptr<Job> & job, Event event);
    bool emit_token(const std::shared_ptr<Job> & job, int32_t token, int64_t position,
                    double seconds, const float * logits_row);
    bool cancelled(const std::shared_ptr<Job> & job) const;
    bool take_slot_locked(const std::shared_ptr<Job> & job);
    void release_slot_locked(const std::shared_ptr<Job> & job);
    void evict_lru_session_locked();

    int64_t max_sequences_;
    int64_t max_sessions_;
    int64_t max_batch_tokens_;
    int64_t context_;
    int64_t vocab_;
    ForwardBatch forward_;
    std::mutex & model_mutex_;
    bool prefix_must_extend_ = false;
    std::function<void(int64_t)> reset_sequence_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::condition_variable release_cv_;
    std::vector<std::deque<std::shared_ptr<Job>>> pending_;
    std::vector<std::shared_ptr<Job>> active_;
    std::vector<int64_t> free_slots_;
    std::map<std::string, SessionState> sessions_;
    uint64_t session_clock_ = 0;
    std::thread thread_;
    bool stop_ = false;
    Stats stats_;
};

}  // namespace ih
