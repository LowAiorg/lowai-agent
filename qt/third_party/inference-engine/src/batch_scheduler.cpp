#include "batch_scheduler.hpp"

#include <algorithm>
#include <numeric>
#include <utility>

#include "errors.hpp"
#include "stop.hpp"
#include "util.hpp"

namespace ih {
namespace {

int64_t now_ns() { return monotonic_ns(); }

int32_t clamp_priority(int32_t priority) {
    return std::max<int32_t>(0, std::min<int32_t>(3, priority));
}

}  // namespace

struct BatchScheduler::Job {
    Request request;
    int64_t slot = -1;
    int64_t prefix_len = 0;
    int64_t kv_position = 0;
    int32_t input_token = 0;
    bool active = false;
    bool done = false;
    bool pin = false;
    bool released = false;
    std::shared_ptr<std::atomic<bool>> cancel;
    std::unique_ptr<Sampler> sampler;
    std::unique_ptr<StopController> stop;
    std::vector<int32_t> history;
    std::vector<int32_t> generated_tokens;
    std::vector<int32_t> kv_tokens;
    int64_t start_ns = 0;
    double prefill_seconds = 0.0;
    double total_seconds = 0.0;
    std::string finish_reason = "length";
    std::string stop_reason = "length";
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Event> events;
};

BatchScheduler::BatchScheduler(int64_t max_sequences, int64_t max_sessions,
                               int64_t max_batch_tokens, int64_t context,
                               int64_t vocab, ForwardBatch forward,
                               std::mutex & model_mutex, bool prefix_must_extend,
                               std::function<void(int64_t)> reset_sequence)
    : max_sequences_(std::max<int64_t>(1, max_sequences)),
      max_sessions_(std::max<int64_t>(0, max_sessions)),
      max_batch_tokens_(std::max<int64_t>(1, max_batch_tokens)),
      context_(std::max<int64_t>(1, context)),
      vocab_(std::max<int64_t>(0, vocab)),
      forward_(std::move(forward)),
      model_mutex_(model_mutex),
      prefix_must_extend_(prefix_must_extend),
      reset_sequence_(std::move(reset_sequence)),
      pending_(4) {
    for (int64_t slot = max_sequences_ - 1; slot >= 0; --slot) {
        free_slots_.push_back(slot);
    }
    thread_ = std::thread([this] { loop(); });
}

BatchScheduler::~BatchScheduler() { stop(); }

BatchScheduler::Stats BatchScheduler::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    Stats result = stats_;
    result.pinned_sessions = static_cast<int64_t>(sessions_.size());
    return result;
}

bool BatchScheduler::cancelled(const std::shared_ptr<Job> & job) const {
    if (job->cancel && job->cancel->load()) return true;
    if (!job->request.cancel_check) return false;
    try {
        return job->request.cancel_check();
    } catch (...) {
        return false;
    }
}

void BatchScheduler::push_event(const std::shared_ptr<Job> & job, Event event) {
    std::lock_guard<std::mutex> lock(job->mutex);
    job->events.push_back(std::move(event));
    job->cv.notify_one();
}

void BatchScheduler::finish(const std::shared_ptr<Job> & job,
                            const std::string & finish_reason,
                            const std::string & stop_reason, bool flush_text) {
    if (flush_text && job->stop) {
        const std::string tail = job->stop->flush();
        if (!tail.empty()) {
            Event text;
            text.kind = Event::Kind::text;
            text.text = tail;
            push_event(job, std::move(text));
        }
    }
    std::lock_guard<std::mutex> lock(job->mutex);
    if (job->done) return;
    job->finish_reason = finish_reason;
    job->stop_reason = stop_reason;
    job->total_seconds =
        job->start_ns > 0
            ? static_cast<double>(now_ns() - job->start_ns) / 1e9
            : 0.0;
    if (job->pin && !job->request.session_id.empty()) {
        // Only tokens whose KV was actually written can be reused. The last
        // sampled token is not fed unless it was the seed of a later step; a
        // stop token is never fed. Keeping the shorter prefix is always safe
        // because the next request re-prefills the remaining token.
        job->kv_tokens = job->request.prompt;
        job->kv_tokens.insert(job->kv_tokens.end(), job->generated_tokens.begin(),
                              job->generated_tokens.end());
        if (job->stop_reason != "stop_token" &&
            job->kv_tokens.size() > job->request.prompt.size()) {
            job->kv_tokens.pop_back();
        }
    }
    job->done = true;
    Event done;
    done.kind = Event::Kind::done;
    job->events.push_back(std::move(done));
    job->cv.notify_one();
}

void BatchScheduler::fail(const std::shared_ptr<Job> & job,
                          const std::string & error) {
    std::lock_guard<std::mutex> lock(job->mutex);
    if (job->done) return;
    job->pin = false;
    job->done = true;
    job->stop_reason = "error";
    Event event;
    event.kind = Event::Kind::error;
    event.text = error;
    job->events.push_back(std::move(event));
    job->cv.notify_one();
}

void BatchScheduler::abort_job(const std::shared_ptr<Job> & job,
                               const std::string & reason) {
    job->pin = false;
    job->active = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++stats_.cancelled;
    }
    finish(job, "stop", reason);
}

bool BatchScheduler::emit_token(const std::shared_ptr<Job> & job, int32_t token,
                                int64_t position, double seconds,
                                const float * logits_row) {
    if (std::find(job->request.stop_ids.begin(), job->request.stop_ids.end(), token) !=
        job->request.stop_ids.end()) {
        finish(job, "stop", "stop_token");
        return false;
    }
    Event event;
    event.kind = Event::Kind::token;
    event.token = token;
    event.position = position;
    event.seconds = seconds;
    if (job->request.logprobs && logits_row != nullptr) {
        SamplingLogprobs logprobs;
        compute_logprobs(logits_row, vocab_, job->sampler->params(), job->history,
                         token, job->request.top_logprobs, logprobs);
        event.has_logprob = true;
        event.logprob = logprobs.chosen_logprob;
        event.top_logprobs = std::move(logprobs.top);
    }
    push_event(job, std::move(event));
    job->generated_tokens.push_back(token);
    job->history.push_back(token);

    if (job->stop) {
        const std::string piece =
            job->request.token_text ? job->request.token_text(token) : std::string();
        const StopController::Feed feed = job->stop->push(piece);
        if (!feed.text.empty()) {
            Event text;
            text.kind = Event::Kind::text;
            text.text = feed.text;
            push_event(job, std::move(text));
        }
        if (feed.stopped) {
            // The held suffix is exactly the stop string; never emit it.
            finish(job, "stop", "stop_string", false);
            return false;
        }
    }
    if (job->request.stop_condition) {
        const std::string reason = job->request.stop_condition(job->generated_tokens);
        if (!reason.empty()) {
            finish(job, reason == "tool_calls" ? "tool_calls" : "stop",
                   "stop_condition");
            return false;
        }
    }
    if (static_cast<int64_t>(job->generated_tokens.size()) >=
        job->request.max_new_tokens) {
        finish(job, "length", "length");
        return false;
    }
    return true;
}

void BatchScheduler::prefill(const std::shared_ptr<Job> & job) {
    job->start_ns = now_ns();
    job->history = job->request.history_prefix;
    job->history.insert(job->history.end(), job->request.prompt.begin(),
                        job->request.prompt.end());
    const int64_t prompt = static_cast<int64_t>(job->request.prompt.size());
    if (job->prefix_len == 0 && reset_sequence_) {
        std::lock_guard<std::mutex> lock(model_mutex_);
        reset_sequence_(job->slot);
    }
    std::vector<float> logits;
    int64_t rows = 0;
    auto run_chunk = [&](const std::vector<int32_t> & tokens, int64_t position,
                         bool last) {
        const size_t count = tokens.size();
        std::vector<int64_t> sequences(count, job->slot);
        std::vector<int64_t> positions(count);
        std::iota(positions.begin(), positions.end(), position);
        std::vector<float> chunk;
        {
            std::lock_guard<std::mutex> lock(model_mutex_);
            chunk = forward_(tokens, sequences, positions, &rows,
                             last ? LogitRows::last : LogitRows::none);
        }
        if (last) logits = std::move(chunk);
    };
    if (job->prefix_len == prompt) {
        // The whole prompt is already in KV. Replay its last token at the same
        // position: the write is idempotent and yields the next-token logits.
        if (cancelled(job)) {
            abort_job(job, "cancelled");
            return;
        }
        run_chunk({job->request.prompt.back()}, prompt - 1, true);
    } else {
        for (int64_t offset = job->prefix_len; offset < prompt;
             offset += max_batch_tokens_) {
            if (cancelled(job)) {
                abort_job(job, "cancelled");
                return;
            }
            const int64_t count = std::min<int64_t>(max_batch_tokens_, prompt - offset);
            const bool last = offset + count >= prompt;
            std::vector<int32_t> tokens(job->request.prompt.begin() + offset,
                                        job->request.prompt.begin() + offset + count);
            run_chunk(tokens, offset, last);
        }
    }
    job->prefill_seconds = static_cast<double>(now_ns() - job->start_ns) / 1e9;
    job->kv_position = prompt;
    if (job->request.max_new_tokens <= 0) {
        finish(job, "length", "length");
        return;
    }
    if (rows != 1 || logits.size() < static_cast<size_t>(vocab_)) {
        throw Error("batched prefill returned an unexpected logits shape",
                    ExitCode::failure, "batch");
    }
    const float * row = logits.data() + (logits.size() - static_cast<size_t>(vocab_));
    std::vector<float> filtered;
    if (job->request.logits_filter) {
        filtered.assign(row, row + vocab_);
        job->request.logits_filter(filtered, job->generated_tokens);
        row = filtered.data();
    }
    const int32_t token = job->sampler->sample(row, vocab_, job->history);
    job->input_token = token;
    job->active = true;
    emit_token(job, token, prompt, 0.0, row);
    if (job->done) job->active = false;
}

void BatchScheduler::decode_step(
    const std::vector<std::shared_ptr<Job>> & jobs) {
    std::vector<int32_t> tokens;
    std::vector<int64_t> sequences;
    std::vector<int64_t> positions;
    std::vector<std::shared_ptr<Job>> live;
    for (const auto & job : jobs) {
        if (job->done || !job->active) continue;
        if (cancelled(job)) {
            abort_job(job, "cancelled");
            continue;
        }
        tokens.push_back(job->input_token);
        sequences.push_back(job->slot);
        positions.push_back(job->kv_position);
        live.push_back(job);
    }
    if (live.empty()) return;
    std::vector<float> logits;
    int64_t rows = 0;
    const int64_t started = now_ns();
    {
        std::lock_guard<std::mutex> lock(model_mutex_);
        logits = forward_(tokens, sequences, positions, &rows, LogitRows::all);
    }
    const int64_t count = static_cast<int64_t>(live.size());
    if (rows != count ||
        logits.size() != static_cast<size_t>(count * vocab_)) {
        throw Error("batched decode returned an unexpected logits shape",
                    ExitCode::failure, "batch");
    }
    const double seconds = static_cast<double>(now_ns() - started) / 1e9;
    for (int64_t index = 0; index < count; ++index) {
        const std::shared_ptr<Job> & job = live[static_cast<size_t>(index)];
        if (cancelled(job)) {
            abort_job(job, "cancelled");
            continue;
        }
        std::vector<float> filtered;
        const float * row = logits.data() + static_cast<size_t>(index * vocab_);
        if (job->request.logits_filter) {
            filtered.assign(row, row + vocab_);
            job->request.logits_filter(filtered, job->generated_tokens);
            row = filtered.data();
        }
        const int32_t token = job->sampler->sample(row, vocab_, job->history);
        job->kv_position += 1;
        job->input_token = token;
        emit_token(job, token, job->kv_position, seconds, row);
        if (job->done) job->active = false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++stats_.decode_steps;
    stats_.batched_tokens += static_cast<uint64_t>(count);
    stats_.max_batch = std::max<int64_t>(stats_.max_batch, count);
}

bool BatchScheduler::take_slot_locked(const std::shared_ptr<Job> & job) {
    job->prefix_len = 0;
    const std::string & session = job->request.session_id;
    if (!session.empty()) {
        const auto found = sessions_.find(session);
        if (found != sessions_.end()) {
            job->slot = found->second.slot;
            std::vector<int32_t> cached = std::move(found->second.tokens);
            sessions_.erase(found);
            // Reuse the common prefix even when the cached KV is longer than
            // the new prompt (the stale suffix is never read) or diverges in
            // the middle. A zero common prefix still reuses the slot, but the
            // prefill overwrites it from position zero.
            const size_t limit = std::min(cached.size(), job->request.prompt.size());
            size_t common = 0;
            while (common < limit &&
                   cached[common] == job->request.prompt[common]) {
                ++common;
            }
            // Shortconv models cannot drop the tail of their recurrent state
            // or replay a token without updating it twice: only a strict
            // extension of the cached tokens is reusable. A fully cached prompt
            // is re-prefilled from zero with a state reset.
            if (prefix_must_extend_ &&
                !(cached.size() < job->request.prompt.size() &&
                  common == cached.size())) {
                common = 0;
            }
            job->prefix_len = static_cast<int64_t>(common);
            return true;
        }
    }
    if (free_slots_.empty() && max_sessions_ > 0 && !sessions_.empty()) {
        evict_lru_session_locked();
    }
    if (free_slots_.empty()) return false;
    job->slot = free_slots_.back();
    free_slots_.pop_back();
    return true;
}

void BatchScheduler::evict_lru_session_locked() {
    auto victim = sessions_.end();
    for (auto it = sessions_.begin(); it != sessions_.end(); ++it) {
        if (victim == sessions_.end() ||
            it->second.last_used < victim->second.last_used) {
            victim = it;
        }
    }
    if (victim == sessions_.end()) return;
    free_slots_.push_back(victim->second.slot);
    sessions_.erase(victim);
}

void BatchScheduler::release_slot_locked(const std::shared_ptr<Job> & job) {
    if (job->pin && !job->request.session_id.empty() && max_sessions_ > 0) {
        SessionState state;
        state.slot = job->slot;
        state.tokens = std::move(job->kv_tokens);
        state.last_used = ++session_clock_;
        sessions_[job->request.session_id] = std::move(state);
        while (static_cast<int64_t>(sessions_.size()) > max_sessions_) {
            evict_lru_session_locked();
        }
    } else {
        free_slots_.push_back(job->slot);
    }
    job->released = true;
    release_cv_.notify_all();
}

void BatchScheduler::loop() {
    while (true) {
        std::vector<std::shared_ptr<Job>> jobs;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&] {
                if (stop_) return true;
                if (!active_.empty()) return true;
                for (const auto & queue : pending_) {
                    if (!queue.empty()) return true;
                }
                return false;
            });
            if (stop_) return;
            for (int priority = 3; priority >= 0; --priority) {
                auto & queue = pending_[static_cast<size_t>(priority)];
                while (!queue.empty()) {
                    std::shared_ptr<Job> job = queue.front();
                    if (!take_slot_locked(job)) break;
                    queue.pop_front();
                    job->pin = !job->request.session_id.empty() && max_sessions_ > 0;
                    if (job->prefix_len > 0) {
                        ++stats_.prefix_hits;
                        stats_.prefix_tokens += job->prefix_len;
                    }
                    lock.unlock();
                    try {
                        prefill(job);
                    } catch (const std::exception & error) {
                        job->pin = false;
                        fail(job, error.what());
                    }
                    lock.lock();
                    if (job->done) {
                        release_slot_locked(job);
                    } else {
                        active_.push_back(job);
                    }
                }
            }
            jobs = active_;
        }
        if (!jobs.empty()) {
            try {
                decode_step(jobs);
            } catch (const std::exception & error) {
                for (const auto & job : jobs) fail(job, error.what());
            }
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = active_.begin(); it != active_.end();) {
                if ((*it)->done) {
                    release_slot_locked(*it);
                    it = active_.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
}

void BatchScheduler::run(const Request & request, GenerationResult & result,
                         const TextCallback & on_text,
                         const TokenCallback & on_token) {
    if (request.prompt.empty()) {
        throw UsageError("batch request requires a non-empty prompt");
    }
    if (request.max_new_tokens < 0) {
        throw UsageError("batch request requires a non-negative token limit");
    }
    if (static_cast<int64_t>(request.prompt.size()) > context_) {
        throw UnsupportedOperationError("batch prompt exceeds the context");
    }
    auto job = std::make_shared<Job>();
    job->request = request;
    job->request.max_new_tokens = std::min<int64_t>(
        request.max_new_tokens,
        std::max<int64_t>(0, context_ - static_cast<int64_t>(request.prompt.size())));
    job->cancel = std::make_shared<std::atomic<bool>>(false);
    job->sampler = std::make_unique<Sampler>(request.sampler, request.sampler.seed);
    if (request.token_text) {
        job->stop = std::make_unique<StopController>(request.stop_strings);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) throw Error("batch scheduler is stopped", ExitCode::failure, "batch");
        pending_[static_cast<size_t>(clamp_priority(request.priority))].push_back(job);
        ++stats_.requests;
    }
    cv_.notify_one();

    result = GenerationResult();
    result.prompt_tokens = request.prompt;
    bool finished = false;
    std::exception_ptr callback_error;
    while (!finished) {
        Event event;
        {
            std::unique_lock<std::mutex> lock(job->mutex);
            job->cv.wait(lock, [&] {
                return !job->events.empty() || job->done;
            });
            if (job->events.empty()) {
                if (job->done) break;
                continue;
            }
            event = std::move(job->events.front());
            job->events.pop_front();
        }
        switch (event.kind) {
        case Event::Kind::token: {
            StepResult step;
            step.token = event.token;
            step.position = event.position;
            step.seconds = event.seconds;
            if (event.has_logprob) {
                step.has_logprob = true;
                step.logprob = event.logprob;
                step.top_logprobs.reserve(event.top_logprobs.size());
                for (const TokenLogprob & entry : event.top_logprobs) {
                    step.top_logprobs.emplace_back(entry.token, entry.logprob);
                }
            }
            result.steps.push_back(step);
            result.generated_tokens.push_back(event.token);
            if (!callback_error && on_token) {
                try {
                    on_token(event.token, event.position);
                } catch (...) {
                    callback_error = std::current_exception();
                    job->cancel->store(true);
                }
            }
            break;
        }
        case Event::Kind::text:
            result.output_text += event.text;
            if (!callback_error && on_text) {
                try {
                    on_text(event.text);
                } catch (...) {
                    callback_error = std::current_exception();
                    job->cancel->store(true);
                }
            }
            break;
        case Event::Kind::error:
            throw Error(event.text, ExitCode::failure, "batch");
        case Event::Kind::done:
            finished = true;
            break;
        }
    }
    {
        // Return only after the scheduler has released the slot and updated
        // the pinned-session/prefix-cache bookkeeping observed by stats().
        std::unique_lock<std::mutex> lock(mutex_);
        release_cv_.wait(lock, [&] { return job->released; });
    }
    {
        std::lock_guard<std::mutex> lock(job->mutex);
        result.finish_reason = job->finish_reason;
        result.stop_reason = job->stop_reason;
        result.prefill_seconds = job->prefill_seconds;
        result.total_seconds = job->total_seconds;
    }
    if (callback_error) std::rethrow_exception(callback_error);
}

void BatchScheduler::stop() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) return;
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    std::vector<std::shared_ptr<Job>> remaining;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto & queue : pending_) {
            while (!queue.empty()) {
                remaining.push_back(queue.front());
                queue.pop_front();
            }
        }
        for (const auto & job : active_) remaining.push_back(job);
        active_.clear();
    }
    for (const auto & job : remaining) {
        fail(job, "batch scheduler stopped");
    }
}

}  // namespace ih
