#pragma once

#include <cstdint>
#include <fstream>
#include <memory>
#include <optional>
#include <string>

#include "json.hpp"

namespace ih {

struct TraceEvent {
    std::string event;
    std::optional<std::string> phase;
    std::optional<int64_t> token;
    std::optional<int64_t> layer;
    std::optional<std::string> operation;
    std::optional<int64_t> duration_ns;
    std::string clock = "host_monotonic";
    Json fields = Json::object();

    Json describe(int64_t host_time_ns) const;
};

class TraceSink {
public:
    virtual ~TraceSink() = default;
    virtual void emit(const TraceEvent & event) = 0;
    virtual void close() {}
};

class NullTraceSink : public TraceSink {
public:
    void emit(const TraceEvent &) override {}
};

// Append-only JSONL evidence. Host timestamps only: device timestamps require
// an explicit clock calibration record and are not mixed here.
class JsonlTraceSink : public TraceSink {
public:
    explicit JsonlTraceSink(const std::string & path);
    void emit(const TraceEvent & event) override;
    void close() override;
    int64_t count() const { return count_; }

private:
    std::ofstream out_;
    int64_t origin_ns_ = 0;
    int64_t count_ = 0;
};

} // namespace ih
