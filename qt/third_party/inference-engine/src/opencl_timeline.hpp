#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "cpu.hpp"
#include "gpu_model.hpp"
#include "json.hpp"

namespace ih {

struct TraceRequest {
    std::string model_path;
    std::optional<std::string> model_sha256;
    std::string prompt;
    std::vector<int32_t> prompt_tokens;
    int64_t context_length = 0;
    int64_t generated_tokens = 0;
    std::string trace_path;
};

// Writes one JSONL document per launch/marker and returns aggregate evidence.
// Device and host clocks stay in separate domains; no timestamp subtraction
// across domains is used.
Json write_opencl_trace(const OpenCLModel & model, const TraceRequest & request);

} // namespace ih
