#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ih::sched {

using DeviceId = uint32_t;
using TaskId = uint64_t;

enum class BackendKind { cpu, opencl, vulkan };
enum class OpKind { matvec, expert_gate_up, expert_down, attention, other };

struct DeviceCaps {
    DeviceId id = 0;
    BackendKind kind = BackendKind::cpu;
    std::string name;
    uint64_t budget_bytes = 0;
    bool host_unified = true;
    bool fp16 = false;
    bool async_submit = false;
    double peak_flops = 1.0;          // effective, not theoretical
    double bandwidth_bytes_s = 1.0;   // effective read/write stream
    double submit_latency_s = 0.0;
};

struct ExpertKey {
    uint32_t layer = 0;
    uint32_t expert = 0;
};

// One (token, expert, weight) routing entry. The scheduler may group these
// into tasks but must never change the router's selection or weight.
struct RouteItem {
    uint32_t token = 0;
    uint32_t expert = 0;
    float weight = 0.0f;
};

struct Task {
    TaskId id = 0;
    OpKind op = OpKind::other;
    uint32_t layer = 0;
    uint64_t bytes = 0;
    double flops = 0.0;
    std::vector<RouteItem> route;
};

struct Assignment {
    TaskId task = 0;
    DeviceId device = 0;
};

struct Plan {
    std::vector<Assignment> assignments;
    bool validated = false;
};

struct RuntimeSnapshot {
    double cpu_util = 0.0;
    double gpu_util = 0.0;
};

struct CostEstimate {
    double seconds = 0.0;
    double uncertainty = 0.0;
};

} // namespace ih::sched
