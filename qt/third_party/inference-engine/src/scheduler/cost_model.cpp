#include "scheduler/cost_model.hpp"

#include <algorithm>
#include <cmath>

namespace ih::sched {

CostEstimate LinearCostModel::estimate(const Task & task, const DeviceCaps & device,
                                       const RuntimeSnapshot & snapshot) const {
    const double util = std::clamp(device.kind == BackendKind::cpu ? snapshot.cpu_util
                                                                  : snapshot.gpu_util,
                                   0.0, 0.95);
    const double rate = 1.0 - util;
    const double compute =
        task.flops > 0.0 && device.peak_flops > 0.0 ? task.flops / (device.peak_flops * rate)
                                                    : 0.0;
    const double memory =
        task.bytes > 0 && device.bandwidth_bytes_s > 0.0
            ? static_cast<double>(task.bytes) / (device.bandwidth_bytes_s * rate)
            : 0.0;
    CostEstimate result;
    result.seconds = device.submit_latency_s + std::max(compute, memory);
    // Small-task estimates are noisy; keep the first model conservative.
    result.uncertainty = std::isfinite(result.seconds) ? 0.05 : 1.0;
    return result;
}

} // namespace ih::sched
