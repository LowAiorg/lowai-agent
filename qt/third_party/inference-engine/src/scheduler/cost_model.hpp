#pragma once

#include "scheduler/types.hpp"

namespace ih::sched {

class CostModel {
public:
    virtual ~CostModel() = default;
    virtual CostEstimate estimate(const Task & task, const DeviceCaps & device,
                                  const RuntimeSnapshot & snapshot) const = 0;
};

// First UMA-aware approximation. It is deliberately simple: latency plus the
// dominant resource, with utilisation reducing the effective rate. UMA devices
// share DRAM, so the contention factor is applied to both CPU and iGPU.
class LinearCostModel : public CostModel {
public:
    CostEstimate estimate(const Task & task, const DeviceCaps & device,
                          const RuntimeSnapshot & snapshot) const override;
};

} // namespace ih::sched
