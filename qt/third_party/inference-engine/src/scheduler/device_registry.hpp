#pragma once

#include <string>
#include <vector>

#include "scheduler/types.hpp"

namespace ih::sched {

class DeviceRegistry {
public:
    // Adds a device. Returns the effective id. Zero ids are auto-assigned
    // starting at 1; duplicate ids are rejected.
    DeviceId add(DeviceCaps caps);
    const DeviceCaps * find(DeviceId id) const;
    const std::vector<DeviceCaps> & devices() const { return devices_; }
    std::vector<DeviceId> by_backend(BackendKind kind) const;

private:
    std::vector<DeviceCaps> devices_;
    DeviceId next_id_ = 1;
};

} // namespace ih::sched
