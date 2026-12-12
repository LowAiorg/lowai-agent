#include "scheduler/device_registry.hpp"

#include <stdexcept>

namespace ih::sched {

DeviceId DeviceRegistry::add(DeviceCaps caps) {
    if (caps.id == 0) {
        caps.id = next_id_++;
    } else if (caps.id >= next_id_) {
        next_id_ = caps.id + 1;
    }
    for (const DeviceCaps & existing : devices_) {
        if (existing.id == caps.id) {
            throw std::invalid_argument("duplicate device id " + std::to_string(caps.id));
        }
    }
    devices_.push_back(std::move(caps));
    return devices_.back().id;
}

const DeviceCaps * DeviceRegistry::find(DeviceId id) const {
    for (const DeviceCaps & device : devices_) {
        if (device.id == id) return &device;
    }
    return nullptr;
}

std::vector<DeviceId> DeviceRegistry::by_backend(BackendKind kind) const {
    std::vector<DeviceId> ids;
    for (const DeviceCaps & device : devices_) {
        if (device.kind == kind) ids.push_back(device.id);
    }
    return ids;
}

} // namespace ih::sched
