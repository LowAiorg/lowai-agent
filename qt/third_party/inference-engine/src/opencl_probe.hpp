#pragma once

#include <optional>
#include <string>

#include "json.hpp"

namespace ih {

// Read-only capability probe: platform/device, FP16, subgroups, workgroup,
// local memory, PCI identity and the render node. It never compiles kernels,
// allocates model buffers or changes the ICD environment.
Json probe_opencl(const std::optional<std::string> & platform_filter = std::nullopt,
                  const std::optional<std::string> & device_filter = std::nullopt);

} // namespace ih
