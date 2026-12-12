#pragma once

#include <optional>
#include <string>

#include "json.hpp"

namespace ih {

// M2 gate: compile the validated OpenCL C program on the real device and
// compare every operator against the C++ reference. The evidence reports
// numeric error and diagnostic kernel time; it is not a model tok/s result.
Json run_operator_checks(const std::string & model_path,
                         const std::optional<std::string> & model_sha256,
                         const std::optional<std::string> & device_filter,
                         int64_t repeat);

} // namespace ih
