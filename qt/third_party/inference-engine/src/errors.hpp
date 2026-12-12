#pragma once

#include <stdexcept>
#include <string>

namespace ih {

enum class ExitCode : int {
    ok = 0,
    failure = 1,
    config = 2,
    unsupported = 3,
    unavailable = 4,
};

// Every engine failure carries an exit code and a category. A valid-but-
// unsupported model is never reported as a malformed container, and neither is
// silently replaced by a CPU fallback or a zero measurement.
class Error : public std::runtime_error {
public:
    Error(std::string message, ExitCode code, const char * category)
        : std::runtime_error(std::move(message)), code_(code), category_(category) {}
    ExitCode code() const noexcept { return code_; }
    const char * category() const noexcept { return category_; }

private:
    ExitCode code_;
    const char * category_;
};

class ModelFormatError : public Error {
public:
    explicit ModelFormatError(const std::string & message)
        : Error(message, ExitCode::failure, "model_format") {}
};

class UnsupportedModelError : public Error {
public:
    explicit UnsupportedModelError(const std::string & message)
        : Error(message, ExitCode::unsupported, "unsupported_model") {}
};

class TokenizerError : public Error {
public:
    explicit TokenizerError(const std::string & message)
        : Error(message, ExitCode::unsupported, "tokenizer") {}
};

class UnsupportedOperationError : public Error {
public:
    explicit UnsupportedOperationError(const std::string & message)
        : Error(message, ExitCode::unsupported, "unsupported_operation") {}
};

class KVError : public Error {
public:
    explicit KVError(const std::string & message)
        : Error(message, ExitCode::failure, "kv_cache") {}
};

class DeviceUnavailableError : public Error {
public:
    explicit DeviceUnavailableError(const std::string & message)
        : Error(message, ExitCode::unavailable, "device_unavailable") {}
};

class PlanError : public Error {
public:
    explicit PlanError(const std::string & message)
        : Error(message, ExitCode::config, "plan") {}
};

class UsageError : public Error {
public:
    explicit UsageError(const std::string & message)
        : Error(message, ExitCode::config, "usage") {}
};

} // namespace ih
