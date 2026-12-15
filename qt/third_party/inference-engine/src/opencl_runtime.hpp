#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "json.hpp"

namespace ih {

struct OpenCLDeviceInfo {
    std::string name;
    std::string vendor;
    std::string version;
    std::string driver_version;
    std::string opencl_c_version;
    std::string platform_name;
    std::string extensions;
    uint32_t vendor_id = 0;
    uint32_t compute_units = 0;
    uint32_t max_clock_mhz = 0;
    uint64_t max_workgroup_size = 0;
    uint64_t local_memory_bytes = 0;
    uint64_t global_memory_bytes = 0;
    uint64_t max_alloc_bytes = 0;
    bool fp16 = false;
    // Half-precision results are only used as GGUF block storage. Some devices
    // accept half loads (vload_half) without advertising cl_khr_fp16; the lab
    // opt-in IH_OPENCL_HALF_STORAGE=1 enables those kernels explicitly.
    bool half_storage = false;
    bool half_storage_forced = false;
    std::vector<uint32_t> subgroup_sizes;
    uint32_t max_num_subgroups = 0;
    std::optional<std::string> pci_bdf;
    std::optional<std::string> render_node;

    bool supports_intel_sg8_blocks() const;
    Json describe() const;
};

// Selects a real GPU through the ICD currently active in the process. A
// non-GPU device is never selected for a GPU plan.
OpenCLDeviceInfo select_opencl_device(const std::optional<std::string> & device_filter = std::nullopt);

struct KernelBuildInfo {
    double build_seconds = 0.0;
    std::string build_log;
    std::string options;
    std::string source_sha256;
    std::string cache_key;
};

struct KernelArg {
    enum class Kind { buffer, float_value, int_value };
    Kind kind = Kind::int_value;
    void * buffer = nullptr;
    float float_value = 0.0f;
    int32_t int_value = 0;

    static KernelArg buffer_arg(void * buffer);
    static KernelArg float_arg(float value);
    static KernelArg int_arg(int32_t value);
};

struct RunStats {
    double wall_seconds = 0.0;
    double device_seconds = 0.0;
};

// One launched kernel. Device timestamps are in the OpenCL device clock
// domain; host timestamps are monotonic nanoseconds relative to the runtime
// origin. They are stored separately and are not subtracted from each other.
struct KernelLaunch {
    int64_t sequence = 0;
    std::string name;
    std::vector<uint64_t> global;
    std::vector<uint64_t> local;
    bool has_device_times = false;
    uint64_t queued_ns = 0;
    uint64_t submit_ns = 0;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    int64_t host_enqueue_ns = 0;
    int64_t host_finish_ns = 0;
    double wall_seconds = 0.0;
    double device_seconds = 0.0;

    Json describe() const;
};

// Thin OpenCL runtime for the M2 operator gate. Buffers created here are owned
// by the runtime; kernels are cached by name. The queue has profiling enabled
// so the evidence can report kernel time separately from enqueue/finish, but
// those timings are diagnostic and never a tok/s claim.
class OpenCLRuntime {
public:
    explicit OpenCLRuntime(const OpenCLDeviceInfo & device, bool profiling = true);
    ~OpenCLRuntime();

    OpenCLRuntime(const OpenCLRuntime &) = delete;
    OpenCLRuntime & operator=(const OpenCLRuntime &) = delete;

    const OpenCLDeviceInfo & device() const { return device_; }

    KernelBuildInfo build(const std::string & source, const std::string & options = "");
    void * kernel(const std::string & name);

    void * create_buffer(const void * data, size_t bytes);
    // Opt-in zero-copy path for read-only weights backed by a live mmap.
    void * create_buffer_host(const void * data, size_t bytes);
    void * create_empty_buffer(size_t bytes);
    // A view over a region of an existing buffer. Used by batched decode to
    // hand one token row at a time to kernels that assume a single sequence.
    // The caller must keep the parent alive and call release_buffer().
    void * create_sub_buffer(void * parent, size_t origin, size_t bytes);
    void release_buffer(void * buffer);
    void write_buffer(void * buffer, const void * data, size_t bytes);
    void write_buffer(void * buffer, const void * data, size_t bytes, size_t offset);
    void read_buffer(void * buffer, void * data, size_t bytes);

    RunStats run(void * kernel, const std::vector<size_t> & global,
                 const std::vector<size_t> & local, const std::vector<KernelArg> & args);

    uint64_t kernel_calls() const;
    uint64_t bytes_written() const;
    uint64_t bytes_read() const;
    uint64_t finish_count() const;
    uint64_t buffer_count() const;
    uint64_t write_calls() const;
    uint64_t read_calls() const;
    double upload_seconds() const;
    double write_seconds() const;
    bool profiling_enabled() const;
    int64_t host_origin_ns() const;
    const std::vector<KernelLaunch> & launches() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    OpenCLDeviceInfo device_;
};

} // namespace ih
