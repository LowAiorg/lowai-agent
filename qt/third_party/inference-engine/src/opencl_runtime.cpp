#include "opencl_runtime.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <sys/utsname.h>

#include "errors.hpp"
#include "sha256.hpp"
#include "util.hpp"

#ifdef IH_HAVE_OPENCL
#include <CL/cl.h>
#endif

#ifndef CL_DEVICE_PCI_BUS_INFO_KHR
#define CL_DEVICE_PCI_BUS_INFO_KHR 0x410F
#endif
#ifndef CL_DEVICE_SUB_GROUP_SIZES_INTEL
#define CL_DEVICE_SUB_GROUP_SIZES_INTEL 0x4108
#endif
#ifndef CL_DEVICE_MAX_NUM_SUB_GROUPS
#define CL_DEVICE_MAX_NUM_SUB_GROUPS 0x105C
#endif

namespace ih {

#ifdef IH_HAVE_OPENCL
namespace {

// Lab opt-in: the engine only selects GPU devices by default. Setting
// IH_OPENCL_ALLOW_CPU=1 lets a CPU OpenCL runtime (PoCL) exercise the same
// kernels on hosts without a supported GPU. It is never enabled implicitly.
bool allow_cpu_opencl_device() {
    const char * value = std::getenv("IH_OPENCL_ALLOW_CPU");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

cl_device_type selectable_device_type() {
    return allow_cpu_opencl_device() ? CL_DEVICE_TYPE_ALL : CL_DEVICE_TYPE_GPU;
}

std::string cl_error(cl_int code) { return "OpenCL error " + std::to_string(code); }

std::string device_string(cl_device_id device, cl_device_info parameter) {
    size_t size = 0;
    if (clGetDeviceInfo(device, parameter, 0, nullptr, &size) != CL_SUCCESS || size <= 1) {
        return {};
    }
    std::string text(size, '\0');
    if (clGetDeviceInfo(device, parameter, size, text.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    while (!text.empty() && text.back() == '\0') text.pop_back();
    return text;
}

template <typename T>
std::optional<T> device_scalar(cl_device_id device, cl_device_info parameter) {
    T value{};
    if (clGetDeviceInfo(device, parameter, sizeof(T), &value, nullptr) != CL_SUCCESS) {
        return std::nullopt;
    }
    return value;
}

template <typename T>
std::vector<T> device_array(cl_device_id device, cl_device_info parameter) {
    size_t size = 0;
    if (clGetDeviceInfo(device, parameter, 0, nullptr, &size) != CL_SUCCESS || size == 0 ||
        size % sizeof(T) != 0) {
        return {};
    }
    std::vector<T> values(size / sizeof(T));
    if (clGetDeviceInfo(device, parameter, size, values.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    return values;
}

std::string platform_string(cl_platform_id platform, cl_platform_info parameter) {
    size_t size = 0;
    if (clGetPlatformInfo(platform, parameter, 0, nullptr, &size) != CL_SUCCESS || size <= 1) {
        return {};
    }
    std::string text(size, '\0');
    if (clGetPlatformInfo(platform, parameter, size, text.data(), nullptr) != CL_SUCCESS) {
        return {};
    }
    while (!text.empty() && text.back() == '\0') text.pop_back();
    return text;
}

std::optional<std::string> render_node_for(const std::string & bdf) {
    static const std::regex pattern(R"(([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])$)");
    std::error_code error;
    for (const auto & entry : std::filesystem::directory_iterator("/sys/class/drm", error)) {
        const std::string name = entry.path().filename().string();
        if (!starts_with(name, "renderD")) continue;
        std::error_code link_error;
        const auto target = std::filesystem::canonical(entry.path() / "device", link_error);
        if (link_error) continue;
        std::smatch match;
        const std::string target_text = target.string();
        if (std::regex_search(target_text, match, pattern) &&
            to_lower(match[1].str()) == to_lower(bdf)) {
            return entry.path().string();
        }
    }
    return std::nullopt;
}

cl_context create_context(cl_platform_id platform, cl_device_id device) {
    cl_int error = CL_SUCCESS;
    const cl_context_properties properties[] = {
        CL_CONTEXT_PLATFORM, reinterpret_cast<cl_context_properties>(platform), 0};
    cl_context context = clCreateContext(properties, 1, &device, nullptr, nullptr, &error);
    if (context == nullptr || error != CL_SUCCESS) {
        throw DeviceUnavailableError("clCreateContext failed: " + cl_error(error));
    }
    return context;
}

cl_command_queue create_queue(cl_context context, cl_device_id device, bool profiling) {
    cl_int error = CL_SUCCESS;
    const cl_queue_properties properties[] = {
        CL_QUEUE_PROPERTIES,
        profiling ? static_cast<cl_queue_properties>(CL_QUEUE_PROFILING_ENABLE) : 0, 0};
    cl_command_queue queue =
        clCreateCommandQueueWithProperties(context, device, properties, &error);
    if (queue == nullptr || error != CL_SUCCESS) {
        throw DeviceUnavailableError("clCreateCommandQueue failed: " + cl_error(error));
    }
    return queue;
}

} // namespace
#endif // IH_HAVE_OPENCL

Json KernelLaunch::describe() const {
    Json out = Json::object();
    out["sequence"] = sequence;
    out["name"] = name;
    out["global"] = json_uint_array(global);
    out["local"] = json_uint_array(local);
    out["has_device_times"] = has_device_times;
    out["host_enqueue_ns"] = host_enqueue_ns;
    out["host_finish_ns"] = host_finish_ns;
    out["wall_seconds"] = wall_seconds;
    out["device_seconds"] = device_seconds;
    if (has_device_times) {
        out["queued_ns"] = queued_ns;
        out["submit_ns"] = submit_ns;
        out["start_ns"] = start_ns;
        out["end_ns"] = end_ns;
        out["queue_wait_ns"] = submit_ns - queued_ns;
        out["start_delay_ns"] = start_ns - submit_ns;
    }
    return out;
}

bool OpenCLDeviceInfo::supports_intel_sg8_blocks() const {
    const std::string list = " " + extensions + " ";
    return fp16 && std::find(subgroup_sizes.begin(), subgroup_sizes.end(), 8u) != subgroup_sizes.end() &&
           list.find(" cl_khr_subgroups ") != std::string::npos &&
           list.find(" cl_intel_required_subgroup_size ") != std::string::npos &&
           list.find(" cl_intel_subgroups ") != std::string::npos;
}

Json OpenCLDeviceInfo::describe() const {
    Json out = Json::object();
    out["name"] = name;
    out["vendor"] = vendor;
    out["vendor_id"] = static_cast<uint64_t>(vendor_id);
    out["version"] = version;
    out["driver_version"] = driver_version;
    out["opencl_c_version"] = opencl_c_version;
    out["platform"] = platform_name;
    out["compute_units"] = static_cast<uint64_t>(compute_units);
    out["max_clock_mhz"] = static_cast<uint64_t>(max_clock_mhz);
    out["max_workgroup_size"] = max_workgroup_size;
    out["local_memory_bytes"] = local_memory_bytes;
    out["global_memory_bytes"] = global_memory_bytes;
    out["max_alloc_bytes"] = max_alloc_bytes;
    out["fp16"] = fp16;
    out["half_storage"] = half_storage;
    out["half_storage_forced"] = half_storage_forced;
    Json sizes = Json::array();
    for (uint32_t size : subgroup_sizes) sizes.push_back(static_cast<uint64_t>(size));
    out["subgroup_sizes"] = sizes;
    out["max_num_subgroups"] = static_cast<uint64_t>(max_num_subgroups);
    out["pci_bdf"] = pci_bdf ? Json(*pci_bdf) : Json(nullptr);
    out["render_node"] = render_node ? Json(*render_node) : Json(nullptr);
    out["extensions"] = json_string_array(split(extensions, ' '));
    return out;
}

KernelArg KernelArg::buffer_arg(void * buffer) {
    KernelArg arg;
    arg.kind = Kind::buffer;
    arg.buffer = buffer;
    return arg;
}

KernelArg KernelArg::float_arg(float value) {
    KernelArg arg;
    arg.kind = Kind::float_value;
    arg.float_value = value;
    return arg;
}

KernelArg KernelArg::int_arg(int32_t value) {
    KernelArg arg;
    arg.kind = Kind::int_value;
    arg.int_value = value;
    return arg;
}

#ifdef IH_HAVE_OPENCL

struct OpenCLRuntime::Impl {
    cl_platform_id platform = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    bool profiling = true;
    int64_t host_origin_ns = 0;
    std::map<std::string, cl_kernel> kernels;
    std::map<cl_kernel, std::string> kernel_names;
    std::vector<cl_mem> buffers;
    std::vector<KernelLaunch> launches;
    uint64_t calls = 0;
    uint64_t written = 0;
    uint64_t read = 0;
    uint64_t finishes = 0;
    uint64_t write_calls = 0;
    uint64_t read_calls = 0;
    uint64_t pending_launches = 0;
    double upload_seconds = 0.0;
    double write_seconds = 0.0;

    ~Impl() {
        for (auto & entry : kernels) {
            if (entry.second != nullptr) clReleaseKernel(entry.second);
        }
        kernels.clear();
        if (program != nullptr) clReleaseProgram(program);
        for (cl_mem buffer : buffers) {
            if (buffer != nullptr) clReleaseMemObject(buffer);
        }
        buffers.clear();
        if (queue != nullptr) clReleaseCommandQueue(queue);
        if (context != nullptr) clReleaseContext(context);
    }
};

namespace {

OpenCLDeviceInfo fill_device_info(cl_platform_id platform, cl_device_id device,
                                  uint32_t platform_index, uint32_t device_index) {
    OpenCLDeviceInfo info;
    info.platform_name = platform_string(platform, CL_PLATFORM_NAME);
    info.name = device_string(device, CL_DEVICE_NAME);
    info.vendor = device_string(device, CL_DEVICE_VENDOR);
    info.version = device_string(device, CL_DEVICE_VERSION);
    info.driver_version = device_string(device, CL_DRIVER_VERSION);
    info.opencl_c_version = device_string(device, CL_DEVICE_OPENCL_C_VERSION);
    info.extensions = device_string(device, CL_DEVICE_EXTENSIONS);
    info.vendor_id = device_scalar<cl_uint>(device, CL_DEVICE_VENDOR_ID).value_or(0);
    info.compute_units = device_scalar<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS).value_or(0);
    info.max_clock_mhz =
        device_scalar<cl_uint>(device, CL_DEVICE_MAX_CLOCK_FREQUENCY).value_or(0);
    info.max_workgroup_size =
        device_scalar<size_t>(device, CL_DEVICE_MAX_WORK_GROUP_SIZE).value_or(0);
    info.local_memory_bytes =
        device_scalar<cl_ulong>(device, CL_DEVICE_LOCAL_MEM_SIZE).value_or(0);
    info.global_memory_bytes =
        device_scalar<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE).value_or(0);
    info.max_alloc_bytes =
        device_scalar<cl_ulong>(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE).value_or(0);
    info.fp16 = info.extensions.find("cl_khr_fp16") != std::string::npos;
    const char * half_override = std::getenv("IH_OPENCL_HALF_STORAGE");
    info.half_storage_forced =
        !info.fp16 && half_override != nullptr && std::strcmp(half_override, "1") == 0;
    info.half_storage = info.fp16 || info.half_storage_forced;
    const auto subgroup_values = device_array<cl_uint>(device, CL_DEVICE_SUB_GROUP_SIZES_INTEL);
    std::set<uint32_t> unique;
    for (cl_uint value : subgroup_values) {
        if (value > 0) unique.insert(value);
    }
    info.subgroup_sizes.assign(unique.begin(), unique.end());
    info.max_num_subgroups =
        device_scalar<cl_uint>(device, CL_DEVICE_MAX_NUM_SUB_GROUPS).value_or(0);
    if (info.extensions.find("cl_khr_pci_bus_info") != std::string::npos) {
        cl_uint pci[4] = {0, 0, 0, 0};
        if (clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(pci), pci, nullptr) ==
            CL_SUCCESS) {
            char buffer[32];
            std::snprintf(buffer, sizeof(buffer), "%04x:%02x:%02x.%x", pci[0], pci[1], pci[2],
                          pci[3]);
            info.pci_bdf = buffer;
            info.render_node = render_node_for(*info.pci_bdf);
        }
    }
    (void)platform_index;
    (void)device_index;
    return info;
}

} // namespace

OpenCLDeviceInfo select_opencl_device(const std::optional<std::string> & device_filter) {
    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS || platform_count == 0) {
        throw DeviceUnavailableError("no OpenCL platforms returned by the ICD loader");
    }
    std::vector<cl_platform_id> platforms(platform_count);
    if (clGetPlatformIDs(platform_count, platforms.data(), nullptr) != CL_SUCCESS) {
        throw DeviceUnavailableError("clGetPlatformIDs failed while enumerating platforms");
    }
    struct Candidate {
        OpenCLDeviceInfo info;
        cl_platform_id platform = nullptr;
        cl_device_id device = nullptr;
    };
    std::vector<Candidate> candidates;
    for (cl_uint platform_index = 0; platform_index < platform_count; ++platform_index) {
        cl_uint device_count = 0;
        if (clGetDeviceIDs(platforms[platform_index], CL_DEVICE_TYPE_ALL, 0, nullptr,
                           &device_count) != CL_SUCCESS ||
            device_count == 0) {
            continue;
        }
        std::vector<cl_device_id> devices(device_count);
        if (clGetDeviceIDs(platforms[platform_index], CL_DEVICE_TYPE_ALL, device_count,
                           devices.data(), nullptr) != CL_SUCCESS) {
            continue;
        }
        for (cl_uint device_index = 0; device_index < device_count; ++device_index) {
            const auto type = device_scalar<cl_device_type>(devices[device_index], CL_DEVICE_TYPE);
            if (!type || (*type & selectable_device_type()) == 0) {
                continue; // never select a CPU device unless IH_OPENCL_ALLOW_CPU=1
            }
            Candidate candidate;
            candidate.info = fill_device_info(platforms[platform_index], devices[device_index],
                                              platform_index, device_index);
            if (device_filter &&
                to_lower(candidate.info.name).find(to_lower(*device_filter)) ==
                    std::string::npos) {
                continue;
            }
            candidate.platform = platforms[platform_index];
            candidate.device = devices[device_index];
            candidates.push_back(std::move(candidate));
        }
    }
    if (candidates.empty()) {
        throw DeviceUnavailableError("no selectable OpenCL GPU device");
    }
    const Candidate * selected = &candidates.front();
    for (const auto & candidate : candidates) {
        if (candidate.info.vendor_id == 0x8086) {
            selected = &candidate;
            break;
        }
    }
    // Keep the IDs out of the public struct by re-resolving them in the
    // constructor through name/vendor. Both are stable for the process.
    OpenCLDeviceInfo info = selected->info;
    info.platform_name = platform_string(selected->platform, CL_PLATFORM_NAME);
    return info;
}

OpenCLRuntime::OpenCLRuntime(const OpenCLDeviceInfo & device, bool profiling)
    : impl_(new Impl()), device_(device) {
    impl_->profiling = profiling;
    impl_->host_origin_ns = monotonic_ns();
    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS || platform_count == 0) {
        throw DeviceUnavailableError("no OpenCL platforms returned by the ICD loader");
    }
    std::vector<cl_platform_id> platforms(platform_count);
    if (clGetPlatformIDs(platform_count, platforms.data(), nullptr) != CL_SUCCESS) {
        throw DeviceUnavailableError("clGetPlatformIDs failed while creating the context");
    }
    bool found = false;
    const cl_device_type device_type = selectable_device_type();
    for (cl_platform_id platform : platforms) {
        cl_uint device_count = 0;
        if (clGetDeviceIDs(platform, device_type, 0, nullptr, &device_count) != CL_SUCCESS ||
            device_count == 0) {
            continue;
        }
        std::vector<cl_device_id> devices(device_count);
        if (clGetDeviceIDs(platform, device_type, device_count, devices.data(), nullptr) !=
            CL_SUCCESS) {
            continue;
        }
        for (cl_device_id candidate : devices) {
            const std::string name = device_string(candidate, CL_DEVICE_NAME);
            const std::string version = device_string(candidate, CL_DEVICE_VERSION);
            const std::string driver = device_string(candidate, CL_DRIVER_VERSION);
            if (name == device_.name && version == device_.version &&
                driver == device_.driver_version &&
                platform_string(platform, CL_PLATFORM_NAME) == device_.platform_name) {
                impl_->platform = platform;
                impl_->device = candidate;
                found = true;
                break;
            }
        }
        if (found) break;
    }
    if (!found) {
        throw DeviceUnavailableError("the selected OpenCL device is no longer available");
    }
    impl_->context = create_context(impl_->platform, impl_->device);
    impl_->queue = create_queue(impl_->context, impl_->device, profiling);
}

OpenCLRuntime::~OpenCLRuntime() = default;

KernelBuildInfo OpenCLRuntime::build(const std::string & source, const std::string & options) {
    if (impl_->program != nullptr) {
        for (auto & entry : impl_->kernels) {
            clReleaseKernel(entry.second);
        }
        impl_->kernels.clear();
        clReleaseProgram(impl_->program);
        impl_->program = nullptr;
    }
    KernelBuildInfo info;
    info.options = options;
    info.source_sha256 = Sha256::hex(source);
    info.cache_key = "sha256:" + Sha256::hex(source + "\0" + options + "\0" + device_.name + "\0" +
                                             device_.version + "\0" + device_.driver_version);
    cl_int error = CL_SUCCESS;
    const char * pointer = source.c_str();
    const size_t length = source.size();
    impl_->program = clCreateProgramWithSource(impl_->context, 1, &pointer, &length, &error);
    if (impl_->program == nullptr || error != CL_SUCCESS) {
        throw DeviceUnavailableError("clCreateProgramWithSource failed: " + cl_error(error));
    }
    const int64_t started = monotonic_ns();
    const cl_int result = clBuildProgram(impl_->program, 1, &impl_->device,
                                         options.empty() ? nullptr : options.c_str(), nullptr,
                                         nullptr);
    info.build_seconds = static_cast<double>(monotonic_ns() - started) / 1e9;
    size_t log_size = 0;
    if (clGetProgramBuildInfo(impl_->program, impl_->device, CL_PROGRAM_BUILD_LOG, 0, nullptr,
                              &log_size) == CL_SUCCESS &&
        log_size > 1) {
        std::string log(log_size, '\0');
        if (clGetProgramBuildInfo(impl_->program, impl_->device, CL_PROGRAM_BUILD_LOG, log_size,
                                  log.data(), nullptr) == CL_SUCCESS) {
            while (!log.empty() && log.back() == '\0') log.pop_back();
            info.build_log = log;
        }
    }
    if (result != CL_SUCCESS) {
        throw DeviceUnavailableError("clBuildProgram failed: " + cl_error(result) + "\n" +
                                     info.build_log.substr(0, 4000));
    }
    return info;
}

void * OpenCLRuntime::kernel(const std::string & name) {
    if (impl_->program == nullptr) {
        throw DeviceUnavailableError("no OpenCL program has been built");
    }
    const auto existing = impl_->kernels.find(name);
    if (existing != impl_->kernels.end()) {
        return existing->second;
    }
    cl_int error = CL_SUCCESS;
    cl_kernel handle = clCreateKernel(impl_->program, name.c_str(), &error);
    if (handle == nullptr || error != CL_SUCCESS) {
        throw DeviceUnavailableError("clCreateKernel(" + name + ") failed: " + cl_error(error));
    }
    impl_->kernels[name] = handle;
    impl_->kernel_names[handle] = name;
    return handle;
}

void * OpenCLRuntime::create_buffer(const void * data, size_t bytes) {
    const int64_t started = monotonic_ns();
    cl_int error = CL_SUCCESS;
    cl_mem buffer = clCreateBuffer(impl_->context,
                                   CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes,
                                   const_cast<void *>(data), &error);
    if (buffer == nullptr || error != CL_SUCCESS) {
        throw DeviceUnavailableError("clCreateBuffer failed: " + cl_error(error));
    }
    impl_->upload_seconds += static_cast<double>(monotonic_ns() - started) / 1e9;
    impl_->buffers.push_back(buffer);
    impl_->written += bytes;
    return buffer;
}

void * OpenCLRuntime::create_buffer_host(const void * data, size_t bytes) {
    const int64_t started = monotonic_ns();
    cl_int error = CL_SUCCESS;
    cl_mem buffer = clCreateBuffer(impl_->context,
                                   CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, bytes,
                                   const_cast<void *>(data), &error);
    if (buffer == nullptr || error != CL_SUCCESS) {
        throw DeviceUnavailableError("clCreateBuffer(USE_HOST_PTR) failed: " +
                                     cl_error(error));
    }
    impl_->upload_seconds += static_cast<double>(monotonic_ns() - started) / 1e9;
    impl_->buffers.push_back(buffer);
    return buffer;
}

void * OpenCLRuntime::create_empty_buffer(size_t bytes) {
    cl_int error = CL_SUCCESS;
    cl_mem buffer = clCreateBuffer(impl_->context, CL_MEM_READ_WRITE, bytes, nullptr, &error);
    if (buffer == nullptr || error != CL_SUCCESS) {
        throw DeviceUnavailableError("clCreateBuffer(" + std::to_string(bytes) +
                                     ") failed: " + cl_error(error));
    }
    impl_->buffers.push_back(buffer);
    return buffer;
}

void * OpenCLRuntime::create_sub_buffer(void * parent, size_t origin, size_t bytes) {
    if (parent == nullptr || bytes == 0) {
        throw DeviceUnavailableError("invalid sub-buffer view");
    }
    cl_buffer_region region{origin, bytes};
    cl_int error = CL_SUCCESS;
    cl_mem buffer = clCreateSubBuffer(static_cast<cl_mem>(parent),
                                      CL_MEM_READ_WRITE, CL_BUFFER_CREATE_TYPE_REGION,
                                      &region, &error);
    if (buffer == nullptr || error != CL_SUCCESS) {
        throw DeviceUnavailableError("clCreateSubBuffer(" + std::to_string(origin) + "," +
                                     std::to_string(bytes) + ") failed: " + cl_error(error));
    }
    impl_->buffers.push_back(buffer);
    return buffer;
}

void OpenCLRuntime::release_buffer(void * buffer) {
    if (buffer == nullptr) return;
    auto & buffers = impl_->buffers;
    const auto position = std::find(buffers.begin(), buffers.end(), static_cast<cl_mem>(buffer));
    if (position != buffers.end()) buffers.erase(position);
    clReleaseMemObject(static_cast<cl_mem>(buffer));
}

void OpenCLRuntime::write_buffer(void * buffer, const void * data, size_t bytes) {
    write_buffer(buffer, data, bytes, 0);
}

void OpenCLRuntime::write_buffer(void * buffer, const void * data, size_t bytes, size_t offset) {
    if (impl_->pending_launches > 0) {
        clFlush(impl_->queue);
        impl_->pending_launches = 0;
    }
    const int64_t started = monotonic_ns();
    const cl_int error = clEnqueueWriteBuffer(impl_->queue, static_cast<cl_mem>(buffer), CL_TRUE,
                                              offset, bytes, data, 0, nullptr, nullptr);
    if (error != CL_SUCCESS) {
        throw DeviceUnavailableError("clEnqueueWriteBuffer failed: " + cl_error(error));
    }
    impl_->write_seconds += static_cast<double>(monotonic_ns() - started) / 1e9;
    impl_->written += bytes;
    ++impl_->write_calls;
}

void OpenCLRuntime::read_buffer(void * buffer, void * data, size_t bytes) {
    if (impl_->pending_launches > 0) {
        clFlush(impl_->queue);
        impl_->pending_launches = 0;
    }
    const cl_int error = clEnqueueReadBuffer(impl_->queue, static_cast<cl_mem>(buffer), CL_TRUE, 0,
                                             bytes, data, 0, nullptr, nullptr);
    if (error != CL_SUCCESS) {
        throw DeviceUnavailableError("clEnqueueReadBuffer failed: " + cl_error(error));
    }
    impl_->read += bytes;
    ++impl_->read_calls;
}

RunStats OpenCLRuntime::run(void * kernel_handle, const std::vector<size_t> & global,
                            const std::vector<size_t> & local,
                            const std::vector<KernelArg> & args) {
    cl_kernel handle = static_cast<cl_kernel>(kernel_handle);
    for (size_t index = 0; index < args.size(); ++index) {
        const KernelArg & arg = args[index];
        cl_int error = CL_SUCCESS;
        if (arg.kind == KernelArg::Kind::buffer) {
            cl_mem memory = static_cast<cl_mem>(arg.buffer);
            error = clSetKernelArg(handle, static_cast<cl_uint>(index), sizeof(memory), &memory);
        } else if (arg.kind == KernelArg::Kind::float_value) {
            error = clSetKernelArg(handle, static_cast<cl_uint>(index), sizeof(float),
                                   &arg.float_value);
        } else {
            error = clSetKernelArg(handle, static_cast<cl_uint>(index), sizeof(int32_t),
                                   &arg.int_value);
        }
        if (error != CL_SUCCESS) {
            throw DeviceUnavailableError("clSetKernelArg(" + std::to_string(index) +
                                         ") failed: " + cl_error(error));
        }
    }
    const auto name = [&]() -> const char * {
        const auto it = impl_->kernel_names.find(handle);
        return it == impl_->kernel_names.end() ? "unnamed" : it->second.c_str();
    };
    if (std::getenv("IH_OPENCL_DEBUG") != nullptr) {
        std::fprintf(stderr, "OPENCL %s global=[", name());
        for (size_t index = 0; index < global.size(); ++index) {
            std::fprintf(stderr, "%s%zu", index ? "," : "", global[index]);
        }
        std::fprintf(stderr, "] local=[");
        for (size_t index = 0; index < local.size(); ++index) {
            std::fprintf(stderr, "%s%zu", index ? "," : "", local[index]);
        }
        std::fprintf(stderr, "]\n");
    }
    // The in-order queue already tracks dependencies. Only the profiler
    // consumes events and launch metadata (hundreds of dispatches per token).
    const int64_t host_enqueue = impl_->profiling ? monotonic_ns() - impl_->host_origin_ns : 0;
    cl_event event = nullptr;
    const cl_int error = clEnqueueNDRangeKernel(
        impl_->queue, handle, static_cast<cl_uint>(global.size()), nullptr, global.data(),
        local.empty() ? nullptr : local.data(), 0, nullptr, impl_->profiling ? &event : nullptr);
    if (error != CL_SUCCESS) {
        std::string detail = std::string("clEnqueueNDRangeKernel(") + name() + ") failed: " +
                             cl_error(error) + " global=[";
        for (size_t index = 0; index < global.size(); ++index) {
            detail += (index ? "," : "") + std::to_string(global[index]);
        }
        detail += "] local=[";
        for (size_t index = 0; index < local.size(); ++index) {
            detail += (index ? "," : "") + std::to_string(local[index]);
        }
        detail += "]";
        throw DeviceUnavailableError(detail);
    }
    double wall_seconds = 0.0;
    double device_seconds = 0.0;
    if (impl_->profiling && event != nullptr) {
        const cl_int wait = clWaitForEvents(1, &event);
        if (wait != CL_SUCCESS) {
            clReleaseEvent(event);
            throw DeviceUnavailableError("clWaitForEvents failed: " + cl_error(wait));
        }
        const int64_t host_finish = monotonic_ns() - impl_->host_origin_ns;
        ++impl_->finishes;
        KernelLaunch launch;
        launch.sequence = static_cast<int64_t>(impl_->launches.size());
        launch.name = name();
        launch.global = global;
        launch.local = local;
        launch.host_enqueue_ns = host_enqueue;
        launch.host_finish_ns = host_finish;
        wall_seconds = static_cast<double>(host_finish - host_enqueue) / 1e9;
        launch.wall_seconds = wall_seconds;
        cl_ulong queued = 0;
        cl_ulong submit = 0;
        cl_ulong started = 0;
        cl_ulong ended = 0;
        if (clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_QUEUED, sizeof(queued), &queued,
                                    nullptr) == CL_SUCCESS &&
            clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_SUBMIT, sizeof(submit), &submit,
                                    nullptr) == CL_SUCCESS &&
            clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(started), &started,
                                    nullptr) == CL_SUCCESS &&
            clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(ended), &ended,
                                    nullptr) == CL_SUCCESS &&
            ended >= started) {
            launch.has_device_times = true;
            launch.queued_ns = queued;
            launch.submit_ns = submit;
            launch.start_ns = started;
            launch.end_ns = ended;
        }
        clReleaseEvent(event);
        launch.device_seconds = launch.has_device_times
                                    ? static_cast<double>(launch.end_ns - launch.start_ns) / 1e9
                                    : 0.0;
        device_seconds = launch.device_seconds;
        impl_->launches.push_back(std::move(launch));
    } else {
        // In-order queue: dependent kernels are serialised by OpenCL. Waiting
        // after every dispatch turned a 2.4 s device workload into a 14 s
        // span on NEO. Flushing every launch is also expensive for MoE
        // (hundreds of small kernels per token), so batch submissions and
        // flush at blocking transfers or every 16 launches.
        ++impl_->pending_launches;
        if (impl_->pending_launches >= 16) {
            const cl_int flush = clFlush(impl_->queue);
            if (flush != CL_SUCCESS) {
                throw DeviceUnavailableError("clFlush failed: " + cl_error(flush));
            }
            impl_->pending_launches = 0;
        }
    }
    ++impl_->calls;
    return RunStats{wall_seconds, device_seconds};
}

uint64_t OpenCLRuntime::kernel_calls() const { return impl_->calls; }
uint64_t OpenCLRuntime::bytes_written() const { return impl_->written; }
uint64_t OpenCLRuntime::bytes_read() const { return impl_->read; }
uint64_t OpenCLRuntime::finish_count() const { return impl_->finishes; }
uint64_t OpenCLRuntime::buffer_count() const { return impl_->buffers.size(); }
uint64_t OpenCLRuntime::write_calls() const { return impl_->write_calls; }
uint64_t OpenCLRuntime::read_calls() const { return impl_->read_calls; }
double OpenCLRuntime::upload_seconds() const { return impl_->upload_seconds; }
double OpenCLRuntime::write_seconds() const { return impl_->write_seconds; }
bool OpenCLRuntime::profiling_enabled() const { return impl_->profiling; }
int64_t OpenCLRuntime::host_origin_ns() const { return impl_->host_origin_ns; }
const std::vector<KernelLaunch> & OpenCLRuntime::launches() const { return impl_->launches; }

#else // IH_HAVE_OPENCL

struct OpenCLRuntime::Impl {};

OpenCLDeviceInfo select_opencl_device(const std::optional<std::string> &) {
    throw DeviceUnavailableError("engine was built without OpenCL support");
}

OpenCLRuntime::OpenCLRuntime(const OpenCLDeviceInfo & device, bool)
    : impl_(new Impl()), device_(device) {
    throw DeviceUnavailableError("engine was built without OpenCL support");
}
OpenCLRuntime::~OpenCLRuntime() = default;
KernelBuildInfo OpenCLRuntime::build(const std::string &, const std::string &) {
    throw DeviceUnavailableError("engine was built without OpenCL support");
}
void * OpenCLRuntime::kernel(const std::string &) {
    throw DeviceUnavailableError("engine was built without OpenCL support");
}
void * OpenCLRuntime::create_buffer(const void *, size_t) {
    throw DeviceUnavailableError("engine was built without OpenCL support");
}
void * OpenCLRuntime::create_buffer_host(const void *, size_t) {
    throw DeviceUnavailableError("engine was built without OpenCL support");
}
void * OpenCLRuntime::create_empty_buffer(size_t) {
    throw DeviceUnavailableError("engine was built without OpenCL support");
}
void * OpenCLRuntime::create_sub_buffer(void *, size_t, size_t) {
    throw DeviceUnavailableError("engine was built without OpenCL support");
}
void OpenCLRuntime::release_buffer(void *) {}
void OpenCLRuntime::write_buffer(void *, const void *, size_t) {}
void OpenCLRuntime::write_buffer(void *, const void *, size_t, size_t) {}
void OpenCLRuntime::read_buffer(void *, void *, size_t) {}
RunStats OpenCLRuntime::run(void *, const std::vector<size_t> &, const std::vector<size_t> &,
                            const std::vector<KernelArg> &) {
    throw DeviceUnavailableError("engine was built without OpenCL support");
}
uint64_t OpenCLRuntime::kernel_calls() const { return 0; }
uint64_t OpenCLRuntime::bytes_written() const { return 0; }
uint64_t OpenCLRuntime::bytes_read() const { return 0; }
uint64_t OpenCLRuntime::finish_count() const { return 0; }
uint64_t OpenCLRuntime::buffer_count() const { return 0; }
uint64_t OpenCLRuntime::write_calls() const { return 0; }
uint64_t OpenCLRuntime::read_calls() const { return 0; }
double OpenCLRuntime::upload_seconds() const { return 0.0; }
double OpenCLRuntime::write_seconds() const { return 0.0; }
bool OpenCLRuntime::profiling_enabled() const { return false; }
int64_t OpenCLRuntime::host_origin_ns() const { return 0; }
const std::vector<KernelLaunch> & OpenCLRuntime::launches() const {
    static const std::vector<KernelLaunch> empty;
    return empty;
}

#endif // IH_HAVE_OPENCL

} // namespace ih
