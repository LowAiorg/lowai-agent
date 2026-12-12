#include "opencl_probe.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <sys/utsname.h>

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
namespace {

#ifdef IH_HAVE_OPENCL

constexpr cl_device_type kGpu = CL_DEVICE_TYPE_GPU;
constexpr cl_device_type kCpu = CL_DEVICE_TYPE_CPU;

// Lab opt-in mirroring the runtime: IH_OPENCL_ALLOW_CPU=1 permits a CPU
// OpenCL device (PoCL) to be reported and selected on hosts without a GPU.
bool allow_cpu_opencl_device() {
    const char * value = std::getenv("IH_OPENCL_ALLOW_CPU");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

bool half_storage_override() {
    const char * value = std::getenv("IH_OPENCL_HALF_STORAGE");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

std::string device_type_name(cl_device_type bits) {
    std::vector<std::string> names;
    if (bits & CL_DEVICE_TYPE_GPU) names.push_back("GPU");
    if (bits & CL_DEVICE_TYPE_CPU) names.push_back("CPU");
    if (bits & CL_DEVICE_TYPE_ACCELERATOR) names.push_back("ACCELERATOR");
    if (bits & CL_DEVICE_TYPE_CUSTOM) names.push_back("CUSTOM");
    if (names.empty()) {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "UNKNOWN(0x%llx)",
                      static_cast<unsigned long long>(bits));
        return buffer;
    }
    return join(names, "|");
}

std::optional<std::string> device_string(cl_device_id device, cl_device_info parameter) {
    size_t size = 0;
    if (clGetDeviceInfo(device, parameter, 0, nullptr, &size) != CL_SUCCESS || size <= 1) {
        return std::nullopt;
    }
    std::string text(size, '\0');
    if (clGetDeviceInfo(device, parameter, size, text.data(), nullptr) != CL_SUCCESS) {
        return std::nullopt;
    }
    while (!text.empty() && text.back() == '\0') {
        text.pop_back();
    }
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

template <typename T>
Json opt_num(const std::optional<T> & value) {
    return value ? Json(static_cast<uint64_t>(*value)) : Json(nullptr);
}

std::map<std::string, std::string> render_nodes() {
    std::map<std::string, std::string> mapping;
    static const std::regex bdf(R"(([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])$)");
    std::error_code error;
    for (const auto & entry : std::filesystem::directory_iterator("/sys/class/drm", error)) {
        const std::string name = entry.path().filename().string();
        if (!starts_with(name, "renderD")) {
            continue;
        }
        std::error_code link_error;
        const auto target = std::filesystem::canonical(entry.path() / "device", link_error);
        if (link_error) {
            continue;
        }
        std::smatch match;
        const std::string text = target.string();
        if (std::regex_search(text, match, bdf)) {
            mapping[to_lower(match[1].str())] = entry.path().string();
        }
    }
    return mapping;
}

Json host_json() {
    Json host = Json::object();
    struct utsname info {};
    if (uname(&info) == 0) {
        host["platform"] = std::string(info.sysname) + " " + info.release;
        host["machine"] = info.machine;
    } else {
        host["platform"] = nullptr;
        host["machine"] = nullptr;
    }
    host["engine"] = "intelhd-engine C++17";
    return host;
}

#endif // IH_HAVE_OPENCL

} // namespace

Json probe_opencl(const std::optional<std::string> & platform_filter,
                  const std::optional<std::string> & device_filter) {
    Json result = Json::object();
    result["schema_version"] = "intelhd-engine-evidence/1";
    result["kind"] = "opencl_probe";
    result["created_at"] = utc_now_iso();
    result["status"] = "unavailable";
    result["reason"] = "";
    result["loader"] = nullptr;
    result["platforms"] = Json::array();
    result["devices"] = Json::array();
    result["selected"] = nullptr;

#ifdef IH_HAVE_OPENCL
    result["host"] = host_json();
    cl_uint platform_count = 0;
    if (clGetPlatformIDs(0, nullptr, &platform_count) != CL_SUCCESS) {
        result["reason"] = "clGetPlatformIDs failed";
        return result;
    }
    if (platform_count == 0) {
        result["reason"] = "no OpenCL platforms returned by the ICD loader";
        return result;
    }
    std::vector<cl_platform_id> platforms(platform_count);
    if (clGetPlatformIDs(platform_count, platforms.data(), nullptr) != CL_SUCCESS) {
        result["reason"] = "clGetPlatformIDs failed while enumerating platforms";
        return result;
    }
    result["loader"] = "libOpenCL";
    const auto nodes = render_nodes();
    Json devices = Json::array();
    Json platform_array = Json::array();

    struct Candidate {
        Json json;
        cl_device_id id = nullptr;
        std::string name;
        uint32_t vendor_id = 0;
        bool gpu = false;
        bool cpu = false;
    };
    std::vector<Candidate> candidates;

    for (cl_uint platform_index = 0; platform_index < platform_count; ++platform_index) {
        const cl_platform_id platform = platforms[platform_index];
        auto platform_string = [&](cl_platform_info parameter) {
            size_t size = 0;
            if (clGetPlatformInfo(platform, parameter, 0, nullptr, &size) != CL_SUCCESS ||
                size <= 1) {
                return std::string();
            }
            std::string text(size, '\0');
            if (clGetPlatformInfo(platform, parameter, size, text.data(), nullptr) !=
                CL_SUCCESS) {
                return std::string();
            }
            while (!text.empty() && text.back() == '\0') text.pop_back();
            return text;
        };
        const std::string platform_name = platform_string(CL_PLATFORM_NAME);
        Json platform_json = Json::object();
        platform_json["index"] = static_cast<uint64_t>(platform_index);
        platform_json["name"] = platform_name;
        platform_json["vendor"] = platform_string(CL_PLATFORM_VENDOR);
        platform_json["version"] = platform_string(CL_PLATFORM_VERSION);
        platform_json["profile"] = platform_string(CL_PLATFORM_PROFILE);
        const std::string extensions = platform_string(CL_PLATFORM_EXTENSIONS);
        platform_json["extensions"] = json_string_array(split(extensions, ' '));
        platform_array.push_back(platform_json);
        if (platform_filter && to_lower(platform_name).find(to_lower(*platform_filter)) ==
                                   std::string::npos) {
            continue;
        }

        cl_uint device_count = 0;
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 0, nullptr, &device_count) !=
                CL_SUCCESS ||
            device_count == 0) {
            continue;
        }
        std::vector<cl_device_id> device_ids(device_count);
        if (clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, device_count, device_ids.data(),
                           nullptr) != CL_SUCCESS) {
            continue;
        }
        for (cl_uint device_index = 0; device_index < device_count; ++device_index) {
            const cl_device_id device = device_ids[device_index];
            const auto name = device_string(device, CL_DEVICE_NAME).value_or("unknown");
            const auto extensions_text = device_string(device, CL_DEVICE_EXTENSIONS).value_or("");
            const std::vector<std::string> extension_list = split(extensions_text, ' ');
            const std::set<std::string> extension_set(extension_list.begin(),
                                                      extension_list.end());
            const auto type_bits = device_scalar<cl_device_type>(device, CL_DEVICE_TYPE).value_or(0);
            const auto vendor_id = device_scalar<cl_uint>(device, CL_DEVICE_VENDOR_ID);
            const bool fp16 = extension_set.count("cl_khr_fp16") != 0;
            const auto subgroup_sizes = device_array<cl_uint>(device, CL_DEVICE_SUB_GROUP_SIZES_INTEL);
            std::set<uint32_t> unique_subgroups;
            for (cl_uint size : subgroup_sizes) {
                if (size > 0) unique_subgroups.insert(size);
            }
            const bool subgroup_support = extension_set.count("cl_khr_subgroups") != 0 ||
                                          extension_set.count("cl_intel_subgroups") != 0 ||
                                          !unique_subgroups.empty();

            std::optional<std::string> pci_bdf;
            if (extension_set.count("cl_khr_pci_bus_info") != 0) {
                cl_uint pci[4] = {0, 0, 0, 0};
                if (clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(pci), pci,
                                    nullptr) == CL_SUCCESS) {
                    char buffer[32];
                    std::snprintf(buffer, sizeof(buffer), "%04x:%02x:%02x.%x", pci[0], pci[1],
                                  pci[2], pci[3]);
                    pci_bdf = buffer;
                }
            }
            const auto local_memory = device_scalar<cl_ulong>(device, CL_DEVICE_LOCAL_MEM_SIZE);
            const auto local_memory_type = device_scalar<cl_uint>(device, CL_DEVICE_LOCAL_MEM_TYPE);
            const auto work_sizes =
                device_array<size_t>(device, CL_DEVICE_MAX_WORK_ITEM_SIZES);
            const auto max_workgroup = device_scalar<size_t>(device, CL_DEVICE_MAX_WORK_GROUP_SIZE);
            const auto max_clock = device_scalar<cl_uint>(device, CL_DEVICE_MAX_CLOCK_FREQUENCY);
            const auto max_dims = device_scalar<cl_uint>(device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS);
            const auto address_bits = device_scalar<cl_uint>(device, CL_DEVICE_ADDRESS_BITS);
            const auto global_memory = device_scalar<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_SIZE);
            const auto max_alloc = device_scalar<cl_ulong>(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
            const auto cache_size = device_scalar<cl_ulong>(device, CL_DEVICE_GLOBAL_MEM_CACHE_SIZE);
            const auto available = device_scalar<cl_bool>(device, CL_DEVICE_AVAILABLE);
            const auto compiler = device_scalar<cl_bool>(device, CL_DEVICE_COMPILER_AVAILABLE);
            const auto linker = device_scalar<cl_bool>(device, CL_DEVICE_LINKER_AVAILABLE);
            const auto fp16_width =
                device_scalar<cl_uint>(device, CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF);
            const auto max_subgroups =
                device_scalar<cl_uint>(device, CL_DEVICE_MAX_NUM_SUB_GROUPS);
            const auto svm_bits = device_scalar<cl_bitfield>(device, CL_DEVICE_SVM_CAPABILITIES);

            Json info = Json::object();
            info["platform_index"] = static_cast<uint64_t>(platform_index);
            info["device_index"] = static_cast<uint64_t>(device_index);
            info["name"] = name;
            info["vendor"] = device_string(device, CL_DEVICE_VENDOR).value_or("");
            info["vendor_id"] = vendor_id ? Json(static_cast<uint64_t>(*vendor_id)) : Json(nullptr);
            info["version"] = device_string(device, CL_DEVICE_VERSION).value_or("");
            info["driver_version"] = device_string(device, CL_DRIVER_VERSION).value_or("");
            info["opencl_c_version"] = device_string(device, CL_DEVICE_OPENCL_C_VERSION).value_or("");
            info["device_type"] = device_type_name(type_bits);
            info["compute_units"] =
                opt_num(device_scalar<cl_uint>(device, CL_DEVICE_MAX_COMPUTE_UNITS));
            info["max_clock_mhz"] =
                opt_num(max_clock);
            info["address_bits"] =
                opt_num(address_bits);
            info["max_workgroup_size"] =
                opt_num(max_workgroup);
            info["max_work_item_dimensions"] =
                opt_num(max_dims);
            std::vector<uint64_t> work_size_values;
            for (size_t value : work_sizes) work_size_values.push_back(value);
            info["max_work_item_sizes"] = json_uint_array(work_size_values);
            info["local_memory_bytes"] =
                opt_num(local_memory);
            if (local_memory_type) {
                const char * label = *local_memory_type == CL_LOCAL ? "local"
                                    : *local_memory_type == CL_GLOBAL ? "global"
                                                                      : "none";
                info["local_memory_type"] = label;
            } else {
                info["local_memory_type"] = nullptr;
            }
            info["global_memory_bytes"] =
                opt_num(global_memory);
            info["max_alloc_bytes"] =
                opt_num(max_alloc);
            info["global_cache_bytes"] =
                opt_num(cache_size);
            info["available"] = available ? Json(static_cast<bool>(*available)) : Json(nullptr);
            info["compiler_available"] = compiler ? Json(static_cast<bool>(*compiler)) : Json(nullptr);
            info["linker_available"] = linker ? Json(static_cast<bool>(*linker)) : Json(nullptr);
            info["fp16"] = fp16;
            info["half_storage"] = fp16 || half_storage_override();
            info["half_storage_forced"] = !fp16 && half_storage_override();
            info["fp16_vector_width"] =
                opt_num(fp16_width);
            info["subgroups"] = subgroup_support;
            std::vector<uint64_t> subgroup_values(unique_subgroups.begin(), unique_subgroups.end());
            info["subgroup_sizes"] = json_uint_array(subgroup_values);
            info["max_num_subgroups"] =
                opt_num(max_subgroups);
            info["intel_subgroups"] = extension_set.count("cl_intel_subgroups") != 0;
            info["svm"] = svm_bits.has_value() && *svm_bits != 0;
            info["pci_bdf"] = pci_bdf ? Json(*pci_bdf) : Json(nullptr);
            info["render_node"] = pci_bdf && nodes.count(to_lower(*pci_bdf))
                                      ? Json(nodes.at(to_lower(*pci_bdf)))
                                      : Json(nullptr);
            info["extensions"] = json_string_array(extension_list);

            Json checks = Json::object();
            checks["gpu_device"] = (type_bits & CL_DEVICE_TYPE_GPU) != 0;
            checks["fp16_advertised"] = fp16;
            checks["subgroups_advertised"] = subgroup_support;
            checks["subgroup_8"] = unique_subgroups.count(8) != 0;
            checks["subgroup_16"] = unique_subgroups.count(16) != 0;
            checks["subgroup_32"] = unique_subgroups.count(32) != 0;
            checks["workgroup_at_least_256"] = max_workgroup && *max_workgroup >= 256;
            checks["local_memory_at_least_64k"] = local_memory && *local_memory >= 64 * 1024;
            checks["compiler_available"] = compiler && *compiler;
            checks["expected_gen9_5_shape"] =
                (type_bits & CL_DEVICE_TYPE_GPU) != 0 && fp16 && subgroup_support &&
                (max_workgroup && *max_workgroup >= 256) &&
                (local_memory && *local_memory >= 64 * 1024);
            info["profile_checks"] = checks;

            devices.push_back(info);
            Candidate candidate;
            candidate.json = info;
            candidate.id = device;
            candidate.name = name;
            candidate.vendor_id = vendor_id ? *vendor_id : 0;
            candidate.gpu = (type_bits & CL_DEVICE_TYPE_GPU) != 0;
            candidate.cpu = (type_bits & CL_DEVICE_TYPE_CPU) != 0;
            candidates.push_back(std::move(candidate));
        }
    }

    result["platforms"] = platform_array;
    result["devices"] = devices;
    if (devices.array_items().empty()) {
        result["reason"] = "no OpenCL devices matched the requested filters";
        return result;
    }

    const Candidate * selected = nullptr;
    const bool allow_cpu = allow_cpu_opencl_device();
    for (const auto & candidate : candidates) {
        if (!candidate.gpu && !(allow_cpu && candidate.cpu)) {
            continue;
        }
        if (device_filter && to_lower(candidate.name).find(to_lower(*device_filter)) ==
                                 std::string::npos) {
            continue;
        }
        if (selected == nullptr ||
            (selected->vendor_id != 0x8086 && candidate.vendor_id == 0x8086)) {
            selected = &candidate;
        }
    }
    if (selected == nullptr) {
        result["reason"] = "no selectable GPU device was found";
        return result;
    }
    result["selected"] = selected->json;
    result["status"] = "available";
    result["reason"] = "";
    return result;
#else
    result["host"] = Json::object();
    result["reason"] = "engine was built without OpenCL headers";
    return result;
#endif
}

} // namespace ih
