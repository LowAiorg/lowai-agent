#include "opencl_timeline.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

#include "errors.hpp"
#include "sha256.hpp"
#include "util.hpp"

namespace ih {
namespace {

Json marker_json(const OpenCLModel::Marker & marker) {
    Json out = Json::object();
    out["event"] = "marker";
    out["name"] = marker.name;
    out["host_ns"] = marker.host_ns;
    out["launch_index"] = marker.launch_index;
    out["position"] = marker.position;
    if (marker.token) out["token"] = *marker.token;
    out["clock"] = "host_monotonic";
    return out;
}

Json launch_json(const KernelLaunch & launch) {
    Json out = launch.describe();
    out["event"] = "kernel";
    out["queue"] = "default";
    out["host_clock"] = "host_monotonic_relative_to_origin";
    out["device_clock"] = "CL_PROFILING_COMMAND_* (device domain)";
    return out;
}

double median(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if (values.size() % 2 == 0) {
        return (values[middle - 1] + values[middle]) / 2.0;
    }
    return values[middle];
}

} // namespace

Json write_opencl_trace(const OpenCLModel & model, const TraceRequest & request) {
    if (!model.profiling_enabled()) {
        throw UnsupportedOperationError(
            "the OpenCL queue was created without profiling; trace requires it");
    }
    const auto & launches = model.launches();
    const auto & markers = model.markers();
    if (launches.empty()) {
        throw UnsupportedOperationError("the trace contains no kernel launches");
    }

    Json header = Json::object();
    header["event"] = "session";
    header["schema_version"] = "intelhd-engine-trace/1";
    header["kind"] = "opencl_trace";
    header["created_at"] = utc_now_iso();
    header["engine"] = "intelhd-engine";
    header["language"] = "C++17";
    header["model_path"] = request.model_path;
    header["model_sha256"] = request.model_sha256 ? Json(*request.model_sha256) : Json(nullptr);
    header["prompt"] = request.prompt;
    header["prompt_tokens"] =
        json_int_array(std::vector<int64_t>(request.prompt_tokens.begin(),
                                           request.prompt_tokens.end()));
    header["context_length"] = request.context_length;
    header["generated_tokens"] = request.generated_tokens;
    header["device"] = model.device().describe();
    header["build"] = Json::object();
    header["build"]["seconds"] = model.build_seconds();
    header["build"]["log"] = model.build_log();
    header["clock_domains"] = Json::object();
    header["clock_domains"]["host"] = "monotonic_ns relative to trial origin";
    header["clock_domains"]["device"] = "CL_PROFILING_COMMAND_* nanoseconds";
    header["clock_domains"]["calibrated"] = false;
    header["clock_domains"]["note"] =
        "host and device epochs are not subtracted; durations are reported per domain";
    header["host_origin_ns"] = model.host_origin_ns();
    header["device_origin_ns"] = launches.front().start_ns;

    // Merge markers and kernel launches by host time. The relative order of
    // launches is preserved; markers are host-side annotations.
    struct Entry {
        int64_t host_ns = 0;
        int order = 0;
        Json payload;
    };
    std::vector<Entry> entries;
    for (const auto & marker : markers) {
        entries.push_back({marker.host_ns, 0, marker_json(marker)});
    }
    for (const auto & launch : launches) {
        entries.push_back({launch.host_enqueue_ns, 1, launch_json(launch)});
    }
    std::stable_sort(entries.begin(), entries.end(),
                     [](const Entry & left, const Entry & right) {
                         if (left.host_ns != right.host_ns) return left.host_ns < right.host_ns;
                         return left.order < right.order;
                     });

    std::string trace;
    trace += header.canonical();
    trace += '\n';
    for (const auto & entry : entries) {
        trace += entry.payload.canonical();
        trace += '\n';
    }
    const std::string trace_parent = dirname_of(request.trace_path);
    if (!trace_parent.empty()) {
        make_directories(trace_parent);
    }
    atomic_write_text(request.trace_path, trace);

    // Aggregates. Device and host totals are kept separate.
    std::map<std::string, std::vector<double>> per_kernel;
    double device_sum = 0.0;
    double host_wall_sum = 0.0;
    int64_t profiled = 0;
    uint64_t first_start = 0;
    uint64_t last_end = 0;
    bool have_span = false;
    for (const auto & launch : launches) {
        host_wall_sum += launch.wall_seconds;
        if (launch.has_device_times) {
            ++profiled;
            device_sum += launch.device_seconds;
            per_kernel[launch.name].push_back(launch.device_seconds);
            if (!have_span) {
                first_start = launch.start_ns;
                last_end = launch.end_ns;
                have_span = true;
            } else {
                first_start = std::min(first_start, launch.start_ns);
                last_end = std::max(last_end, launch.end_ns);
            }
        }
    }
    Json summary = Json::array();
    for (const auto & entry : per_kernel) {
        const double sum = std::accumulate(entry.second.begin(), entry.second.end(), 0.0);
        Json item = Json::object();
        item["name"] = entry.first;
        item["calls"] = static_cast<int64_t>(entry.second.size());
        item["device_seconds_sum"] = sum;
        item["device_seconds_median"] = median(entry.second);
        item["device_seconds_max"] = *std::max_element(entry.second.begin(), entry.second.end());
        item["device_seconds_mean"] = sum / static_cast<double>(entry.second.size());
        summary.push_back(item);
    }

    double host_request_seconds = 0.0;
    for (size_t index = 0; index < markers.size(); ++index) {
        if (markers[index].name == "request_start") {
            for (size_t end = index + 1; end < markers.size(); ++end) {
                if (markers[end].name == "generation_end") {
                    host_request_seconds =
                        static_cast<double>(markers[end].host_ns - markers[index].host_ns) / 1e9;
                    break;
                }
            }
        }
    }
    const double device_span_seconds =
        have_span ? static_cast<double>(last_end - first_start) / 1e9 : 0.0;

    Json evidence = Json::object();
    evidence["schema_version"] = "intelhd-engine-evidence/1";
    evidence["kind"] = "opencl_timeline";
    evidence["created_at"] = utc_now_iso();
    evidence["status"] = "completed";
    evidence["trace_file"] = request.trace_path;
    evidence["trace_schema_version"] = "intelhd-engine-trace/1";
    evidence["trace_sha256"] = sha256_file_hex(request.trace_path);
    evidence["clock"] = Json::object();
    evidence["clock"]["host"] = "monotonic_ns relative to trial origin";
    evidence["clock"]["device"] = "CL_PROFILING_COMMAND_* nanoseconds";
    evidence["clock"]["calibrated"] = false;
    evidence["clock"]["note"] =
        "no host/device epoch subtraction; use per-domain durations and the launch table";
    evidence["coverage"] = Json::object();
    evidence["coverage"]["launches"] = static_cast<int64_t>(launches.size());
    evidence["coverage"]["profiled_launches"] = profiled;
    evidence["coverage"]["missing_device_times"] =
        static_cast<int64_t>(launches.size()) - profiled;
    evidence["coverage"]["markers"] = static_cast<int64_t>(markers.size());
    evidence["kernel_summary"] = summary;
    evidence["totals"] = Json::object();
    evidence["totals"]["device_kernel_seconds"] = device_sum;
    evidence["totals"]["device_span_seconds"] = device_span_seconds;
    evidence["totals"]["device_gap_seconds"] = device_span_seconds - device_sum;
    evidence["totals"]["host_kernel_wall_seconds"] = host_wall_sum;
    evidence["totals"]["host_request_seconds"] = host_request_seconds;
    evidence["totals"]["host_gap_seconds"] = host_request_seconds - host_wall_sum;
    evidence["copies"] = Json::object();
    evidence["copies"]["buffers"] = model.buffer_count();
    evidence["copies"]["bytes_written"] = model.bytes_written();
    evidence["copies"]["bytes_read"] = model.bytes_read();
    evidence["copies"]["write_calls"] = model.write_calls();
    evidence["copies"]["read_calls"] = model.read_calls();
    evidence["copies"]["kernel_finishes"] = model.kernel_finishes();
    Json markers_json = Json::array();
    for (const auto & marker : markers) {
        markers_json.push_back(marker_json(marker));
    }
    evidence["markers"] = markers_json;
    evidence["limits"] = json_string_array(
        {"profiling is enabled; trace timings are for attribution, not tok/s",
         "one queue and one device; no concurrent kernels are represented",
         "host and device clocks are stored in separate domains and not subtracted",
         "no memory-bandwidth counters or per-EU occupancy in this version"});
    return evidence;
}

} // namespace ih
