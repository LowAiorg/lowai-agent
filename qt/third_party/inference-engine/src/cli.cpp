#include "cli.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <poll.h>
#include <sched.h>
#include <sys/utsname.h>
#include <unistd.h>

#include "agent_tools.hpp"
#include "architecture.hpp"
#include "batch_cpu.hpp"
#include "batch_scheduler.hpp"
#include "chat.hpp"
#include "chat_template.hpp"
#include "corpus.hpp"
#include "cpu.hpp"
#include "dequant.hpp"
#include "errors.hpp"
#include "source_provenance.hpp"
#include "gguf.hpp"
#include "ggml_types.hpp"
#include "gbnf.hpp"
#include "generation.hpp"
#include "gpu_model.hpp"
#include "http_server.hpp"
#include "hybrid_model.hpp"
#include "json.hpp"
#include "json_prefix.hpp"
#include "json_schema.hpp"
#include "mcp.hpp"
#include "session_crypto.hpp"
#include "tool_grammar.hpp"
#include "kv_cache.hpp"
#include "model_download.hpp"
#include "opencl_ops.hpp"
#include "opencl_timeline.hpp"
#include "opencl_probe.hpp"
#include "perplexity.hpp"
#include "plan.hpp"
#include "reference.hpp"
#include "sha256.hpp"
#include "tokenizer.hpp"
#include "trace.hpp"
#include "util.hpp"
#include "weights.hpp"

namespace ih {
namespace {

constexpr const char * kVersion = "0.11.0";
constexpr const char * kEvidenceSchema = "intelhd-engine-evidence/1";

struct ParsedArgs {
    std::map<std::string, std::string> options;
    std::map<std::string, std::vector<std::string>> multiple;
    std::set<std::string> flags;
    std::vector<std::string> positional;

    bool flag(const std::string & name) const { return flags.count(name) != 0; }
    std::string option(const std::string & name, const std::string & fallback = "") const {
        const auto position = options.find(name);
        return position == options.end() ? fallback : position->second;
    }
    std::vector<std::string> option_all(const std::string & name) const {
        const auto position = multiple.find(name);
        if (position != multiple.end()) return position->second;
        const auto single = options.find(name);
        if (single != options.end()) return {single->second};
        return {};
    }
    std::string require(const std::string & name) const {
        const auto position = options.find(name);
        if (position == options.end() || position->second.empty()) {
            throw UsageError("missing required option --" + name);
        }
        return position->second;
    }
    std::optional<std::string> optional(const std::string & name) const {
        const auto position = options.find(name);
        if (position == options.end()) {
            return std::nullopt;
        }
        return position->second;
    }
    int64_t integer(const std::string & name, int64_t fallback) const {
        const auto position = options.find(name);
        if (position == options.end()) {
            return fallback;
        }
        int64_t value = 0;
        if (!parse_i64(position->second, value)) {
            throw UsageError("--" + name + " must be an integer, got '" + position->second + "'");
        }
        return value;
    }
    double number(const std::string & name, double fallback) const {
        const auto position = options.find(name);
        if (position == options.end()) {
            return fallback;
        }
        double value = 0.0;
        if (!parse_double(position->second, value)) {
            throw UsageError("--" + name + " must be a number, got '" + position->second + "'");
        }
        return value;
    }
};

ParsedArgs parse_args(int argc, char ** argv, int start, const std::set<std::string> & options,
                      const std::set<std::string> & flags) {
    ParsedArgs parsed;
    for (int index = start; index < argc; ++index) {
        const std::string argument = argv[index];
        if (!starts_with(argument, "--")) {
            parsed.positional.push_back(argument);
            continue;
        }
        const size_t equals = argument.find('=');
        const std::string name =
            equals == std::string::npos ? argument.substr(2) : argument.substr(2, equals - 2);
        if (name == "help") {
            parsed.flags.insert("help");
            continue;
        }
        if (flags.count(name) != 0) {
            if (equals != std::string::npos) {
                throw UsageError("--" + name + " is a flag and takes no value");
            }
            parsed.flags.insert(name);
            continue;
        }
        if (options.count(name) == 0) {
            throw UsageError("unknown option --" + name);
        }
        std::string value;
        if (equals != std::string::npos) {
            value = argument.substr(equals + 1);
        } else {
            if (index + 1 >= argc) {
                throw UsageError("--" + name + " requires a value");
            }
            value = argv[++index];
        }
        parsed.options[name] = value;
        parsed.multiple[name].push_back(value);
    }
    return parsed;
}

std::string cli_read_matching_line(const std::string & path, const std::string & prefix) {
    std::ifstream input(path);
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind(prefix, 0) == 0) return line.substr(prefix.size());
    }
    return "unknown";
}

std::string cli_executable_path() {
    std::error_code error;
    const auto path = std::filesystem::read_symlink("/proc/self/exe", error);
    return error ? std::string("unknown") : path.string();
}

std::string trim_copy(const std::string & value) {
    size_t begin = 0;
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin]))) ++begin;
    size_t end = value.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(value[end - 1]))) --end;
    return value.substr(begin, end - begin);
}

std::optional<std::string> cpuinfo_value(const std::string & line, const std::string & key) {
    if (!starts_with(line, key)) return std::nullopt;
    const auto colon = line.find(':');
    if (colon == std::string::npos) return std::nullopt;
    return trim_copy(line.substr(colon + 1));
}

std::optional<std::string> read_optional_file(const std::string & path) {
    if (!file_exists(path)) return std::nullopt;
    try {
        return trim_copy(read_file_text(path));
    } catch (const Error &) {
        return std::nullopt;
    }
}

Json load_average_json() {
    Json out = Json::object();
    std::string text;
    try {
        text = read_file_text("/proc/loadavg");
    } catch (const Error &) {
        return out;
    }
    std::istringstream stream(text);
    double one = 0.0;
    double five = 0.0;
    double fifteen = 0.0;
    std::string running;
    if (stream >> one >> five >> fifteen) {
        out["1m"] = one;
        out["5m"] = five;
        out["15m"] = fifteen;
        if (stream >> running) {
            const auto slash = running.find('/');
            if (slash != std::string::npos) {
                out["runnable"] = static_cast<int64_t>(std::stoll(running.substr(0, slash)));
                out["tasks"] = static_cast<int64_t>(std::stoll(running.substr(slash + 1)));
            }
        }
    }
    return out;
}

Json hardware_json() {
    Json hardware = Json::object();
    Json cpu = Json::object();
    std::string text;
    try {
        text = read_file_text("/proc/cpuinfo");
    } catch (const Error &) {
    }

    std::string model;
    std::string vendor;
    std::string flags;
    std::string cache_string;
    std::set<std::string> core_keys;
    std::set<std::string> socket_ids;
    std::vector<double> cpuinfo_mhz;
    int logical = 0;
    std::string physical_id;
    std::string core_id;
    std::optional<double> current_mhz;

    auto flush = [&]() {
        if (logical == 0) return;
        if (physical_id.empty() || core_id.empty()) {
            core_keys.insert("cpu:" + std::to_string(logical - 1));
        } else {
            core_keys.insert(physical_id + ":" + core_id);
        }
        if (!physical_id.empty()) socket_ids.insert(physical_id);
        if (current_mhz) cpuinfo_mhz.push_back(*current_mhz);
        physical_id.clear();
        core_id.clear();
        current_mhz.reset();
    };

    for (const auto & line : split(text, '\n')) {
        if (const auto value = cpuinfo_value(line, "processor")) {
            flush();
            ++logical;
        } else if (const auto value = cpuinfo_value(line, "model name")) {
            if (model.empty()) model = *value;
        } else if (const auto value = cpuinfo_value(line, "vendor_id")) {
            if (vendor.empty()) vendor = *value;
        } else if (const auto value = cpuinfo_value(line, "physical id")) {
            physical_id = *value;
        } else if (const auto value = cpuinfo_value(line, "core id")) {
            core_id = *value;
        } else if (const auto value = cpuinfo_value(line, "cpu MHz")) {
            double mhz = 0.0;
            if (parse_double(*value, mhz)) current_mhz = mhz;
        } else if (const auto value = cpuinfo_value(line, "flags")) {
            if (flags.empty()) flags = *value;
        } else if (const auto value = cpuinfo_value(line, "cache size")) {
            if (cache_string.empty()) cache_string = *value;
        }
    }
    flush();

    if (!model.empty()) cpu["model"] = model;
    if (!vendor.empty()) cpu["vendor"] = vendor;
    cpu["logical_cpus"] = static_cast<int64_t>(logical);
    cpu["physical_cores"] = static_cast<int64_t>(core_keys.size());
    cpu["sockets"] = static_cast<int64_t>(socket_ids.empty() ? 1 : socket_ids.size());
    cpu["threads_per_core"] = core_keys.empty()
                                  ? Json(nullptr)
                                  : Json(static_cast<double>(logical) /
                                         static_cast<double>(core_keys.size()));
    int numa_nodes = 0;
    for (int index = 0; index < 64; ++index) {
        if (is_directory("/sys/devices/system/node/node" + std::to_string(index))) ++numa_nodes;
    }
    cpu["numa_nodes"] = static_cast<int64_t>(numa_nodes);

    // Per-CPU current frequency from cpufreq, with /proc/cpuinfo as fallback.
    std::vector<double> frequencies;
    for (int index = 0; index < logical; ++index) {
        const auto value = read_optional_file(
            "/sys/devices/system/cpu/cpu" + std::to_string(index) + "/cpufreq/scaling_cur_freq");
        double khz = 0.0;
        if (value && parse_double(*value, khz) && khz > 0.0) {
            frequencies.push_back(khz / 1000.0);
        } else if (index < static_cast<int>(cpuinfo_mhz.size())) {
            frequencies.push_back(cpuinfo_mhz[static_cast<size_t>(index)]);
        }
    }
    if (!frequencies.empty()) {
        std::vector<double> sorted = frequencies;
        std::sort(sorted.begin(), sorted.end());
        const size_t middle = sorted.size() / 2;
        const double median = sorted.size() % 2 == 0
                                  ? (sorted[middle - 1] + sorted[middle]) / 2.0
                                  : sorted[middle];
        Json freq = Json::object();
        freq["sample"] = "scaling_cur_freq_at_evidence_write";
        freq["min_mhz"] = sorted.front();
        freq["median_mhz"] = median;
        freq["max_mhz"] = sorted.back();
        std::vector<float> per_cpu;
        per_cpu.reserve(frequencies.size());
        for (double value : frequencies) per_cpu.push_back(static_cast<float>(value));
        freq["per_cpu_mhz"] = json_double_array(per_cpu);
        if (const auto governor = read_optional_file("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")) {
            freq["governor"] = *governor;
        }
        if (const auto driver = read_optional_file("/sys/devices/system/cpu/cpu0/cpufreq/scaling_driver")) {
            freq["driver"] = *driver;
        }
        cpu["frequency"] = freq;
    }
    const auto max_freq = read_optional_file("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq");
    double max_khz = 0.0;
    if (max_freq && parse_double(*max_freq, max_khz)) cpu["max_mhz"] = max_khz / 1000.0;
    const auto min_freq = read_optional_file("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_min_freq");
    double min_khz = 0.0;
    if (min_freq && parse_double(*min_freq, min_khz)) cpu["min_mhz"] = min_khz / 1000.0;

    Json isa = Json::object();
    for (const std::string feature : {"avx2", "fma", "avx512f", "sse4_2"}) {
        isa[feature] = flags.find(" " + feature + " ") != std::string::npos ||
                       starts_with(flags, feature + " ") ||
                       ends_with(flags, " " + feature);
    }
    cpu["isa"] = isa;

    Json cache = Json::object();
    for (int index = 0; index < 6; ++index) {
        const std::string base =
            "/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(index);
        const auto level = read_optional_file(base + "/level");
        const auto size = read_optional_file(base + "/size");
        if (!level || !size) continue;
        const std::string key = "L" + *level;
        if (!cache.find(key)) cache[key] = *size;
    }
    if (!cache_string.empty()) cache["reported"] = cache_string;
    if (!cache.object_items().empty()) cpu["cache"] = cache;

    hardware["cpu"] = cpu;

    Json affinity = Json::object();
    std::vector<int64_t> allowed;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        for (int index = 0; index < CPU_SETSIZE; ++index) {
            if (CPU_ISSET(index, &set)) allowed.push_back(index);
        }
    }
    affinity["cpus"] = json_int_array(allowed);
    affinity["count"] = static_cast<int64_t>(allowed.size());
    affinity["source"] = "sched_getaffinity";
    hardware["affinity"] = affinity;

    Json openmp = Json::object();
    openmp["max_threads"] = static_cast<int64_t>(cpu_threads_default());
    openmp["effective_threads"] = static_cast<int64_t>(cpu_threads());
    if (const char * value = std::getenv("IH_CPU_THREADS")) {
        openmp["requested_threads"] = std::string(value);
    } else {
        openmp["requested_threads"] = nullptr;
    }
    openmp["avx2_enabled"] = cpu_has_avx2();
    openmp["avx2_forced_off"] = std::getenv("IH_CPU_NO_AVX2") != nullptr;
    hardware["openmp"] = openmp;

    Json environment = Json::object();
    for (const char * name : {"IH_CPU_THREADS", "IH_CPU_NO_AVX2", "IH_OPENCL_HALF_STORAGE",
                              "OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES",
                              "GOMP_CPU_AFFINITY"}) {
        if (const char * value = std::getenv(name)) {
            environment[name] = std::string(value);
        } else {
            environment[name] = nullptr;
        }
    }
    hardware["environment"] = environment;

    Json memory = Json::object();
    if (const auto meminfo = read_optional_file("/proc/meminfo")) {
        for (const auto & line : split(*meminfo, '\n')) {
            for (const std::string key : {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}) {
                const auto value = cpuinfo_value(line, key);
                if (!value) continue;
                std::istringstream stream(*value);
                uint64_t kib = 0;
                if (stream >> kib) memory[key + "_bytes"] = kib * 1024;
            }
        }
    }
    hardware["memory"] = memory;
    hardware["load_average"] = load_average_json();

    Json os = Json::object();
    utsname info{};
    if (uname(&info) == 0) {
        os["kernel_release"] = info.release;
        os["machine"] = info.machine;
    }
    if (const auto release = read_optional_file("/etc/os-release")) {
        for (const auto & line : split(*release, '\n')) {
            if (starts_with(line, "PRETTY_NAME=")) {
                std::string name = line.substr(std::string("PRETTY_NAME=").size());
                if (name.size() >= 2 && name.front() == '"' && name.back() == '"') {
                    name = name.substr(1, name.size() - 2);
                }
                os["distribution"] = name;
            }
        }
    }
    hardware["os"] = os;

    return hardware;
}

Json provenance_json() {
    static const std::string binary_sha = [] {
        try {
            return sha256_file_hex(cli_executable_path());
        } catch (...) {
            return std::string("unavailable");
        }
    }();
    utsname info{};
    const std::string kernel = uname(&info) == 0 ? info.release : "unknown";
    Json out = Json::object();
    out["engine_version"] = IH_ENGINE_VERSION;
    out["build_type"] = IH_BUILD_TYPE;
    out["source_sha256"] = IH_SOURCE_HASH;
    out["binary_path"] = cli_executable_path();
    out["binary_sha256"] = binary_sha;
    out["build_timestamp"] = std::string(__DATE__) + " " + __TIME__;
    out["compiler"] = __VERSION__;
    out["host_cpu"] = cli_read_matching_line("/proc/cpuinfo", "model name\t: ");
    out["kernel_release"] = kernel;
    out["hardware"] = hardware_json();
    return out;
}

Json command_json(const std::string & name, int argc, char ** argv) {
    Json out = Json::object();
    out["name"] = name;
    Json arguments = Json::array();
    for (int index = 2; index < argc; ++index) {
        arguments.push_back(std::string(argv[index]));
    }
    out["argv"] = arguments;
    out["created_at"] = utc_now_iso();
    return out;
}

void write_or_print(const Json & document, const ParsedArgs & args, bool pretty_json) {
    if (const auto output = args.optional("output")) {
        const std::string path = home_expand(*output);
        atomic_write_text(path, document.dump(2) + "\n");
        if (!pretty_json) {
            std::cout << "evidence: " << path << "\n";
        }
    }
    if (pretty_json) {
        std::cout << document.dump(2) << "\n";
    }
}

struct Bundle {
    GgufModel model;
    ArchitectureSpec spec;
    TensorValidation validation;
    GgufTokenizer tokenizer;
    LlamaWeights weights;
};

struct OpenCLAvailability {
    bool available = false;
    bool half_storage = false;
    uint64_t global_bytes = 0;
    std::string name;
};

OpenCLAvailability probe_opencl_availability(const std::optional<std::string> & device) {
    try {
        const OpenCLDeviceInfo info = select_opencl_device(device);
        return {true, info.half_storage, info.global_memory_bytes, info.name};
    } catch (...) {
        return {};
    }
}

void validate_opencl_kv(const OpenCLAvailability & opencl, const std::string & kv_dtype) {
    if (kv_dtype == "f16" && !opencl.half_storage) {
        throw UnsupportedOperationError(
            "OpenCL KV f16 requires half storage; use --kv-type f32 on this device");
    }
}

std::optional<std::string> expected_sha(const ParsedArgs & args) {
    return args.optional("sha256");
}

bool compute_hash(const ParsedArgs & args) { return !args.flag("no-hash"); }

Bundle load_bundle(const ParsedArgs & args, bool load_weights, bool quantized = false) {
    Bundle bundle{GgufModel(home_expand(args.require("model")), expected_sha(args),
                            compute_hash(args)),
                  ArchitectureSpec{},
                  TensorValidation{},
                  GgufTokenizer(),
                  LlamaWeights{}};
    bundle.model.open();
    bundle.spec = resolve_architecture(bundle.model);
    bundle.validation = validate_model(bundle.model);
    if (!bundle.validation.ok()) {
        std::string message;
        for (size_t index = 0; index < bundle.validation.errors.size() && index < 6; ++index) {
            message += (index ? "; " : "") + bundle.validation.errors[index];
        }
        throw UnsupportedModelError(message);
    }
    bundle.tokenizer = GgufTokenizer::from_gguf(bundle.model.metadata());
    if (load_weights) {
        bundle.weights = load_llama_weights(bundle.model, bundle.spec, quantized);
    }
    return bundle;
}

GgufTokenizer load_tokenizer(const ParsedArgs & args, std::unique_ptr<GgufModel> & holder) {
    holder = std::make_unique<GgufModel>(home_expand(args.require("model")), expected_sha(args),
                                         compute_hash(args));
    holder->open();
    return GgufTokenizer::from_gguf(holder->metadata());
}

Json model_evidence(GgufModel & model, const std::optional<ArchitectureSpec> & spec,
                    const std::optional<TensorValidation> & validation,
                    const std::optional<GgufTokenizer> & tokenizer, bool include_tensors,
                    bool include_preview) {
    Json document = model.manifest(include_tensors, include_preview);
    Json & model_json = document["model"];
    if (spec) {
        model_json["config"] = spec->as_json();
    }
    if (validation) {
        model_json["tensor_validation"] = validation->describe();
    }
    if (tokenizer) {
        model_json["tokenizer"] = tokenizer->metadata().describe();
    }
    Json digest_input = Json::object();
    digest_input["model_sha256"] = model_json.find("model_sha256") ? *model_json.find("model_sha256")
                                                                   : Json(nullptr);
    digest_input["artifact_hash"] = model_json.find("artifact_hash") ? *model_json.find("artifact_hash")
                                                                     : Json(nullptr);
    if (spec) {
        digest_input["config"] = spec->as_json();
    }
    digest_input["tensor_count"] = model.tensors().size();
    Json types = Json::object();
    for (const auto & entry : model.tensor_types()) {
        types[entry.first] = entry.second;
    }
    digest_input["tensor_types"] = types;
    model_json["evidence_digest"] = "sha256:" + Sha256::hex(digest_input.canonical());

    document["checks"]["metadata"] = "pass";
    document["checks"]["architecture"] =
        validation ? (validation->ok() ? "pass" : "fail") : "fail";
    document["checks"]["tensor_set"] = validation ? (validation->ok() ? "pass" : "fail") : "fail";
    document["checks"]["tokenizer"] = tokenizer ? "parsed" : "not_requested";
    document["engine"] = Json::object();
    document["engine"]["name"] = "intelhd-engine";
    document["engine"]["version"] = kVersion;
    document["engine"]["language"] = "C++17";
    document["engine"]["execution_implemented"] = true;
    document["engine"]["note"] =
        "M0-M6: inspect/validate/tokenizer/plan, float32 CPU reference, "
        "OpenCL Gen9.5 execution, kernel timeline, pp/tg bench and thermal policy";
    return document;
}

std::string prompt_from_args(const ParsedArgs & args) {
    if (const auto file = args.optional("prompt-file")) {
        return read_file_text(home_expand(*file));
    }
    return args.require("prompt");
}

// The OpenCL-only experiments must not be silently accepted by the CPU path:
// they would change neither the result nor the recorded evidence.
void reject_opencl_only_flags(const ParsedArgs & args, const std::string & backend) {
    if (backend != "cpu") return;
    for (const char * flag : {"fuse-kv", "gpu-greedy", "no-vec-decode", "moe-intel", "no-moe-t4", "moe-t8"}) {
        if (args.flag(flag)) {
            throw UsageError(std::string("--") + flag + " requires the opencl_gen9 backend");
        }
    }
    if (args.optional("decode-variant")) {
        throw UsageError("--decode-variant requires the opencl_gen9 backend");
    }
}

struct DecodeVariant {
    bool vec = true;
    bool sg = true;
};

// H4c/H4d decode strategy. Default is the eight-lane subgroup GEMV; the
// --no-vec-decode alias keeps the scalar control used by the H4c evidence.
DecodeVariant decode_variant_from(const ParsedArgs & args) {
    const std::string variant = args.option("decode-variant", "sg");
    if (variant != "scalar" && variant != "vec" && variant != "sg") {
        throw UsageError("--decode-variant must be scalar, vec or sg");
    }
    DecodeVariant result;
    result.vec = variant != "scalar";
    result.sg = variant == "sg";
    if (args.flag("no-vec-decode")) {
        result.vec = false;
        result.sg = false;
    }
    return result;
}

struct KvPagingOptions {
    bool paged = false;
    int64_t block_size = 256;
    int64_t sinks = 0;
    int64_t recent = 0;
};

KvPagingOptions kv_paging_from_args(const ParsedArgs & args) {
    KvPagingOptions options;
    options.paged = args.flag("kv-paged");
    options.block_size = args.integer("kv-block-size", 256);
    options.sinks = args.integer("kv-sinks", 0);
    options.recent = args.integer("kv-recent", 0);
    if (options.block_size <= 0) throw UsageError("--kv-block-size must be positive");
    if (options.sinks < 0 || options.recent < 0) {
        throw UsageError("--kv-sinks and --kv-recent must be non-negative");
    }
    if (options.recent > 0) options.paged = true;
    return options;
}

std::string kv_dtype_from_args(const ParsedArgs & args) {
    const std::string dtype = args.option("kv-type", args.option("kv-dtype", "f32"));
    if (dtype == "f32" || dtype == "f16" || dtype == "q8_0" || dtype == "q4_0") {
        if (dtype == "q4_0") {
            std::cerr << "aviso: --kv-type q4_0 es experimental; la PPL puede subir "
                         "~4-6 % en CPU. Usa f16 o q8_0 para calidad.\n";
        }
        return dtype;
    }
    throw UsageError("--kv-type must be f32, f16, q8_0 or q4_0");
}

std::vector<std::pair<int32_t, float>> parse_logit_bias(const std::string & text) {
    std::vector<std::pair<int32_t, float>> result;
    if (text.empty()) return result;
    for (const std::string & item : split(text, ',', false)) {
        const size_t colon = item.find(':');
        if (colon == std::string::npos) {
            throw UsageError("--logit-bias entries must be TOKEN:BIAS, got '" + item + "'");
        }
        int64_t token = 0;
        double bias = 0.0;
        if (!parse_i64(item.substr(0, colon), token)) {
            throw UsageError("--logit-bias token must be an integer, got '" +
                             item.substr(0, colon) + "'");
        }
        if (!parse_double(item.substr(colon + 1), bias) || !std::isfinite(bias)) {
            throw UsageError("--logit-bias value must be a finite number, got '" +
                             item.substr(colon + 1) + "'");
        }
        result.emplace_back(static_cast<int32_t>(token), static_cast<float>(bias));
    }
    return result;
}

SamplerParams sampler_from_args(const ParsedArgs & args, double default_top_p) {
    SamplerParams sampler;
    sampler.temperature = args.number("temperature", 0.0);
    sampler.top_p = args.number("top-p", default_top_p);
    sampler.top_k = args.integer("top-k", 0);
    sampler.min_p = args.number("min-p", 0.0);
    sampler.typical_p = args.number("typical-p", 1.0);
    sampler.repeat_penalty = args.number("repeat-penalty", 1.0);
    sampler.repeat_last_n = args.integer("repeat-last-n", 64);
    sampler.presence_penalty = args.number("presence-penalty", 0.0);
    sampler.frequency_penalty = args.number("frequency-penalty", 0.0);
    sampler.seed = static_cast<uint64_t>(args.integer("seed", 1234));
    sampler.logit_bias = parse_logit_bias(args.option("logit-bias", ""));
    if (sampler.temperature < 0.0) {
        throw UsageError("--temperature must be >= 0");
    }
    if (!(sampler.top_p > 0.0 && sampler.top_p <= 1.0)) {
        throw UsageError("--top-p must be in (0, 1]");
    }
    if (sampler.top_k < 0) {
        throw UsageError("--top-k must be >= 0");
    }
    if (!(sampler.min_p >= 0.0 && sampler.min_p < 1.0)) {
        throw UsageError("--min-p must be in [0, 1)");
    }
    if (!(sampler.typical_p > 0.0 && sampler.typical_p <= 1.0)) {
        throw UsageError("--typical-p must be in (0, 1]");
    }
    if (!(sampler.repeat_penalty > 0.0)) {
        throw UsageError("--repeat-penalty must be > 0");
    }
    if (sampler.repeat_last_n < 0) {
        throw UsageError("--repeat-last-n must be >= 0");
    }
    if (!std::isfinite(sampler.presence_penalty) ||
        !std::isfinite(sampler.frequency_penalty)) {
        throw UsageError("penalties must be finite numbers");
    }
    return sampler;
}

// Applies a grammar (JSON Schema or GBNF) to a generation request. The
// callbacks receive the full prefix and keep an incremental text buffer, so the
// same class works with session-based commands and backend generate() adapters.
class GrammarFilter {
public:
    using Predicate = std::function<bool(const std::string &)>;
    using ExtensionPredicate =
        std::function<bool(const std::string &, const std::string &)>;

    GrammarFilter(Predicate accepts, Predicate complete, const GgufTokenizer & tokenizer,
                  ExtensionPredicate extension = {})
        : accepts_(std::move(accepts)),
          complete_(std::move(complete)),
          extension_(std::move(extension)),
          tokenizer_(tokenizer) {
        token_bytes_.resize(static_cast<size_t>(tokenizer_.metadata().vocab_size));
        for (size_t id = 0; id < token_bytes_.size(); ++id) {
            token_bytes_[id] = tokenizer_.token_bytes(static_cast<int32_t>(id));
        }
    }

    void reset() {
        text_.clear();
        processed_ = 0;
    }

    void filter(std::vector<float> & logits, const std::vector<int32_t> & generated) {
        refresh(generated);
        std::vector<float> masked = logits;
        int64_t allowed = 0;
        for (int64_t id = 0; id < static_cast<int64_t>(token_bytes_.size()); ++id) {
            const std::string & piece = token_bytes_[static_cast<size_t>(id)];
            const bool ok = !piece.empty() &&
                            (extension_ ? extension_(text_, piece)
                                        : accepts_(text_ + piece));
            if (!ok) {
                masked[static_cast<size_t>(id)] = -INFINITY;
            } else {
                ++allowed;
            }
        }
        if (allowed > 0) {
            logits = std::move(masked);
        }
    }

    std::string stop_condition(const std::vector<int32_t> & generated) {
        refresh(generated);
        return complete_(text_) ? std::string("stop") : std::string();
    }

private:
    void refresh(const std::vector<int32_t> & generated) {
        for (; processed_ < generated.size(); ++processed_) {
            text_ += tokenizer_.token_text(generated[processed_], false);
        }
    }

    Predicate accepts_;
    Predicate complete_;
    ExtensionPredicate extension_;
    const GgufTokenizer & tokenizer_;
    std::vector<std::string> token_bytes_;
    std::string text_;
    size_t processed_ = 0;
};

std::optional<Json> json_schema_from_args(const ParsedArgs & args) {
    const auto path = args.optional("json-schema");
    if (!path) return std::nullopt;
    std::ifstream input(home_expand(*path), std::ios::binary);
    if (!input) {
        throw Error("cannot open JSON schema " + *path, ExitCode::failure, "io");
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    Json schema;
    try {
        schema = Json::parse(buffer.str());
    } catch (const std::exception & error) {
        throw UsageError("invalid --json-schema: " + std::string(error.what()));
    }
    if (!schema.is_object()) {
        throw UsageError("--json-schema must contain a JSON object");
    }
    return schema;
}

std::optional<std::string> gbnf_text_from_args(const ParsedArgs & args) {
    const auto path = args.optional("grammar");
    if (!path) return std::nullopt;
    return read_file_text(home_expand(*path));
}

// Builds the grammar adapter for --json-schema or --grammar. The two flags are
// mutually exclusive.
std::unique_ptr<GrammarFilter> grammar_from_args(const ParsedArgs & args,
                                                 const GgufTokenizer & tokenizer) {
    if (args.optional("json-schema") && args.optional("grammar")) {
        throw UsageError("--json-schema and --grammar are mutually exclusive");
    }
    const std::optional<Json> schema = json_schema_from_args(args);
    const std::optional<std::string> gbnf = gbnf_text_from_args(args);
    if (schema) {
        JsonSchemaGrammar grammar(*schema);
        return std::make_unique<GrammarFilter>(
            [grammar](const std::string & text) { return grammar.accepts(text); },
            [grammar](const std::string & text) { return grammar.complete(text); },
            tokenizer);
    }
    if (gbnf) {
        GbnfGrammar grammar(*gbnf);
        return std::make_unique<GrammarFilter>(
            [grammar](const std::string & text) { return grammar.accepts(text); },
            [grammar](const std::string & text) { return grammar.complete(text); },
            tokenizer,
            [grammar](const std::string & prefix, const std::string & piece) {
                return grammar.accepts_extension(prefix, piece);
            });
    }
    return nullptr;
}

uint64_t opencl_extra_per_token(const ArchitectureSpec & spec) {
    int64_t max_heads = 1;
    for (int64_t heads : spec.head_count) max_heads = std::max(max_heads, heads);
    // attention scores: batch (<=kMaxOpenClBatch) * heads * context * 4 bytes.
    return static_cast<uint64_t>(max_heads) * static_cast<uint64_t>(kMaxOpenClBatch) * 4ull;
}

ContextSelection select_context_for_backend(const GgufModel & model,
                                            const ArchitectureSpec & spec, bool gpu,
                                            uint64_t weights_bytes, int64_t minimum_context,
                                            int64_t generation_tokens, uint64_t budget,
                                            KvType kv_type, bool full_logits,
                                            bool swa_aware = true, bool flash_attn = true,
                                            bool paged = false, int64_t block_size = 256,
                                            int64_t sinks = 0, int64_t recent = 0,
                                            uint64_t weights_override = 0) {
    if (!gpu) {
        return select_context(spec, weights_bytes, minimum_context, generation_tokens, budget,
                              kv_type, full_logits, 0, swa_aware, paged, block_size, sinks,
                              recent);
    }
    const uint64_t extra_per_token =
        flash_attn ? 0 : opencl_extra_per_token(spec);
    ContextSelection selection = select_context(
        spec, weights_bytes, minimum_context, generation_tokens, budget, kv_type, full_logits,
        extra_per_token, swa_aware, paged, block_size, sinks, recent);
    while (selection.context_length > 0) {
        const OpenCLMemoryEstimate estimate = estimate_opencl_memory(
            model, spec, selection.context_length, kv_type,
            std::min<int64_t>(kMaxOpenClBatch, selection.context_length), swa_aware, flash_attn, paged,
            block_size, sinks, recent, weights_override);
        if (estimate.total_bytes <= budget) break;
        const int64_t next_max = selection.context_length - 256;
        if (next_max < minimum_context) {
            selection.context_length = 0;
            selection.reason =
                "OpenCL weights + KV + scratch do not fit the GPU budget even at the "
                "minimum context; use --kv-type f16/q8_0 or --backend cpu";
            break;
        }
        ArchitectureSpec limited = spec;
        limited.context_length = next_max;
        selection = select_context(limited, weights_bytes, minimum_context, generation_tokens,
                                   budget, kv_type, full_logits, extra_per_token, swa_aware,
                                   paged, block_size, sinks, recent);
    }
    return selection;
}

uint64_t slice_weights_bytes(const GgufModel & model, const ArchitectureSpec & spec) {
    uint64_t total = 0;
    auto add = [&](const std::string & name) {
        if (model.has_tensor(name)) total += model.tensor(name).nbytes;
    };
    add("token_embd.weight");
    add("output_norm.weight");
    add("token_embd_norm.weight");
    add("output.weight");
    add("rope_freqs.weight");
    for (int64_t layer = 0; layer < spec.block_count; ++layer) {
        const std::string prefix =
            "blk." + std::to_string(spec.layer_offset + layer) + ".";
        for (const TensorInfo & info : model.tensors()) {
            if (info.name.rfind(prefix, 0) == 0) {
                total += info.nbytes;
            }
        }
    }
    return total;
}

struct HybridSlices {
    ArchitectureSpec gpu;
    ArchitectureSpec cpu;
    uint64_t gpu_weights = 0;
    uint64_t cpu_weights = 0;
};

HybridSlices hybrid_slices(const GgufModel & model, const ArchitectureSpec & full_spec,
                           int64_t gpu_layers) {
    HybridSlices slices;
    slices.gpu = slice_architecture(full_spec, 0, gpu_layers);
    slices.cpu = slice_architecture(full_spec, gpu_layers, full_spec.block_count);
    slices.gpu_weights = slice_weights_bytes(model, slices.gpu);
    slices.cpu_weights = slice_weights_bytes(model, slices.cpu);
    return slices;
}

ContextSelection select_hybrid_context(
    const GgufModel & model, const ArchitectureSpec & full_spec,
    const ArchitectureSpec & gpu_spec, const ArchitectureSpec & cpu_spec,
    uint64_t gpu_weights, uint64_t cpu_weights, int64_t minimum_context,
    int64_t generation_tokens, uint64_t gpu_budget, uint64_t host_budget, KvType kv_type,
    bool full_logits, bool swa_aware, bool flash_attn, bool paged, int64_t block_size,
    int64_t sinks, int64_t recent) {
    ContextSelection result;
    result.weights_bytes = gpu_weights + cpu_weights;
    result.available_bytes = std::min(gpu_budget, host_budget);
    const int64_t maximum = full_spec.context_length;
    const int64_t step = maximum >= 4096 ? 256 : 64;
    for (int64_t candidate = maximum; candidate >= minimum_context; candidate -= step) {
        const int64_t batch = std::min<int64_t>(kMaxOpenClBatch, candidate);
        const OpenCLMemoryEstimate gpu_estimate = estimate_opencl_memory(
            model, gpu_spec, candidate, kv_type, batch, swa_aware, flash_attn, paged,
            block_size, sinks, recent, gpu_weights);
        if (gpu_estimate.total_bytes > gpu_budget) continue;
        // The CPU tail shares the activation/logits estimate but never
        // materializes the GPU score buffer.
        const OpenCLMemoryEstimate cpu_estimate = estimate_opencl_memory(
            model, cpu_spec, candidate, kv_type, batch, swa_aware, true, paged,
            block_size, sinks, recent, cpu_weights);
        if (host_budget > 0 && cpu_estimate.total_bytes > host_budget) continue;
        result.context_length = candidate;
        result.kv_bytes = gpu_estimate.kv_bytes + cpu_estimate.kv_bytes;
        result.total_bytes = gpu_estimate.total_bytes + cpu_estimate.total_bytes;
        result.reason = "split context " + std::to_string(candidate) +
                        " fits GPU prefix and CPU tail (generation " +
                        std::to_string(generation_tokens) + ")";
        return result;
    }
    result.reason =
        "split weights + KV + scratch do not fit the GPU/CPU budgets even at the "
        "minimum context";
    return result;
}

void warn_if_f32_large(const ArchitectureSpec & spec, uint64_t f32_weights,
                       uint64_t host_available, int64_t context, const std::string & command) {
    if (host_available == 0 || f32_weights == 0) return;
    const uint64_t estimate =
        f32_weights +
        spec.kv_bytes_per_token(4) * static_cast<uint64_t>(std::max<int64_t>(1, context)) +
        static_cast<uint64_t>(spec.vocab_size) * 4ull;
    if (estimate > host_available) {
        std::cerr << "aviso: " << command << " float32 necesita ~" << estimate
                  << " bytes y hay ~" << host_available
                  << " disponibles; usa --cpu-quantized\n";
    }
}

bool help_color_enabled() {
    const char * no_color = std::getenv("NO_COLOR");
    if (no_color != nullptr && *no_color != '\0') return false;
    const char * term = std::getenv("TERM");
    if (term != nullptr && std::strcmp(term, "dumb") == 0) return false;
    return ::isatty(STDOUT_FILENO) == 1;
}

void print_help() {
    const bool color = help_color_enabled();
    const auto bold = [color](const std::string & text) {
        return color ? "\033[1m" + text + "\033[0m" : text;
    };
    const auto cyan = [color](const std::string & text) {
        return color ? "\033[36m" + text + "\033[0m" : text;
    };
    const auto green = [color](const std::string & text) {
        return color ? "\033[32m" + text + "\033[0m" : text;
    };
    const auto dim = [color](const std::string & text) {
        return color ? "\033[2m" + text + "\033[0m" : text;
    };

    const std::string rule(74, '=');
    std::cout
        << bold(rule) << "\n"
        << bold(" intelHD engine " + std::string(kVersion) +
                "  ·  inferencia local de LLM en CPU y OpenCL")
        << "\n"
        << bold(rule) << "\n\n"
        << " ihengine es un motor nativo para modelos GGUF. Puede ejecutar en CPU\n"
        << " (float32 o cuantizada) y en GPU Intel Gen9.5 u otro dispositivo OpenCL.\n\n"
        << bold("USO") << "\n"
        << "   ihengine <comando> [opciones]\n\n"
        << bold("PRIMEROS PASOS") << "\n"
        << "   1. Descarga un modelo pequeño del catálogo:\n"
        << "        " << cyan("ihengine download smollm2-135m") << "\n"
        << "   2. Comprueba el modelo y, si existe, el dispositivo OpenCL:\n"
        << "        ihengine validate --model " << dim("MODELO.gguf") << "\n"
        << "        ihengine gpu\n"
        << "   3. Inicia un chat (usa --backend cpu si no hay OpenCL):\n"
        << "        ihengine chat --model " << dim("MODELO.gguf")
        << " --backend opencl_gen9\n\n"
        << bold("COMANDOS") << "\n"
        << green("  Descarga y preparación\n")
        << "    download <nombre>      descarga un GGUF del catálogo o desde una URL\n"
        << "    inspect --model M      manifiesto completo del modelo\n"
        << "    validate --model M     valida arquitectura, tensores y tokenizer\n"
        << "    plan --model M         plan de ejecución y presupuesto de memoria\n\n"
        << green("  Ejecución\n")
        << "    run --model M ...      generación por lotes (greedy o muestreo)\n"
        << "    chat --model M ...     chat multturno; sin --prompt abre un REPL\n"
        << "    serve --model M ...    servidor OpenAI-compatible local (SSE, tools)\n"
        << "    agent --model M ...    bucle de herramientas sobre un sandbox\n"
        << "    mcp --command CMD|--http URL  herramientas/recursos/prompts MCP\n"
        << "    bench --model M ...    mide prefill y decode (pp/tg)\n"
        << "    batch-probe --model M  mide reutilización de pesos por lote (sin KV)\n"
        << "    batch-run --model M    N secuencias con KV por petición (G2.1 CPU / G2.2 OpenCL)\n"
        << "    perplexity --model M   perplejidad sobre un corpus\n"
        << "    trace --model M ...    timeline de kernels OpenCL\n\n"
        << green("  Diagnóstico\n")
        << "    gpu                    sonda OpenCL de solo lectura\n"
        << "    kernels --model M      operadores OpenCL frente a la referencia C++\n"
        << "    bandwidth              techo de lectura de memoria\n"
        << "    tokenize --model M     IDs y piezas del tokenizer\n"
        << "    compare-tokenizer      comparación con llama-tokenize\n"
        << "    compare-logits         logits frente a un oráculo\n"
        << "    matvec --model M       banco numérico de un tensor real\n"
        << "    version                versión del motor\n\n"
        << bold("BACKENDS") << "\n"
        << "   --backend auto           elige CPU cuantizada u OpenCL según memoria (default)\n"
        << "   --backend cpu            CPU float32 de referencia\n"
        << "   --cpu-quantized          mantiene los bloques GGUF en RAM (7B/8B)\n"
        << "   --backend opencl_gen9    GPU Intel Gen9.5 u otro dispositivo OpenCL\n\n"
        << bold("MODELOS Y VARIABLES DE ENTORNO") << "\n"
        << "   Directorio por defecto: ~/.local/share/ihengine/models\n"
        << "   IH_MODEL_DIR=DIR         cambia el directorio de modelos\n"
        << "   IH_CPU_THREADS=N         limita los hilos de CPU\n"
        << "   IH_OPENCL_HALF_STORAGE=1 activa half storage en GPUs sin fp16\n"
        << "   NO_COLOR=1               desactiva el color de esta ayuda\n\n"
        << bold("EJEMPLOS") << "\n"
        << "   ihengine download --list\n"
        << "   ihengine download qwen2.5-3b\n"
        << "   ihengine run --model " << dim("M.gguf")
        << " --backend cpu --cpu-quantized \\\n"
        << "     --prompt \"Explica qué es OpenCL\" --max-new-tokens 128\n"
        << "   ihengine bench --model " << dim("M.gguf")
        << " --backend opencl_gen9 --pp 32 --tg 16\n\n"
        << bold("AYUDA DETALLADA") << "\n"
        << "   ihengine help <comando>     p. ej. ihengine help run\n"
        << "   ihengine <comando> --help   ayuda del comando\n"
        << "   man ihengine                manual instalado por el paquete .deb\n\n"
        << bold("CÓDIGOS DE SALIDA") << "\n"
        << "   0 correcto · 1 error · 2 uso/configuración · 3 no soportado ·\n"
        << "   4 no disponible\n";
}

void print_command_help(const std::string & command) {
    const auto line = [](const std::string & text) { std::cout << text << "\n"; };
    if (command == "download") {
        line("ihengine download — descarga de modelos GGUF\n\n"
             "Uso:\n"
             "  ihengine download <nombre>\n"
             "  ihengine download --list\n"
             "  ihengine download --repo ORG/REPO --file ARCHIVO.gguf\n"
             "  ihengine download --url https://.../ARCHIVO.gguf [--name ARCHIVO.gguf]\n\n"
             "Opciones:\n"
             "  --output-dir DIR     destino (por defecto ~/.local/share/ihengine/models)\n"
             "  --name ARCHIVO       nombre final cuando se usa --url\n"
             "  --revision REF       rama, etiqueta o commit (por defecto main)\n"
             "  --sha256 HASH        verifica un SHA-256 concreto (el catálogo ya trae uno)\n"
             "  --force              vuelve a descargar aunque ya exista\n"
             "  --no-verify          no exige cabecera GGUF ni hash de catálogo\n"
             "  --json               emite el resultado como JSON\n"
             "  --print-path         imprime solo la ruta final del modelo\n"
             "  --quiet              sin mensajes de progreso\n\n"
             "Usa curl o wget del sistema y conserva .part para reanudar. El paquete\n"
             "Ubuntu recomienda curl. `ihengine download --list` muestra el catálogo.\n");
        return;
    }
    if (command == "run") {
        line("ihengine run — generación greedy (prompt a texto)\n\n"
             "Uso:\n"
             "  ihengine run --model M.gguf --prompt \"...\" [opciones]\n\n"
             "Opciones principales:\n"
             "  --backend auto|cpu|opencl_gen9  backend (por defecto auto)\n"
             "  --cpu-quantized             fuerza CPU con bloques GGUF en RAM\n"
             "  --gpu-layers N             split persistente: N capas en GPU y el resto en CPU\n"
             "  --stream-layers N          N capas residentes; el resto se sube por capa\n"
             "  --prompt TEXTO              prompt; o --prompt-file ARCHIVO\n"
             "  --context N|auto            contexto; auto elige el mayor que cabe\n"
             "  --kv-type f32|f16|q8_0|q4_0 caché KV (por defecto f32)\n"
             "  --no-swa-kv                 control: KV completa en capas locales\n"
             "  --no-flash-attn             control: atención por scores materializados\n"
             "  --max-new-tokens N          tokens a generar (por defecto 16)\n"
             "  --temperature T             muestreo; 0 = greedy (por defecto 0)\n"
             "  --top-p P                   nucleus sampling (por defecto 1.0)\n"
             "  --top-k N                   candidatos del muestreo (0 = sin límite)\n"
             "  --min-p P                   min-p (por defecto 0)\n"
             "  --typical-p P               typical sampling (por defecto 1.0)\n"
             "  --repeat-penalty P          penalización de repetición (1.0 = off)\n"
             "  --repeat-last-n N           ventana de penalizaciones (por defecto 64)\n"
             "  --presence-penalty P        penalización de presencia\n"
             "  --frequency-penalty P       penalización de frecuencia\n"
             "  --logit-bias ID:VAL[,..]    sesgo por token\n"
             "  --seed N                    semilla del muestreo\n"
             "  --logprobs                  incluye logprob del token elegido\n"
             "  --top-logprobs N            alternativas con su logprob\n"
             "  --json-schema ARCHIVO       restringe la salida a un JSON Schema\n"
             "  --grammar ARCHIVO           gramática GBNF (alternativa a JSON Schema)\n"
             "  --stop-eos                  detiene en el token EOS del tokenizer\n"
             "  --stop-token ID[,ID...]     tokens de parada adicionales\n"
             "  --stop TEXTO                cadena de parada (repetible)\n"
             "  --output ARCHIVO            escribe la evidencia JSON\n"
             "  --json                      imprime la evidencia JSON\n\n"
             "Logits: --last-logits (defecto) proyecta solo la última fila;\n"
             "  --full-logits conserva todas las filas (control y diagnóstico).\n"
             "OpenCL: --device N, --gpu-greedy, --fuse-kv,\n"
             "  --decode-variant sg|vec|scalar, --no-fusion, --no-small-opt.\n");
        return;
    }
    if (command == "serve") {
        line("ihengine serve — servidor HTTP OpenAI-compatible local\n\n"
             "Uso:\n"
             "  ihengine serve --model M.gguf --port 8080 [opciones]\n\n"
             "Endpoints:\n"
             "  GET  /health\n"
             "  GET  /v1/models\n"
             "  POST /v1/chat/completions\n"
             "  POST /v1/completions\n"
             "  POST /v1/embeddings\n\n"
             "Opciones:\n"
             "  --host H                  bind (por defecto 127.0.0.1)\n"
             "  --port N                  puerto (por defecto 8080)\n"
             "  --api-key K               exige Authorization: Bearer K\n"
             "  --cors-origin ORIGIN      CORS (por defecto *; 'none' desactiva)\n"
             "  --max-body-mb N           límite de body (por defecto 8)\n"
             "  --max-concurrent N        conexiones simultáneas (por defecto 4)\n"
             "  --batch-sequences N       peticiones batched en OpenCL (4; 0/1 off)\n"
             "  --max-tokens N            tope de tokens por petición (4096)\n"
             "  --model-id ID             id expuesto en /v1/models\n"
             "  --max-sessions N          sesiones con snapshot LRU (4)\n"
             "  --max-session-mb N        tamaño máximo por snapshot (512)\n"
             "  --session-dir DIR         persiste snapshots entre reinicios\n"
             "  --session-key K           cifra los snapshots (ChaCha20-Poly1305)\n"
             "  --session-kdf-iterations N  iteraciones PBKDF2 (120000)\n"
             "  --context N               contexto (por defecto 2048)\n"
             "  --backend cpu|opencl_gen9|auto\n"
             "  --kv-type, --decode-variant, --device, --cpu-quantized\n\n"
             "Acepta stream=true (SSE), tools/tool_choice/parallel_tool_calls,\n"
             "response_format json_schema, usage, finish_reason y errores OpenAI.\n");
        return;
    }
    if (command == "mcp") {
        line("ihengine mcp — cliente MCP (stdio o Streamable HTTP)\n\n"
             "Uso:\n"
             "  ihengine mcp --command \"CMD\" [--json]\n"
             "  ihengine mcp --http URL [--token K] [--header 'K: V'] [--json]\n"
             "  ihengine mcp ... --call NOMBRE --args '{\"k\":\"v\"}'\n"
             "  ihengine mcp ... --list-resources | --read-resource URI\n"
             "  ihengine mcp ... --list-prompts | --get-prompt NOMBRE [--args JSON]\n\n"
             "Opciones:\n"
             "  --command CMD|URL       endpoint stdio o HTTP (repetible)\n"
             "  --http URL              alias de endpoint HTTP (repetible)\n"
             "  --prefix NAME           prefijo de herramientas por servidor (orden)\n"
             "  --header 'K: V'         cabecera HTTP (repetible)\n"
             "  --token K               Authorization: Bearer K\n"
             "  --timeout N             timeout por petición (30 s)\n"
             "  --call NOMBRE           ejecuta una herramienta (mcp__...)\n"
             "  --read-resource URI     lee un recurso MCP\n"
             "  --get-prompt NOMBRE     renderiza un prompt MCP\n"
             "  --json                  salida JSON\n\n"
             "Las herramientas se nombran mcp__<tool> o mcp__<prefijo>__<tool>.\n");
        return;
    }
    if (command == "chat") {
        line("ihengine chat — chat multturno con plantilla y caché de prefijo\n\n"
             "Uso:\n"
             "  ihengine chat --model M.gguf [--backend opencl_gen9] [opciones]\n"
             "  ihengine chat --model M.gguf --prompt \"Hola\" --max-new-tokens 64\n\n"
             "Opciones:\n"
             "  --backend auto|cpu|opencl_gen9  backend (por defecto auto)\n"
             "  --cpu-quantized         fuerza CPU con bloques GGUF en RAM\n"
             "  --gpu-layers N          split persistente: N capas en GPU y el resto en CPU\n"
             "  --stream-layers N       N capas residentes; el resto se sube por capa\n"
             "  --system TEXTO          mensaje de sistema\n"
             "  --prompt TEXTO          un solo turno; sin --prompt abre el REPL\n"
             "  --prompt-file ARCHIVO   prompt desde un archivo\n"
             "  --context N|auto        contexto (por defecto 2048, mínimo 32)\n"
             "  --kv-type f32|f16|q8_0|q4_0  caché KV (por defecto f32)\n"
             "  --max-new-tokens N      longitud máxima de cada respuesta\n"
             "  --temperature T         muestreo; 0 = greedy (por defecto 0)\n"
             "  --top-p P               nucleus sampling (por defecto 0.95)\n"
             "  --top-k N               top-k del muestreo (0 = sin límite)\n"
             "  --min-p P               min-p (por defecto 0)\n"
             "  --typical-p P           typical sampling (por defecto 1.0)\n"
             "  --repeat-penalty P      penalización de repetición (1.0 = off)\n"
             "  --repeat-last-n N       ventana de penalizaciones (por defecto 64)\n"
             "  --presence-penalty P    penalización de presencia\n"
             "  --frequency-penalty P   penalización de frecuencia\n"
             "  --logit-bias ID:VAL[..] sesgo por token\n"
             "  --seed N                semilla del muestreo\n"
             "  --logprobs / --top-logprobs N  logprob del token y alternativas\n"
             "  --json-schema ARCHIVO   restringe la salida a un JSON Schema\n"
             "  --grammar ARCHIVO       gramática GBNF (alternativa a JSON Schema)\n"
             "  --chat-template-dir DIR base segura para include/import del template\n"
             "  --stop TEXTO            cadena de parada (repetible)\n"
             "  --show-prompt           muestra el prompt renderizado\n"
             "  --dump-prompt ARCHIVO   guarda el prompt renderizado\n\n"
             "En el REPL: /reset, /stats y /exit.\n");
        return;
    }
    if (command == "agent") {
        line("ihengine agent — bucle de herramientas con sandbox\n\n"
             "Uso:\n"
             "  ihengine agent --model M.gguf --workspace DIR --prompt \"...\" [opciones]\n\n"
             "Opciones:\n"
             "  --backend auto|cpu|opencl_gen9  backend (por defecto auto)\n"
             "  --cpu-quantized         fuerza CPU con bloques GGUF en RAM\n"
             "  --gpu-layers N          split persistente: N capas en GPU y el resto en CPU\n"
             "  --stream-layers N       N capas residentes; el resto se sube por capa\n"
             "  --context N|auto        contexto (por defecto 2048)\n"
             "  --kv-type f32|f16|q8_0|q4_0  caché KV (por defecto f32)\n"
             "  --temperature/--top-p/--top-k/--min-p/--typical-p  muestreo\n"
             "  --repeat-penalty/--presence-penalty/--frequency-penalty\n"
             "  --logit-bias ID:VAL      sesgo por token; --stop TEXTO para parar\n"
             "  --logprobs / --top-logprobs N  logprob del token y alternativas\n"
             "  --chat-template-dir DIR  base segura para include/import del template\n"
             "  --workspace DIR         raíz permitida para las herramientas\n"
             "  --tools builtin|FILE    herramientas integradas o un esquema JSON\n"
             "  --max-rounds N          límite de rondas del bucle\n"
             "  --allow-write           añade escritura y apply_patch\n"
             "  --allow-shell           añade run_shell, run_tests y run_build\n"
             "  --allow-net             añade fetch_url (requiere curl)\n"
             "  --yes                   no pide confirmación para acciones sensibles\n"
             "  --no-json-tools         desactiva la gramática JSON de herramientas\n"
             "  --mcp-command CMD|URL   añade un servidor MCP stdio o HTTP\n"
             "  --mcp-http URL          alias de --mcp-command URL\n"
             "                          (repetible; varios servidores a la vez)\n"
             "  --mcp-prefix NAME       prefijo de nombres por servidor (orden)\n"
             "  --mcp-header 'K: V'     cabecera HTTP para servidores MCP HTTP\n"
             "  --mcp-token TOKEN       Authorization: Bearer para MCP HTTP\n"
             "  --mcp-resource URI      inyecta un recurso MCP en el contexto\n"
             "  --mcp-prompt NAME       inyecta un prompt MCP en el contexto\n"
             "  --mcp-timeout N         timeout MCP en segundos (30)\n\n"
             "Herramientas de lectura: list_dir, read_file, read_files, grep, glob,\n"
             "tree, file_info, outline, calculator, today, git_status y git_diff.\n");
        return;
    }
    if (command == "bench") {
        line("ihengine bench — medida de prefill y decode sin profiling\n\n"
             "Uso:\n"
             "  ihengine bench --model M.gguf --pp 32 --tg 16 [opciones]\n\n"
             "Opciones:\n"
             "  --backend cpu|opencl_gen9   backend (por defecto opencl_gen9)\n"
             "  --pp N                      tokens de prefill\n"
             "  --tg N                      tokens de decode\n"
             "  --repeat N                  repeticiones (mediana)\n"
             "  --gpu-layers N              split persistente: N capas en GPU y el resto en CPU\n"
             "  --stream-layers N           N capas residentes; el resto se sube por capa\n"
             "  --context N                 contexto de la prueba\n"
             "  --sustain-seconds N         ventana sostenida con el modelo cargado\n"
             "  --thermal-abort-c C         temperatura de aborto (política térmica)\n"
             "  --thermal-cooldown-c C      temperatura de cooldown\n"
             "  --variant ...               variante de kernels (por defecto q6k-tiled)\n"
             "  --json / --output ARCHIVO   evidencia JSON\n");
        return;
    }
    if (command == "batch-probe") {
        line("ihengine batch-probe — reutilización de pesos por lote (CPU)\n\n"
             "Uso:\n"
             "  ihengine batch-probe --model M.gguf [opciones]\n\n"
             "Opciones:\n"
             "  --tensor NOMBRE       matriz a medir (por defecto blk.0.ffn_down.weight)\n"
             "  --tokens LISTA        tokens por lote, p. ej. 1,2,4,8,16\n"
             "  --repeat N            repeticiones (mediana no; media)\n"
             "  --json / --output     evidencia JSON\n\n"
             "Es un límite superior de weight reuse: mide matmul con N tokens y\n"
             "compara con N llamadas de un token. No incluye KV, atención ni\n"
             "concurrencia real. IH_CPU_THREADS=N controla los hilos.\n");
        return;
    }
    if (command == "batch-run") {
        line("ihengine batch-run — G2.1: N secuencias con KV por petición (CPU)\n\n"
             "Uso:\n"
             "  ihengine batch-run --model M.gguf --prompt \"...\" --sequences 4\n\n"
             "Opciones:\n"
             "  --sequences N       secuencias concurrentes (1–32, por defecto 4)\n"
             "  --context N         contexto por secuencia (por defecto 128)\n"
             "  --max-new-tokens N  tokens por secuencia\n"
             "  --backend cpu|opencl_gen9  referencia CPU (G2.1) u OpenCL (G2.2)\n"
             "  --kv-type f32|f16|q8_0|q4_0  caché KV (OpenCL; por defecto f32)\n"
             "  --decode-variant scalar|vec|sg  kernel de decode OpenCL\n"
             "  --json / --output   evidencia JSON\n\n"
             "Comparte pesos entre secuencias, mantiene una KV independiente por\n"
             "secuencia y agrupa los matmuls. En OpenCL la atención se ejecuta por\n"
             "token contra la KV de su secuencia; el decode lee los pesos una vez\n"
             "para todo el lote.\n");
        return;
    }
    if (command == "inspect" || command == "validate") {
        line("ihengine " + command + " — " +
             (command == "inspect" ? "manifiesto completo del GGUF"
                                   : "validación de arquitectura, tensores y tokenizer") +
             "\n\n"
             "Uso:\n"
             "  ihengine " + command + " --model M.gguf [opciones]\n\n"
             "Opciones:\n"
             "  --model ARCHIVO       modelo GGUF (obligatorio)\n"
             "  --sha256 HASH         exige un SHA-256 concreto\n"
             "  --no-hash             no calcula el hash del modelo\n"
             "  --output ARCHIVO      escribe la evidencia JSON\n"
             "  --json                imprime la evidencia JSON\n\n"
             "inspect añade --no-tensors y --no-metadata-preview para acortar la salida.\n");
        return;
    }
    if (command == "tokenize" || command == "compare-tokenizer") {
        line("ihengine " + command + " — tokenización y comparación\n\n"
             "Uso:\n"
             "  ihengine tokenize --model M.gguf --prompt \"...\" [opciones]\n"
             "  ihengine compare-tokenizer --model M.gguf --llama-tokenize BIN\n\n"
             "Opciones de tokenize:\n"
             "  --prompt TEXTO | --prompt-file ARCHIVO | --corpus\n"
             "  --ids                 muestra los IDs\n"
             "  --decode              decodifica IDs en lugar de codificar\n"
             "  --no-bos              no añade BOS\n"
             "  --no-parse-special    no interpreta tokens especiales\n"
             "  --skip-special        omite tokens especiales en la salida\n");
        return;
    }
    if (command == "gpu" || command == "bandwidth") {
        if (command == "gpu") {
            line("ihengine gpu — sonda OpenCL de solo lectura\n\n"
                 "Uso:\n"
                 "  ihengine gpu [--platform N] [--device N] [--json]\n\n"
                 "Lista plataforma, dispositivo, fp16, subgrupos, memoria local y\n"
                 "nodos PCI/render. No compila kernels ni modifica el sistema.\n");
        } else {
            line("ihengine bandwidth — techo de lectura de memoria OpenCL\n\n"
                 "Uso:\n"
                 "  ihengine bandwidth [--device N] [--size-mb N] [--repeat N]\n\n"
                 "Opciones:\n"
                 "  --size-mb N     tamaño de cada prueba (por defecto 256)\n"
                 "  --workgroup N   tamaño de grupo (debe dividir el global 4096)\n"
                 "  --repeat N      repeticiones\n");
        }
        return;
    }
    if (command == "plan") {
        line("ihengine plan — plan de ejecución y presupuesto de memoria\n\n"
             "Uso:\n"
             "  ihengine plan --model M.gguf [--backend cpu|opencl_gen9] [opciones]\n\n"
             "Opciones:\n"
             "  --context N|auto, --batch N, --ubatch N, --prompt-tokens N, --generation N\n"
             "  --gpu-layers N              split persistente: N capas en GPU y el resto en CPU\n"
             "  --stream-layers N           N capas residentes; el resto se sube por capa\n"
             "  --kv-type f32|f16|q8_0|q4_0  tipo de la caché KV\n"
             "  --no-swa-kv                  control: no reducir KV en capas SWA\n"
             "  --no-flash-attn              control: atención con scores materializados\n"
             "  --device N            dispositivo OpenCL\n"
             "  --output ARCHIVO      plan congelado en JSON\n");
        return;
    }
    if (command == "perplexity") {
        line("ihengine perplexity — perplejidad con protocolo de chunks\n\n"
             "Uso:\n"
             "  ihengine perplexity --model M.gguf --corpus C.txt [opciones]\n\n"
             "Opciones:\n"
             "  --backend cpu|opencl_gen9   backend (por defecto opencl_gen9)\n"
             "  --gpu-layers N              split persistente: N capas en GPU y el resto en CPU\n"
             "  --stream-layers N           N capas residentes; el resto se sube por capa\n"
             "  --context N                 contexto por chunk (por defecto 128)\n"
             "  --chunks N                  número de chunks (por defecto 2)\n"
             "  --reference-ppl N           PPL de referencia\n"
             "  --max-ppl-increase-percent N  gate máximo de aumento\n"
             "  --json / --output ARCHIVO   evidencia JSON\n");
        return;
    }
    if (command == "kernels" || command == "trace" || command == "matvec" ||
        command == "compare-logits") {
        if (command == "kernels") {
            line("ihengine kernels — gate de operadores OpenCL\n\n"
                 "Uso: ihengine kernels --model M.gguf [--device N] [--repeat N]\n\n"
                 "Compila la fuente embebida y compara cada operador contra la\n"
                 "referencia C++. El caso se elige por el tipo real de cada tensor.\n");
        } else if (command == "trace") {
            line("ihengine trace — timeline de kernels OpenCL\n\n"
                 "Uso: ihengine trace --model M.gguf --trace-output T.jsonl [opciones]\n\n"
                 "Opciones: --prompt, --prompt-file, --context, --max-new-tokens,\n"
                 "--device, --variant, --decode-variant, --gpu-greedy.\n");
        } else if (command == "matvec") {
            line("ihengine matvec — banco numérico de un tensor\n\n"
                 "Uso: ihengine matvec --model M.gguf --tensor NOMBRE [opciones]\n\n"
                 "Opciones: --rows N, --repeat N, --raw-output ARCHIVO.\n");
        } else {
            line("ihengine compare-logits — logits frente a un oráculo\n\n"
                 "Uso: ihengine compare-logits --model M.gguf --reference R [opciones]\n\n"
                 "Opciones: --prompt, --prompt-file, --context, --steps, --top-k,\n"
                 "--min-top1, --max-abs, --max-kl, --skip-bos, --json.\n");
        }
        return;
    }
    if (command == "version") {
        line("Uso: ihengine version\n\nMuestra la versión del motor y el estándar C++.\n");
        return;
    }
    print_help();
}


int cmd_inspect(int argc, char ** argv, const ParsedArgs & args) {
    GgufModel model(home_expand(args.require("model")), expected_sha(args), compute_hash(args));
    model.open();
    std::optional<ArchitectureSpec> spec;
    std::optional<TensorValidation> validation;
    std::optional<GgufTokenizer> tokenizer;
    std::vector<std::string> errors;
    try {
        spec = resolve_architecture(model);
        validation = validate_model(model);
        errors = validation->errors;
    } catch (const Error & error) {
        errors.push_back(error.what());
    }
    try {
        tokenizer = GgufTokenizer::from_gguf(model.metadata());
    } catch (const Error & error) {
        errors.push_back(std::string("tokenizer: ") + error.what());
    }
    Json document = model_evidence(model, spec, validation, tokenizer,
                                   !args.flag("no-tensors"), !args.flag("no-metadata-preview"));
    document["status"] = errors.empty() ? "valid" : "unsupported";
    document["errors"] = json_string_array(errors);
    document["command"] = command_json("inspect", argc, argv);
    write_or_print(document, args, args.flag("json"));
    if (!args.flag("json")) {
        const Json & model_json = document["model"];
        std::cout << "model:        " << std::string(json_get<std::string>(*model_json.find("model_path"))) << "\n";
        const Json * sha = model_json.find("model_sha256");
        std::cout << "sha256:       " << (sha && !sha->is_null() ? json_get<std::string>(*sha) : "<not computed>") << "\n";
        std::cout << "gguf:         v" << model.version() << " (" << model.tensors().size() << " tensors)\n";
        if (spec) {
            std::cout << "architecture: " << spec->architecture << " (" << spec->name << ")\n";
            std::cout << "layers:       " << spec->block_count << "\n";
            std::cout << "embedding:    " << spec->embedding_length
                      << "  ffn: " << spec->feed_forward_length << "\n";
            std::cout << "context:      " << spec->context_length
                      << "  vocab: " << spec->vocab_size << "\n";
        }
        std::cout << "status:       " << std::string(json_get<std::string>(document["status"])) << "\n";
        for (const auto & error : errors) {
            std::cout << "error:        " << error << "\n";
        }
    }
    return errors.empty() ? static_cast<int>(ExitCode::ok)
                          : static_cast<int>(ExitCode::unsupported);
}

int cmd_validate(int argc, char ** argv, const ParsedArgs & args) {
    GgufModel model(home_expand(args.require("model")), expected_sha(args), compute_hash(args));
    model.open();
    std::optional<ArchitectureSpec> spec;
    std::optional<TensorValidation> validation;
    std::optional<GgufTokenizer> tokenizer;
    std::vector<std::string> errors;
    try {
        spec = resolve_architecture(model);
        validation = validate_model(model);
        errors = validation->errors;
    } catch (const Error & error) {
        errors.push_back(error.what());
    }
    try {
        tokenizer = GgufTokenizer::from_gguf(model.metadata());
    } catch (const Error & error) {
        errors.push_back(std::string("tokenizer: ") + error.what());
    }
    Json document = model_evidence(model, spec, validation, tokenizer, true, true);
    document["status"] = errors.empty() ? "valid" : "unsupported";
    document["errors"] = json_string_array(errors);
    document["command"] = command_json("validate", argc, argv);
    write_or_print(document, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "status: " << std::string(json_get<std::string>(document["status"])) << "\n";
        for (const auto & error : errors) {
            std::cout << "error: " << error << "\n";
        }
    }
    return errors.empty() ? static_cast<int>(ExitCode::ok)
                          : static_cast<int>(ExitCode::unsupported);
}

int cmd_tokenize(int argc, char ** argv, const ParsedArgs & args) {
    std::unique_ptr<GgufModel> holder;
    const GgufTokenizer tokenizer = load_tokenizer(args, holder);
    const bool add_special = !args.flag("no-bos");
    const bool parse_special = !args.flag("no-parse-special");

    struct Item {
        std::string id;
        std::string text;
    };
    std::vector<Item> items;
    if (args.flag("corpus")) {
        for (const auto & prompt : canonical_prompts()) {
            items.push_back({prompt.id, prompt.text});
        }
    } else {
        items.push_back({"prompt", prompt_from_args(args)});
    }

    Json payload = Json::object();
    payload["schema_version"] = "intelhd-engine-tokenize/1";
    payload["kind"] = "tokenize";
    payload["created_at"] = utc_now_iso();
    payload["model_path"] = holder->path();
    if (!holder->shards().empty() && holder->shards()[0].sha256) {
        payload["model_sha256"] = *holder->shards()[0].sha256;
    } else {
        payload["model_sha256"] = nullptr;
    }
    payload["add_bos"] = add_special;
    payload["parse_special"] = parse_special;
    Json item_array = Json::array();
    for (const auto & item : items) {
        const auto ids = tokenizer.encode(item.text, add_special, parse_special);
        Json entry = Json::object();
        entry["id"] = item.id;
        entry["text"] = item.text;
        entry["ids"] = json_int_array(std::vector<int64_t>(ids.begin(), ids.end()));
        entry["decoded"] = tokenizer.decode(ids, args.flag("skip-special"));
        item_array.push_back(entry);
    }
    payload["items"] = item_array;
    payload["command"] = command_json("tokenize", argc, argv);

    if (const auto output = args.optional("output")) {
        atomic_write_text(home_expand(*output), payload.dump(2) + "\n");
    }
    if (args.flag("json")) {
        std::cout << payload.dump(2) << "\n";
    } else if (args.flag("ids")) {
        for (const auto & entry : payload["items"].array_items()) {
            std::cout << "[";
            const auto & ids = entry.find("ids")->array_items();
            for (size_t index = 0; index < ids.size(); ++index) {
                if (index) std::cout << ", ";
                std::cout << json_get<int64_t>(ids[index]);
            }
            std::cout << "]\n";
        }
    } else {
        for (const auto & entry : payload["items"].array_items()) {
            std::cout << json_get<std::string>(*entry.find("id")) << ": "
                      << entry.find("ids")->dump(0) << "\n";
        }
        if (const auto output = args.optional("output")) {
            std::cout << "evidence: " << home_expand(*output) << "\n";
        }
    }
    return static_cast<int>(ExitCode::ok);
}

int cmd_compare_tokenizer(int argc, char ** argv, const ParsedArgs & args) {
    std::unique_ptr<GgufModel> holder;
    const GgufTokenizer tokenizer = load_tokenizer(args, holder);
    const std::string binary = find_llama_tokenize(args.optional("llama-tokenize"));
    const bool add_special = !args.flag("no-bos");
    const bool parse_special = !args.flag("no-parse-special");

    Json results = Json::array();
    int64_t matches = 0;
    for (const auto & prompt : canonical_prompts()) {
        const auto engine_ids =
            tokenizer.encode(prompt.text, add_special, parse_special);
        std::vector<std::string> command = {binary, "-m", holder->path(), "--ids", "--stdin"};
        if (!add_special) command.push_back("--no-bos");
        if (!parse_special) command.push_back("--no-parse-special");
        const ProcessOutput output = run_process(command, prompt.text);
        if (output.exit_code != 0) {
            throw Error("llama-tokenize exited " + std::to_string(output.exit_code) + ": " +
                            output.standard_error.substr(0, 2000),
                        ExitCode::unavailable, "reference");
        }
        const auto reference_ids = parse_token_ids_line(output.standard_output);
        if (!reference_ids) {
            throw Error("could not parse token ids from llama-tokenize output",
                        ExitCode::unavailable, "reference");
        }
        const bool match = engine_ids == *reference_ids;
        matches += match ? 1 : 0;
        int64_t first_difference = -1;
        for (size_t index = 0;
             index < std::min(engine_ids.size(), reference_ids->size()); ++index) {
            if (engine_ids[index] != (*reference_ids)[index]) {
                first_difference = static_cast<int64_t>(index);
                break;
            }
        }
        if (first_difference < 0 && engine_ids.size() != reference_ids->size()) {
            first_difference = static_cast<int64_t>(std::min(engine_ids.size(), reference_ids->size()));
        }
        Json row = Json::object();
        row["id"] = prompt.id;
        row["tags"] = prompt.tags;
        row["text"] = prompt.text;
        row["engine_ids"] = json_int_array(
            std::vector<int64_t>(engine_ids.begin(), engine_ids.end()));
        row["reference_ids"] = json_int_array(
            std::vector<int64_t>(reference_ids->begin(), reference_ids->end()));
        row["match"] = match;
        row["first_difference"] = first_difference < 0 ? Json(nullptr) : Json(first_difference);
        Json run = Json::object();
        run["argv"] = json_string_array(command);
        run["returncode"] = output.exit_code;
        run["stderr_tail"] = output.standard_error.substr(0, 2000);
        row["reference_run"] = run;
        results.push_back(row);
    }

    Json evidence = Json::object();
    evidence["schema_version"] = kEvidenceSchema;
    evidence["kind"] = "tokenizer_comparison";
    evidence["created_at"] = utc_now_iso();
    evidence["model_path"] = holder->path();
    evidence["model_sha256"] = holder->shards().empty() || !holder->shards()[0].sha256
                                   ? Json(nullptr)
                                   : Json(*holder->shards()[0].sha256);
    evidence["reference"] = binary;
    evidence["prompt_count"] = static_cast<int64_t>(canonical_prompts().size());
    evidence["match_count"] = matches;
    evidence["mismatch_count"] = static_cast<int64_t>(canonical_prompts().size()) - matches;
    evidence["conclusion"] = matches == static_cast<int64_t>(canonical_prompts().size())
                                 ? "pass"
                                 : "fail";
    Json prompts = Json::array();
    for (const auto & prompt : canonical_prompts()) {
        Json item = Json::object();
        item["id"] = prompt.id;
        item["tags"] = prompt.tags;
        item["text"] = prompt.text;
        prompts.push_back(item);
    }
    evidence["prompts"] = prompts;
    evidence["results"] = results;
    evidence["engine"] = tokenizer.metadata().describe();
    evidence["command"] = command_json("compare-tokenizer", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        for (const auto & row : results.array_items()) {
            const bool match = json_get<bool>(*row.find("match"));
            std::cout << (match ? "OK   " : "FAIL ") << json_get<std::string>(*row.find("id"))
                      << " " << json_get<std::string>(*row.find("tags")) << "\n";
            if (!match) {
                std::cout << "     engine:    " << row.find("engine_ids")->dump(0) << "\n";
                std::cout << "     reference: " << row.find("reference_ids")->dump(0) << "\n";
            }
        }
        std::cout << "conclusion: " << std::string(json_get<std::string>(evidence["conclusion"]))
                  << " (" << matches << "/" << canonical_prompts().size() << ")\n";
        if (const auto output = args.optional("output")) {
            std::cout << "evidence: " << home_expand(*output) << "\n";
        }
    }
    return json_get<std::string>(*evidence.find("conclusion")) == "pass"
               ? static_cast<int>(ExitCode::ok)
               : static_cast<int>(ExitCode::unsupported);
}

int cmd_gpu(int argc, char ** argv, const ParsedArgs & args) {
    Json evidence = probe_opencl(args.optional("platform"), args.optional("device"));
    Json digest_input = evidence;
    evidence["probe_digest"] = "sha256:" + Sha256::hex(digest_input.canonical());
    evidence["command"] = command_json("gpu", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "status: " << std::string(json_get<std::string>(evidence["status"])) << "\n";
        const Json * reason = evidence.find("reason");
        if (reason && !reason->is_null() && !json_get<std::string>(*reason).empty()) {
            std::cout << "reason: " << json_get<std::string>(*reason) << "\n";
        }
        for (const auto & platform : evidence["platforms"].array_items()) {
            std::cout << "platform " << json_get<uint64_t>(*platform.find("index")) << ": "
                      << json_get<std::string>(*platform.find("name")) << " ("
                      << json_get<std::string>(*platform.find("version")) << ")\n";
        }
        for (const auto & device : evidence["devices"].array_items()) {
            std::cout << "device " << json_get<uint64_t>(*device.find("platform_index")) << "."
                      << json_get<uint64_t>(*device.find("device_index")) << ": "
                      << json_get<std::string>(*device.find("name")) << " ["
                      << json_get<std::string>(*device.find("device_type")) << "] CU="
                      << device.find("compute_units")->dump(0) << " WG="
                      << device.find("max_workgroup_size")->dump(0) << " local="
                      << device.find("local_memory_bytes")->dump(0) << " fp16="
                      << (json_get<bool>(*device.find("fp16")) ? "true" : "false")
                      << " half_storage="
                      << (device.find("half_storage") &&
                                  json_get<bool>(*device.find("half_storage"))
                              ? "true"
                              : "false")
                      << " subgroups=" << device.find("subgroup_sizes")->dump(0)
                      << " pci=" << device.find("pci_bdf")->dump(0) << " node="
                      << device.find("render_node")->dump(0) << "\n";
        }
        const Json * selected = evidence.find("selected");
        if (selected && !selected->is_null()) {
            std::cout << "selected: " << json_get<std::string>(*selected->find("name")) << "\n";
        }
        if (const auto output = args.optional("output")) {
            std::cout << "evidence: " << home_expand(*output) << "\n";
        }
    }
    return json_get<std::string>(*evidence.find("status")) == "available"
               ? static_cast<int>(ExitCode::ok)
               : static_cast<int>(ExitCode::unavailable);
}

int cmd_bandwidth(int argc, char ** argv, const ParsedArgs & args) {
    const OpenCLDeviceInfo device = select_opencl_device(args.optional("device"));
    OpenCLRuntime runtime(device, true);
    const char * source = R"CLC(
__kernel void read_sum_f32(__global const float4 * data, __global float * out,
                           const int n4) {
    const size_t gid = (size_t) get_global_id(0);
    const size_t stride = (size_t) get_global_size(0);
    float4 acc = (float4) (0.0f, 0.0f, 0.0f, 0.0f);
    for (size_t i = gid; i < (size_t) n4; i += stride) {
        acc += data[i];
    }
    out[gid] = acc.x + acc.y + acc.z + acc.w;
}
)CLC";
    const KernelBuildInfo build = runtime.build(source, "-cl-fast-relaxed-math");
    void * kernel = runtime.kernel("read_sum_f32");
    const int64_t repeat = std::max<int64_t>(1, args.integer("repeat", 5));
    std::vector<int64_t> sizes_mb;
    if (const auto value = args.optional("size-mb")) {
        std::stringstream stream(*value);
        std::string item;
        while (std::getline(stream, item, ',')) {
            sizes_mb.push_back(std::stoll(item));
        }
    } else {
        sizes_mb = {64, 256, 1024};
    }
    std::vector<int64_t> workgroups;
    if (const auto value = args.optional("workgroup")) {
        std::stringstream stream(*value);
        std::string item;
        while (std::getline(stream, item, ',')) {
            workgroups.push_back(std::stoll(item));
        }
    } else {
        workgroups = {64, 128, 256};
    }
    Json results = Json::array();
    std::vector<void *> buffers;
    for (int64_t size_mb : sizes_mb) {
        if (size_mb <= 0) throw UsageError("--size-mb entries must be positive");
        const size_t bytes = static_cast<size_t>(size_mb) * 1024ull * 1024ull;
        if (bytes > device.max_alloc_bytes) {
            throw UsageError("size " + std::to_string(size_mb) +
                             " MB exceeds the device max allocation");
        }
        void * data = runtime.create_empty_buffer(bytes);
        buffers.push_back(data);
        for (int64_t workgroup : workgroups) {
            if (workgroup <= 0 || workgroup > static_cast<int64_t>(device.max_workgroup_size)) {
                throw UsageError("workgroup must be in [1, max_workgroup_size]");
            }
            const size_t global = 4096;
            const size_t local = static_cast<size_t>(workgroup);
            if (global % local != 0) {
                throw UsageError("workgroup must divide the fixed global size 4096");
            }
            void * out = runtime.create_empty_buffer(global * sizeof(float));
            buffers.push_back(out);
            const std::vector<KernelArg> kernel_args = {
                KernelArg::buffer_arg(data), KernelArg::buffer_arg(out),
                KernelArg::int_arg(static_cast<int32_t>(bytes / (sizeof(float) * 4)))};
            for (int64_t warmup = 0; warmup < 2; ++warmup) {
                runtime.run(kernel, {global}, {local}, kernel_args);
            }
            std::vector<double> seconds;
            for (int64_t run_index = 0; run_index < repeat; ++run_index) {
                const RunStats stats = runtime.run(kernel, {global}, {local}, kernel_args);
                seconds.push_back(stats.device_seconds);
            }
            std::sort(seconds.begin(), seconds.end());
            const double median = seconds[seconds.size() / 2];
            const double gbps = median > 0
                ? static_cast<double>(bytes) / median / 1e9
                : 0.0;
            Json row = Json::object();
            row["size_mb"] = size_mb;
            row["workgroup"] = workgroup;
            row["global"] = static_cast<int64_t>(global);
            row["bytes"] = static_cast<int64_t>(bytes);
            row["median_seconds"] = median;
            row["min_seconds"] = seconds.front();
            row["max_seconds"] = seconds.back();
            row["gbps"] = gbps;
            results.push_back(row);
            std::cout << "size " << std::setw(5) << size_mb << " MB  WG " << std::setw(3)
                      << workgroup << "  " << std::fixed << std::setprecision(2)
                      << gbps << " GB/s  (" << median * 1e3 << " ms)\n";
        }
    }
    Json evidence = Json::object();
    evidence["schema_version"] = kEvidenceSchema;
    evidence["kind"] = "opencl_bandwidth";
    evidence["created_at"] = utc_now_iso();
    evidence["status"] = "completed";
    evidence["device"] = device.describe();
    evidence["build"] = Json::object();
    evidence["build"]["seconds"] = build.build_seconds;
    evidence["build"]["options"] = build.options;
    evidence["build"]["log"] = build.build_log;
    evidence["repeat"] = repeat;
    evidence["results"] = results;
    evidence["provenance"] = provenance_json();
    evidence["command"] = command_json("bandwidth", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    return static_cast<int>(ExitCode::ok);
}

int cmd_kernels(int argc, char ** argv, const ParsedArgs & args) {
    const std::string model = args.optional("model").value_or("");
    Json evidence = run_operator_checks(model, args.optional("sha256"), args.optional("device"),
                                        args.integer("repeat", 3));
    evidence["command"] = command_json("kernels", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        const Json & device = evidence["device"];
        std::cout << "device:      " << std::string(json_get<std::string>(*device.find("name")))
                  << "\n";
        std::cout << "driver:      "
                  << std::string(json_get<std::string>(*device.find("driver_version"))) << "\n";
        std::cout << "build:       "
                  << json_get<double>(*evidence["build"].find("build_seconds")) << " s ("
                  << std::string(json_get<std::string>(*evidence["build"].find("options")))
                  << ")\n";
        int64_t passed = 0;
        int64_t total = 0;
        for (const auto & item : evidence["operators"].array_items()) {
            ++total;
            const bool ok = json_get<bool>(*item.find("passed"));
            passed += ok ? 1 : 0;
            std::cout << (ok ? "OK   " : "FAIL ")
                      << std::string(json_get<std::string>(*item.find("name"))) << "  "
                      << std::string(json_get<std::string>(*item.find("shape")))
                      << "  max_abs=" << json_get<double>(*item.find("max_abs"))
                      << " tol=" << json_get<double>(*item.find("tolerance")) << "\n";
        }
        std::cout << "status:      "
                  << std::string(json_get<std::string>(*evidence.find("status"))) << " ("
                  << passed << "/" << total << ")\n";
        if (const auto output = args.optional("output")) {
            std::cout << "evidence:    " << home_expand(*output) << "\n";
        }
    }
    return json_get<std::string>(*evidence.find("status")) == "pass"
               ? static_cast<int>(ExitCode::ok)
               : static_cast<int>(ExitCode::failure);
}

std::optional<double> cpu_temperature_c() {
    std::error_code error;
    for (const auto & zone : std::filesystem::directory_iterator("/sys/class/thermal", error)) {
        const std::string type_path = (zone.path() / "type").string();
        const std::string temp_path = (zone.path() / "temp").string();
        if (!file_exists(type_path) || !file_exists(temp_path)) continue;
        std::string type;
        try {
            type = to_lower(read_file_text(type_path));
        } catch (const Error &) {
            continue;
        }
        if (type.find("x86_pkg_temp") == std::string::npos &&
            type.find("cpu") == std::string::npos) {
            continue;
        }
        try {
            std::string text = read_file_text(temp_path);
            // sysfs exposes "66000\n"; parse_double is strict about trailing
            // characters, so trim whitespace before parsing.
            text.erase(
                std::remove_if(text.begin(), text.end(), [](unsigned char character) {
                    return std::isspace(character) != 0;
                }),
                text.end());
            double millidegrees = 0.0;
            if (parse_double(text, millidegrees)) {
                return millidegrees / 1000.0;
            }
        } catch (const Error &) {
        }
    }
    return std::nullopt;
}

std::optional<int64_t> proc_status_bytes(const std::string & path, const std::string & key) {
    if (!file_exists(path)) {
        return std::nullopt;
    }
    std::string text;
    try {
        text = read_file_text(path);
    } catch (const Error &) {
        return std::nullopt;
    }
    const auto position = text.find(key);
    if (position == std::string::npos) {
        return std::nullopt;
    }
    size_t start = position + key.size();
    while (start < text.size() && (text[start] == ' ' || text[start] == '\t')) ++start;
    size_t end = start;
    while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end]))) ++end;
    int64_t value = 0;
    if (end == start || !parse_i64(text.substr(start, end - start), value)) {
        return std::nullopt;
    }
    return value * 1024;
}

int cmd_trace(int argc, char ** argv, const ParsedArgs & args) {
    const std::string backend = args.option("backend", "opencl_gen9");
    if (backend != "opencl_gen9") {
        throw UnsupportedOperationError(
            "trace currently instruments the OpenCL backend only; CPU tracing uses the "
            "engine trace JSONL from `run --trace-output`");
    }
    const DecodeVariant decode = decode_variant_from(args);
    Bundle bundle = load_bundle(args, false);
    const std::string prompt = prompt_from_args(args);
    const auto prompt_ids = bundle.tokenizer.encode(prompt, true, true);
    if (prompt_ids.empty()) {
        throw ModelFormatError("tokenizer produced an empty prompt");
    }
    const int64_t context = args.integer("context", 128);
    const int64_t max_new = args.integer("max-new-tokens", 4);
    if (static_cast<int64_t>(prompt_ids.size()) + max_new > context) {
        throw ModelFormatError("prompt + max-new-tokens exceeds context");
    }
    const std::string trace_path = home_expand(args.require("trace-output"));
    const std::string variant = args.option("variant", "both-vec");
    if (variant != "baseline" && variant != "q6k-tiled" && variant != "q6k-scalar" &&
        variant != "q4k-tiled" && variant != "both-tiled" && variant != "q6k-vec" &&
        variant != "q4k-vec" && variant != "both-vec") {
        throw UsageError("--variant must be baseline, q6k-tiled, q6k-scalar, "
                         "q4k-tiled, q4k-vec, both-tiled, both-vec or q6k-vec");
    }
    OpenCLModel model(bundle.model, bundle.spec, context, args.optional("device"), true,
                      variant == "q6k-tiled" || variant == "both-tiled" ||
                          variant == "q6k-vec" || variant == "q6k-scalar" ||
                          variant == "both-vec",
                      variant == "q4k-tiled" || variant == "both-tiled" ||
                          variant == "q4k-vec" || variant == "both-vec",
                      !args.flag("no-fusion"),
                      !args.flag("no-small-opt"), args.flag("fuse-kv"),
                      decode.vec, decode.sg, variant != "q6k-scalar",
                      variant == "q4k-vec" || variant == "both-vec", args.flag("moe-intel"), (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4)));
    const GenerationResult result = model.generate(prompt_ids, max_new, {}, false, args.flag("last-logits"), args.flag("gpu-greedy"));
    const std::string generated_text = bundle.tokenizer.decode(result.generated_tokens, false);

    TraceRequest request;
    request.model_path = bundle.model.path();
    if (!bundle.model.shards().empty() && bundle.model.shards()[0].sha256) {
        request.model_sha256 = bundle.model.shards()[0].sha256;
    }
    request.prompt = prompt;
    request.prompt_tokens = prompt_ids;
    request.context_length = context;
    request.generated_tokens = static_cast<int64_t>(result.generated_tokens.size());
    request.trace_path = trace_path;
    Json evidence = write_opencl_trace(model, request);
    evidence["provenance"] = provenance_json();
    Json generation = result.describe(false);
    generation["generated_text"] = generated_text;
    evidence["generation"] = generation;
    evidence["model_path"] = bundle.model.path();
    evidence["model_sha256"] = request.model_sha256 ? Json(*request.model_sha256) : Json(nullptr);
    evidence["device"] = model.device().describe();
    evidence["backend"] = model.backend_json();
    evidence["command"] = command_json("trace", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "backend:     opencl_gen9 ("
                  << std::string(json_get<std::string>(*evidence["device"].find("name")))
                  << ")\n";
        std::cout << "trace:       " << trace_path << "\n";
        std::cout << "launches:    "
                  << json_get<int64_t>(*evidence["coverage"].find("launches")) << " ("
                  << json_get<int64_t>(*evidence["coverage"].find("profiled_launches"))
                  << " profiled)\n";
        std::cout << "device sum:  "
                  << json_get<double>(*evidence["totals"].find("device_kernel_seconds"))
                  << " s  span "
                  << json_get<double>(*evidence["totals"].find("device_span_seconds")) << " s\n";
        std::cout << "host request:"
                  << json_get<double>(*evidence["totals"].find("host_request_seconds")) << " s\n";
        std::cout << "generated:   " << json_int_array(std::vector<int64_t>(
                                                       result.generated_tokens.begin(),
                                                       result.generated_tokens.end())).dump(0)
                  << "\n";
        if (const auto output = args.optional("output")) {
            std::cout << "evidence:    " << home_expand(*output) << "\n";
        }
    }
    return static_cast<int>(ExitCode::ok);
}

const CpuMatrix * probe_matrix(const LlamaWeights & weights, const std::string & name) {
    if (name == "token_embd.weight") return &weights.token_embd;
    if (name == "output.weight") return &weights.output_weights();
    int64_t layer = 0;
    char role[128] = {};
    if (std::sscanf(name.c_str(), "blk.%lld.%127s", &layer, role) != 2) return nullptr;
    if (layer < 0 || layer >= static_cast<int64_t>(weights.layers.size())) return nullptr;
    const LayerWeights & source = weights.layers[static_cast<size_t>(layer)];
    const std::string key = role;
    if (key == "attn_norm.weight") return nullptr;  // not a matrix
    if (key == "attn_q.weight") return &source.wq;
    if (key == "attn_k.weight") return &source.wk;
    if (key == "attn_v.weight") return &source.wv;
    if (key == "attn_output.weight") return &source.wo;
    if (key == "ffn_gate.weight") return &source.w_gate;
    if (key == "ffn_up.weight") return &source.w_up;
    if (key == "ffn_down.weight") return &source.w_down;
    if (key == "ffn_gate_inp.weight") return &source.router;
    return nullptr;
}

int cmd_batch_probe(int argc, char ** argv, const ParsedArgs & args) {
    Bundle bundle = load_bundle(args, false);
    bundle.weights = load_llama_weights(bundle.model, bundle.spec, true);
    const std::string tensor = args.option("tensor", "blk.0.ffn_down.weight");
    const CpuMatrix * matrix = probe_matrix(bundle.weights, tensor);
    if (matrix == nullptr || matrix->empty()) {
        throw UsageError("tensor '" + tensor + "' is not a supported matrix for batch-probe");
    }
    std::vector<int64_t> tokens_list;
    for (const std::string & item : split(args.option("tokens", "1,2,4,8,16"), ',')) {
        int64_t value = 0;
        if (!parse_i64(item, value) || value <= 0 || value > 64) {
            throw UsageError("--tokens must be a comma-separated list in [1, 64]");
        }
        tokens_list.push_back(value);
    }
    if (tokens_list.empty()) throw UsageError("--tokens is empty");
    const int64_t repeat = std::max<int64_t>(1, args.integer("repeat", 3));
    int64_t max_tokens = 0;
    for (int64_t value : tokens_list) max_tokens = std::max(max_tokens, value);

    std::vector<float> input(static_cast<size_t>(max_tokens * matrix->cols));
    for (size_t index = 0; index < input.size(); ++index) {
        input[index] = std::sin(0.013f * static_cast<float>(index));
    }
    std::vector<float> separate(static_cast<size_t>(max_tokens * matrix->rows));
    std::vector<float> batched(static_cast<size_t>(max_tokens * matrix->rows));

    Json rows = Json::array();
    auto measure = [&](int64_t tokens, bool batch) {
        const int64_t started = monotonic_ns();
        if (batch) {
            matrix->matmul(input.data(), tokens, batched.data());
        } else {
            for (int64_t token = 0; token < tokens; ++token) {
                matrix->matmul(input.data() + token * matrix->cols, 1,
                               separate.data() + token * matrix->rows);
            }
        }
        return static_cast<double>(monotonic_ns() - started) / 1e9;
    };
    // Warmup and numeric check on a small batch.
    measure(1, true);
    measure(1, false);

    for (int64_t tokens : tokens_list) {
        double separate_seconds = 0.0;
        double batch_seconds = 0.0;
        for (int64_t run = 0; run < repeat; ++run) {
            separate_seconds += measure(tokens, false);
            batch_seconds += measure(tokens, true);
        }
        separate_seconds /= static_cast<double>(repeat);
        batch_seconds /= static_cast<double>(repeat);
        double max_abs = 0.0;
        for (int64_t index = 0; index < tokens * matrix->rows; ++index) {
            max_abs = std::max(max_abs, static_cast<double>(std::fabs(
                                            separate[static_cast<size_t>(index)] -
                                            batched[static_cast<size_t>(index)])));
        }
        Json row = Json::object();
        row["tokens"] = tokens;
        row["separate_seconds"] = separate_seconds;
        row["batch_seconds"] = batch_seconds;
        row["separate_tokens_s"] =
            separate_seconds > 0 ? Json(static_cast<double>(tokens) / separate_seconds) : Json(nullptr);
        row["batch_tokens_s"] =
            batch_seconds > 0 ? Json(static_cast<double>(tokens) / batch_seconds) : Json(nullptr);
        row["speedup"] =
            batch_seconds > 0 && separate_seconds > 0
                ? Json(separate_seconds / batch_seconds)
                : Json(nullptr);
        row["max_abs"] = max_abs;
        rows.push_back(row);
        std::cout << "batch-probe tokens=" << tokens << " separate=" << separate_seconds
                  << " s batch=" << batch_seconds << " s speedup="
                  << (batch_seconds > 0 ? separate_seconds / batch_seconds : 0.0)
                  << " max_abs=" << max_abs << "\n";
    }
    Json evidence = Json::object();
    evidence["schema_version"] = kEvidenceSchema;
    evidence["kind"] = "batch_probe";
    evidence["created_at"] = utc_now_iso();
    evidence["provenance"] = provenance_json();
    evidence["tensor"] = tensor;
    evidence["rows"] = matrix->rows;
    evidence["cols"] = matrix->cols;
    evidence["threads"] = cpu_threads();
    evidence["rows_data"] = rows;
    evidence["note"] =
        "weight-reuse upper bound: one matrix read for N tokens; no KV/attention/concurrency";
    write_or_print(evidence, args, args.flag("json"));
    return static_cast<int>(ExitCode::ok);
}

int cmd_batch_run(int argc, char ** argv, const ParsedArgs & args) {
    std::string backend = args.option("backend", "cpu");
    if (backend == "opencl") backend = "opencl_gen9";
    const bool use_gpu = backend == "opencl_gen9";
    if (!use_gpu && backend != "cpu") {
        throw UsageError("batch-run supports --backend cpu or opencl_gen9");
    }
    const int64_t sequences = args.integer("sequences", 4);
    if (sequences < 1 || sequences > 32) {
        throw UsageError("--sequences must be in [1, 32]");
    }
    const int64_t max_new = args.integer("max-new-tokens", 8);
    const int64_t context = args.integer("context", 128);
    if (context < 32 || max_new < 0) throw UsageError("invalid batch context/max tokens");
    Bundle bundle = load_bundle(args, false);
    const std::string prompt = prompt_from_args(args);
    const std::vector<int32_t> prompt_ids = bundle.tokenizer.encode(prompt, true, true);
    if (prompt_ids.empty()) throw ModelFormatError("tokenizer produced an empty prompt");
    if (static_cast<int64_t>(prompt_ids.size()) + max_new > context) {
        throw UnsupportedOperationError("prompt + max-new-tokens exceeds batch context");
    }
    const int64_t vocab = bundle.spec.vocab_size;

    std::unique_ptr<BatchCpuModel> cpu_batch;
    std::unique_ptr<OpenCLModel> gpu_batch;
    std::function<std::vector<float>(const std::vector<int32_t> &,
                                     const std::vector<int64_t> &,
                                     const std::vector<int64_t> &, int64_t *)>
        step;
    std::function<int64_t(int64_t)> position_of;
    if (use_gpu) {
        const DecodeVariant decode = decode_variant_from(args);
        const KvType kv_type = kv_type_from_string(args.option("kv-type", "f32"));
        const OpenCLAvailability opencl = probe_opencl_availability(args.optional("device"));
        if (!opencl.available) {
            throw UnsupportedOperationError(
                "OpenCL is not available; use --backend cpu");
        }
        validate_opencl_kv(opencl, args.option("kv-type", "f32"));
        gpu_batch = std::make_unique<OpenCLModel>(
            bundle.model, bundle.spec, context, args.optional("device"),
            args.flag("profile-kernels"), true, true, true, true, false, decode.vec,
            decode.sg, true, true, false, 4, kv_type, true, true, false, 256, 0, 0,
            false, -1);
        gpu_batch->reset();
        step = [&](const std::vector<int32_t> & tokens,
                   const std::vector<int64_t> & seq_ids,
                   const std::vector<int64_t> & positions, int64_t * rows) {
            return gpu_batch->forward_batch(tokens, seq_ids, positions, rows);
        };
        position_of = [&](int64_t sequence) {
            return gpu_batch->sequence_position(sequence);
        };
    } else {
        bundle.weights = load_llama_weights(bundle.model, bundle.spec, true);
        cpu_batch = std::make_unique<BatchCpuModel>(bundle.weights, bundle.spec, context,
                                                    sequences);
        step = [&](const std::vector<int32_t> & tokens,
                   const std::vector<int64_t> & seq_ids,
                   const std::vector<int64_t> & positions, int64_t * rows) {
            return cpu_batch->forward_batch(tokens, seq_ids, positions, LogitRows::last,
                                            rows);
        };
        position_of = [&](int64_t sequence) { return cpu_batch->position(sequence); };
    }

    std::vector<std::vector<int32_t>> generated(static_cast<size_t>(sequences));
    std::vector<std::vector<float>> logits(static_cast<size_t>(sequences));
    const bool batch_progress = std::getenv("IH_BATCH_PROGRESS") != nullptr;
    const auto prefill_started = std::chrono::steady_clock::now();
    const int64_t prompt_length = static_cast<int64_t>(prompt_ids.size());
    if (batch_progress) {
        std::cerr << "batch prefill: prompt=" << prompt_length
                  << " sequences=" << sequences << "\n";
    }
    const int64_t max_prefill_batch = use_gpu ? kMaxOpenClBatch : 4096;
    if (prompt_length * sequences <= max_prefill_batch) {
        std::vector<int32_t> tokens;
        std::vector<int64_t> seq_ids;
        std::vector<int64_t> positions;
        tokens.reserve(static_cast<size_t>(prompt_length * sequences));
        seq_ids.reserve(static_cast<size_t>(prompt_length * sequences));
        positions.reserve(static_cast<size_t>(prompt_length * sequences));
        for (int64_t sequence = 0; sequence < sequences; ++sequence) {
            for (int64_t index = 0; index < prompt_length; ++index) {
                tokens.push_back(prompt_ids[static_cast<size_t>(index)]);
                seq_ids.push_back(sequence);
                positions.push_back(index);
            }
        }
        int64_t rows = 0;
        const std::vector<float> result = step(tokens, seq_ids, positions, &rows);
        const bool grouped = rows == static_cast<int64_t>(tokens.size());
        const bool per_sequence = rows == sequences;
        if (!grouped && !per_sequence) {
            throw Error("batched prefill returned an unexpected logits shape",
                        ExitCode::failure, "batch");
        }
        if (result.size() != static_cast<size_t>(rows * vocab)) {
            throw Error("batched prefill returned an unexpected logits shape",
                        ExitCode::failure, "batch");
        }
        for (int64_t sequence = 0; sequence < sequences; ++sequence) {
            const int64_t row = grouped ? (sequence + 1) * prompt_length - 1 : sequence;
            const std::vector<float> last_row(
                result.begin() + row * vocab, result.begin() + (row + 1) * vocab);
            logits[static_cast<size_t>(sequence)] = last_row;
        }
    } else {
        // Long prompts: advance in rounds. Each round keeps the total token
        // count within the device batch and shares the weight read across all
        // sequences; positions continue where the previous round stopped.
        const int64_t round_budget = use_gpu ? kMaxOpenClBatch : 4096;
        const int64_t chunk = std::max<int64_t>(1, round_budget / sequences);
        for (int64_t start = 0; start < prompt_length; start += chunk) {
            const int64_t end = std::min(prompt_length, start + chunk);
            const int64_t chunk_length = end - start;
            std::vector<int32_t> tokens;
            std::vector<int64_t> seq_ids;
            std::vector<int64_t> positions;
            tokens.reserve(static_cast<size_t>(chunk_length * sequences));
            seq_ids.reserve(static_cast<size_t>(chunk_length * sequences));
            positions.reserve(static_cast<size_t>(chunk_length * sequences));
            for (int64_t sequence = 0; sequence < sequences; ++sequence) {
                for (int64_t index = start; index < end; ++index) {
                    tokens.push_back(prompt_ids[static_cast<size_t>(index)]);
                    seq_ids.push_back(sequence);
                    positions.push_back(index);
                }
            }
            int64_t rows = 0;
            const std::vector<float> result = step(tokens, seq_ids, positions, &rows);
            if (batch_progress) {
                const double elapsed =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                  prefill_started)
                        .count();
                std::cerr << "batch prefill: " << end << "/" << prompt_length
                          << " tokens, " << elapsed << " s\n";
            }
            const bool grouped = rows == static_cast<int64_t>(tokens.size());
            const bool per_sequence = rows == sequences;
            if ((!grouped && !per_sequence) ||
                result.size() != static_cast<size_t>(rows * vocab)) {
                throw Error("batch prefill returned an unexpected logits shape",
                            ExitCode::failure, "batch");
            }
            for (int64_t sequence = 0; sequence < sequences; ++sequence) {
                const int64_t row =
                    grouped ? (sequence + 1) * chunk_length - 1 : sequence;
                const std::vector<float> last_row(
                    result.begin() + row * vocab, result.begin() + (row + 1) * vocab);
                logits[static_cast<size_t>(sequence)] = last_row;
            }
        }
    }
    const double prefill_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - prefill_started)
            .count();

    const std::optional<int64_t> eos = bundle.tokenizer.metadata().eos_id;
    const size_t decode_launch_begin = gpu_batch ? gpu_batch->launches().size() : 0;
    const auto decode_started = std::chrono::steady_clock::now();
    int64_t generated_total = 0;
    for (int64_t step_index = 0; step_index < max_new; ++step_index) {
        std::vector<int32_t> tokens;
        std::vector<int64_t> seq_ids;
        std::vector<int64_t> positions;
        std::vector<int64_t> active;
        for (int64_t sequence = 0; sequence < sequences; ++sequence) {
            const auto & row = logits[static_cast<size_t>(sequence)];
            if (row.empty()) continue;
            const int64_t token = static_cast<int64_t>(
                std::max_element(row.begin(), row.end()) - row.begin());
            if (eos && token == *eos) {
                logits[static_cast<size_t>(sequence)].clear();
                continue;
            }
            generated[static_cast<size_t>(sequence)].push_back(static_cast<int32_t>(token));
            ++generated_total;
            tokens.push_back(static_cast<int32_t>(token));
            seq_ids.push_back(sequence);
            positions.push_back(position_of(sequence));
            active.push_back(sequence);
        }
        if (tokens.empty()) break;
        if (batch_progress && (step_index % 16 == 0 || step_index + 1 == max_new)) {
            const double elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              decode_started)
                    .count();
            std::cerr << "batch decode: step " << (step_index + 1) << "/" << max_new
                      << ", generated=" << generated_total << ", " << elapsed << " s\n";
        }
        int64_t rows = 0;
        const std::vector<float> result = step(tokens, seq_ids, positions, &rows);
        if (rows != static_cast<int64_t>(active.size()) ||
            result.size() != static_cast<size_t>(rows * vocab)) {
            throw Error("batch decode returned an unexpected logits shape",
                        ExitCode::failure, "batch");
        }
        for (int64_t index = 0; index < rows; ++index) {
            const std::vector<float> row(
                result.begin() + index * vocab, result.begin() + (index + 1) * vocab);
            logits[static_cast<size_t>(active[static_cast<size_t>(index)])] = row;
        }
    }
    const double decode_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_started)
            .count();

    Json evidence = Json::object();
    evidence["schema_version"] = kEvidenceSchema;
    evidence["kind"] = "batch_run";
    evidence["created_at"] = utc_now_iso();
    evidence["provenance"] = provenance_json();
    evidence["backend"] = use_gpu ? Json("opencl_gen9") : Json("cpu_reference");
    evidence["sequences"] = sequences;
    evidence["context"] = context;
    evidence["prompt_tokens"] = static_cast<int64_t>(prompt_ids.size());
    evidence["prefill_seconds"] = prefill_seconds;
    evidence["decode_seconds"] = decode_seconds;
    evidence["generated_total"] = generated_total;
    evidence["decode_tokens_s"] = decode_seconds > 0.0
                                      ? Json(static_cast<double>(generated_total) /
                                             decode_seconds)
                                      : Json(nullptr);
    if (gpu_batch) {
        evidence["device"] = gpu_batch->device().describe();
        evidence["opencl"] = gpu_batch->backend_json();
        struct KernelTotal {
            int64_t calls = 0;
            double device_seconds = 0.0;
            double wall_seconds = 0.0;
        };
        std::map<std::string, KernelTotal> totals;
        const auto & launches = gpu_batch->launches();
        for (size_t index = decode_launch_begin; index < launches.size(); ++index) {
            const KernelLaunch & launch = launches[index];
            KernelTotal & total = totals[launch.name];
            ++total.calls;
            total.device_seconds += launch.device_seconds;
            total.wall_seconds += launch.wall_seconds;
        }
        std::vector<std::pair<std::string, KernelTotal>> ordered(totals.begin(),
                                                                 totals.end());
        std::sort(ordered.begin(), ordered.end(),
                  [](const auto & left, const auto & right) {
                      return left.second.device_seconds > right.second.device_seconds;
                  });
        Json kernels = Json::array();
        double kernel_sum = 0.0;
        for (const auto & entry : ordered) {
            Json item = Json::object();
            item["name"] = entry.first;
            item["calls"] = entry.second.calls;
            item["device_seconds"] = entry.second.device_seconds;
            item["wall_seconds"] = entry.second.wall_seconds;
            kernels.push_back(item);
            kernel_sum += entry.second.device_seconds;
        }
        evidence["decode_kernels"] = kernels;
        evidence["decode_kernel_seconds"] = kernel_sum;
    }
    Json per_sequence = Json::array();
    for (int64_t sequence = 0; sequence < sequences; ++sequence) {
        Json item = Json::object();
        item["sequence"] = sequence;
        item["tokens"] = json_int_array(std::vector<int64_t>(
            generated[static_cast<size_t>(sequence)].begin(),
            generated[static_cast<size_t>(sequence)].end()));
        item["text"] = bundle.tokenizer.decode(generated[static_cast<size_t>(sequence)], false);
        item["position"] = position_of(sequence);
        per_sequence.push_back(item);
    }
    evidence["sequences_data"] = per_sequence;
    evidence["note"] = use_gpu
        ? "G2.2 OpenCL: shared weights, one KV buffer per sequence; matmuls "
          "batched, rope/KV/attention per token against its own sequence"
        : "G2.1 CPU reference: shared weights, one ReferenceKVCache per sequence; "
          "matmuls batched, attention per sequence/token";
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "backend:      " << (use_gpu ? "opencl_gen9" : "cpu_reference")
                  << "\n";
        std::cout << "sequences:    " << sequences << "\n";
        std::cout << "prefill:      " << prefill_seconds << " s\n";
        std::cout << "decode:       " << decode_seconds << " s ("
                  << (decode_seconds > 0 ? generated_total / decode_seconds : 0.0)
                  << " tok/s agregados)\n";
        for (int64_t sequence = 0; sequence < sequences; ++sequence) {
            std::cout << "seq " << sequence << ": "
                      << quote_for_log(bundle.tokenizer.decode(
                             generated[static_cast<size_t>(sequence)], false))
                      << "\n";
        }
        if (const auto output = args.optional("output")) {
            std::cout << "evidence:     " << home_expand(*output) << "\n";
        }
    }
    return static_cast<int>(ExitCode::ok);
}

int cmd_bench(int argc, char ** argv, const ParsedArgs & args) {
    std::string backend = args.option("backend", "opencl_gen9");
    const std::string requested_backend = backend;
    if (backend != "auto" && backend != "cpu" && backend != "opencl_gen9") {
        throw UsageError("unknown backend '" + backend +
                         "'; available: [auto, cpu, opencl_gen9]");
    }
    const std::string kv_dtype = kv_dtype_from_args(args);
    const KvPagingOptions paging = kv_paging_from_args(args);
    const Json load_average_start = load_average_json();
    const DecodeVariant decode = decode_variant_from(args);
    const bool gpu_greedy = args.flag("gpu-greedy");
    const bool last_logits = !args.flag("full-logits");
    int32_t selected_token = 0;
    const std::string variant = args.option("variant", "both-vec");
    if (variant != "baseline" && variant != "q6k-tiled" && variant != "q6k-scalar" &&
        variant != "q4k-tiled" && variant != "both-tiled" && variant != "q6k-vec" &&
        variant != "q4k-vec" && variant != "both-vec") {
        throw UsageError("--variant must be baseline, q6k-tiled, q6k-scalar, "
                         "q4k-tiled, q4k-vec, both-tiled, both-vec or q6k-vec");
    }
    const bool tiled_q6k = variant == "q6k-tiled" || variant == "both-tiled" ||
                           variant == "q6k-vec" || variant == "q6k-scalar" ||
                           variant == "both-vec";
    const bool tiled_q4k = variant == "q4k-tiled" || variant == "both-tiled" ||
                           variant == "q4k-vec" || variant == "both-vec";
    const bool q6k_vec = variant != "q6k-scalar";
    const bool q4k_vec = variant == "q4k-vec" || variant == "both-vec";

    Bundle bundle = load_bundle(args, false);
    const int64_t gpu_layers = args.integer("gpu-layers", 0);
    const int64_t stream_layers = args.integer("stream-layers", -1);
    if (gpu_layers < 0) {
        throw UsageError("--gpu-layers must be non-negative");
    }
    if (stream_layers >= bundle.spec.block_count) {
        throw UsageError("--stream-layers must be smaller than the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (stream_layers >= 0 && gpu_layers > 0) {
        throw UsageError("--stream-layers and --gpu-layers are mutually exclusive");
    }
    if (gpu_layers > bundle.spec.block_count) {
        throw UsageError("--gpu-layers " + std::to_string(gpu_layers) +
                         " exceeds the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (gpu_layers > 0) {
        if (args.flag("cpu-quantized")) {
            throw UsageError("--gpu-layers cannot be combined with --cpu-quantized");
        }
        if (backend == "cpu") {
            throw UsageError("--gpu-layers requires --backend opencl_gen9 or auto");
        }
        if (backend == "auto") {
            backend = "opencl_gen9";
        }
    }
    if (stream_layers >= 0) {
        if (args.flag("cpu-quantized")) {
            throw UsageError("--stream-layers cannot be combined with --cpu-quantized");
        }
        if (backend == "cpu") {
            throw UsageError("--stream-layers requires --backend opencl_gen9 or auto");
        }
        if (backend == "auto") {
            backend = "opencl_gen9";
        }
    }
    const std::string prompt = prompt_from_args(args);
    const auto base_tokens = bundle.tokenizer.encode(prompt, true, true);
    if (base_tokens.empty()) {
        throw ModelFormatError("tokenizer produced an empty prompt");
    }
    const int64_t pp = args.integer("pp", 32);
    const int64_t tg = args.integer("tg", 8);
    if (pp < 1 || tg < 0) {
        throw UsageError("bench requires pp >= 1 and tg >= 0");
    }
    const int64_t minimum_context = std::max<int64_t>(1, pp + tg);
    const std::string context_arg = args.option("context", "128");
    const bool auto_context = context_arg == "auto";
    int64_t context = auto_context
                          ? std::min<int64_t>(bundle.spec.context_length,
                                              std::max<int64_t>(2048, minimum_context))
                          : 0;
    if (!auto_context && (!parse_i64(context_arg, context) || context < 1)) {
        throw UsageError("--context must be a positive integer or 'auto'");
    }

    const OpenCLAvailability opencl = probe_opencl_availability(args.optional("device"));
    const uint64_t quantized_weights = estimate_weights_bytes(bundle.model, true);
    const uint64_t f32_weights = estimate_weights_bytes(bundle.model, false);
    const uint64_t host_available = host_available_memory_bytes();
    const BackendSelection backend_selection = select_backend(
        bundle.spec, quantized_weights, f32_weights, context, tg, backend,
        args.flag("cpu-quantized"), opencl.available, opencl.global_bytes, host_available,
        !last_logits, kv_type_from_string(kv_dtype));
    backend = backend_selection.backend;
    const bool use_gpu = backend == "opencl_gen9";
    const bool cpu_quantized = backend == "cpu" && backend_selection.cpu_quantized;
    if (use_gpu && args.flag("cpu-quantized")) {
        throw UsageError("--cpu-quantized requires --backend cpu");
    }
    if (use_gpu && !opencl.available) {
        throw UnsupportedOperationError(
            "OpenCL is not available; use --backend cpu or --backend auto");
    }
    if (use_gpu) validate_opencl_kv(opencl, kv_dtype);
    if (gpu_greedy && !use_gpu) throw UsageError("--gpu-greedy requires OpenCL");
    reject_opencl_only_flags(args, backend);
    ContextSelection context_selection;
    if (auto_context) {
        if (gpu_layers > 0) {
            const HybridSlices slices = hybrid_slices(bundle.model, bundle.spec, gpu_layers);
            context_selection = select_hybrid_context(
                bundle.model, bundle.spec, slices.gpu, slices.cpu, slices.gpu_weights,
                slices.cpu_weights, minimum_context, tg,
                opencl_auto_gpu_budget(opencl.global_bytes), host_available,
                kv_type_from_string(kv_dtype), !last_logits, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent);
        } else if (stream_layers >= 0) {
            const uint64_t streamed_weights =
                streaming_weights_bytes(bundle.model, bundle.spec, stream_layers);
            context_selection = select_context_for_backend(
                bundle.model, bundle.spec, true, streamed_weights, minimum_context, tg,
                opencl_auto_gpu_budget(opencl.global_bytes),
                kv_type_from_string(kv_dtype), !last_logits, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent, streamed_weights);
        } else {
            const uint64_t weights_bytes = cpu_quantized ? quantized_weights : f32_weights;
            context_selection = select_context_for_backend(
                bundle.model, bundle.spec, use_gpu, weights_bytes, minimum_context, tg,
                backend_selection.budget_bytes, kv_type_from_string(kv_dtype), !last_logits,
                !args.flag("no-swa-kv"), !args.flag("no-flash-attn"), paging.paged,
                paging.block_size, paging.sinks, paging.recent);
        }
        if (context_selection.context_length == 0) {
            throw PlanError(context_selection.reason);
        }
        context = context_selection.context_length;
    } else {
        if (context > bundle.spec.context_length) {
            throw PlanError("context_length " + std::to_string(context) +
                            " exceeds the model context " +
                            std::to_string(bundle.spec.context_length));
        }
        context_selection.context_length = context;
        context_selection.available_bytes = backend_selection.budget_bytes;
        context_selection.reason = "explicit --context";
    }
    if (!use_gpu && !cpu_quantized) {
        warn_if_f32_large(bundle.spec, f32_weights, host_available, context, "bench");
    }
    if (!use_gpu) {
        bundle.weights = load_llama_weights(bundle.model, bundle.spec, cpu_quantized);
    }
    int64_t repeat = std::max<int64_t>(1, args.integer("repeat", 3));
    const int64_t sustain_seconds = std::max<int64_t>(0, args.integer("sustain-seconds", 0));
    const double thermal_abort_c = args.number("thermal-abort-c", 0.0);
    const double thermal_cooldown_c =
        args.number("thermal-cooldown-c", thermal_abort_c > 0.0 ? thermal_abort_c - 5.0 : 0.0);
    const int64_t thermal_cooldown_timeout_s =
        std::max<int64_t>(0, args.integer("thermal-cooldown-timeout-s", 180));
    if (thermal_abort_c < 0.0 || thermal_cooldown_c < 0.0) {
        throw UsageError("thermal limits must be non-negative");
    }
    if (thermal_abort_c > 0.0 && thermal_cooldown_c > thermal_abort_c) {
        throw UsageError("--thermal-cooldown-c must be <= --thermal-abort-c");
    }
    if (thermal_abort_c > 0.0 && sustain_seconds == 0) {
        throw UsageError("--thermal-abort-c requires --sustain-seconds");
    }
    if (pp < 1 || tg < 0 || pp + tg > context) {
        throw UsageError("bench requires pp >= 1, tg >= 0 and pp + tg <= context");
    }
    if (pp > kMaxOpenClBatch && use_gpu) {
        throw UnsupportedOperationError(
            "the current OpenCL prefill batch is " + std::to_string(kMaxOpenClBatch) +
            " tokens; lower --pp or use CPU");
    }
    // Build an exact-length pp sequence from the tokenized prompt, keeping a
    // single BOS and cycling the remaining body.
    std::vector<int32_t> pp_tokens;
    pp_tokens.reserve(static_cast<size_t>(pp));
    pp_tokens.push_back(base_tokens[0]);
    const size_t body_start = base_tokens.size() > 1 ? 1 : 0;
    const size_t body_size = base_tokens.size() - body_start;
    for (int64_t index = 1; index < pp; ++index) {
        pp_tokens.push_back(base_tokens[body_start + (static_cast<size_t>(index - 1) % body_size)]);
    }

    std::function<std::vector<float>(const std::vector<int32_t> &, std::optional<int64_t>)> forward;
    std::function<void()> reset;
    std::unique_ptr<LlamaCpu> cpu;
    std::unique_ptr<LlamaCpu> hybrid_cpu;
    LlamaWeights hybrid_tail_weights;
    std::unique_ptr<OpenCLModel> gpu;
    uint64_t weights_bytes = 0;
    double load_seconds = 0.0;
    double build_seconds = 0.0;
    if (use_gpu && gpu_layers > 0) {
        if (gpu_greedy) {
            throw UsageError("--gpu-greedy is not available with --gpu-layers");
        }
        if (args.optional("hidden-dump")) {
            throw UsageError("--hidden-dump is not available with --gpu-layers");
        }
        const ArchitectureSpec gpu_spec = slice_architecture(bundle.spec, 0, gpu_layers);
        const ArchitectureSpec cpu_spec =
            slice_architecture(bundle.spec, gpu_layers, bundle.spec.block_count);
        gpu = std::make_unique<OpenCLModel>(
            bundle.model, gpu_spec, context, args.optional("device"), false, tiled_q6k,
            tiled_q4k, !args.flag("no-fusion"), !args.flag("no-small-opt"),
            args.flag("fuse-kv"), decode.vec, decode.sg, q6k_vec, q4k_vec,
            args.flag("moe-intel"),
            (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4)),
            kv_type_from_string(kv_dtype), !args.flag("no-swa-kv"),
            !args.flag("no-flash-attn"), paging.paged, paging.block_size, paging.sinks,
            paging.recent, true);
        const std::string probe_name = bundle.model.has_tensor("blk.0.attn_q.weight")
                                           ? "blk.0.attn_q.weight"
                                           : "token_embd.weight";
        const GgmlType * probe_type =
            ggml_type_by_name(bundle.model.tensor(probe_name).type_name);
        const bool tail_quantized = probe_type != nullptr && probe_type->quantized;
        hybrid_tail_weights = load_llama_weights(bundle.model, cpu_spec, tail_quantized);
        hybrid_cpu = std::make_unique<LlamaCpu>(
            hybrid_tail_weights, context, nullptr, 8, kv_dtype, !args.flag("no-swa-kv"),
            paging.paged, paging.block_size, paging.sinks, paging.recent);
        const LogitRows tail_rows =
            last_logits ? LogitRows::last : LogitRows::all;
        forward = [&, tail_rows](const std::vector<int32_t> & tokens,
                                 std::optional<int64_t> position) {
            const int64_t start = position.value_or(gpu->position());
            const std::vector<float> hidden = gpu->forward_hidden(tokens, start);
            return hybrid_cpu->forward_hidden(hidden, static_cast<int64_t>(tokens.size()),
                                              start, tail_rows);
        };
        reset = [&]() {
            gpu->reset();
            hybrid_cpu->reset();
        };
        weights_bytes = gpu->weights_bytes() + hybrid_tail_weights.nbytes;
        load_seconds = hybrid_tail_weights.load_seconds;
        build_seconds = gpu->build_seconds();
    } else if (use_gpu) {
        gpu = std::make_unique<OpenCLModel>(bundle.model, bundle.spec, context,
                                           args.optional("device"), false, tiled_q6k, tiled_q4k,
                                           !args.flag("no-fusion"),
                      !args.flag("no-small-opt"), args.flag("fuse-kv"),
                      decode.vec, decode.sg, q6k_vec, q4k_vec, args.flag("moe-intel"),
                      (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4)),
                      kv_type_from_string(kv_dtype), !args.flag("no-swa-kv"),
                      !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                      paging.sinks, paging.recent, false, stream_layers);
        const auto rows = (gpu_greedy || last_logits) ? OpenCLModel::LogitRows::last
                                                 : OpenCLModel::LogitRows::all;
        forward = [&, rows](const std::vector<int32_t> & tokens, std::optional<int64_t> position) {
            if (gpu->moe() && tokens.size() > 1 && tokens.size() <= 8) {
                std::vector<float> logits;
                const int64_t start = position.value_or(0);
                for (size_t index = 0; index < tokens.size(); ++index) {
                    const bool last = index + 1 == tokens.size();
                    logits = gpu->forward({tokens[index]}, start + static_cast<int64_t>(index),
                                          last ? OpenCLModel::LogitRows::last
                                               : OpenCLModel::LogitRows::none,
                                          last && gpu_greedy ? &selected_token : nullptr);
                }
                return logits;
            }
            return gpu->forward(tokens, position, rows, gpu_greedy ? &selected_token : nullptr);
        };
        reset = [&]() { gpu->reset(); };
        weights_bytes = gpu->weights_bytes();
        build_seconds = gpu->build_seconds();
    } else {
        cpu = std::make_unique<LlamaCpu>(
            bundle.weights, context, nullptr, 8, kv_dtype, !args.flag("no-swa-kv"),
            paging.paged, paging.block_size, paging.sinks, paging.recent);
        const LogitRows cpu_rows = last_logits ? LogitRows::last : LogitRows::all;
        forward = [&, cpu_rows](const std::vector<int32_t> & tokens,
                                std::optional<int64_t> position) {
            return cpu->forward(tokens, position, cpu_rows);
        };
        reset = [&]() { cpu->reset(); };
        weights_bytes = bundle.weights.nbytes;
        load_seconds = bundle.weights.load_seconds;
    }
    const int64_t vocab = bundle.spec.vocab_size;

    GenerationConfig bench_config;
    bench_config.context_length = context;
    bench_config.vocab_size = vocab;
    bench_config.emit_stop_token = true;
    bench_config.use_greedy_token = gpu_greedy;
    if (use_gpu && gpu_layers == 0) {
        bench_config.max_batch = gpu->max_batch();
        bench_config.tokenwise_prefill = gpu->moe();
        bench_config.prompt_logits_over_batch = false;
    } else if (use_gpu && gpu_layers > 0) {
        bench_config.max_batch = gpu->max_batch();
    }
    const LogitRows bench_rows =
        (gpu_greedy || last_logits) ? LogitRows::last : LogitRows::all;
    GenerationSession bench_session(
        bench_config,
        [&](const std::vector<int32_t> & tokens, int64_t start, LogitRows rows,
            int32_t * greedy) {
            if (use_gpu && gpu_layers > 0) {
                const std::vector<float> hidden = gpu->forward_hidden(tokens, start);
                return hybrid_cpu->forward_hidden(
                    hidden, static_cast<int64_t>(tokens.size()), start, rows);
            }
            if (use_gpu) {
                const OpenCLModel::LogitRows gpu_rows =
                    rows == LogitRows::all
                        ? OpenCLModel::LogitRows::all
                        : (rows == LogitRows::none ? OpenCLModel::LogitRows::none
                                                   : OpenCLModel::LogitRows::last);
                return gpu->forward(tokens, start, gpu_rows, greedy);
            }
            return cpu->forward(tokens, start, rows);
        },
        0);

    // Warmup outside the measured window.
    reset();
    {
        GenerationRequest warmup;
        warmup.prompt_tokens = pp_tokens;
        warmup.max_new_tokens = 0;
        warmup.prompt_rows = bench_rows;
        warmup.include_top_k = false;
        bench_session.generate(warmup);
    }

    Json sustain = Json::object();
    Json sustain_windows = Json::array();
    std::vector<double> sustain_prefill;
    std::vector<double> sustain_decode;
    double sustain_prefill_median = 0.0;
    double sustain_decode_median = 0.0;
    if (sustain_seconds > 0) {
        const auto temperature_start = cpu_temperature_c();
        if (thermal_abort_c > 0.0 && !temperature_start) {
            throw UnsupportedOperationError(
                "thermal policy requested but no x86_pkg_temp/cpu sensor is readable");
        }
        const int64_t started = monotonic_ns();
        int64_t windows = 0;
        double active_seconds = 0.0;
        double cooldown_seconds = 0.0;
        int64_t cooldown_budget = thermal_cooldown_timeout_s;
        std::string stop_reason = "duration";
        while (active_seconds < static_cast<double>(sustain_seconds)) {
            if (thermal_abort_c > 0.0) {
                auto temperature = cpu_temperature_c();
                if (temperature && *temperature >= thermal_abort_c) {
                    stop_reason = "thermal_abort";
                    break;
                }
                if (thermal_cooldown_c > 0.0 && temperature &&
                    *temperature >= thermal_cooldown_c) {
                    while (cooldown_budget > 0) {
                        std::this_thread::sleep_for(std::chrono::seconds(5));
                        cooldown_budget -= 5;
                        cooldown_seconds += 5.0;
                        temperature = cpu_temperature_c();
                        if (!temperature || *temperature < thermal_cooldown_c) {
                            break;
                        }
                    }
                    if (temperature && *temperature >= thermal_abort_c) {
                        stop_reason = "thermal_abort";
                        break;
                    }
                    if (temperature && *temperature >= thermal_cooldown_c) {
                        stop_reason = "cooldown_timeout";
                        break;
                    }
                }
            }
            reset();
            const int64_t window_start = monotonic_ns();
            GenerationRequest window_request;
            window_request.prompt_tokens = pp_tokens;
            window_request.max_new_tokens = tg;
            window_request.prompt_rows = bench_rows;
            window_request.include_top_k = false;
            const GenerationResult window_result = bench_session.generate(window_request);
            const double prefill = window_result.prefill_seconds;
            const double decode = window_result.total_seconds - window_result.prefill_seconds;
            const double window_seconds = static_cast<double>(monotonic_ns() - window_start) / 1e9;
            sustain_prefill.push_back(prefill);
            sustain_decode.push_back(decode);
            active_seconds += window_seconds;
            Json window = Json::object();
            window["index"] = windows;
            window["elapsed_seconds"] = static_cast<double>(monotonic_ns() - started) / 1e9;
            window["active_seconds"] = active_seconds;
            window["prefill_seconds"] = prefill;
            window["decode_seconds"] = decode;
            window["window_seconds"] = window_seconds;
            window["prefill_tokens_s"] = prefill > 0 ? Json(static_cast<double>(pp) / prefill)
                                                     : Json(nullptr);
            window["decode_tokens_s"] = decode > 0 && tg > 0
                                            ? Json(static_cast<double>(tg) / decode)
                                            : Json(nullptr);
            if (const auto temperature = cpu_temperature_c()) {
                window["cpu_temperature_c"] = *temperature;
            } else {
                window["cpu_temperature_c"] = nullptr;
            }
            sustain_windows.push_back(window);
            ++windows;
        }
        const auto temperature_end = cpu_temperature_c();
        auto median_of = [](std::vector<double> values) {
            std::sort(values.begin(), values.end());
            if (values.empty()) return 0.0;
            const size_t middle = values.size() / 2;
            return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2.0
                                          : values[middle];
        };
        const double prefill_median = median_of(sustain_prefill);
        const double decode_median = median_of(sustain_decode);
        sustain_prefill_median = prefill_median;
        sustain_decode_median = decode_median;
        sustain["duration_seconds"] = static_cast<double>(monotonic_ns() - started) / 1e9;
        sustain["active_seconds"] = active_seconds;
        sustain["cooldown_seconds"] = cooldown_seconds;
        sustain["stop_reason"] = stop_reason;
        sustain["windows"] = windows;
        sustain["thermal_abort_c"] = thermal_abort_c > 0.0 ? Json(thermal_abort_c) : Json(nullptr);
        sustain["thermal_cooldown_c"] =
            thermal_cooldown_c > 0.0 ? Json(thermal_cooldown_c) : Json(nullptr);
        sustain["thermal_cooldown_timeout_s"] = thermal_cooldown_timeout_s;
        sustain["prefill_tokens_s_median"] =
            prefill_median > 0 ? Json(static_cast<double>(pp) / prefill_median) : Json(nullptr);
        sustain["decode_tokens_s_median"] =
            decode_median > 0 && tg > 0 ? Json(static_cast<double>(tg) / decode_median)
                                        : Json(nullptr);
        sustain["prefill_first_seconds"] = sustain_prefill.empty() ? Json(nullptr) : Json(sustain_prefill.front());
        sustain["prefill_last_seconds"] = sustain_prefill.empty() ? Json(nullptr) : Json(sustain_prefill.back());
        sustain["decode_first_seconds"] = sustain_decode.empty() ? Json(nullptr) : Json(sustain_decode.front());
        sustain["decode_last_seconds"] = sustain_decode.empty() ? Json(nullptr) : Json(sustain_decode.back());
        sustain["prefill_degradation_percent"] =
            sustain_prefill.size() > 1
                ? Json(100.0 * (sustain_prefill.back() / sustain_prefill.front() - 1.0))
                : Json(nullptr);
        sustain["decode_degradation_percent"] =
            sustain_decode.size() > 1
                ? Json(100.0 * (sustain_decode.back() / sustain_decode.front() - 1.0))
                : Json(nullptr);
        sustain["cpu_temperature_start_c"] =
            temperature_start ? Json(*temperature_start) : Json(nullptr);
        sustain["cpu_temperature_end_c"] = temperature_end ? Json(*temperature_end) : Json(nullptr);
        sustain["windows_data"] = sustain_windows;
        sustain["note"] =
            "continuous windows with the model loaded; optional thermal abort/cooldown; CPU package temperature sampled, no GPU temperature sensor";
    }
    if (sustain_seconds > 0) {
        repeat = 0;
    }

    std::vector<double> prefill_times;
    std::vector<double> decode_times;
    std::vector<double> token_times;
    std::vector<int32_t> generated;
    for (int64_t run = 0; run < repeat; ++run) {
        reset();
        GenerationRequest request;
        request.prompt_tokens = pp_tokens;
        request.max_new_tokens = tg;
        request.prompt_rows = bench_rows;
        request.include_top_k = false;
        const GenerationResult result = bench_session.generate(request);
        prefill_times.push_back(result.prefill_seconds);
        decode_times.push_back(result.total_seconds - result.prefill_seconds);
        generated = result.generated_tokens;
        // steps[k].seconds is the time to produce token k; the first entry is
        // the prefill time, so only the forwarded tokens count as decode steps.
        for (size_t index = 1; index < result.steps.size(); ++index) {
            token_times.push_back(result.steps[index].seconds);
        }
    }
    auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        if (values.empty()) return 0.0;
        const size_t middle = values.size() / 2;
        return values.size() % 2 == 0 ? (values[middle - 1] + values[middle]) / 2.0
                                      : values[middle];
    };
    const double prefill_median = median(prefill_times);
    const double decode_median = median(decode_times);
    const double token_median = median(token_times);
    std::string token_bytes;
    for (int32_t token : pp_tokens) {
        token_bytes.append(reinterpret_cast<const char *>(&token), sizeof(token));
    }

    Json evidence = Json::object();
    evidence["schema_version"] = kEvidenceSchema;
    evidence["kind"] = "engine_bench";
    evidence["provenance"] = provenance_json();
    evidence["created_at"] = utc_now_iso();
    evidence["status"] = "completed";
    evidence["backend"] = use_gpu ? gpu->backend_json() : Json::object();
    if (!use_gpu) {
        evidence["backend"]["name"] = cpu_quantized ? "cpu_quantized" : "cpu_reference";
        evidence["backend"]["weights_dtype"] = cpu_quantized ? "gguf_quantized" : "float32";
        evidence["backend"]["profiling"] = false;
        evidence["backend"]["threads_effective"] = static_cast<int64_t>(cpu_threads());
        evidence["backend"]["threads_default"] = static_cast<int64_t>(cpu_threads_default());
        if (const char * value = std::getenv("IH_CPU_THREADS")) {
            evidence["backend"]["threads_requested"] = std::string(value);
        } else {
            evidence["backend"]["threads_requested"] = nullptr;
        }
        evidence["backend"]["avx2"] = cpu_has_avx2();
    } else {
        evidence["backend"]["profiling"] = false;
    }
    Json model_json = bundle.model.manifest(false, true)["model"];
    model_json["config"] = bundle.spec.as_json();
    evidence["model"] = model_json;
    evidence["bench"] = Json::object();
    evidence["bench"]["gpu_greedy"] = gpu_greedy;
    evidence["bench"]["gpu_layers"] = gpu_layers;
    evidence["bench"]["cpu_layers"] = bundle.spec.block_count - gpu_layers;
    evidence["bench"]["offload"] = gpu_layers > 0;
    evidence["bench"]["last_logits"] = gpu_greedy || last_logits;
    evidence["bench"]["kv_dtype"] = kv_dtype;
    Json bench_context = Json::object();
    bench_context["requested"] = context_arg;
    bench_context["effective"] = context;
    bench_context["auto"] = auto_context;
    bench_context["reason"] = context_selection.reason;
    bench_context["estimated_bytes"] = context_selection.total_bytes;
    bench_context["available_bytes"] = context_selection.available_bytes;
    evidence["context"] = bench_context;
    Json bench_backend = Json::object();
    bench_backend["requested"] = requested_backend;
    bench_backend["effective"] = backend;
    bench_backend["cpu_quantized"] = cpu_quantized;
    bench_backend["reason"] = backend_selection.reason;
    bench_backend["estimated_bytes"] = backend_selection.estimated_bytes;
    bench_backend["budget_bytes"] = backend_selection.budget_bytes;
    evidence["backend_selection"] = bench_backend;
    evidence["bench"]["pp_tokens"] = pp;
    evidence["bench"]["tg_tokens"] = tg;
    evidence["bench"]["context"] = context;
    evidence["bench"]["repeat"] = repeat;
    evidence["bench"]["load_average_start"] = load_average_start;
    evidence["bench"]["load_average_end"] = load_average_json();
    evidence["bench"]["variant"] = use_gpu ? variant : "none";
    evidence["bench"]["pp_token_sha256"] = Sha256::hex(token_bytes);
    evidence["bench"]["prefill_seconds"] = json_double_array(
        std::vector<float>(prefill_times.begin(), prefill_times.end()));
    evidence["bench"]["decode_seconds"] = json_double_array(
        std::vector<float>(decode_times.begin(), decode_times.end()));
    evidence["bench"]["prefill_median_seconds"] = prefill_median;
    evidence["bench"]["decode_median_seconds"] = decode_median;
    evidence["bench"]["prefill_tokens_s"] =
        prefill_median > 0.0 ? Json(static_cast<double>(pp) / prefill_median) : Json(nullptr);
    evidence["bench"]["decode_tokens_s"] =
        decode_median > 0.0 && tg > 0 ? Json(static_cast<double>(tg) / decode_median) : Json(nullptr);
    evidence["bench"]["per_token_median_seconds"] = tg > 0 ? Json(token_median) : Json(nullptr);
    if (sustain_seconds > 0) {
        evidence["bench"]["prefill_median_seconds"] = sustain_prefill_median;
        evidence["bench"]["decode_median_seconds"] = sustain_decode_median;
        evidence["bench"]["prefill_tokens_s"] =
            sustain_prefill_median > 0
                ? Json(static_cast<double>(pp) / sustain_prefill_median)
                : Json(nullptr);
        evidence["bench"]["decode_tokens_s"] =
            sustain_decode_median > 0 && tg > 0
                ? Json(static_cast<double>(tg) / sustain_decode_median)
                : Json(nullptr);
    }
    evidence["bench"]["generated_tokens"] = json_int_array(
        std::vector<int64_t>(generated.begin(), generated.end()));
    if (sustain_seconds > 0) {
        evidence["sustain"] = sustain;
    }
    evidence["build"] = Json::object();
    evidence["build"]["weights_bytes"] = weights_bytes;
    evidence["build"]["load_seconds"] = load_seconds;
    evidence["build"]["opencl_build_seconds"] = build_seconds;
    evidence["memory"] = Json::object();
    const auto rss = proc_status_bytes("/proc/self/status", "VmHWM:");
    const auto pss = proc_status_bytes("/proc/self/smaps_rollup", "Pss:");
    evidence["memory"]["rss_peak_bytes"] = rss ? Json(*rss) : Json(nullptr);
    evidence["memory"]["pss_bytes"] = pss ? Json(*pss) : Json(nullptr);
    evidence["memory"]["measured"] = rss.has_value() || pss.has_value();
    evidence["memory"]["note"] =
        "RSS/PSS are host process values; the integrated GPU shares system RAM and no "
        "dedicated VRAM is assumed";
    evidence["limits"] = json_string_array(
        {"bench runs with the profiling queue disabled and is the promotion candidate format",
         "one request, greedy decoding, dense f32 KV; no server concurrency",
         "pp is limited to " + std::to_string(kMaxOpenClBatch) +
             " on the current OpenCL prefill batch",
         "load/build/compilation are excluded from pp/tg medians",
         "sustained windows sample CPU package temperature; no GPU temperature or frequency sampling"});
    evidence["command"] = command_json("bench", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "backend:      " << backend << "\n";
        std::cout << "pp/tg:        " << pp << "/" << tg << "  repeat " << repeat
                  << "  variant " << (use_gpu ? variant : "none") << "\n";
        if (sustain_seconds == 0) {
            std::cout << "prefill:      " << prefill_median << " s ("
                      << json_get<double>(*evidence["bench"].find("prefill_tokens_s"))
                      << " tok/s)\n";
            std::cout << "decode:       " << decode_median << " s ("
                      << (tg > 0 ? json_get<double>(*evidence["bench"].find("decode_tokens_s"))
                                 : 0.0)
                      << " tok/s)\n";
        }
        if (sustain_seconds > 0) {
            std::cout << "sustain:      " << sustain_seconds << " s, "
                      << json_get<int64_t>(*sustain.find("windows")) << " windows\n";
            std::cout << "prefill med:  "
                      << (sustain.find("prefill_tokens_s_median")->is_null()
                              ? 0.0
                              : json_get<double>(*sustain.find("prefill_tokens_s_median")))
                      << " tok/s  degrade "
                      << (sustain.find("prefill_degradation_percent")->is_null()
                              ? 0.0
                              : json_get<double>(*sustain.find("prefill_degradation_percent")))
                      << " %\n";
            std::cout << "decode med:   "
                      << (sustain.find("decode_tokens_s_median")->is_null()
                              ? 0.0
                              : json_get<double>(*sustain.find("decode_tokens_s_median")))
                      << " tok/s  degrade "
                      << (sustain.find("decode_degradation_percent")->is_null()
                              ? 0.0
                              : json_get<double>(*sustain.find("decode_degradation_percent")))
                      << " %\n";
            if (thermal_abort_c > 0.0) {
                std::cout << "thermal:      stop "
                          << json_get<std::string>(*sustain.find("stop_reason"))
                          << ", active " << json_get<double>(*sustain.find("active_seconds"))
                          << " s, cooldown " << json_get<double>(*sustain.find("cooldown_seconds"))
                          << " s\n";
            }
        }
        std::cout << "RSS peak:     " << (rss ? std::to_string(*rss) : "null") << " bytes\n";
        if (const auto output = args.optional("output")) {
            std::cout << "evidence:     " << home_expand(*output) << "\n";
        }
    }
    return static_cast<int>(ExitCode::ok);
}

int cmd_plan(int argc, char ** argv, const ParsedArgs & args) {
    GgufModel model(home_expand(args.require("model")), expected_sha(args), compute_hash(args));
    model.open();
    const ArchitectureSpec spec = resolve_architecture(model);
    const TensorValidation validation = validate_model(model);
    if (!validation.ok()) {
        throw UnsupportedModelError(validation.errors.empty() ? "tensor validation failed"
                                                              : validation.errors[0]);
    }
    const int64_t gpu_layers = args.integer("gpu-layers", 0);
    if (gpu_layers < 0) {
        throw UsageError("--gpu-layers must be non-negative");
    }
    if (gpu_layers >= spec.block_count) {
        throw UsageError("--gpu-layers must be smaller than the model block count " +
                         std::to_string(spec.block_count));
    }
    const int64_t stream_layers = args.integer("stream-layers", -1);
    if (stream_layers >= spec.block_count) {
        throw UsageError("--stream-layers must be smaller than the model block count " +
                         std::to_string(spec.block_count));
    }
    if (stream_layers >= 0 && gpu_layers > 0) {
        throw UsageError("--stream-layers and --gpu-layers are mutually exclusive");
    }
    std::string backend = args.option("backend", "auto");
    if ((gpu_layers > 0 || stream_layers >= 0) && backend == "auto") {
        backend = "opencl_gen9";
    }
    if ((gpu_layers > 0 || stream_layers >= 0) && backend == "cpu") {
        throw UsageError("--gpu-layers/--stream-layers require --backend opencl_gen9 or auto");
    }
    const std::string requested_backend = backend;
    if (backend != "auto" && backend != "cpu" && backend != "opencl_gen9") {
        throw UsageError("unknown backend '" + backend +
                         "'; available: [auto, cpu, opencl_gen9]");
    }
    const OpenCLAvailability opencl = probe_opencl_availability(args.optional("device"));
    std::optional<std::string> device = args.optional("device");
    auto optional_int = [&](const std::string & name) -> std::optional<int64_t> {
        if (!args.optional(name)) {
            return std::nullopt;
        }
        return args.integer(name, 0);
    };
    const int64_t generation = args.integer("generation", 64);
    const std::string kv_dtype = kv_dtype_from_args(args);
    const KvPagingOptions paging = kv_paging_from_args(args);
    const int64_t prompt_tokens =
        optional_int("prompt-tokens")
            .value_or(std::min<int64_t>(128, std::max<int64_t>(1, spec.context_length - generation)));
    const int64_t minimum_context = std::max<int64_t>(1, prompt_tokens + generation);
    const std::string context_arg = args.option("context", "512");
    const bool auto_context = context_arg == "auto";
    int64_t context = auto_context ? std::min<int64_t>(spec.context_length, 2048) : 0;
    if (!auto_context && (!parse_i64(context_arg, context) || context < 1)) {
        throw UsageError("--context must be a positive integer or 'auto'");
    }
    const uint64_t quantized_weights = estimate_weights_bytes(model, true);
    const uint64_t f32_weights = estimate_weights_bytes(model, false);
    const uint64_t host_available = host_available_memory_bytes();
    const BackendSelection backend_selection = select_backend(
        spec, quantized_weights, f32_weights, context, generation, backend, false,
        opencl.available, opencl.global_bytes, host_available, false,
        kv_type_from_string(kv_dtype));
    backend = backend_selection.backend;
    if (backend == "opencl_gen9" && !opencl.available) {
        throw DeviceUnavailableError("no OpenCL GPU available for opencl_gen9 plan");
    }
    ContextSelection context_selection;
    if (auto_context) {
        if (gpu_layers > 0) {
            const HybridSlices slices = hybrid_slices(model, spec, gpu_layers);
            context_selection = select_hybrid_context(
                model, spec, slices.gpu, slices.cpu, slices.gpu_weights,
                slices.cpu_weights, minimum_context, generation,
                opencl_auto_gpu_budget(opencl.global_bytes), host_available,
                kv_type_from_string(kv_dtype), false, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent);
        } else if (stream_layers >= 0) {
            const uint64_t streamed_weights =
                streaming_weights_bytes(model, spec, stream_layers);
            context_selection = select_context_for_backend(
                model, spec, true, streamed_weights, minimum_context, generation,
                opencl_auto_gpu_budget(opencl.global_bytes),
                kv_type_from_string(kv_dtype), false, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent, streamed_weights);
        } else {
            const uint64_t weights_bytes = backend == "cpu" && !backend_selection.cpu_quantized
                                               ? f32_weights
                                               : quantized_weights;
            context_selection = select_context_for_backend(
                model, spec, backend == "opencl_gen9", weights_bytes, minimum_context,
                generation, backend_selection.budget_bytes,
                kv_type_from_string(kv_dtype), false, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent);
        }
        if (context_selection.context_length == 0) {
            throw PlanError(context_selection.reason);
        }
        context = context_selection.context_length;
    } else {
        context_selection.context_length = context;
        context_selection.available_bytes = backend_selection.budget_bytes;
        context_selection.reason = "explicit --context";
    }
    if (backend == "opencl_gen9") {
        device = opencl.name;
    } else {
        device = args.optional("device");
    }
    const ExecutionPlan plan = make_plan(
        model, spec, backend, context, optional_int("batch"), optional_int("ubatch"),
        optional_int("prompt-tokens"), generation, kv_dtype, device,
        !args.flag("no-swa-kv"), paging.paged, paging.block_size, paging.sinks,
        paging.recent, gpu_layers,
        (gpu_layers > 0 || stream_layers >= 0)
            ? opencl_auto_gpu_budget(opencl.global_bytes)
            : 0,
        host_available, stream_layers);
    Json payload = Json::object();
    payload["schema_version"] = "intelhd-engine-plan-evidence/1";
    payload["kind"] = "execution_plan";
    payload["created_at"] = utc_now_iso();
    payload["plan"] = plan.as_json();
    payload["kv_dtype"] = kv_dtype;
    Json context_json = Json::object();
    context_json["requested"] = context_arg;
    context_json["effective"] = context;
    context_json["auto"] = auto_context;
    context_json["reason"] = context_selection.reason;
    context_json["estimated_bytes"] = context_selection.total_bytes;
    context_json["available_bytes"] = context_selection.available_bytes;
    payload["context"] = context_json;
    Json backend_json = Json::object();
    backend_json["requested"] = requested_backend;
    backend_json["effective"] = backend;
    backend_json["cpu_quantized"] = backend_selection.cpu_quantized;
    backend_json["reason"] = backend_selection.reason;
    backend_json["estimated_bytes"] = backend_selection.estimated_bytes;
    backend_json["budget_bytes"] = backend_selection.budget_bytes;
    payload["backend_selection"] = backend_json;
    payload["command"] = command_json("plan", argc, argv);
    write_or_print(payload, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "backend:    " << plan.backend << " ("
                  << (plan.device ? *plan.device : "host") << ")\n";
        std::cout << "context:    " << plan.context_length << " tokens\n";
        std::cout << "batch:      " << plan.batch_size << " (ubatch " << plan.ubatch_size << ")\n";
        std::cout << "kv/token:   " << plan.kv_bytes_per_token << " bytes (" << plan.kv_dtype << ")\n";
        std::cout << "kv total:   " << plan.kv_bytes_total << " bytes\n";
        if (plan.offload) {
            std::cout << "offload:    " << plan.offload->gpu_layers << " GPU + "
                      << plan.offload->cpu_layers << " CPU layers\n";
            std::cout << "gpu est:    " << plan.offload->gpu_estimate_bytes
                      << " bytes (budget " << plan.offload->gpu_budget_bytes << ")\n";
            std::cout << "cpu est:    " << plan.offload->cpu_estimate_bytes
                      << " bytes (host " << plan.offload->host_available_bytes << ")\n";
        }
        if (plan.stream) {
            std::cout << "stream:     " << plan.stream->resident_layers
                      << " resident + " << plan.stream->streamed_layers
                      << " streamed layers\n";
            std::cout << "stream dev: " << plan.stream->device_estimate_bytes
                      << " bytes (budget " << plan.stream->gpu_budget_bytes << ")\n";
        }
        std::cout << "memory est: " << plan.total_memory_bytes_estimated()
                  << " bytes (not measured)\n";
        if (const auto output = args.optional("output")) {
            std::cout << "evidence:   " << home_expand(*output) << "\n";
        }
    }
    return static_cast<int>(ExitCode::ok);
}

int cmd_matvec(int argc, char ** argv, const ParsedArgs & args) {
    GgufModel model(home_expand(args.require("model")), expected_sha(args), compute_hash(args));
    model.open();
    const std::string tensor_name = args.option("tensor", "blk.0.ffn_gate.weight");
    const TensorInfo & info = model.tensor(tensor_name);
    const int64_t rows_requested = args.integer("rows", 32);
    int64_t repeat = std::max<int64_t>(1, args.integer("repeat", 3));
    const int64_t cols = static_cast<int64_t>(info.shape[0]);
    const int64_t rows_available = info.shape.size() > 1 ? static_cast<int64_t>(info.shape[1]) : 1;
    const int64_t rows = std::min(rows_requested, rows_available);
    if (cols <= 0 || rows <= 0) {
        throw ModelFormatError("tensor " + tensor_name + " has an unusable shape");
    }
    const uint64_t row_bytes = info.nbytes / static_cast<uint64_t>(rows_available);
    std::vector<uint8_t> bytes = model.tensor_bytes(tensor_name);
    bytes.resize(static_cast<size_t>(row_bytes * static_cast<uint64_t>(rows)));
    const int64_t dequant_started = monotonic_ns();
    const std::vector<float> weights =
        dequantize_tensor(bytes, info.type_name, {static_cast<uint64_t>(cols),
                                                  static_cast<uint64_t>(rows)});
    const double dequant_seconds =
        static_cast<double>(monotonic_ns() - dequant_started) / 1e9;

    std::vector<float> vector(static_cast<size_t>(cols));
    uint64_t state = 4242 + static_cast<uint64_t>(rows) + static_cast<uint64_t>(cols);
    for (int64_t index = 0; index < cols; ++index) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        vector[static_cast<size_t>(index)] =
            static_cast<float>((static_cast<int64_t>(state >> 33) % 2001) - 1000) / 1000.0f;
    }
    std::vector<float> output(static_cast<size_t>(rows));
    std::vector<double> timings;
    double checksum = 0.0;
    for (int64_t run = 0; run < repeat; ++run) {
        const int64_t started = monotonic_ns();
        matvec(weights, rows, cols, vector, output);
        const double seconds = static_cast<double>(monotonic_ns() - started) / 1e9;
        timings.push_back(seconds);
        checksum = 0.0;
        for (float value : output) checksum += value;
        if (run == 0) {
            // Independent scalar reference over the same dequantized weights.
            for (int64_t row = 0; row < rows; ++row) {
                long double expected = 0.0L;
                const float * weight_row = weights.data() + row * cols;
                for (int64_t col = 0; col < cols; ++col) {
                    expected += static_cast<long double>(weight_row[col]) *
                                static_cast<long double>(vector[static_cast<size_t>(col)]);
                }
                const double difference =
                    std::fabs(static_cast<double>(expected) - output[static_cast<size_t>(row)]);
                if (difference > 1e-2) {
                    throw Error("matvec harness disagrees with its scalar reference at row " +
                                    std::to_string(row) + " (diff " + std::to_string(difference) + ")",
                                ExitCode::failure, "numeric");
                }
            }
        }
    }
    std::sort(timings.begin(), timings.end());
    const double median = timings[timings.size() / 2];

    Json evidence = Json::object();
    evidence["schema_version"] = kEvidenceSchema;
    evidence["kind"] = "matvec_harness";
    evidence["created_at"] = utc_now_iso();
    evidence["status"] = "pass";
    evidence["tensor"] = Json::object();
    evidence["tensor"]["name"] = tensor_name;
    evidence["tensor"]["type"] = info.type_name;
    evidence["tensor"]["gguf_shape"] = json_uint_array(info.shape);
    evidence["shape"] = Json::object();
    evidence["shape"]["rows"] = rows;
    evidence["shape"]["cols"] = cols;
    evidence["dequant_seconds"] = dequant_seconds;
    evidence["matvec_seconds"] = json_double_array(
        std::vector<float>(timings.begin(), timings.end()));
    evidence["matvec_median_seconds"] = median;
    evidence["checksum"] = checksum;
    evidence["reference"] = "long double scalar dot product over the same dequantized weights";
    if (const auto raw = args.optional("raw-output")) {
        const std::string path = home_expand(*raw);
        atomic_write_binary(path, output.data(), output.size() * sizeof(float));
        evidence["raw_output"] = path;
        evidence["raw_output_sha256"] = sha256_file_hex(path);
        evidence["raw_output_note"] =
            "float32 little-endian, row-major [rows]; compare with tools/reference/numpy_reference.py";
    }
    evidence["notes"] = json_string_array(
        {"this is an M1 operator harness, not model tok/s",
         "timings include only the matvec loop, not dequantization or GGUF I/O"});
    evidence["command"] = command_json("matvec", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "tensor:     " << tensor_name << " (" << info.type_name << ")\n";
        std::cout << "shape:      " << rows << " x " << cols << "\n";
        std::cout << "dequant:    " << dequant_seconds << " s\n";
        std::cout << "matvec:     " << median << " s (median of " << repeat << ")\n";
        if (const auto output = args.optional("output")) {
            std::cout << "evidence:   " << home_expand(*output) << "\n";
        }
    }
    return static_cast<int>(ExitCode::ok);
}

void write_logits_binary(const std::string & path, const std::vector<float> & prompt_logits,
                         int64_t prompt_rows, const std::vector<StepResult> & steps,
                         int64_t vocab, const std::vector<int32_t> & prompt_tokens,
                         const std::vector<int32_t> & generated) {
    std::string out;
    out.append("_IHENGR1_", 8);
    const int32_t header[3] = {static_cast<int32_t>(vocab), static_cast<int32_t>(prompt_rows),
                               static_cast<int32_t>(steps.size())};
    out.append(reinterpret_cast<const char *>(header), sizeof(header));
    out.append(reinterpret_cast<const char *>(prompt_logits.data()),
               static_cast<size_t>(prompt_rows * vocab) * sizeof(float));
    for (const auto & step : steps) {
        if (step.logits.size() != static_cast<size_t>(vocab)) {
            throw Error("step logits have the wrong size", ExitCode::failure, "logits");
        }
        out.append(reinterpret_cast<const char *>(step.logits.data()),
                   step.logits.size() * sizeof(float));
    }
    const int32_t prompt_count = static_cast<int32_t>(prompt_tokens.size());
    out.append(reinterpret_cast<const char *>(&prompt_count), sizeof(prompt_count));
    out.append(reinterpret_cast<const char *>(prompt_tokens.data()),
               prompt_tokens.size() * sizeof(int32_t));
    const int32_t generated_count = static_cast<int32_t>(generated.size());
    out.append(reinterpret_cast<const char *>(&generated_count), sizeof(generated_count));
    out.append(reinterpret_cast<const char *>(generated.data()),
               generated.size() * sizeof(int32_t));
    atomic_write_binary(home_expand(path), out.data(), out.size());
}

int cmd_run(int argc, char ** argv, const ParsedArgs & args) {
    std::string backend = args.option("backend", "auto");
    const std::string requested_backend = backend;
    if (backend != "auto" && backend != "cpu" && backend != "opencl_gen9") {
        throw UsageError("unknown backend '" + backend +
                         "'; available: [auto, cpu, opencl_gen9]");
    }
    if (backend == "auto" && args.flag("cpu-quantized")) backend = "cpu";
    if (backend == "opencl_gen9" && args.flag("cpu-quantized")) {
        throw UsageError("--cpu-quantized requires --backend cpu");
    }
    const DecodeVariant decode = decode_variant_from(args);
    Bundle bundle = load_bundle(args, false);
    const std::string prompt = prompt_from_args(args);
    const bool add_special = !args.flag("no-bos");
    const auto prompt_ids = bundle.tokenizer.encode(prompt, add_special, true);
    if (prompt_ids.empty()) {
        throw ModelFormatError("tokenizer produced an empty prompt");
    }
    const int64_t max_new = args.integer("max-new-tokens", 16);
    if (max_new < 0) throw UsageError("--max-new-tokens must be non-negative");
    const int64_t gpu_layers = args.integer("gpu-layers", 0);
    const int64_t stream_layers = args.integer("stream-layers", -1);
    if (gpu_layers < 0) {
        throw UsageError("--gpu-layers must be non-negative");
    }
    if (stream_layers >= bundle.spec.block_count) {
        throw UsageError("--stream-layers must be smaller than the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (stream_layers >= 0 && gpu_layers > 0) {
        throw UsageError("--stream-layers and --gpu-layers are mutually exclusive");
    }
    if (gpu_layers > bundle.spec.block_count) {
        throw UsageError("--gpu-layers " + std::to_string(gpu_layers) +
                         " exceeds the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (gpu_layers > 0) {
        if (args.flag("cpu-quantized")) {
            throw UsageError("--gpu-layers cannot be combined with --cpu-quantized");
        }
        if (backend == "cpu") {
            throw UsageError("--gpu-layers requires --backend opencl_gen9 or auto");
        }
        if (backend == "auto") {
            backend = "opencl_gen9";
        }
    }
    if (stream_layers >= 0) {
        if (args.flag("cpu-quantized")) {
            throw UsageError("--stream-layers cannot be combined with --cpu-quantized");
        }
        if (backend == "cpu") {
            throw UsageError("--stream-layers requires --backend opencl_gen9 or auto");
        }
        if (backend == "auto") {
            backend = "opencl_gen9";
        }
    }
    const bool logits_requested = args.optional("logits-output").has_value();
    if (args.flag("gpu-greedy") && (backend != "opencl_gen9" || logits_requested)) {
        throw UsageError("--gpu-greedy requires opencl_gen9 and token-only output");
    }

    const OpenCLAvailability opencl = probe_opencl_availability(args.optional("device"));
    const uint64_t quantized_weights = estimate_weights_bytes(bundle.model, true);
    const uint64_t f32_weights = estimate_weights_bytes(bundle.model, false);
    const uint64_t host_available = host_available_memory_bytes();
    const bool full_logits = args.flag("full-logits") || logits_requested;
    const std::string kv_dtype = kv_dtype_from_args(args);
    const KvPagingOptions paging = kv_paging_from_args(args);

    const std::string context_arg = args.option("context", "512");
    const bool auto_context = context_arg == "auto";
    int64_t context = 0;
    if (!auto_context) {
        if (!parse_i64(context_arg, context) || context < 1) {
            throw UsageError("--context must be a positive integer or 'auto'");
        }
    } else {
        context = std::min<int64_t>(bundle.spec.context_length, 2048);
    }
    const int64_t minimum_context =
        std::max<int64_t>(1, static_cast<int64_t>(prompt_ids.size()) + max_new);
    if (context < minimum_context) {
        if (!auto_context) {
            throw ModelFormatError("prompt + max-new-tokens exceeds context");
        }
        context = minimum_context;
    }

    const BackendSelection backend_selection = select_backend(
        bundle.spec, quantized_weights, f32_weights, context, max_new, backend,
        args.flag("cpu-quantized"), opencl.available, opencl.global_bytes, host_available,
        full_logits, kv_type_from_string(kv_dtype));
    backend = backend_selection.backend;
    bool cpu_quantized = backend_selection.cpu_quantized;
    if (backend == "opencl_gen9" && !opencl.available) {
        throw UnsupportedOperationError(
            "OpenCL is not available; use --backend cpu or --backend auto");
    }
    if (backend == "opencl_gen9") validate_opencl_kv(opencl, kv_dtype);
    if (backend == "cpu" && !cpu_quantized && host_available > 0 &&
        backend_selection.estimated_bytes > host_available) {
        std::cerr << "aviso: el modelo float32 necesita ~"
                  << backend_selection.estimated_bytes << " bytes y hay ~"
                  << host_available << " disponibles; usa --cpu-quantized\n";
    }

    ContextSelection context_selection;
    if (auto_context) {
        if (gpu_layers > 0) {
            const HybridSlices slices = hybrid_slices(bundle.model, bundle.spec, gpu_layers);
            context_selection = select_hybrid_context(
                bundle.model, bundle.spec, slices.gpu, slices.cpu, slices.gpu_weights,
                slices.cpu_weights, minimum_context, max_new,
                opencl_auto_gpu_budget(opencl.global_bytes), host_available,
                kv_type_from_string(kv_dtype), full_logits, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent);
        } else if (stream_layers >= 0) {
            const uint64_t streamed_weights =
                streaming_weights_bytes(bundle.model, bundle.spec, stream_layers);
            context_selection = select_context_for_backend(
                bundle.model, bundle.spec, true, streamed_weights, minimum_context, max_new,
                opencl_auto_gpu_budget(opencl.global_bytes),
                kv_type_from_string(kv_dtype), full_logits, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent, streamed_weights);
        } else {
            const uint64_t weights_bytes =
                (backend == "cpu" && !cpu_quantized) ? f32_weights : quantized_weights;
            context_selection = select_context_for_backend(
                bundle.model, bundle.spec, backend == "opencl_gen9", weights_bytes,
                minimum_context, max_new, backend_selection.budget_bytes,
                kv_type_from_string(kv_dtype), full_logits, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent);
        }
        if (context_selection.context_length == 0) {
            throw PlanError(context_selection.reason);
        }
        context = context_selection.context_length;
    } else {
        if (context > bundle.spec.context_length) {
            throw PlanError("context_length " + std::to_string(context) +
                            " exceeds the model context " +
                            std::to_string(bundle.spec.context_length));
        }
        context_selection.context_length = context;
        context_selection.available_bytes = backend_selection.budget_bytes;
        context_selection.reason = "explicit --context";
    }

    if (args.flag("gpu-greedy") && backend != "opencl_gen9") {
        throw UsageError("--gpu-greedy requires opencl_gen9");
    }
    reject_opencl_only_flags(args, backend);
    if (backend == "cpu" && args.optional("hidden-dump")) {
        throw UsageError("--hidden-dump requires --backend opencl_gen9");
    }
    if (backend == "cpu") {
        bundle.weights = load_llama_weights(bundle.model, bundle.spec, cpu_quantized);
    }

    std::vector<int32_t> stop_ids;
    if (args.flag("stop-eos") && bundle.tokenizer.metadata().eos_id) {
        stop_ids.push_back(static_cast<int32_t>(*bundle.tokenizer.metadata().eos_id));
    }
    for (const auto & value : split(args.option("stop-token"), ',')) {
        int64_t token = 0;
        if (!parse_i64(value, token)) {
            throw UsageError("--stop-token must be a comma-separated list of integers");
        }
        stop_ids.push_back(static_cast<int32_t>(token));
    }
    const SamplerParams sampler = sampler_from_args(args, 1.0);
    const std::vector<std::string> stop_strings = args.option_all("stop");
    const std::function<std::string(int32_t)> token_text = [&](int32_t id) {
        return bundle.tokenizer.token_text(id, false);
    };
    std::unique_ptr<GrammarFilter> grammar_filter =
        grammar_from_args(args, bundle.tokenizer);
    std::function<void(std::vector<float> &, const std::vector<int32_t> &)>
        grammar_logits_filter;
    std::function<std::string(const std::vector<int32_t> &)> grammar_stop;
    if (grammar_filter) {
        grammar_logits_filter = [&](std::vector<float> & logits,
                                    const std::vector<int32_t> & generated) {
            grammar_filter->filter(logits, generated);
        };
        grammar_stop = [&](const std::vector<int32_t> & generated) {
            return grammar_filter->stop_condition(generated);
        };
    }

    ExecutionPlan plan;
    GenerationResult result;
    std::unique_ptr<OpenCLModel> gpu;
    std::unique_ptr<HybridModel> hybrid;
    std::unique_ptr<JsonlTraceSink> trace;
    const bool last_logits = !args.flag("full-logits");
    if (backend == "cpu") {
        TraceSink * trace_ptr = nullptr;
        if (const auto trace_path = args.optional("trace-output")) {
            trace = std::make_unique<JsonlTraceSink>(home_expand(*trace_path));
            trace_ptr = trace.get();
        }
        plan = make_plan(bundle.model, bundle.spec, "cpu", context,
                         static_cast<int64_t>(prompt_ids.size()),
                         static_cast<int64_t>(prompt_ids.size()),
                         static_cast<int64_t>(prompt_ids.size()), max_new, kv_dtype,
                         std::nullopt, !args.flag("no-swa-kv"), paging.paged,
                         paging.block_size, paging.sinks, paging.recent);
        LlamaCpu cpu(bundle.weights, context, trace_ptr, args.integer("top-k", 8), kv_dtype,
                     !args.flag("no-swa-kv"), paging.paged, paging.block_size,
                     paging.sinks, paging.recent);
        const LogitRows cpu_rows =
            (logits_requested || args.flag("full-logits")) ? LogitRows::all
                                                           : LogitRows::last;
        result = cpu.generate(prompt_ids, max_new, stop_ids, logits_requested, cpu_rows,
                              sampler, stop_strings, token_text,
                              args.flag("logprobs"), args.integer("top-logprobs", 0),
                              grammar_logits_filter, grammar_stop);
        if (trace) trace->close();
    } else {
        if (args.optional("trace-output")) {
            throw UnsupportedOperationError(
                "the OpenCL timeline is M4; --trace-output is not available for opencl_gen9 yet");
        }
        if (gpu_layers > 0) {
            if (args.flag("gpu-greedy")) {
                throw UsageError("--gpu-greedy is not available with --gpu-layers");
            }
            if (args.optional("hidden-dump")) {
                throw UsageError("--hidden-dump is not available with --gpu-layers");
            }
            HybridOptions options;
            options.context_length = context;
            options.gpu_layers = gpu_layers;
            options.device_filter = args.optional("device");
            options.fuse_ops = !args.flag("no-fusion");
            options.small_opt = !args.flag("no-small-opt");
            options.fuse_kv = args.flag("fuse-kv");
            options.vec_decode = decode.vec;
            options.decode_sg = decode.sg;
            options.moe_intel = args.flag("moe-intel");
            options.moe_reuse = (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4));
            options.top_k = args.integer("top-k", 8);
            options.kv_dtype = kv_dtype;
            options.swa_kv = !args.flag("no-swa-kv");
            options.flash_attn = !args.flag("no-flash-attn");
            options.paged = paging.paged;
            options.kv_block_size = paging.block_size;
            options.kv_sinks = paging.sinks;
            options.kv_recent = paging.recent;
            hybrid = std::make_unique<HybridModel>(bundle.model, bundle.spec, options);
            plan = make_plan(bundle.model, bundle.spec, "opencl_gen9", context,
                             static_cast<int64_t>(prompt_ids.size()),
                             static_cast<int64_t>(prompt_ids.size()),
                             static_cast<int64_t>(prompt_ids.size()), max_new, kv_dtype,
                             hybrid->gpu().device().name, !args.flag("no-swa-kv"),
                             paging.paged, paging.block_size, paging.sinks, paging.recent);
            const LogitRows rows = (logits_requested || args.flag("full-logits"))
                                       ? LogitRows::all
                                       : LogitRows::last;
            result = hybrid->generate(prompt_ids, max_new, stop_ids, logits_requested, rows,
                                      sampler, stop_strings, token_text,
                                      args.flag("logprobs"),
                                      args.integer("top-logprobs", 0),
                                      grammar_logits_filter, grammar_stop);
        } else {
            gpu = std::make_unique<OpenCLModel>(bundle.model, bundle.spec, context,
                                               args.optional("device"), false, true, true,
                                               !args.flag("no-fusion"),
                          !args.flag("no-small-opt"), args.flag("fuse-kv"),
                          decode.vec, decode.sg, true, true, args.flag("moe-intel"),
                          (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4)),
                          kv_type_from_string(kv_dtype), !args.flag("no-swa-kv"),
                          !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                          paging.sinks, paging.recent, false, stream_layers);
            if (const auto hidden = args.optional("hidden-dump")) {
                gpu->set_hidden_dump(home_expand(*hidden));
            }
            plan = make_plan(bundle.model, bundle.spec, "opencl_gen9", context,
                             static_cast<int64_t>(prompt_ids.size()),
                             static_cast<int64_t>(prompt_ids.size()),
                             static_cast<int64_t>(prompt_ids.size()), max_new, kv_dtype,
                             gpu->device().name, !args.flag("no-swa-kv"), paging.paged,
                             paging.block_size, paging.sinks, paging.recent);
            result = gpu->generate(prompt_ids, max_new, stop_ids, logits_requested,
                                   last_logits, args.flag("gpu-greedy"), sampler,
                                   stop_strings, token_text, args.flag("logprobs"),
                                   args.integer("top-logprobs", 0),
                                   grammar_logits_filter, grammar_stop);
        }
    }
    const std::string generated_text = result.output_text;
    const Json manifest = bundle.model.manifest(false, true);

    Json evidence = Json::object();
    evidence["schema_version"] = kEvidenceSchema;
    evidence["kind"] = "engine_run";
    evidence["provenance"] = provenance_json();
    evidence["last_logits"] = last_logits && !logits_requested;
    evidence["kv_dtype"] = kv_dtype;
    evidence["created_at"] = utc_now_iso();
    evidence["status"] = result.finish_reason == "length" ? "completed" : result.finish_reason;
    if (backend == "cpu") {
        Json backend_json = Json::object();
        backend_json["name"] = cpu_quantized ? "cpu_quantized" : "cpu_reference";
        backend_json["device"] = "host";
        backend_json["weights_dtype"] = cpu_quantized ? "gguf_quantized" : "float32";
        backend_json["execution_verified"] = true;
        backend_json["fallback"] = nullptr;
        evidence["backend"] = backend_json;
    } else {
        evidence["backend"] = hybrid ? hybrid->gpu().backend_json() : gpu->backend_json();
        evidence["backend"]["offload"] = gpu_layers > 0;
        if (gpu_layers > 0) {
            evidence["backend"]["gpu_layers"] = gpu_layers;
            evidence["backend"]["cpu_layers"] = bundle.spec.block_count - gpu_layers;
        }
    }
    if (gpu_layers > 0) {
        evidence["offload"] = Json::object();
        evidence["offload"]["enabled"] = true;
        evidence["offload"]["gpu_layers"] = gpu_layers;
        evidence["offload"]["cpu_layers"] = bundle.spec.block_count - gpu_layers;
        evidence["offload"]["boundary_transfer"] = "hidden state once per token";
    }
    Json model_json = manifest["model"];
    model_json["config"] = bundle.spec.as_json();
    model_json["tensor_validation"] = bundle.validation.describe();
    evidence["model"] = model_json;
    evidence["tokenizer"] = bundle.tokenizer.metadata().describe();
    evidence["plan"] = plan.as_json();
    Json context_json = Json::object();
    context_json["requested"] = context_arg;
    context_json["effective"] = context;
    context_json["auto"] = auto_context;
    context_json["reason"] = context_selection.reason;
    context_json["estimated_bytes"] = context_selection.total_bytes;
    context_json["available_bytes"] = context_selection.available_bytes;
    evidence["context"] = context_json;
    Json backend_selection_json = Json::object();
    backend_selection_json["requested"] = requested_backend;
    backend_selection_json["effective"] = backend;
    backend_selection_json["cpu_quantized"] = cpu_quantized;
    backend_selection_json["reason"] = backend_selection.reason;
    backend_selection_json["estimated_bytes"] = backend_selection.estimated_bytes;
    backend_selection_json["budget_bytes"] = backend_selection.budget_bytes;
    evidence["backend_selection"] = backend_selection_json;
    Json prompt_json = Json::object();
    prompt_json["text"] = prompt;
    prompt_json["tokens"] = json_int_array(
        std::vector<int64_t>(prompt_ids.begin(), prompt_ids.end()));
    evidence["prompt"] = prompt_json;
    Json generation = result.describe(false);
    generation["generated_text"] = generated_text;
    generation["finish_reason"] = result.finish_reason;
    evidence["generation"] = generation;
    Json usage = Json::object();
    usage["prompt_tokens"] = static_cast<int64_t>(result.prompt_tokens.size());
    usage["completion_tokens"] = static_cast<int64_t>(result.generated_tokens.size());
    usage["total_tokens"] = static_cast<int64_t>(result.prompt_tokens.size() +
                                                 result.generated_tokens.size());
    evidence["usage"] = usage;
    Json metrics = Json::object();
    metrics["prefill_seconds"] = result.prefill_seconds;
    metrics["total_seconds"] = result.total_seconds;
    metrics["decode_tokens_s"] =
        result.total_seconds > result.prefill_seconds && !result.generated_tokens.empty()
            ? Json(static_cast<double>(result.generated_tokens.size()) /
                   (result.total_seconds - result.prefill_seconds))
            : Json(nullptr);
    metrics["kv_bytes"] = result.kv_bytes;
    metrics["weights_bytes"] = backend == "cpu"
                                   ? bundle.weights.nbytes
                                   : (hybrid ? hybrid->weights_bytes() : gpu->weights_bytes());
    metrics["measured"] = true;
    if (backend == "cpu") {
        metrics["load_seconds"] = bundle.weights.load_seconds;
        metrics["note"] = cpu_quantized
                              ? "quantized CPU path; weights stay in GGUF block form"
                              : "float32 reference path; not an optimized tok/s result";
    } else {
        if (hybrid) {
            metrics["load_seconds"] = hybrid->load_seconds();
        }
        metrics["kernel_seconds"] =
            hybrid ? hybrid->gpu().kernel_wall_seconds() : gpu->kernel_wall_seconds();
        metrics["kernel_device_seconds"] = hybrid ? hybrid->gpu().kernel_device_seconds()
                                                  : gpu->kernel_device_seconds();
        metrics["note"] = hybrid
                              ? "persistent layer split: GPU prefix + CPU tail; kernel seconds cover the prefix only"
                              : "correctness path with scalar OpenCL kernels; kernel seconds exclude host gaps";
    }
    evidence["metrics"] = metrics;
    evidence["weights"] = result.weights;
    if (args.optional("logits-output")) {
        write_logits_binary(*args.optional("logits-output"), result.prompt_logits,
                            static_cast<int64_t>(result.prompt_tokens.size()), result.steps,
                            bundle.spec.vocab_size, result.prompt_tokens,
                            result.generated_tokens);
        evidence["logits_output"] = home_expand(*args.optional("logits-output"));
    }
    if (const auto row_output = args.optional("logits-row-output")) {
        if (args.flag("gpu-greedy")) {
            throw UsageError("--logits-row-output is not available with --gpu-greedy");
        }
        if (result.steps.empty() || result.steps[0].logits.empty()) {
            throw UsageError("--logits-row-output requires at least one generated token");
        }
        const std::string path = home_expand(*row_output);
        const std::vector<float> & row = result.steps[0].logits;
        std::ofstream output(path, std::ios::binary);
        if (!output) {
            throw Error("cannot open " + path + " for the logits row", ExitCode::failure, "io");
        }
        output.write(reinterpret_cast<const char *>(row.data()),
                     static_cast<std::streamsize>(row.size() * sizeof(float)));
        Json row_json = Json::object();
        row_json["path"] = path;
        row_json["values"] = static_cast<int64_t>(row.size());
        row_json["sha256"] = Sha256::hex(row.data(), row.size() * sizeof(float));
        evidence["logits_row_output"] = row_json;
    }
    evidence["command"] = command_json("run", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "backend:       " << backend << "\n";
        std::cout << "prompt tokens: " << prompt_ids.size() << "\n";
        std::cout << "generated:     " << json_int_array(std::vector<int64_t>(
                                                       result.generated_tokens.begin(),
                                                       result.generated_tokens.end())).dump(0)
                  << "\n";
        std::cout << "text:          " << quote_for_log(generated_text) << "\n";
        std::cout << "prefill:       " << result.prefill_seconds << " s\n";
        std::cout << "total:         " << result.total_seconds << " s\n";
        std::cout << "stop:          " << result.finish_reason << " (" << result.stop_reason
                  << ")\n";
        std::cout << "kv:            " << result.kv_bytes << " bytes\n";
        if (const auto output = args.optional("output")) {
            std::cout << "evidence:      " << home_expand(*output) << "\n";
        }
    }
    return static_cast<int>(ExitCode::ok);
}

int cmd_perplexity(int argc, char ** argv, const ParsedArgs & args) {
    const std::string backend = args.option("backend", "cpu");
    if (backend != "cpu" && backend != "opencl_gen9") {
        throw UsageError("unknown backend '" + backend + "'; available: [cpu, opencl_gen9]");
    }
    reject_opencl_only_flags(args, backend);
    const DecodeVariant decode = decode_variant_from(args);
    const std::string kv_dtype = kv_dtype_from_args(args);
    const KvPagingOptions paging = kv_paging_from_args(args);
    const OpenCLAvailability opencl = probe_opencl_availability(args.optional("device"));
    if (backend == "opencl_gen9") validate_opencl_kv(opencl, kv_dtype);
    const bool cpu_quantized = backend == "cpu" && args.flag("cpu-quantized");
    if (backend != "cpu" && args.flag("cpu-quantized")) {
        throw UsageError("--cpu-quantized requires --backend cpu");
    }
    Bundle bundle = load_bundle(args, backend == "cpu", cpu_quantized);
    const int64_t gpu_layers = args.integer("gpu-layers", 0);
    const int64_t stream_layers = args.integer("stream-layers", -1);
    if (gpu_layers < 0) {
        throw UsageError("--gpu-layers must be non-negative");
    }
    if (stream_layers >= bundle.spec.block_count) {
        throw UsageError("--stream-layers must be smaller than the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (stream_layers >= 0 && gpu_layers > 0) {
        throw UsageError("--stream-layers and --gpu-layers are mutually exclusive");
    }
    if (gpu_layers > bundle.spec.block_count) {
        throw UsageError("--gpu-layers " + std::to_string(gpu_layers) +
                         " exceeds the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (gpu_layers > 0) {
        if (backend == "cpu") {
            throw UsageError("--gpu-layers requires --backend opencl_gen9");
        }
        if (args.flag("cpu-quantized")) {
            throw UsageError("--gpu-layers cannot be combined with --cpu-quantized");
        }
        if (!opencl.available) {
            throw UnsupportedOperationError(
                "perplexity --gpu-layers requires OpenCL; use --backend cpu");
        }
    }
    if (stream_layers >= 0) {
        if (backend == "cpu") {
            throw UsageError("--stream-layers requires --backend opencl_gen9");
        }
        if (args.flag("cpu-quantized")) {
            throw UsageError("--stream-layers cannot be combined with --cpu-quantized");
        }
        if (!opencl.available) {
            throw UnsupportedOperationError(
                "perplexity --stream-layers requires OpenCL; use --backend cpu");
        }
    }
    const std::string corpus_path = home_expand(args.require("corpus"));
    const std::string corpus = read_file_text(corpus_path);
    const int64_t context = args.integer("context", 128);
    if (backend == "cpu" && !cpu_quantized) {
        warn_if_f32_large(bundle.spec, estimate_weights_bytes(bundle.model, false),
                          host_available_memory_bytes(), context, "perplexity");
    }
    std::optional<int64_t> chunks;
    if (args.optional("chunks")) {
        chunks = args.integer("chunks", 0);
    }
    PerplexityResult result;
    std::unique_ptr<OpenCLModel> gpu;
    std::unique_ptr<HybridModel> hybrid;
    if (backend == "cpu") {
        LlamaCpu cpu(bundle.weights, context, nullptr, 8, kv_dtype,
                     !args.flag("no-swa-kv"), paging.paged, paging.block_size,
                     paging.sinks, paging.recent);
        result = compute_perplexity(cpu, bundle.tokenizer, corpus, context, chunks,
                                    !args.flag("no-bos") &&
                                        bundle.tokenizer.metadata().add_bos);
    } else if (gpu_layers > 0) {
        HybridOptions options;
        options.context_length = context;
        options.gpu_layers = gpu_layers;
        options.device_filter = args.optional("device");
        options.fuse_ops = !args.flag("no-fusion");
        options.small_opt = !args.flag("no-small-opt");
        options.fuse_kv = args.flag("fuse-kv");
        options.vec_decode = decode.vec;
        options.decode_sg = decode.sg;
        options.moe_intel = args.flag("moe-intel");
        options.moe_reuse = (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4));
        options.kv_dtype = kv_dtype;
        options.swa_kv = !args.flag("no-swa-kv");
        options.flash_attn = !args.flag("no-flash-attn");
        options.paged = paging.paged;
        options.kv_block_size = paging.block_size;
        options.kv_sinks = paging.sinks;
        options.kv_recent = paging.recent;
        hybrid = std::make_unique<HybridModel>(bundle.model, bundle.spec, options);
        result = compute_perplexity_hybrid(*hybrid, bundle.tokenizer, corpus, context, chunks,
                                           !args.flag("no-bos") &&
                                               bundle.tokenizer.metadata().add_bos);
    } else {
        gpu = std::make_unique<OpenCLModel>(bundle.model, bundle.spec, context,
                                           args.optional("device"), false, true, true,
                                           !args.flag("no-fusion"),
                      !args.flag("no-small-opt"), args.flag("fuse-kv"),
                      decode.vec, decode.sg, true, true, args.flag("moe-intel"),
                      (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4)),
                      kv_type_from_string(kv_dtype), !args.flag("no-swa-kv"),
                      !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                      paging.sinks, paging.recent, false, stream_layers);
        result = compute_perplexity_opencl(*gpu, bundle.tokenizer, corpus, context, chunks,
                                           !args.flag("no-bos") &&
                                               bundle.tokenizer.metadata().add_bos);
    }
    const double max_increase = args.number("max-ppl-increase-percent", 1.0);
    std::optional<double> reference_ppl;
    std::optional<double> delta;
    std::string gate = "not_applicable";
    if (args.optional("reference-ppl")) {
        reference_ppl = args.number("reference-ppl", 0.0);
        if (*reference_ppl <= 0.0) {
            throw UsageError("--reference-ppl must be positive");
        }
        delta = (result.ppl - *reference_ppl) / *reference_ppl * 100.0;
        gate = *delta <= max_increase ? "pass" : "fail";
    }
    const Json manifest = bundle.model.manifest(false, true);

    Json evidence = Json::object();
    evidence["schema_version"] = kEvidenceSchema;
    evidence["kind"] = "perplexity";
    evidence["provenance"] = provenance_json();
    evidence["created_at"] = utc_now_iso();
    evidence["kv_dtype"] = kv_dtype;
    evidence["status"] = "completed";
    if (hybrid) {
        evidence["backend"] = hybrid->gpu().backend_json();
        evidence["backend"]["offload"] = true;
        evidence["backend"]["gpu_layers"] = gpu_layers;
        evidence["backend"]["cpu_layers"] = bundle.spec.block_count - gpu_layers;
        evidence["offload"] = Json::object();
        evidence["offload"]["enabled"] = true;
        evidence["offload"]["gpu_layers"] = gpu_layers;
        evidence["offload"]["cpu_layers"] = bundle.spec.block_count - gpu_layers;
        evidence["metrics"] = Json::object();
        evidence["metrics"]["kernel_seconds"] = hybrid->gpu().kernel_wall_seconds();
        evidence["metrics"]["kernel_device_seconds"] =
            hybrid->gpu().kernel_device_seconds();
    } else if (gpu) {
        evidence["backend"] = gpu->backend_json();
        evidence["metrics"] = Json::object();
        evidence["metrics"]["kernel_seconds"] = gpu->kernel_wall_seconds();
        evidence["metrics"]["kernel_device_seconds"] = gpu->kernel_device_seconds();
    } else {
        Json backend_json = Json::object();
        backend_json["name"] = cpu_quantized ? "cpu_quantized" : "cpu_reference";
        backend_json["weights_dtype"] = cpu_quantized ? "gguf_quantized" : "float32";
        evidence["backend"] = backend_json;
    }
    Json model_json = manifest["model"];
    model_json["config"] = bundle.spec.as_json();
    evidence["model"] = model_json;
    evidence["tokenizer"] = bundle.tokenizer.metadata().describe();
    Json corpus_json = Json::object();
    corpus_json["path"] = corpus_path;
    corpus_json["sha256"] = Sha256::hex(corpus);
    corpus_json["characters"] = static_cast<int64_t>(corpus.size());
    evidence["corpus"] = corpus_json;
    evidence["result"] = result.describe();
    Json reference = Json::object();
    reference["ppl"] = reference_ppl ? Json(*reference_ppl) : Json(nullptr);
    reference["delta_percent"] = delta ? Json(*delta) : Json(nullptr);
    reference["max_increase_percent"] = max_increase;
    reference["gate"] = gate;
    evidence["reference"] = reference;
    evidence["command"] = command_json("perplexity", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "backend:     " << backend << "\n";
        std::cout << "chunks:      " << result.chunks << "\n";
        std::cout << "scored:      " << result.scored_tokens << " tokens\n";
        std::cout << "nll:         " << result.nll << "\n";
        std::cout << "ppl:         " << result.ppl << "\n";
        if (reference_ppl) {
            std::cout << "reference:   " << *reference_ppl << "\n";
            std::cout << "delta:       " << *delta << " %\n";
            std::cout << "gate:        " << gate << "\n";
        }
        std::cout << "seconds:     " << result.seconds << "\n";
        if (const auto output = args.optional("output")) {
            std::cout << "evidence:    " << home_expand(*output) << "\n";
        }
    }
    return static_cast<int>(ExitCode::ok);
}

int cmd_compare_logits(int argc, char ** argv, const ParsedArgs & args) {
    const std::string backend = args.option("backend", "cpu");
    if (backend != "cpu" && backend != "opencl_gen9") {
        throw UsageError("unknown backend '" + backend + "'; available: [cpu, opencl_gen9]");
    }
    if (backend == "cpu" && args.optional("hidden-dump")) {
        throw UsageError("--hidden-dump requires --backend opencl_gen9");
    }
    reject_opencl_only_flags(args, backend);
    const DecodeVariant decode = decode_variant_from(args);
    const std::string kv_dtype = kv_dtype_from_args(args);
    const KvPagingOptions paging = kv_paging_from_args(args);
    const OpenCLAvailability opencl = probe_opencl_availability(args.optional("device"));
    if (backend == "opencl_gen9") validate_opencl_kv(opencl, kv_dtype);
    const bool cpu_quantized = backend == "cpu" && args.flag("cpu-quantized");
    if (backend != "cpu" && args.flag("cpu-quantized")) {
        throw UsageError("--cpu-quantized requires --backend cpu");
    }
    Bundle bundle = load_bundle(args, backend == "cpu", cpu_quantized);
    const std::string prompt = prompt_from_args(args);
    const auto prompt_ids = bundle.tokenizer.encode(prompt, true, true);
    const int64_t context = args.integer("context", 128);
    const int64_t steps = args.integer("steps", 4);
    if (backend == "cpu" && !cpu_quantized) {
        warn_if_f32_large(bundle.spec, estimate_weights_bytes(bundle.model, false),
                          host_available_memory_bytes(), context, "compare-logits");
    }
    const std::string variant = args.option("variant", "both-vec");
    if (variant != "baseline" && variant != "q6k-tiled" && variant != "q6k-scalar" &&
        variant != "q4k-tiled" && variant != "both-tiled" && variant != "q6k-vec" &&
        variant != "q4k-vec" && variant != "both-vec") {
        throw UsageError("--variant must be baseline, q6k-tiled, q6k-scalar, "
                         "q4k-tiled, q4k-vec, both-tiled, both-vec or q6k-vec");
    }
    if (static_cast<int64_t>(prompt_ids.size()) + steps > context) {
        throw ModelFormatError("prompt + steps exceeds context");
    }
    ReferenceLogits reference = read_reference_logits(home_expand(args.require("reference")));
    if (reference.prompt_token_ids &&
        *reference.prompt_token_ids != std::vector<int32_t>(prompt_ids.begin(), prompt_ids.end())) {
        throw ModelFormatError("prompt token IDs differ from the reference");
    }
    GenerationResult result;
    std::unique_ptr<OpenCLModel> gpu;
    if (backend == "cpu") {
        LlamaCpu cpu(bundle.weights, context, nullptr, args.integer("top-k", 10), kv_dtype,
                     !args.flag("no-swa-kv"), paging.paged, paging.block_size,
                     paging.sinks, paging.recent);
        result = cpu.generate(prompt_ids, steps, {}, true);
    } else {
        gpu = std::make_unique<OpenCLModel>(
            bundle.model, bundle.spec, context, args.optional("device"), false,
            variant == "q6k-tiled" || variant == "both-tiled" ||
                variant == "q6k-vec" || variant == "q6k-scalar" || variant == "both-vec",
            variant == "q4k-tiled" || variant == "both-tiled" ||
                variant == "q4k-vec" || variant == "both-vec",
            !args.flag("no-fusion"),
                      !args.flag("no-small-opt"), args.flag("fuse-kv"),
                      decode.vec, decode.sg, variant != "q6k-scalar",
                      variant == "q4k-vec" || variant == "both-vec", args.flag("moe-intel"),
                      (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4)),
                      kv_type_from_string(kv_dtype), !args.flag("no-swa-kv"),
                      !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                      paging.sinks, paging.recent);
        if (const auto hidden = args.optional("hidden-dump")) {
            gpu->set_hidden_dump(home_expand(*hidden));
        }
        result = gpu->generate(prompt_ids, steps, {}, true);
    }
    std::vector<float> engine_rows = result.prompt_logits;
    for (size_t index = 1; index < result.steps.size(); ++index) {
        engine_rows.insert(engine_rows.end(), result.steps[index].logits.begin(),
                           result.steps[index].logits.end());
    }
    int64_t engine_row_count =
        static_cast<int64_t>(engine_rows.size()) / bundle.spec.vocab_size;
    const bool skip_bos = args.flag("skip-bos");
    if (skip_bos) {
        if (reference.row_count < 2 || engine_row_count < 2) {
            throw UsageError("--skip-bos requires at least two compared rows");
        }
        const size_t vocab = static_cast<size_t>(bundle.spec.vocab_size);
        reference.rows.erase(reference.rows.begin(),
                             reference.rows.begin() + static_cast<std::ptrdiff_t>(vocab));
        reference.row_count -= 1;
        engine_rows.erase(engine_rows.begin(),
                          engine_rows.begin() + static_cast<std::ptrdiff_t>(vocab));
        engine_row_count -= 1;
    }
    std::optional<std::string> model_sha;
    if (!bundle.model.shards().empty() && bundle.model.shards()[0].sha256) {
        model_sha = bundle.model.shards()[0].sha256;
    }
    Json evidence = logits_comparison_json(
        bundle.model.path(), model_sha,
        backend == "cpu" ? (cpu_quantized ? "cpu_quantized" : "cpu_reference")
                         : "opencl_gen9_reference",
        backend == "cpu" ? "host" : gpu->device().name, reference, engine_rows,
        engine_row_count, args.integer("top-k", 10),
        args.number("min-top1", 0.95), args.number("max-abs", 1.0),
        args.number("max-kl", 0.01));
    if (skip_bos) {
        evidence["skipped_rows"] = 1;
        evidence["skip_reason"] = "llama.cpp helper row 0 (BOS) is not a valid oracle";
    }
    if (gpu) {
        evidence["backend"] = gpu->backend_json();
        evidence["metrics"] = Json::object();
        evidence["metrics"]["kernel_seconds"] = gpu->kernel_wall_seconds();
        evidence["metrics"]["kernel_device_seconds"] = gpu->kernel_device_seconds();
    }
    evidence["command"] = command_json("compare-logits", argc, argv);
    write_or_print(evidence, args, args.flag("json"));
    if (!args.flag("json")) {
        std::cout << "backend:     " << backend << "\n";
        std::cout << "rows:        " << json_get<int64_t>(*evidence.find("rows_compared")) << "\n";
        std::cout << "top1 rate:   " << json_get<double>(*evidence.find("top1_rate")) << "\n";
        std::cout << "max abs:     " << json_get<double>(*evidence.find("max_abs")) << "\n";
        std::cout << "mean KL:     " << json_get<double>(*evidence.find("mean_kl")) << "\n";
        std::cout << "status:      "
                  << std::string(json_get<std::string>(*evidence.find("status"))) << "\n";
        if (const auto output = args.optional("output")) {
            std::cout << "evidence:    " << home_expand(*output) << "\n";
        }
    }
    return evidence.find("status") &&
                   json_get<std::string>(*evidence.find("status")) == "pass"
               ? static_cast<int>(ExitCode::ok)
               : static_cast<int>(ExitCode::unsupported);
}


std::vector<int32_t> chat_stop_ids(const GgufTokenizer & tokenizer, ChatFamily family) {
    std::vector<int32_t> ids;
    if (const auto eos = tokenizer.metadata().eos_id) {
        ids.push_back(static_cast<int32_t>(*eos));
    }
    auto add_special = [&](const char * text) {
        const std::vector<int32_t> encoded = tokenizer.encode(text, false, true);
        if (encoded.size() == 1 &&
            std::find(ids.begin(), ids.end(), encoded.front()) == ids.end()) {
            ids.push_back(encoded.front());
        }
    };
    if (family == ChatFamily::llama3) {
        add_special("<|eot_id|>");
        add_special("<|eom_id|>");
    } else if (family == ChatFamily::chatml) {
        add_special("<|im_end|>");
    } else if (family == ChatFamily::granite) {
        add_special("<|end_of_text|>");
    } else if (family == ChatFamily::gemma3) {
        add_special("<end_of_turn>");
    }
    return ids;
}

std::vector<float> forward_chunked(OpenCLModel & model, const std::vector<int32_t> & tokens,
                                   int64_t start_pos) {
    const int64_t batch = std::max<int64_t>(1, model.max_batch());
    std::vector<float> logits;
    for (int64_t offset = 0; offset < static_cast<int64_t>(tokens.size()); offset += batch) {
        const int64_t count =
            std::min<int64_t>(batch, static_cast<int64_t>(tokens.size()) - offset);
        std::vector<int32_t> chunk(tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                                   tokens.begin() + static_cast<std::ptrdiff_t>(offset + count));
        const bool last = offset + count >= static_cast<int64_t>(tokens.size());
        logits = model.forward(chunk, start_pos + offset,
                               last ? OpenCLModel::LogitRows::last
                                    : OpenCLModel::LogitRows::none);
    }
    return logits;
}

int cmd_chat(int argc, char ** argv, const ParsedArgs & args) {
    std::string backend = args.option("backend", "auto");
    if (backend != "auto" && backend != "cpu" && backend != "opencl_gen9") {
        throw UsageError("unknown backend '" + backend +
                         "'; available: [auto, cpu, opencl_gen9]");
    }
    if (backend == "auto" && args.flag("cpu-quantized")) backend = "cpu";
    if (backend == "opencl_gen9" && args.flag("cpu-quantized")) {
        throw UsageError("--cpu-quantized requires --backend cpu");
    }
    const std::string kv_dtype = kv_dtype_from_args(args);
    const KvPagingOptions paging = kv_paging_from_args(args);
    const OpenCLAvailability opencl = probe_opencl_availability(args.optional("device"));
    Bundle bundle = load_bundle(args, false);
    const int64_t gpu_layers = args.integer("gpu-layers", 0);
    const int64_t stream_layers = args.integer("stream-layers", -1);
    if (gpu_layers < 0) {
        throw UsageError("--gpu-layers must be non-negative");
    }
    if (stream_layers >= bundle.spec.block_count) {
        throw UsageError("--stream-layers must be smaller than the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (stream_layers >= 0 && gpu_layers > 0) {
        throw UsageError("--stream-layers and --gpu-layers are mutually exclusive");
    }
    if (gpu_layers > bundle.spec.block_count) {
        throw UsageError("--gpu-layers " + std::to_string(gpu_layers) +
                         " exceeds the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (gpu_layers > 0) {
        if (args.flag("cpu-quantized")) {
            throw UsageError("--gpu-layers cannot be combined with --cpu-quantized");
        }
        if (backend == "cpu") {
            throw UsageError("--gpu-layers requires --backend opencl_gen9 or auto");
        }
        if (backend == "auto") {
            backend = "opencl_gen9";
        }
    }
    if (stream_layers >= 0) {
        if (args.flag("cpu-quantized")) {
            throw UsageError("--stream-layers cannot be combined with --cpu-quantized");
        }
        if (backend == "cpu") {
            throw UsageError("--stream-layers requires --backend opencl_gen9 or auto");
        }
        if (backend == "auto") {
            backend = "opencl_gen9";
        }
    }
    const int64_t max_new = args.integer("max-new-tokens", 256);
    const std::string context_arg = args.option("context", "2048");
    const bool auto_context = context_arg == "auto";
    int64_t context = auto_context ? 2048 : args.integer("context", 2048);
    if (!auto_context && context < 32) {
        throw UsageError("--context must be at least 32 for chat");
    }

    const uint64_t quantized_weights = estimate_weights_bytes(bundle.model, true);
    const uint64_t f32_weights = estimate_weights_bytes(bundle.model, false);
    const uint64_t host_available = host_available_memory_bytes();
    const BackendSelection backend_selection = select_backend(
        bundle.spec, quantized_weights, f32_weights, context, max_new, backend,
        args.flag("cpu-quantized"), opencl.available, opencl.global_bytes, host_available,
        false, kv_type_from_string(kv_dtype));
    backend = backend_selection.backend;
    const bool cpu_quantized = backend == "cpu" && backend_selection.cpu_quantized;
    if (backend == "opencl_gen9") {
        if (!opencl.available) {
            throw UnsupportedOperationError(
                "chat requires OpenCL or an explicit --backend cpu");
        }
        validate_opencl_kv(opencl, kv_dtype);
    }
    if (auto_context) {
        const int64_t minimum_context = std::max<int64_t>(32, max_new + 32);
        ContextSelection selected;
        if (gpu_layers > 0) {
            const HybridSlices slices = hybrid_slices(bundle.model, bundle.spec, gpu_layers);
            selected = select_hybrid_context(
                bundle.model, bundle.spec, slices.gpu, slices.cpu, slices.gpu_weights,
                slices.cpu_weights, minimum_context, max_new,
                opencl_auto_gpu_budget(opencl.global_bytes), host_available,
                kv_type_from_string(kv_dtype), false, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent);
        } else if (stream_layers >= 0) {
            const uint64_t streamed_weights =
                streaming_weights_bytes(bundle.model, bundle.spec, stream_layers);
            selected = select_context_for_backend(
                bundle.model, bundle.spec, true, streamed_weights, minimum_context, max_new,
                opencl_auto_gpu_budget(opencl.global_bytes),
                kv_type_from_string(kv_dtype), false, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent, streamed_weights);
        } else {
            const uint64_t weights_bytes = cpu_quantized ? quantized_weights : f32_weights;
            selected = select_context_for_backend(
                bundle.model, bundle.spec, backend == "opencl_gen9", weights_bytes,
                minimum_context, max_new, backend_selection.budget_bytes,
                kv_type_from_string(kv_dtype), false, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent);
        }
        if (selected.context_length == 0) throw PlanError(selected.reason);
        context = std::max<int64_t>(32, selected.context_length);
    }
    if (backend == "cpu" && !cpu_quantized) {
        warn_if_f32_large(bundle.spec, f32_weights, host_available, context, "chat");
    }
    const SamplerParams sampler = sampler_from_args(args, 0.95);
    const DecodeVariant decode = decode_variant_from(args);
    std::unique_ptr<LlamaCpu> cpu_model;
    std::unique_ptr<OpenCLModel> gpu_model;
    std::unique_ptr<HybridModel> hybrid_model;
    std::function<std::vector<float>(const std::vector<int32_t> &, std::optional<int64_t>)>
        chat_forward;
    std::function<void()> chat_reset;
    std::function<int64_t()> chat_position;
    if (backend == "cpu") {
        bundle.weights = load_llama_weights(bundle.model, bundle.spec, cpu_quantized);
        cpu_model = std::make_unique<LlamaCpu>(
            bundle.weights, context, nullptr, 8, kv_dtype, !args.flag("no-swa-kv"),
            paging.paged, paging.block_size, paging.sinks, paging.recent);
        chat_forward = [&](const std::vector<int32_t> & tokens,
                           std::optional<int64_t> start) {
            const int64_t batch = 128;
            const int64_t start_pos = start.value_or(cpu_model->position());
            std::vector<float> logits;
            for (int64_t offset = 0; offset < static_cast<int64_t>(tokens.size());
                 offset += batch) {
                const int64_t count =
                    std::min<int64_t>(batch, static_cast<int64_t>(tokens.size()) - offset);
                std::vector<int32_t> chunk(tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                                           tokens.begin() +
                                               static_cast<std::ptrdiff_t>(offset + count));
                const bool last = offset + count >= static_cast<int64_t>(tokens.size());
                logits = cpu_model->forward(chunk, start_pos + offset,
                                            last ? LogitRows::last : LogitRows::none);
            }
            return logits;
        };
        chat_reset = [&] { cpu_model->reset(); };
        chat_position = [&] { return cpu_model->position(); };
    } else if (gpu_layers > 0) {
        HybridOptions options;
        options.context_length = context;
        options.gpu_layers = gpu_layers;
        options.device_filter = args.optional("device");
        options.fuse_ops = !args.flag("no-fusion");
        options.small_opt = !args.flag("no-small-opt");
        options.fuse_kv = args.flag("fuse-kv");
        options.vec_decode = decode.vec;
        options.decode_sg = decode.sg;
        options.moe_intel = args.flag("moe-intel");
        options.moe_reuse = (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4));
        options.kv_dtype = kv_dtype;
        options.swa_kv = !args.flag("no-swa-kv");
        options.flash_attn = !args.flag("no-flash-attn");
        options.paged = paging.paged;
        options.kv_block_size = paging.block_size;
        options.kv_sinks = paging.sinks;
        options.kv_recent = paging.recent;
        hybrid_model = std::make_unique<HybridModel>(bundle.model, bundle.spec, options);
        chat_forward = [&](const std::vector<int32_t> & tokens,
                           std::optional<int64_t> start) {
            const int64_t batch = std::max<int64_t>(1, hybrid_model->gpu().max_batch());
            const int64_t start_pos = start.value_or(hybrid_model->position());
            std::vector<float> logits;
            for (int64_t offset = 0; offset < static_cast<int64_t>(tokens.size());
                 offset += batch) {
                const int64_t count =
                    std::min<int64_t>(batch, static_cast<int64_t>(tokens.size()) - offset);
                std::vector<int32_t> chunk(
                    tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                    tokens.begin() + static_cast<std::ptrdiff_t>(offset + count));
                const bool last = offset + count >= static_cast<int64_t>(tokens.size());
                logits = hybrid_model->forward(chunk, start_pos + offset,
                                               last ? LogitRows::last : LogitRows::none);
            }
            return logits;
        };
        chat_reset = [&] { hybrid_model->reset(); };
        chat_position = [&] { return hybrid_model->position(); };
    } else {
        gpu_model = std::make_unique<OpenCLModel>(
            bundle.model, bundle.spec, context, args.optional("device"), false, true, true,
            !args.flag("no-fusion"), !args.flag("no-small-opt"), args.flag("fuse-kv"),
            decode.vec, decode.sg, true, true, args.flag("moe-intel"),
            (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4)),
            kv_type_from_string(kv_dtype), !args.flag("no-swa-kv"),
                      !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                      paging.sinks, paging.recent, false, stream_layers);
        chat_forward = [&](const std::vector<int32_t> & tokens,
                           std::optional<int64_t> start) {
            return forward_chunked(*gpu_model, tokens, start.value_or(gpu_model->position()));
        };
        chat_reset = [&] { gpu_model->reset(); };
        chat_position = [&] { return gpu_model->position(); };
    }
    std::string bos_text;
    if (const auto bos = bundle.tokenizer.metadata().bos_id) {
        bos_text = bundle.tokenizer.token_text(static_cast<int32_t>(*bos), false);
    }
    const ChatTemplate chat_template = ChatTemplate::from_metadata(
        bundle.model.metadata(), bos_text, args.option("chat-template-dir", ""));
    const std::string family_name = chat_template.name();
    std::vector<int32_t> stop_ids;
    if (chat_template.known()) {
        stop_ids = chat_stop_ids(bundle.tokenizer, chat_template.family());
    } else if (const auto eos = bundle.tokenizer.metadata().eos_id) {
        stop_ids.push_back(static_cast<int32_t>(*eos));
    }
    std::vector<ChatMessage> messages;
    const std::string system_prompt = args.option("system", "");
    if (!system_prompt.empty()) {
        messages.push_back({"system", system_prompt});
    }
    std::vector<int32_t> cached;
    // One session per conversation so the RNG advances across turns exactly
    // like the previous std::mt19937_64(sampler.seed) loop.
    GenerationConfig chat_config;
    chat_config.context_length = context;
    chat_config.vocab_size = bundle.spec.vocab_size;
    chat_config.max_batch = 0;  // chat_forward already chunks the prefill
    chat_config.emit_stop_token = false;
    chat_config.token_text = [&](int32_t id) {
        return bundle.tokenizer.token_text(id, false);
    };
    GenerationSession chat_session(
        chat_config,
        [&](const std::vector<int32_t> & tokens, int64_t start, LogitRows,
            int32_t *) { return chat_forward(tokens, start); },
        sampler.seed);
    std::unique_ptr<GrammarFilter> chat_grammar =
        grammar_from_args(args, bundle.tokenizer);
    int64_t reused_last = 0;
    int64_t fresh_last = 0;
    double prefill_last = 0.0;
    int64_t generated_last = 0;

    auto print_escaped = [](const std::string & text) {
        for (unsigned char c : text) {
            if (c == '\n') std::cout << "\\n";
            else if (c == '\r') std::cout << "\\r";
            else if (c == '\t') std::cout << "\\t";
            else if (c < 32 || c >= 127) {
                std::cout << "\\x" << std::hex << std::setw(2) << std::setfill('0')
                          << static_cast<int>(c) << std::dec;
            } else {
                std::cout << static_cast<char>(c);
            }
        }
        std::cout << "\n";
    };

    auto run_turn = [&](const std::string & text) {
        messages.push_back({"user", text});
        const std::string rendered = chat_template.render(messages, true);
        if (const auto dump = args.optional("dump-prompt")) {
            std::ofstream out(home_expand(*dump), std::ios::binary);
            if (!out) throw Error("cannot open " + *dump + " for the prompt dump", ExitCode::failure, "io");
            out.write(rendered.data(), static_cast<std::streamsize>(rendered.size()));
        }
        if (args.flag("show-prompt")) {
            std::cout << "prompt(" << family_name << "): ";
            print_escaped(rendered);
        }
        std::vector<int32_t> ids = bundle.tokenizer.encode(rendered, true, true);
        if (static_cast<int64_t>(ids.size()) >= context) {
            messages.pop_back();
            std::cerr << "error: conversation is " << ids.size() << " tokens; context is "
                      << context << " (use /reset or a larger --context)\n";
            return false;
        }
        size_t common = 0;
        while (common < ids.size() && common < cached.size() && ids[common] == cached[common]) {
            ++common;
        }
        if (common < cached.size()) {
            chat_reset();
            cached.clear();
            common = 0;
        }
        const std::vector<int32_t> fresh(ids.begin() + static_cast<std::ptrdiff_t>(common),
                                         ids.end());
        reused_last = static_cast<int64_t>(common);
        fresh_last = static_cast<int64_t>(fresh.size());
        cached = ids;
        const int64_t limit =
            std::min<int64_t>(max_new, context - static_cast<int64_t>(ids.size()));
        GenerationRequest request;
        request.prompt_tokens = fresh;
        request.start_position = static_cast<int64_t>(common);
        request.history_prefix.assign(ids.begin(),
                                      ids.begin() + static_cast<std::ptrdiff_t>(common));
        request.max_new_tokens = limit;
        request.stop_ids = stop_ids;
        request.stop_strings = args.option_all("stop");
        request.prompt_rows = LogitRows::last;
        request.include_logits = false;
        request.include_top_k = false;
        request.logprobs = args.flag("logprobs");
        request.top_logprobs = args.integer("top-logprobs", 0);
        request.sampler = sampler;
        if (chat_grammar) {
            chat_grammar->reset();
            request.logits_filter = [&](std::vector<float> & logits,
                                        const std::vector<int32_t> & generated) {
                chat_grammar->filter(logits, generated);
            };
            request.stop_condition = [&](const std::vector<int32_t> & generated) {
                return chat_grammar->stop_condition(generated);
            };
        }
        request.hooks.text_delta = [](const std::string & text) {
            std::cout << text << std::flush;
        };
        // Only the tokens whose KV state was actually advanced belong to the
        // reusable prefix; the final token is not forwarded.
        request.hooks.decode_forward_end = [&](int32_t token, int64_t, double) {
            cached.push_back(token);
        };
        const GenerationResult result = chat_session.generate(request);
        prefill_last = result.prefill_seconds;
        generated_last = static_cast<int64_t>(result.generated_tokens.size());
        messages.push_back({"assistant", result.output_text});
        std::cout << "\n";
        const double decode_seconds =
            result.total_seconds > result.prefill_seconds
                ? result.total_seconds - result.prefill_seconds
                : 0.0;
        const double decode_rate = decode_seconds > 0.0
                                       ? static_cast<double>(generated_last) / decode_seconds
                                       : 0.0;
        std::cout << "[" << family_name << "] prefill " << fresh_last
                  << " tok (reused " << reused_last << ", " << prefill_last << " s) | gen "
                  << generated_last << " tok (" << decode_rate << " tok/s) | finish "
                  << result.finish_reason << " | usage " << ids.size() << "/"
                  << generated_last << "\n";
        return true;
    };

    const auto single = args.optional("prompt");
    if (single) {
        run_turn(*single);
        return static_cast<int>(ExitCode::ok);
    }
    if (const auto file = args.optional("prompt-file")) {
        std::ifstream input(home_expand(*file), std::ios::binary);
        if (!input) throw Error("cannot open " + *file, ExitCode::failure, "io");
        std::ostringstream buffer;
        buffer << input.rdbuf();
        run_turn(buffer.str());
        return static_cast<int>(ExitCode::ok);
    }

    std::cout << "ihengine chat \xe2\x80\x94 " << family_name << ", context "
              << context << ", " << (sampler.temperature > 0.0 ? "sampled" : "greedy")
              << ". /reset /stats /exit\n";
    for (;;) {
        std::cout << "user> " << std::flush;
        std::string line;
        if (!std::getline(std::cin, line)) {
            std::cout << "\n";
            break;
        }
        if (line == "/exit" || line == "/quit") {
            break;
        }
        if (line == "/reset") {
            chat_reset();
            cached.clear();
            messages.clear();
            if (!system_prompt.empty()) messages.push_back({"system", system_prompt});
            std::cout << "reset\n";
            continue;
        }
        if (line == "/stats") {
            std::cout << "position " << chat_position() << "/" << context << ", cached "
                      << cached.size() << " tokens, last prefill " << fresh_last
                      << " (reused " << reused_last << "), last gen " << generated_last << "\n";
            continue;
        }
        if (line.empty()) {
            continue;
        }
        std::cout << "assistant: " << std::flush;
        run_turn(line);
    }
    return static_cast<int>(ExitCode::ok);
}


// ---------------------------------------------------------------------------
// Agent: tool-calling loop with built-in tools.
// ---------------------------------------------------------------------------

int cmd_mcp(const ParsedArgs & args) {
    std::vector<std::string> endpoints = args.option_all("command");
    {
        const std::string single = args.option("command", "");
        if (endpoints.empty() && !single.empty()) endpoints.push_back(single);
    }
    for (const std::string & url : args.option_all("http")) {
        if (!url.empty()) endpoints.push_back(url);
    }
    if (endpoints.empty()) {
        throw UsageError("mcp requires --command \"...\" or --http URL");
    }
    if (endpoints.size() > 16) throw UsageError("mcp supports at most 16 servers");
    std::vector<std::string> prefixes = args.option_all("prefix");
    std::vector<std::string> headers = args.option_all("header");
    const std::string token = args.option("token", "");
    if (!token.empty()) headers.push_back("Authorization: Bearer " + token);
    const int64_t timeout = args.integer("timeout", 30);
    const bool single = endpoints.size() == 1;
    std::vector<std::unique_ptr<McpClient>> clients;
    for (size_t index = 0; index < endpoints.size(); ++index) {
        std::string prefix;
        if (index < prefixes.size()) {
            prefix = prefixes[index];
        } else if (!single) {
            prefix = "server" + std::to_string(index + 1);
        }
        clients.push_back(
            std::make_unique<McpClient>(endpoints[index], timeout, prefix, headers));
    }

    const std::string call = args.option("call", "");
    const std::string read_resource = args.option("read-resource", "");
    const std::string get_prompt = args.option("get-prompt", "");
    const bool list_resources = args.flag("list-resources");
    const bool list_prompts = args.flag("list-prompts");
    Json output = Json::object();
    auto parse_args = [&]() {
        Json arguments = Json::object();
        const std::string raw = args.option("args", "{}");
        try {
            arguments = Json::parse(raw);
        } catch (const std::exception & error) {
            throw UsageError("invalid --args JSON: " + std::string(error.what()));
        }
        return arguments;
    };
    if (!call.empty()) {
        const Json arguments = parse_args();
        bool found = false;
        for (auto & client : clients) {
            if (client->original_name(call).empty()) continue;
            output["tool"] = call;
            output["result"] = client->call_tool(call, arguments);
            found = true;
            break;
        }
        if (!found) throw UsageError("unknown MCP tool " + call);
    } else if (!read_resource.empty()) {
        output["uri"] = read_resource;
        output["content"] = Json(nullptr);
        bool found = false;
        for (auto & client : clients) {
            const Json result = client->read_resource(read_resource);
            const Json * error = result.find("error");
            if (error != nullptr) continue;
            output["content"] = result;
            found = true;
            break;
        }
        if (!found) throw UsageError("no MCP server could read " + read_resource);
    } else if (!get_prompt.empty()) {
        const Json arguments = parse_args();
        output["prompt"] = get_prompt;
        output["content"] = Json(nullptr);
        bool found = false;
        for (auto & client : clients) {
            const Json result = client->get_prompt(get_prompt, arguments);
            const Json * error = result.find("error");
            if (error != nullptr) continue;
            output["content"] = result;
            found = true;
            break;
        }
        if (!found) throw UsageError("no MCP server has prompt " + get_prompt);
    } else if (list_resources) {
        output["resources"] = Json::array();
        for (auto & client : clients) {
            const Json result = client->list_resources();
            const Json * resources = result.find("resources");
            if (resources == nullptr || !resources->is_array()) continue;
            for (const Json & resource : resources->array_items()) {
                output["resources"].push_back(resource);
            }
        }
    } else if (list_prompts) {
        output["prompts"] = Json::array();
        for (auto & client : clients) {
            const Json result = client->list_prompts();
            const Json * prompts = result.find("prompts");
            if (prompts == nullptr || !prompts->is_array()) continue;
            for (const Json & prompt : prompts->array_items()) {
                output["prompts"].push_back(prompt);
            }
        }
    } else {
        output["tools"] = Json::array();
        for (const auto & client : clients) {
            for (const Json & tool : client->openai_tools()) {
                output["tools"].push_back(tool);
            }
        }
    }
    if (args.flag("json")) {
        std::cout << output.dump(2) << "\n";
    } else if (!call.empty() || !read_resource.empty() || !get_prompt.empty()) {
        const Json * result = output.find("result");
        if (result == nullptr) result = output.find("content");
        std::cout << (result != nullptr ? result->dump(2) : std::string("null")) << "\n";
    } else if (list_resources || list_prompts) {
        const char * key = list_resources ? "resources" : "prompts";
        for (const Json & item : output[key].array_items()) {
            const Json * name = item.find(list_resources ? "uri" : "name");
            const Json * description = item.find("description");
            std::cout << (name != nullptr && name->is_string()
                              ? name->get<std::string>()
                              : std::string())
                      << ": "
                      << (description != nullptr && description->is_string()
                              ? description->get<std::string>()
                              : std::string())
                      << "\n";
        }
    } else {
        for (const auto & client : clients) {
            for (const Json & tool : client->openai_tools()) {
                const Json * function = tool.find("function");
                const Json * name = function != nullptr ? function->find("name") : nullptr;
                const Json * description =
                    function != nullptr ? function->find("description") : nullptr;
                std::cout
                    << (name != nullptr && name->is_string() ? name->get<std::string>() : "")
                    << ": "
                    << (description != nullptr && description->is_string()
                            ? description->get<std::string>()
                            : "")
                    << "\n";
            }
        }
    }
    return static_cast<int>(ExitCode::ok);
}

int cmd_agent(int argc, char ** argv, const ParsedArgs & args) {
    std::string backend = args.option("backend", "auto");
    if (backend != "auto" && backend != "cpu" && backend != "opencl_gen9") {
        throw UsageError("unknown backend '" + backend +
                         "'; available: [auto, cpu, opencl_gen9]");
    }
    if (backend == "auto" && args.flag("cpu-quantized")) backend = "cpu";
    if (backend == "opencl_gen9" && args.flag("cpu-quantized")) {
        throw UsageError("--cpu-quantized requires --backend cpu");
    }
    const std::string kv_dtype = kv_dtype_from_args(args);
    const KvPagingOptions paging = kv_paging_from_args(args);
    const OpenCLAvailability opencl = probe_opencl_availability(args.optional("device"));
    Bundle bundle = load_bundle(args, false);
    const int64_t gpu_layers = args.integer("gpu-layers", 0);
    const int64_t stream_layers = args.integer("stream-layers", -1);
    if (gpu_layers < 0) {
        throw UsageError("--gpu-layers must be non-negative");
    }
    if (stream_layers >= bundle.spec.block_count) {
        throw UsageError("--stream-layers must be smaller than the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (stream_layers >= 0 && gpu_layers > 0) {
        throw UsageError("--stream-layers and --gpu-layers are mutually exclusive");
    }
    if (gpu_layers > bundle.spec.block_count) {
        throw UsageError("--gpu-layers " + std::to_string(gpu_layers) +
                         " exceeds the model block count " +
                         std::to_string(bundle.spec.block_count));
    }
    if (gpu_layers > 0) {
        if (args.flag("cpu-quantized")) {
            throw UsageError("--gpu-layers cannot be combined with --cpu-quantized");
        }
        if (backend == "cpu") {
            throw UsageError("--gpu-layers requires --backend opencl_gen9 or auto");
        }
        if (backend == "auto") {
            backend = "opencl_gen9";
        }
    }
    if (stream_layers >= 0) {
        if (args.flag("cpu-quantized")) {
            throw UsageError("--stream-layers cannot be combined with --cpu-quantized");
        }
        if (backend == "cpu") {
            throw UsageError("--stream-layers requires --backend opencl_gen9 or auto");
        }
        if (backend == "auto") {
            backend = "opencl_gen9";
        }
    }
    const int64_t max_new = args.integer("max-new-tokens", 256);
    const int64_t max_rounds = args.integer("max-rounds", 4);
    const std::string context_arg = args.option("context", "2048");
    const bool auto_context = context_arg == "auto";
    int64_t context = auto_context ? 2048 : args.integer("context", 2048);
    if (!auto_context && context < 32) {
        throw UsageError("--context must be at least 32 for agent");
    }
    const uint64_t quantized_weights = estimate_weights_bytes(bundle.model, true);
    const uint64_t f32_weights = estimate_weights_bytes(bundle.model, false);
    const uint64_t host_available = host_available_memory_bytes();
    const BackendSelection backend_selection = select_backend(
        bundle.spec, quantized_weights, f32_weights, context, max_new, backend,
        args.flag("cpu-quantized"), opencl.available, opencl.global_bytes, host_available,
        false, kv_type_from_string(kv_dtype));
    backend = backend_selection.backend;
    const bool cpu_quantized = backend == "cpu" && backend_selection.cpu_quantized;
    if (backend == "opencl_gen9") {
        if (!opencl.available) {
            throw UnsupportedOperationError(
                "agent requires OpenCL or an explicit --backend cpu");
        }
        validate_opencl_kv(opencl, kv_dtype);
    }
    if (auto_context) {
        const int64_t minimum_context = std::max<int64_t>(32, max_new + 32);
        ContextSelection selected;
        if (gpu_layers > 0) {
            const HybridSlices slices = hybrid_slices(bundle.model, bundle.spec, gpu_layers);
            selected = select_hybrid_context(
                bundle.model, bundle.spec, slices.gpu, slices.cpu, slices.gpu_weights,
                slices.cpu_weights, minimum_context, max_new,
                opencl_auto_gpu_budget(opencl.global_bytes), host_available,
                kv_type_from_string(kv_dtype), false, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent);
        } else if (stream_layers >= 0) {
            const uint64_t streamed_weights =
                streaming_weights_bytes(bundle.model, bundle.spec, stream_layers);
            selected = select_context_for_backend(
                bundle.model, bundle.spec, true, streamed_weights, minimum_context, max_new,
                opencl_auto_gpu_budget(opencl.global_bytes),
                kv_type_from_string(kv_dtype), false, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent, streamed_weights);
        } else {
            const uint64_t weights_bytes = cpu_quantized ? quantized_weights : f32_weights;
            selected = select_context_for_backend(
                bundle.model, bundle.spec, backend == "opencl_gen9", weights_bytes,
                minimum_context, max_new, backend_selection.budget_bytes,
                kv_type_from_string(kv_dtype), false, !args.flag("no-swa-kv"),
                !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                paging.sinks, paging.recent);
        }
        if (selected.context_length == 0) throw PlanError(selected.reason);
        context = std::max<int64_t>(32, selected.context_length);
    }
    if (backend == "cpu" && !cpu_quantized) {
        warn_if_f32_large(bundle.spec, f32_weights, host_available, context, "agent");
    }
    const SamplerParams sampler = sampler_from_args(args, 0.95);
    const DecodeVariant decode = decode_variant_from(args);
    std::unique_ptr<LlamaCpu> cpu_model;
    std::unique_ptr<OpenCLModel> gpu_model;
    std::unique_ptr<HybridModel> hybrid_model;
    std::function<std::vector<float>(const std::vector<int32_t> &, std::optional<int64_t>)>
        agent_forward;
    std::function<void()> agent_reset;
    if (backend == "cpu") {
        bundle.weights = load_llama_weights(bundle.model, bundle.spec, cpu_quantized);
        cpu_model = std::make_unique<LlamaCpu>(
            bundle.weights, context, nullptr, 8, kv_dtype, !args.flag("no-swa-kv"),
            paging.paged, paging.block_size, paging.sinks, paging.recent);
        agent_forward = [&](const std::vector<int32_t> & tokens,
                            std::optional<int64_t> start) {
            const int64_t batch = 128;
            const int64_t start_pos = start.value_or(cpu_model->position());
            std::vector<float> logits;
            for (int64_t offset = 0; offset < static_cast<int64_t>(tokens.size());
                 offset += batch) {
                const int64_t count =
                    std::min<int64_t>(batch, static_cast<int64_t>(tokens.size()) - offset);
                std::vector<int32_t> chunk(tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                                           tokens.begin() +
                                               static_cast<std::ptrdiff_t>(offset + count));
                const bool last = offset + count >= static_cast<int64_t>(tokens.size());
                logits = cpu_model->forward(chunk, start_pos + offset,
                                            last ? LogitRows::last : LogitRows::none);
            }
            return logits;
        };
        agent_reset = [&] { cpu_model->reset(); };
    } else if (gpu_layers > 0) {
        HybridOptions options;
        options.context_length = context;
        options.gpu_layers = gpu_layers;
        options.device_filter = args.optional("device");
        options.fuse_ops = !args.flag("no-fusion");
        options.small_opt = !args.flag("no-small-opt");
        options.fuse_kv = args.flag("fuse-kv");
        options.vec_decode = decode.vec;
        options.decode_sg = decode.sg;
        options.moe_intel = args.flag("moe-intel");
        options.moe_reuse = (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4));
        options.kv_dtype = kv_dtype;
        options.swa_kv = !args.flag("no-swa-kv");
        options.flash_attn = !args.flag("no-flash-attn");
        options.paged = paging.paged;
        options.kv_block_size = paging.block_size;
        options.kv_sinks = paging.sinks;
        options.kv_recent = paging.recent;
        hybrid_model = std::make_unique<HybridModel>(bundle.model, bundle.spec, options);
        agent_forward = [&](const std::vector<int32_t> & tokens,
                            std::optional<int64_t> start) {
            const int64_t batch = std::max<int64_t>(1, hybrid_model->gpu().max_batch());
            const int64_t start_pos = start.value_or(hybrid_model->position());
            std::vector<float> logits;
            for (int64_t offset = 0; offset < static_cast<int64_t>(tokens.size());
                 offset += batch) {
                const int64_t count =
                    std::min<int64_t>(batch, static_cast<int64_t>(tokens.size()) - offset);
                std::vector<int32_t> chunk(
                    tokens.begin() + static_cast<std::ptrdiff_t>(offset),
                    tokens.begin() + static_cast<std::ptrdiff_t>(offset + count));
                const bool last = offset + count >= static_cast<int64_t>(tokens.size());
                logits = hybrid_model->forward(chunk, start_pos + offset,
                                               last ? LogitRows::last : LogitRows::none);
            }
            return logits;
        };
        agent_reset = [&] { hybrid_model->reset(); };
    } else {
        gpu_model = std::make_unique<OpenCLModel>(
            bundle.model, bundle.spec, context, args.optional("device"), false, true, true,
            !args.flag("no-fusion"), !args.flag("no-small-opt"), args.flag("fuse-kv"),
            decode.vec, decode.sg, true, true, args.flag("moe-intel"),
            (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4)),
            kv_type_from_string(kv_dtype), !args.flag("no-swa-kv"),
                      !args.flag("no-flash-attn"), paging.paged, paging.block_size,
                      paging.sinks, paging.recent, false, stream_layers);
        agent_forward = [&](const std::vector<int32_t> & tokens,
                            std::optional<int64_t> start) {
            return forward_chunked(*gpu_model, tokens, start.value_or(gpu_model->position()));
        };
        agent_reset = [&] { gpu_model->reset(); };
    }
    const ChatFamily family = detect_chat_family(bundle.model.metadata());
    std::string agent_bos_text;
    if (const auto bos = bundle.tokenizer.metadata().bos_id) {
        agent_bos_text = bundle.tokenizer.token_text(static_cast<int32_t>(*bos), false);
    }
    const ChatTemplate agent_template = ChatTemplate::from_metadata(
        bundle.model.metadata(), agent_bos_text,
        args.option("chat-template-dir", ""));
    if (family != ChatFamily::chatml && family != ChatFamily::llama3) {
        throw UnsupportedOperationError(
            "tool calling is available for chatml and llama3 templates in this build");
    }
    ToolContext tool_context;
    tool_context.workspace = std::filesystem::weakly_canonical(args.option("workspace", "."));
    tool_context.allow_write = args.flag("allow-write");
    tool_context.allow_shell = args.flag("allow-shell");
    tool_context.allow_net = args.flag("allow-net");
    tool_context.assume_yes = args.flag("yes");
    std::vector<Json> tools;
    const std::string tools_option = args.option("tools", "builtin");
    if (tools_option == "builtin") {
        tools = builtin_tool_specs(tool_context.allow_write, tool_context.allow_shell, tool_context.allow_net);
    } else {
        std::ifstream input(home_expand(tools_option), std::ios::binary);
        if (!input) throw Error("cannot open tools file " + tools_option, ExitCode::failure, "io");
        std::ostringstream buffer;
        buffer << input.rdbuf();
        const Json parsed = Json::parse(buffer.str());
        if (!parsed.is_array()) {
            throw UsageError("tools file must contain a JSON array");
        }
        tools = parsed.array_items();
    }
    std::vector<std::unique_ptr<McpClient>> mcp_clients;
    {
        std::vector<std::string> mcp_commands = args.option_all("mcp-command");
        if (mcp_commands.empty()) {
            const std::string single = args.option("mcp-command", "");
            if (!single.empty()) mcp_commands.push_back(single);
        }
        for (const std::string & url : args.option_all("mcp-http")) {
            if (!url.empty()) mcp_commands.push_back(url);
        }
        if (mcp_commands.size() > 16) {
            throw UsageError("agent supports at most 16 MCP servers");
        }
        std::vector<std::string> mcp_prefixes = args.option_all("mcp-prefix");
        std::vector<std::string> mcp_headers = args.option_all("mcp-header");
        const std::string mcp_token = args.option("mcp-token", "");
        if (!mcp_token.empty()) {
            mcp_headers.push_back("Authorization: Bearer " + mcp_token);
        }
        const int64_t mcp_timeout = args.integer("mcp-timeout", 30);
        const bool single_mcp = mcp_commands.size() == 1;
        for (size_t index = 0; index < mcp_commands.size(); ++index) {
            std::string prefix;
            if (index < mcp_prefixes.size()) {
                prefix = mcp_prefixes[index];
            } else if (!single_mcp) {
                prefix = "server" + std::to_string(index + 1);
            }
            auto client = std::make_unique<McpClient>(
                mcp_commands[index], mcp_timeout, prefix, mcp_headers);
            for (const Json & tool : client->openai_tools()) tools.push_back(tool);
            mcp_clients.push_back(std::move(client));
        }
    }
    std::string mcp_context;
    auto append_mcp_context = [&](const std::string & label, const std::string & text) {
        if (!mcp_context.empty()) mcp_context += "\n\n";
        mcp_context += label + "\n" + text;
    };
    for (const std::string & uri : args.option_all("mcp-resource")) {
        if (uri.empty()) continue;
        bool found = false;
        for (auto & client : mcp_clients) {
            const Json result = client->read_resource(uri);
            if (result.find("error") != nullptr) continue;
            append_mcp_context("MCP resource " + uri + ":", result.get<std::string>());
            found = true;
            break;
        }
        if (!found) {
            throw Error("no MCP server could read resource " + uri,
                        ExitCode::failure, "mcp");
        }
    }
    for (const std::string & name : args.option_all("mcp-prompt")) {
        if (name.empty()) continue;
        bool found = false;
        for (auto & client : mcp_clients) {
            const Json result = client->get_prompt(name, Json::object());
            if (result.find("error") != nullptr) continue;
            append_mcp_context("MCP prompt " + name + ":", result.get<std::string>());
            found = true;
            break;
        }
        if (!found) {
            throw Error("no MCP server has prompt " + name, ExitCode::failure, "mcp");
        }
    }
    const std::vector<int32_t> stop_ids = chat_stop_ids(bundle.tokenizer, family);
    GenerationConfig agent_config;
    agent_config.context_length = context;
    agent_config.vocab_size = bundle.spec.vocab_size;
    agent_config.max_batch = 0;
    agent_config.emit_stop_token = false;
    agent_config.token_text = [&](int32_t id) {
        return bundle.tokenizer.token_text(id, false);
    };
    GenerationSession agent_session(
        agent_config,
        [&](const std::vector<int32_t> & tokens, int64_t start, LogitRows, int32_t *) {
            return agent_forward(tokens, start);
        },
        sampler.seed);
    std::vector<ChatMessage> messages;
    const std::string system_prompt = args.option("system", "");
    if (!system_prompt.empty()) {
        messages.push_back({"system", system_prompt});
    }
    if (!mcp_context.empty()) {
        messages.push_back({"system", mcp_context});
    }
    const auto prompt = args.optional("prompt");
    if (!prompt) {
        throw UsageError("agent requires --prompt");
    }
    messages.push_back({"user", *prompt});

    const bool grammar = !args.flag("no-json-tools");
    std::vector<ToolSchema> schemas;
    for (const Json & tool : tools) {
        const Json * function = tool.find("function");
        if (!function || !function->is_object()) {
            continue;
        }
        ToolSchema schema;
        if (const Json * name = function->find("name"); name && name->is_string()) {
            schema.name = name->get<std::string>();
        }
        if (const Json * parameters = function->find("parameters"); parameters && parameters->is_object()) {
            schema.parameters = *parameters;
        } else {
            schema.parameters = Json::object();
        }
        if (!schema.name.empty()) {
            schemas.push_back(schema);
        }
    }
    std::vector<std::string> token_bytes;
    if (grammar) {
        token_bytes.resize(static_cast<size_t>(bundle.spec.vocab_size));
        for (size_t id = 0; id < token_bytes.size(); ++id) {
            token_bytes[id] = bundle.tokenizer.token_bytes(static_cast<int32_t>(id));
        }
    }
    std::vector<int32_t> cached;
    std::string final_text;
    std::string last_call_signature;
    int repeat_count = 0;
    std::string last_tool_text;

    for (int64_t round = 0; round < max_rounds; ++round) {
        const std::string rendered = agent_template.render(messages, true, tools);
        if (round == 0 && args.optional("dump-prompt")) {
            std::ofstream out(home_expand(*args.optional("dump-prompt")), std::ios::binary);
            if (!out) {
                throw Error("cannot open the prompt dump", ExitCode::failure, "io");
            }
            out.write(rendered.data(), static_cast<std::streamsize>(rendered.size()));
        }
        std::vector<int32_t> ids = bundle.tokenizer.encode(rendered, true, true);
        if (static_cast<int64_t>(ids.size()) >= context) {
            throw UnsupportedOperationError("agent conversation exceeds the context");
        }
        size_t common = 0;
        while (common < ids.size() && common < cached.size() && ids[common] == cached[common]) {
            ++common;
        }
        if (common < cached.size()) {
            agent_reset();
            cached.clear();
            common = 0;
        }
        const std::vector<int32_t> fresh(ids.begin() + static_cast<std::ptrdiff_t>(common),
                                         ids.end());
        cached = ids;
        const int64_t limit =
            std::min<int64_t>(max_new, context - static_cast<int64_t>(ids.size()));
        std::string agent_text;
        bool json_mode = false;
        size_t json_start = 0;
        GenerationRequest request;
        request.prompt_tokens = fresh;
        request.start_position = static_cast<int64_t>(common);
        request.history_prefix.assign(ids.begin(),
                                      ids.begin() + static_cast<std::ptrdiff_t>(common));
        request.max_new_tokens = limit;
        request.stop_ids = stop_ids;
        request.stop_strings = args.option_all("stop");
        request.include_logits = false;
        request.include_top_k = false;
        request.logprobs = args.flag("logprobs");
        request.top_logprobs = args.integer("top-logprobs", 0);
        request.sampler = sampler;
        request.hooks.token = [&](int32_t token, int64_t) {
            agent_text += bundle.tokenizer.token_text(token, false);
            if (!grammar || json_mode) return;
            if (family == ChatFamily::chatml) {
                const size_t marker = agent_text.find("<tool_call>");
                if (marker != std::string::npos) {
                    json_mode = true;
                    json_start = marker + std::strlen("<tool_call>");
                }
            } else {
                const size_t marker = agent_text.find("<|python_tag|>");
                if (marker != std::string::npos) {
                    json_mode = true;
                    json_start = marker + std::strlen("<|python_tag|>");
                } else {
                    const size_t first = agent_text.find_first_not_of(" \n\r\t");
                    if (first != std::string::npos && agent_text[first] == '{') {
                        json_mode = true;
                        json_start = first;
                    }
                }
            }
        };
        request.logits_filter = [&](std::vector<float> & logits,
                                    const std::vector<int32_t> &) {
            if (!json_mode) return;
            const std::string prefix = agent_text.substr(json_start);
            std::vector<float> masked = logits;
            int64_t allowed = 0;
            for (int64_t id = 0; id < static_cast<int64_t>(token_bytes.size()); ++id) {
                const std::string & piece = token_bytes[static_cast<size_t>(id)];
                if (piece.empty()) {
                    masked[static_cast<size_t>(id)] = -INFINITY;
                    continue;
                }
                bool complete = false;
                size_t end = 0;
                const bool ok =
                    schemas.empty()
                        ? json_prefix_status(prefix + piece, complete, end)
                        : tool_prefix_status(prefix + piece, schemas, complete, end);
                if (ok) {
                    ++allowed;
                } else {
                    masked[static_cast<size_t>(id)] = -INFINITY;
                }
            }
            if (allowed > 0) {
                logits = std::move(masked);
            }
        };
        request.stop_condition = [&](const std::vector<int32_t> &) -> std::string {
            if (!json_mode) return std::string();
            const std::string prefix = agent_text.substr(json_start);
            bool complete = false;
            size_t end = 0;
            const bool ok =
                schemas.empty()
                    ? json_prefix_status(prefix, complete, end)
                    : tool_prefix_status(prefix, schemas, complete, end);
            return ok && complete ? std::string("tool_calls") : std::string();
        };
        request.hooks.decode_forward_end = [&](int32_t token, int64_t, double) {
            cached.push_back(token);
        };
        const GenerationResult result = agent_session.generate(request);
        std::string text = result.output_text;
        if (json_mode && json_start <= text.size()) {
            const std::string prefix = text.substr(json_start);
            bool complete = false;
            size_t end = 0;
            const bool ok = schemas.empty()
                                ? json_prefix_status(prefix, complete, end)
                                : tool_prefix_status(prefix, schemas, complete, end);
            if (ok && complete) {
                text = text.substr(0, json_start + end);
            }
        }
        std::string content;
        const std::vector<ToolCall> calls = parse_tool_calls(family, text, content);
        if (calls.empty()) {
            final_text = content.empty() ? text : content;
            break;
        }
        if (!content.empty()) {
            std::cout << content << "\n";
        }
        messages.push_back({"assistant", content, calls});
        bool repeated = false;
        for (const ToolCall & call : calls) {
            const std::string signature = call.name + "|" + call.arguments.dump(0);
            if (!last_call_signature.empty() && signature == last_call_signature) {
                repeated = true;
                ++repeat_count;
            } else {
                repeat_count = 0;
                last_call_signature = signature;
            }
            Json result;
            bool handled = false;
            for (auto & client : mcp_clients) {
                if (client->original_name(call.name).empty()) continue;
                result = client->call_tool(call.name, call.arguments);
                handled = true;
                break;
            }
            if (!handled) {
                result = execute_tool(call.name, call.arguments, tool_context);
            }
            last_tool_text = tool_result_text(result);
            std::cout << "[tool] " << call.name << "(" << call.arguments.dump(0) << ") -> "
                      << last_tool_text << "\n";
            messages.push_back({"tool", last_tool_text, {}});
        }
        if (repeated) {
            if (repeat_count >= 2) {
                final_text = last_tool_text;
                break;
            }
            messages.push_back({"user",
                                "You already have the tool result above. Answer the original "
                                "question now without calling any tool."});
        }
        final_text.clear();
    }
    if (!final_text.empty()) {
        std::cout << final_text << "\n";
    }
    return static_cast<int>(ExitCode::ok);
}

int cmd_download(const ParsedArgs & args) {
    if (args.flag("list")) {
        print_model_catalog(args.flag("json"));
        return static_cast<int>(ExitCode::ok);
    }

    ModelDownloadOptions options;
    options.output_dir = args.option("output-dir");
    options.name = args.option("name");
    options.revision = args.option("revision", "main");
    options.sha256 = args.option("sha256");
    options.repo = args.option("repo");
    options.file = args.option("file");
    options.url = args.option("url");
    options.force = args.flag("force");
    options.verify_gguf = !args.flag("no-verify");
    options.json = args.flag("json");
    options.quiet = args.flag("quiet");
    options.print_path = args.flag("print-path");
    if (options.print_path && options.json) {
        throw UsageError("--print-path y --json son excluyentes");
    }

    if (!args.positional.empty()) {
        if (args.positional.size() > 1) {
            throw UsageError("download acepta un solo nombre de modelo");
        }
        const std::string & value = args.positional.front();
        if (value == "list") {
            print_model_catalog(args.flag("json"));
            return static_cast<int>(ExitCode::ok);
        }
        const bool is_url = starts_with(value, "http://") || starts_with(value, "https://");
        if (is_url) {
            if (!options.url.empty()) {
                throw UsageError("indica el modelo por posición o con --url, no ambos");
            }
            options.url = value;
        } else {
            if (!options.alias.empty()) {
                throw UsageError("indica el modelo por posición una sola vez");
            }
            options.alias = value;
        }
    }
    if (!options.alias.empty() && (!options.url.empty() || !options.repo.empty() ||
                                   !options.file.empty())) {
        throw UsageError("usa un alias del catálogo o --url/--repo+--file, no varios a la vez");
    }
    if (!options.url.empty() && (!options.repo.empty() || !options.file.empty())) {
        throw UsageError("usa --url o --repo/--file, no ambos");
    }
    return run_model_download(options);
}

} // namespace


// ---------------------------------------------------------------------------
// OpenAI-compatible local server
// ---------------------------------------------------------------------------

namespace {

std::string json_error(const std::string & message, const std::string & type = "invalid_request_error",
                       const std::string & param = "", const std::string & code = "") {
    Json error = Json::object();
    error["message"] = message;
    error["type"] = type;
    error["param"] = param.empty() ? Json(nullptr) : Json(param);
    error["code"] = code.empty() ? Json(nullptr) : Json(code);
    Json root = Json::object();
    root["error"] = error;
    return root.dump(0);
}

void split_reasoning_text(const std::string & text, std::string & content,
                          std::string & reasoning) {
    content.clear();
    reasoning.clear();
    bool inside = false;
    size_t position = 0;
    while (position < text.size()) {
        if (!inside) {
            const size_t marker = text.find("<think>", position);
            if (marker == std::string::npos) {
                content += text.substr(position);
                break;
            }
            content += text.substr(position, marker - position);
            position = marker + 7;
            inside = true;
        } else {
            const size_t marker = text.find("</think>", position);
            if (marker == std::string::npos) {
                reasoning += text.substr(position);
                break;
            }
            reasoning += text.substr(position, marker - position);
            position = marker + 8;
            inside = false;
        }
    }
    while (!content.empty() && (content.front() == '\n' || content.front() == '\r')) {
        content.erase(content.begin());
    }
}

class ReasoningChunker {
public:
    template <typename Emit>
    void feed(const std::string & text, Emit emit) {
        pending_ += text;
        while (true) {
            const std::string marker = inside_ ? "</think>" : "<think>";
            const size_t position = pending_.find(marker);
            if (position != std::string::npos) {
                if (position > 0) emit(pending_.substr(0, position), inside_);
                pending_.erase(0, position + marker.size());
                inside_ = !inside_;
                continue;
            }
            const size_t keep = marker.size() - 1;
            if (pending_.size() > keep) {
                const size_t flush = pending_.size() - keep;
                emit(pending_.substr(0, flush), inside_);
                pending_.erase(0, flush);
            }
            break;
        }
    }
    template <typename Emit>
    void finish(Emit emit) {
        if (!pending_.empty()) emit(pending_, inside_);
        pending_.clear();
    }

private:
    bool inside_ = false;
    std::string pending_;
};

int64_t json_int_or(const Json & object, const char * key, int64_t fallback) {
    const Json * value = object.find(key);
    if (value == nullptr || !value->is_number()) return fallback;
    return value->as_int64();
}

double json_double_or(const Json & object, const char * key, double fallback) {
    const Json * value = object.find(key);
    if (value == nullptr || !value->is_number()) return fallback;
    return value->as_double();
}

std::string json_string_or(const Json & object, const char * key,
                           const std::string & fallback = "") {
    const Json * value = object.find(key);
    if (value == nullptr || !value->is_string()) return fallback;
    return value->get<std::string>();
}

std::vector<std::string> json_stop_strings(const Json & object) {
    std::vector<std::string> stops;
    const Json * value = object.find("stop");
    if (value == nullptr) return stops;
    if (value->is_string()) {
        stops.push_back(value->get<std::string>());
    } else if (value->is_array()) {
        for (const Json & item : value->array_items()) {
            if (item.is_string()) stops.push_back(item.get<std::string>());
        }
    }
    return stops;
}

ChatMessage chat_from_openai(const Json & item) {
    ChatMessage message;
    message.role = json_string_or(item, "role", "user");
    if (message.role == "developer") message.role = "system";
    const Json * content = item.find("content");
    if (content != nullptr) {
        if (content->is_string()) {
            message.content = content->get<std::string>();
        } else if (content->is_array()) {
            for (const Json & part : content->array_items()) {
                if (part.is_object() && json_string_or(part, "type") == "text") {
                    message.content += json_string_or(part, "text");
                }
            }
        }
    }
    if (const Json * calls = item.find("tool_calls"); calls != nullptr && calls->is_array()) {
        for (const Json & call : calls->array_items()) {
            ToolCall parsed;
            if (const Json * function = call.find("function"); function != nullptr) {
                parsed.name = json_string_or(*function, "name");
                const Json * arguments = function->find("arguments");
                if (arguments != nullptr) {
                    if (arguments->is_string()) {
                        try {
                            parsed.arguments = Json::parse(arguments->get<std::string>());
                        } catch (...) {
                            parsed.arguments = Json::object();
                        }
                    } else {
                        parsed.arguments = *arguments;
                    }
                }
            }
            if (!parsed.name.empty()) message.tool_calls.push_back(std::move(parsed));
        }
    }
    return message;
}

Json tool_calls_json(const std::vector<ToolCall> & calls, uint64_t & counter) {
    Json result = Json::array();
    for (const ToolCall & call : calls) {
        Json entry = Json::object();
        entry["id"] = "call_" + std::to_string(counter++);
        entry["type"] = "function";
        Json function = Json::object();
        function["name"] = call.name;
        function["arguments"] = call.arguments.dump(0);
        entry["function"] = function;
        result.push_back(entry);
    }
    return result;
}

}  // namespace

int cmd_serve(int argc, char ** argv, const ParsedArgs & args) {
    (void)argc;
    (void)argv;
    if (args.flag("help")) {
        std::cout << "ihengine serve --model M.gguf --port 8080 [opciones]\n"
                     "Endpoints: /health, /v1/models, /v1/chat/completions, "
                     "/v1/completions, /v1/embeddings.\n"
                     "OpenCL denso: --batch-sequences N comparte los matmuls de "
                     "decode entre peticiones (0/1 desactiva).\n";
        return static_cast<int>(ExitCode::ok);
    }
    const int64_t port = args.integer("port", 8080);
    if (port <= 0 || port > 65535) throw UsageError("--port must be in [1, 65535]");
    const std::string host = args.option("host", "127.0.0.1");
    const std::string cors_origin = args.option("cors-origin", "*");
    const int64_t max_body_mb = args.integer("max-body-mb", 8);
    const int64_t max_concurrent = args.integer("max-concurrent", 4);
    const int64_t batch_sequences_arg = args.integer("batch-sequences", 4);
    if (batch_sequences_arg < 0 || batch_sequences_arg > 32) {
        throw UsageError("--batch-sequences must be in [0, 32]");
    }
    const int64_t max_tokens_cap = args.integer("max-tokens", 4096);
    const int64_t max_sessions = args.integer("max-sessions", 4);
    const int64_t max_session_mb = args.integer("max-session-mb", 512);
    const std::string session_dir = args.option("session-dir", "");
    std::string session_key = args.option("session-key", "");
    if (session_key.empty()) {
        if (const char * env = std::getenv("IH_SESSION_KEY"); env != nullptr) {
            session_key = env;
        }
    }
    const int64_t session_kdf_iterations =
        args.integer("session-kdf-iterations", 120000);
    if (session_kdf_iterations <= 0 || session_kdf_iterations > 10000000) {
        throw UsageError("--session-kdf-iterations must be in [1, 10000000]");
    }
    if (!session_key.empty() && session_dir.empty()) {
        throw UsageError("--session-key requires --session-dir");
    }
    if (max_sessions <= 0 || max_sessions > 64) {
        throw UsageError("--max-sessions must be in [1, 64]");
    }
    if (max_session_mb <= 0 || max_session_mb > 16384) {
        throw UsageError("--max-session-mb must be in [1, 16384]");
    }
    if (max_body_mb <= 0 || max_body_mb > 1024) {
        throw UsageError("--max-body-mb must be in [1, 1024]");
    }
    if (max_concurrent <= 0 || max_concurrent > 128) {
        throw UsageError("--max-concurrent must be in [1, 128]");
    }
    if (max_tokens_cap <= 0) throw UsageError("--max-tokens must be positive");
    std::string api_key = args.option("api-key", "");
    if (api_key.empty()) {
        if (const char * env = std::getenv("IH_API_KEY"); env != nullptr) api_key = env;
    }

    const std::string kv_dtype = kv_dtype_from_args(args);
    const KvPagingOptions paging = kv_paging_from_args(args);
    const DecodeVariant decode = decode_variant_from(args);
    Bundle bundle = load_bundle(args, false);
    const int64_t context = args.integer("context", 2048);
    if (context < 32) throw UsageError("--context must be at least 32");
    if (context > bundle.spec.context_length) {
        throw UsageError("--context exceeds the model context");
    }
    const OpenCLAvailability opencl = probe_opencl_availability(args.optional("device"));
    std::string backend = args.option("backend", "auto");
    if (args.flag("cpu-quantized")) backend = "cpu";
    if (backend == "auto") backend = opencl.available ? "opencl_gen9" : "cpu";
    if (backend != "cpu" && backend != "opencl_gen9") {
        throw UsageError("serve backend must be cpu or opencl_gen9");
    }
    if (backend == "opencl_gen9") {
        if (!opencl.available) {
            throw UnsupportedOperationError("OpenCL is not available");
        }
        validate_opencl_kv(opencl, kv_dtype);
    }
    std::unique_ptr<LlamaCpu> cpu_model;
    std::unique_ptr<OpenCLModel> gpu_model;
    std::function<std::vector<float>(const std::vector<int32_t> &, int64_t, LogitRows)> forward;
    std::function<void()> reset_model;
    if (backend == "cpu") {
        bundle.weights = load_llama_weights(bundle.model, bundle.spec,
                                            args.flag("cpu-quantized"));
        cpu_model = std::make_unique<LlamaCpu>(
            bundle.weights, context, nullptr, 8, kv_dtype, !args.flag("no-swa-kv"),
            paging.paged, paging.block_size, paging.sinks, paging.recent);
        reset_model = [&] { cpu_model->reset(); };
        forward = [&](const std::vector<int32_t> & tokens, int64_t start, LogitRows rows) {
            std::vector<float> logits;
            const int64_t batch = 128;
            for (int64_t offset = 0; offset < static_cast<int64_t>(tokens.size());
                 offset += batch) {
                const int64_t count =
                    std::min<int64_t>(batch, static_cast<int64_t>(tokens.size()) - offset);
                std::vector<int32_t> chunk(tokens.begin() + offset,
                                           tokens.begin() + offset + count);
                const bool last = offset + count >= static_cast<int64_t>(tokens.size());
                logits = cpu_model->forward(chunk, start + offset,
                                            last ? rows : LogitRows::none);
            }
            return logits;
        };
    } else {
        const int64_t stream_layers = args.integer("stream-layers", -1);
        gpu_model = std::make_unique<OpenCLModel>(
            bundle.model, bundle.spec, context, args.optional("device"), false, true, true,
            !args.flag("no-fusion"), !args.flag("no-small-opt"), args.flag("fuse-kv"),
            decode.vec, decode.sg, true, true, args.flag("moe-intel"),
            (args.flag("no-moe-t4") ? 1 : (args.flag("moe-t8") ? 8 : 4)),
            kv_type_from_string(kv_dtype), !args.flag("no-swa-kv"),
            !args.flag("no-flash-attn"), paging.paged, paging.block_size, paging.sinks,
            paging.recent, false, stream_layers);
        reset_model = [&] { gpu_model->reset(); };
        forward = [&](const std::vector<int32_t> & tokens, int64_t start, LogitRows) {
            return forward_chunked(*gpu_model, tokens, start);
        };
    }
    std::string bos_text;
    if (const auto bos = bundle.tokenizer.metadata().bos_id) {
        bos_text = bundle.tokenizer.token_text(static_cast<int32_t>(*bos), false);
    }
    const ChatTemplate chat_template = ChatTemplate::from_metadata(
        bundle.model.metadata(), bos_text, args.option("chat-template-dir", ""));
    std::vector<int32_t> default_stop_ids;
    if (chat_template.known()) {
        default_stop_ids = chat_stop_ids(bundle.tokenizer, chat_template.family());
    } else if (const auto eos = bundle.tokenizer.metadata().eos_id) {
        default_stop_ids.push_back(static_cast<int32_t>(*eos));
    }
    GenerationConfig generation_config;
    generation_config.context_length = context;
    generation_config.vocab_size = bundle.spec.vocab_size;
    generation_config.max_batch = 0;
    generation_config.emit_stop_token = false;
    generation_config.reseed_per_request = true;
    generation_config.token_text = [&](int32_t id) {
        return bundle.tokenizer.token_text(id, false);
    };
    GenerationSession session(
        generation_config,
        [&](const std::vector<int32_t> & tokens, int64_t start, LogitRows rows,
            int32_t * greedy) {
            (void)greedy;
            return forward(tokens, start, rows);
        });
    std::mutex generation_mutex;
    // G2.3/G2.4: continuous batching for dense OpenCL models with a linear KV.
    // The scheduler shares decode matmuls across concurrent requests while the
    // serialized path (grammar/tools/logprobs/session cache) keeps working
    // under the same model mutex.
    std::unique_ptr<BatchScheduler> batch_scheduler;
    int64_t batch_sequences_effective = 0;
    if (backend == "opencl_gen9" && gpu_model && batch_sequences_arg >= 2 &&
        !paging.paged) {
        const std::string & arch = bundle.spec.architecture;
        // forward_batch handles shortconv state per sequence (lfm2moe and
        // smallthinker); dense lfm2 and mamba3 are still rejected there.
        const bool stateful = arch == "mamba3" || arch == "lfm2";
        if (!stateful) {
            int64_t sequences = std::min<int64_t>(batch_sequences_arg,
                                                  gpu_model->max_batch());
            const uint64_t per_sequence_kv = gpu_model->kv_bytes();
            const uint64_t weights = gpu_model->weights_bytes();
            const uint64_t margin = 768ull << 20;
            while (sequences > 1 && opencl.global_bytes > 0 &&
                   weights + static_cast<uint64_t>(sequences + 1) * per_sequence_kv +
                           margin >
                       opencl.global_bytes) {
                --sequences;
            }
            if (sequences >= 2) {
                const bool shortconv = arch == "lfm2moe" || arch == "smallthinker";
                batch_sequences_effective = sequences;
                batch_scheduler = std::make_unique<BatchScheduler>(
                    sequences, std::min<int64_t>(max_sessions, sequences),
                    gpu_model->max_batch(), context,
                    bundle.spec.vocab_size,
                    [&](const std::vector<int32_t> & tokens,
                        const std::vector<int64_t> & sequences_ids,
                        const std::vector<int64_t> & positions, int64_t * rows,
                        LogitRows logit_rows) {
                        const OpenCLModel::LogitRows gpu_rows =
                            logit_rows == LogitRows::all
                                ? OpenCLModel::LogitRows::all
                                : (logit_rows == LogitRows::last
                                       ? OpenCLModel::LogitRows::last
                                       : OpenCLModel::LogitRows::none);
                        return gpu_model->forward_batch(tokens, sequences_ids, positions,
                                                        rows, gpu_rows);
                    },
                    generation_mutex, shortconv,
                    [&](int64_t sequence) {
                        gpu_model->reset_batch_sequence(sequence);
                    });
            }
        }
    }
    const std::string model_id = args.option(
        "model-id", std::filesystem::path(bundle.model.path()).stem().string());
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    std::atomic<uint64_t> call_counter{1};
    std::cerr << "ihengine serve: model=" << model_id << " backend=" << backend
              << " context=" << context
              << " batch_sequences=" << batch_sequences_effective << "\n";

    auto parse_sampler = [&](const Json & body) {
        SamplerParams sampler;
        sampler.temperature = json_double_or(body, "temperature", 0.8);
        sampler.top_p = json_double_or(body, "top_p", 1.0);
        sampler.top_k = json_int_or(body, "top_k", 0);
        sampler.min_p = json_double_or(body, "min_p", 0.0);
        sampler.typical_p = json_double_or(body, "typical_p", 1.0);
        sampler.repeat_penalty = json_double_or(body, "repeat_penalty", 1.0);
        sampler.repeat_last_n = json_int_or(body, "repeat_last_n", 64);
        sampler.presence_penalty = json_double_or(body, "presence_penalty", 0.0);
        sampler.frequency_penalty = json_double_or(body, "frequency_penalty", 0.0);
        const int64_t seed = json_int_or(body, "seed", -1);
        if (seed >= 0) {
            sampler.seed = static_cast<uint64_t>(seed);
        } else {
            sampler.seed = std::random_device{}();
        }
        return sampler;
    };

    using LogitsFilter = std::function<void(std::vector<float> &, const std::vector<int32_t> &)>;
    using StopCondition = std::function<std::string(const std::vector<int32_t> &)>;
    std::string cached_session;
    std::vector<int32_t> cached_tokens;
    int64_t last_cache_common = 0;
    struct SessionSnapshot {
        std::vector<int32_t> tokens;
        std::vector<uint8_t> state;
        uint64_t last_used = 0;
    };
    std::map<std::string, SessionSnapshot> session_snapshots;
    uint64_t session_clock = 0;
    bool active_state_valid = false;
    const uint64_t max_session_bytes =
        static_cast<uint64_t>(max_session_mb) * 1024ull * 1024ull;
    auto session_file_key = [](const std::string & id) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out;
        out.reserve(id.size() * 2);
        for (unsigned char c : id) {
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 0x0F]);
        }
        return out;
    };
    auto persist_session = [&](const std::string & id, const SessionSnapshot & snapshot) {
        if (session_dir.empty()) return;
        try {
            std::filesystem::create_directories(session_dir);
            const std::string key = session_file_key(id);
            const std::filesystem::path base = std::filesystem::path(session_dir) / key;
            const std::filesystem::path state_tmp = base.string() + ".bin.tmp";
            const std::filesystem::path state_path = base.string() + ".bin";
            std::vector<uint8_t> payload = snapshot.state;
            if (!session_key.empty()) {
                payload = encrypt_session_blob(
                    snapshot.state, session_key,
                    static_cast<uint32_t>(session_kdf_iterations));
            }
            {
                std::ofstream out(state_tmp, std::ios::binary | std::ios::trunc);
                if (!out) throw Error("cannot write session state", ExitCode::failure, "io");
                out.write(reinterpret_cast<const char *>(payload.data()),
                          static_cast<std::streamsize>(payload.size()));
            }
            std::filesystem::rename(state_tmp, state_path);
            Json meta = Json::object();
            meta["session_id"] = id;
            meta["tokens"] = json_int_array(std::vector<int64_t>(
                snapshot.tokens.begin(), snapshot.tokens.end()));
            meta["state_bytes"] = static_cast<int64_t>(snapshot.state.size());
            meta["encrypted"] = !session_key.empty();
            meta["kdf_iterations"] = session_kdf_iterations;
            meta["context"] = context;
            meta["paged"] = paging.paged;
            meta["block_size"] = paging.block_size;
            meta["kv_type"] = kv_dtype;
            meta["backend"] = backend;
            const std::filesystem::path meta_tmp = base.string() + ".json.tmp";
            const std::string meta_text = meta.dump(0);
            std::vector<uint8_t> meta_bytes(meta_text.begin(), meta_text.end());
            if (!session_key.empty()) {
                meta_bytes = encrypt_session_blob(
                    meta_bytes, session_key,
                    static_cast<uint32_t>(session_kdf_iterations));
            }
            {
                std::ofstream out(meta_tmp, std::ios::binary | std::ios::trunc);
                if (!out) throw Error("cannot write session metadata", ExitCode::failure, "io");
                out.write(reinterpret_cast<const char *>(meta_bytes.data()),
                          static_cast<std::streamsize>(meta_bytes.size()));
            }
            std::filesystem::rename(meta_tmp, base.string() + ".json");
        } catch (const std::exception & error) {
            std::cerr << "ihengine serve: cannot persist session " << id << ": "
                      << error.what() << "\n";
        }
    };
    auto snapshot_model = [&]() -> std::vector<uint8_t> {
        return gpu_model ? gpu_model->export_session_state()
                         : cpu_model->snapshot_state();
    };
    auto restore_model_state = [&](const std::vector<uint8_t> & state) {
        if (gpu_model) {
            gpu_model->import_session_state(state);
        } else {
            cpu_model->restore_state(state);
        }
    };
    auto save_active_session = [&]() {
        if (!active_state_valid || cached_session.empty() || cached_tokens.empty()) {
            return;
        }
        try {
            std::vector<uint8_t> state = snapshot_model();
            if (state.size() > max_session_bytes) {
                std::cerr << "ihengine serve: session " << cached_session
                          << " state exceeds --max-session-mb; not cached\n";
                return;
            }
            SessionSnapshot snapshot;
            snapshot.tokens = cached_tokens;
            snapshot.state = std::move(state);
            snapshot.last_used = ++session_clock;
            const std::string id = cached_session;
            session_snapshots[id] = snapshot;
            persist_session(id, snapshot);
            while (static_cast<int64_t>(session_snapshots.size()) > max_sessions) {
                auto oldest = session_snapshots.begin();
                for (auto it = session_snapshots.begin();
                     it != session_snapshots.end(); ++it) {
                    if (it->second.last_used < oldest->second.last_used) oldest = it;
                }
                session_snapshots.erase(oldest);
            }
        } catch (const std::exception & error) {
            std::cerr << "ihengine serve: session snapshot failed: " << error.what()
                      << "\n";
        }
    };
    if (!session_dir.empty()) {
        try {
            std::filesystem::create_directories(session_dir);
            for (const auto & entry : std::filesystem::directory_iterator(session_dir)) {
                if (!entry.is_regular_file() || entry.path().extension() != ".json") continue;
                std::ifstream input(entry.path(), std::ios::binary);
                if (!input) continue;
                input.seekg(0, std::ios::end);
                const std::streamsize meta_size = input.tellg();
                if (meta_size <= 0 || meta_size > 64 * 1024 * 1024) continue;
                input.seekg(0, std::ios::beg);
                std::string raw_meta(static_cast<size_t>(meta_size), '\0');
                input.read(raw_meta.data(), meta_size);
                std::vector<uint8_t> meta_bytes(raw_meta.begin(), raw_meta.end());
                if (is_encrypted_session_blob(meta_bytes)) {
                    if (session_key.empty()) {
                        std::cerr << "ihengine serve: encrypted session metadata ignored "
                                     "(set --session-key or IH_SESSION_KEY)\n";
                        continue;
                    }
                    meta_bytes = decrypt_session_blob(meta_bytes, session_key);
                } else if (!session_key.empty()) {
                    std::cerr << "ihengine serve: unencrypted session metadata ignored "
                                 "while --session-key is set\n";
                    continue;
                }
                try {
                    const Json meta = Json::parse(
                        std::string(meta_bytes.begin(), meta_bytes.end()));
                    const std::string id = meta.find("session_id") != nullptr &&
                                                   meta.find("session_id")->is_string()
                                               ? meta.find("session_id")->get<std::string>()
                                               : std::string();
                    if (id.empty()) continue;
                    // Snapshots are only valid for the same model layout.
                    const bool layout_matches =
                        json_int_or(meta, "context", -1) == context &&
                        (json_int_or(meta, "paged", 0) != 0) == paging.paged &&
                        json_int_or(meta, "block_size", -1) == paging.block_size &&
                        json_string_or(meta, "kv_type", "") == kv_dtype &&
                        json_string_or(meta, "backend", "") == backend;
                    if (!layout_matches) {
                        std::cerr << "ihengine serve: session snapshot for '" << id
                                  << "' was written with a different "
                                     "context/paged/kv-type/backend; ignored\n";
                        continue;
                    }
                    const std::filesystem::path state_path =
                        entry.path().parent_path() /
                        (session_file_key(id) + ".bin");
                    std::ifstream state_input(state_path, std::ios::binary);
                    if (!state_input) continue;
                    state_input.seekg(0, std::ios::end);
                    const std::streamsize size = state_input.tellg();
                    if (size <= 0 || static_cast<uint64_t>(size) > max_session_bytes) {
                        continue;
                    }
                    state_input.seekg(0, std::ios::beg);
                    std::vector<uint8_t> blob(static_cast<size_t>(size));
                    state_input.read(reinterpret_cast<char *>(blob.data()), size);
                    if (is_encrypted_session_blob(blob)) {
                        if (session_key.empty()) {
                            std::cerr << "ihengine serve: encrypted session snapshot ignored "
                                         "(set --session-key or IH_SESSION_KEY)\n";
                            continue;
                        }
                        blob = decrypt_session_blob(blob, session_key);
                        if (static_cast<uint64_t>(blob.size()) > max_session_bytes) {
                            continue;
                        }
                    } else if (!session_key.empty()) {
                        std::cerr << "ihengine serve: unencrypted session snapshot ignored "
                                     "while --session-key is set\n";
                        continue;
                    }
                    SessionSnapshot snapshot;
                    snapshot.state = std::move(blob);
                    if (const Json * tokens = meta.find("tokens");
                        tokens != nullptr && tokens->is_array()) {
                        for (const Json & token : tokens->array_items()) {
                            if (token.is_number()) {
                                snapshot.tokens.push_back(
                                    static_cast<int32_t>(token.as_int64()));
                            }
                        }
                    }
                    snapshot.last_used = ++session_clock;
                    session_snapshots[id] = std::move(snapshot);
                } catch (...) {
                    continue;
                }
            }
            while (static_cast<int64_t>(session_snapshots.size()) > max_sessions) {
                auto oldest = session_snapshots.begin();
                for (auto it = session_snapshots.begin();
                     it != session_snapshots.end(); ++it) {
                    if (it->second.last_used < oldest->second.last_used) oldest = it;
                }
                session_snapshots.erase(oldest);
            }
            std::cerr << "ihengine serve: loaded " << session_snapshots.size()
                      << " session snapshot(s) from " << session_dir << "\n";
        } catch (const std::exception & error) {
            std::cerr << "ihengine serve: cannot load sessions: " << error.what() << "\n";
        }
    }
    auto peer_closed = [](int fd) {
        if (fd < 0) return false;
        struct pollfd descriptor;
        descriptor.fd = fd;
        descriptor.events = POLLERR | POLLHUP;
#ifdef POLLRDHUP
        descriptor.events |= POLLRDHUP;
#endif
        descriptor.revents = 0;
        if (poll(&descriptor, 1, 0) <= 0) return false;
        int closed = POLLERR | POLLHUP;
#ifdef POLLRDHUP
        closed |= POLLRDHUP;
#endif
        return (descriptor.revents & closed) != 0;
    };
    auto run_generation = [&](const std::string & prompt_text, const SamplerParams & sampler,
                              int64_t max_tokens, const std::vector<std::string> & stop_strings,
                              std::shared_ptr<GrammarFilter> grammar,
                              const GenerationHooks & hooks, GenerationResult & result,
                              LogitsFilter extra_filter, StopCondition extra_stop,
                              const std::string & session_id, bool logprobs,
                              int64_t top_logprobs, bool explicit_session = false,
                              int priority = 0, int client_fd = -1) {
        std::vector<int32_t> prompt = bundle.tokenizer.encode(prompt_text, true, true);
        if (prompt.empty()) throw UsageError("prompt tokenization produced no tokens");
        if (static_cast<int64_t>(prompt.size()) >= context) {
            throw UnsupportedOperationError("prompt exceeds the context");
        }
        int64_t limit = std::min<int64_t>(max_tokens, max_tokens_cap);
        limit = std::min<int64_t>(limit, context - static_cast<int64_t>(prompt.size()));
        if (limit <= 0) throw UsageError("no room left for generated tokens");
        // The scheduler covers filters, grammars, tool masks, logprobs and
        // in-memory session prefixes. The serialized GenerationSession remains
        // for the CPU backend and for persisted session snapshots.
        if (batch_scheduler) {
            BatchScheduler::Request batch_request;
            batch_request.prompt = prompt;
            batch_request.max_new_tokens = limit;
            batch_request.sampler = sampler;
            batch_request.stop_ids = default_stop_ids;
            batch_request.stop_strings = stop_strings;
            batch_request.token_text = generation_config.token_text;
            batch_request.logprobs = logprobs;
            batch_request.top_logprobs = top_logprobs;
            batch_request.session_id = explicit_session ? session_id : std::string();
            batch_request.priority = priority;
            if (grammar || extra_filter) {
                batch_request.logits_filter =
                    [grammar, extra_filter](std::vector<float> & logits,
                                            const std::vector<int32_t> & generated) {
                        if (grammar) grammar->filter(logits, generated);
                        if (extra_filter) extra_filter(logits, generated);
                    };
            }
            if (grammar || extra_stop) {
                batch_request.stop_condition = [grammar, extra_stop](
                                                   const std::vector<int32_t> & generated) {
                    if (grammar) {
                        const std::string reason = grammar->stop_condition(generated);
                        if (!reason.empty()) return reason;
                    }
                    return extra_stop ? extra_stop(generated) : std::string();
                };
            }
            if (client_fd >= 0) {
                batch_request.cancel_check = [client_fd, peer_closed]() {
                    return peer_closed(client_fd);
                };
            }
            if (hooks.prefill_start) {
                hooks.prefill_start(static_cast<int64_t>(prompt.size()));
            }
            batch_scheduler->run(
                batch_request, result,
                [&](const std::string & text) {
                    if (hooks.text_delta) hooks.text_delta(text);
                },
                [&](int32_t token, int64_t position) {
                    if (hooks.token) hooks.token(token, position);
                });
            if (hooks.prefill_end) hooks.prefill_end(result.prefill_seconds);
            if (hooks.generation_end) {
                hooks.generation_end(
                    result.total_seconds,
                    static_cast<int64_t>(result.generated_tokens.size()),
                    result.stop_reason);
            }
            return;
        }
        std::lock_guard<std::mutex> lock(generation_mutex);
        size_t common = 0;
        if (cached_session != session_id) {
            save_active_session();
            const auto found = session_snapshots.find(session_id);
            if (found != session_snapshots.end()) {
                try {
                    restore_model_state(found->second.state);
                    cached_tokens = found->second.tokens;
                    cached_session = session_id;
                    active_state_valid = true;
                    found->second.last_used = ++session_clock;
                } catch (const std::exception & error) {
                    std::cerr << "ihengine serve: session restore failed: "
                              << error.what() << "\n";
                    reset_model();
                    cached_tokens.clear();
                    cached_session = session_id;
                    active_state_valid = false;
                }
            } else {
                reset_model();
                cached_tokens.clear();
                cached_session = session_id;
                active_state_valid = false;
            }
        }
        if (active_state_valid && !cached_tokens.empty()) {
            const size_t limit_common = std::min(prompt.size(), cached_tokens.size());
            while (common < limit_common && prompt[common] == cached_tokens[common]) {
                ++common;
            }
            if (common < cached_tokens.size()) {
                reset_model();
                cached_tokens.clear();
                common = 0;
                active_state_valid = false;
                session_snapshots.erase(session_id);
            }
        }
        if (!active_state_valid || cached_tokens.empty() || common >= prompt.size()) {
            reset_model();
            cached_tokens.clear();
            common = 0;
            active_state_valid = false;
        }
        last_cache_common = static_cast<int64_t>(common);
        session.reseed(sampler.seed);
        GenerationRequest request;
        request.prompt_tokens.assign(prompt.begin() + static_cast<std::ptrdiff_t>(common),
                                     prompt.end());
        request.start_position = static_cast<int64_t>(common);
        request.history_prefix.assign(prompt.begin(),
                                      prompt.begin() + static_cast<std::ptrdiff_t>(common));
        request.max_new_tokens = limit;
        request.stop_ids = default_stop_ids;
        request.stop_strings = stop_strings;
        request.sampler = sampler;
        request.hooks = hooks;
        request.logprobs = logprobs;
        request.top_logprobs = top_logprobs;
        if (grammar || extra_filter) {
            request.logits_filter = [grammar, extra_filter](
                                        std::vector<float> & logits,
                                        const std::vector<int32_t> & generated) {
                if (grammar) grammar->filter(logits, generated);
                if (extra_filter) extra_filter(logits, generated);
            };
        }
        if (grammar || extra_stop) {
            request.stop_condition = [grammar, extra_stop](
                                         const std::vector<int32_t> & generated) {
                if (grammar) {
                    const std::string reason = grammar->stop_condition(generated);
                    if (!reason.empty()) return reason;
                }
                return extra_stop ? extra_stop(generated) : std::string();
            };
        }
        result = session.generate(request);
        cached_tokens = prompt;
        cached_tokens.insert(cached_tokens.end(), result.generated_tokens.begin(),
                             result.generated_tokens.end());
        cached_session = session_id;
        active_state_valid = true;
        if (!session_dir.empty()) save_active_session();
    };

    auto tools_from_body = [&](const Json & body) {
        std::vector<Json> tools;
        const Json * value = body.find("tools");
        if (value == nullptr || !value->is_array()) return tools;
        for (const Json & item : value->array_items()) {
            if (item.is_object()) tools.push_back(item);
        }
        std::string choice = "auto";
        const Json * choice_value = body.find("tool_choice");
        std::string only;
        if (choice_value != nullptr) {
            if (choice_value->is_string()) {
                choice = choice_value->get<std::string>();
            } else if (choice_value->is_object()) {
                if (const Json * function = choice_value->find("function");
                    function != nullptr) {
                    only = json_string_or(*function, "name");
                    choice = "function";
                }
            }
        }
        if (choice == "none") return std::vector<Json>();
        if (choice == "function" && !only.empty()) {
            std::vector<Json> filtered;
            for (const Json & item : tools) {
                const Json * function = item.find("function");
                if (function != nullptr && json_string_or(*function, "name") == only) {
                    filtered.push_back(item);
                }
            }
            return filtered;
        }
        return tools;
    };

    auto grammar_from_body = [&](const Json & body,
                                 const GgufTokenizer & tokenizer) -> std::shared_ptr<GrammarFilter> {
        const Json * format = body.find("response_format");
        if (format == nullptr || !format->is_object()) return nullptr;
        const std::string type = json_string_or(*format, "type");
        Json schema;
        if (type == "json_schema") {
            const Json * json_schema = format->find("json_schema");
            if (json_schema == nullptr || !json_schema->is_object()) {
                throw UsageError("response_format.json_schema is required");
            }
            const Json * inner = json_schema->find("schema");
            if (inner == nullptr || !inner->is_object()) {
                throw UsageError("response_format.json_schema.schema is required");
            }
            schema = *inner;
        } else if (type == "json_object") {
            schema = Json::object();
            schema["type"] = "object";
            schema["additionalProperties"] = true;
        } else if (!type.empty() && type != "text") {
            throw UsageError("unsupported response_format type '" + type + "'");
        }
        if (schema.is_object()) {
            auto json_grammar = std::make_shared<JsonSchemaGrammar>(schema);
            auto accepts = [json_grammar](const std::string & text) {
                return json_grammar->accepts(text);
            };
            auto complete = [json_grammar](const std::string & text) {
                return json_grammar->complete(text);
            };
            return std::make_shared<GrammarFilter>(accepts, complete, tokenizer);
        }
        return nullptr;
    };

    auto parse_calls = [&](const std::string & text, const std::vector<Json> & tools,
                           bool parallel, std::string * cleaned = nullptr) {
        std::vector<ToolCall> calls;
        if (tools.empty()) return calls;
        std::string content;
        calls = parse_tool_calls(chat_template.family(), text, content);
        if (cleaned != nullptr) *cleaned = content;
        if (!parallel && calls.size() > 1) calls.resize(1);
        std::vector<ToolCall> allowed;
        for (const ToolCall & call : calls) {
            bool known = false;
            for (const Json & tool : tools) {
                const Json * function = tool.find("function");
                if (function != nullptr && json_string_or(*function, "name") == call.name) {
                    known = true;
                    break;
                }
            }
            if (known) allowed.push_back(call);
        }
        return allowed;
    };

    auto finish_reason = [](const GenerationResult & result, bool tool_calls) {
        if (tool_calls) return std::string("tool_calls");
        if (result.finish_reason == "length") return std::string("length");
        if (result.finish_reason == "content_filter") return std::string("content_filter");
        return std::string("stop");
    };

    auto usage_json = [](int64_t prompt_tokens, int64_t completion_tokens) {
        Json usage = Json::object();
        usage["prompt_tokens"] = prompt_tokens;
        usage["completion_tokens"] = completion_tokens;
        usage["total_tokens"] = prompt_tokens + completion_tokens;
        return usage;
    };

    HttpServerOptions server_options;
    server_options.host = host;
    server_options.port = static_cast<int>(port);
    server_options.max_body_bytes = static_cast<size_t>(max_body_mb) * 1024u * 1024u;
    server_options.max_connections = static_cast<int>(max_concurrent);
    server_options.cors_origin = cors_origin;
    server_options.api_key = api_key;
    HttpServer server(server_options);

    server.run([&](const HttpRequest & request, HttpResponseWriter & writer) {
        if (request.method == "GET" && request.path == "/health") {
            Json health = Json::object();
            health["status"] = "ok";
            health["model"] = model_id;
            health["backend"] = backend;
            health["batch_sequences"] = batch_sequences_effective;
            if (batch_scheduler) {
                const BatchScheduler::Stats stats = batch_scheduler->stats();
                Json batch = Json::object();
                batch["requests"] = static_cast<int64_t>(stats.requests);
                batch["decode_steps"] = static_cast<int64_t>(stats.decode_steps);
                batch["batched_tokens"] = static_cast<int64_t>(stats.batched_tokens);
                batch["max_batch"] = stats.max_batch;
                batch["prefix_hits"] = stats.prefix_hits;
                batch["prefix_tokens"] = stats.prefix_tokens;
                batch["pinned_sessions"] = stats.pinned_sessions;
                batch["cancelled"] = static_cast<int64_t>(stats.cancelled);
                health["batch"] = batch;
            }
            writer.send_json(200, health.dump(0));
            return;
        }
        if (request.method == "GET" &&
            (request.path == "/v1/models" || request.path == "/models")) {
            Json model = Json::object();
            model["id"] = model_id;
            model["object"] = "model";
            model["created"] = created;
            model["owned_by"] = "ihengine";
            Json data = Json::array();
            data.push_back(model);
            Json root = Json::object();
            root["object"] = "list";
            root["data"] = data;
            writer.send_json(200, root.dump(0));
            return;
        }
        if (request.method == "GET" &&
            (request.path == "/v1/models/" + model_id || request.path == "/models/" + model_id)) {
            Json model = Json::object();
            model["id"] = model_id;
            model["object"] = "model";
            model["created"] = created;
            model["owned_by"] = "ihengine";
            writer.send_json(200, model.dump(0));
            return;
        }
        if (request.method == "POST" &&
            (request.path == "/v1/embeddings" || request.path == "/embeddings")) {
            try {
                Json body = Json::parse(request.body);
                const Json * input = body.find("input");
                if (input == nullptr) throw UsageError("input is required");
                std::vector<std::vector<int32_t>> batches;
                if (input->is_string()) {
                    batches.push_back(bundle.tokenizer.encode(input->get<std::string>(),
                                                              true, true));
                } else if (input->is_array()) {
                    for (const Json & item : input->array_items()) {
                        if (item.is_string()) {
                            batches.push_back(bundle.tokenizer.encode(
                                item.get<std::string>(), true, true));
                        } else if (item.is_array()) {
                            std::vector<int32_t> ids;
                            for (const Json & id : item.array_items()) {
                                if (id.is_number()) {
                                    ids.push_back(static_cast<int32_t>(id.as_int64()));
                                }
                            }
                            batches.push_back(std::move(ids));
                        }
                    }
                }
                if (batches.empty()) throw UsageError("input must contain at least one string");
                if (batches.size() > 64) throw UsageError("at most 64 embeddings per request");
                int64_t dimensions = 0;
                if (const Json * value = body.find("dimensions");
                    value != nullptr && value->is_number()) {
                    dimensions = value->as_int64();
                }
                const int64_t n_embd = bundle.spec.embedding_length;
                if (dimensions < 0 || dimensions > n_embd) {
                    throw UsageError("dimensions must be between 0 and embedding_length");
                }
                std::vector<int32_t> special_ids;
                const TokenizerMetadata & tokenizer_meta = bundle.tokenizer.metadata();
                if (tokenizer_meta.bos_id) special_ids.push_back(*tokenizer_meta.bos_id);
                if (tokenizer_meta.eos_id) special_ids.push_back(*tokenizer_meta.eos_id);
                if (tokenizer_meta.unk_id) special_ids.push_back(*tokenizer_meta.unk_id);
                Json data = Json::array();
                int64_t prompt_tokens = 0;
                for (size_t index = 0; index < batches.size(); ++index) {
                    const std::vector<int32_t> & tokens = batches[index];
                    if (tokens.empty()) throw UsageError("empty embedding input");
                    prompt_tokens += static_cast<int64_t>(tokens.size());
                    std::vector<float> hidden;
                    {
                        std::lock_guard<std::mutex> lock(generation_mutex);
                        save_active_session();
                        reset_model();
                        cached_session.clear();
                        cached_tokens.clear();
                        active_state_valid = false;
                        hidden = gpu_model ? gpu_model->forward_embedding_hidden(tokens)
                                           : cpu_model->forward_embedding_hidden(tokens);
                    }
                    if (hidden.size() != tokens.size() * static_cast<size_t>(n_embd)) {
                        throw Error("embedding forward returned an unexpected shape",
                                    ExitCode::failure, "embeddings");
                    }
                    std::vector<float> pooled(static_cast<size_t>(n_embd), 0.0f);
                    int64_t counted = 0;
                    for (size_t token = 0; token < tokens.size(); ++token) {
                        bool special = false;
                        for (int32_t id : special_ids) {
                            if (tokens[token] == id) {
                                special = true;
                                break;
                            }
                        }
                        if (special) continue;
                        for (int64_t dim = 0; dim < n_embd; ++dim) {
                            pooled[static_cast<size_t>(dim)] +=
                                hidden[token * static_cast<size_t>(n_embd) +
                                       static_cast<size_t>(dim)];
                        }
                        ++counted;
                    }
                    if (counted == 0) {
                        counted = static_cast<int64_t>(tokens.size());
                        std::fill(pooled.begin(), pooled.end(), 0.0f);
                        for (size_t token = 0; token < tokens.size(); ++token) {
                            for (int64_t dim = 0; dim < n_embd; ++dim) {
                                pooled[static_cast<size_t>(dim)] +=
                                    hidden[token * static_cast<size_t>(n_embd) +
                                           static_cast<size_t>(dim)];
                            }
                        }
                    }
                    for (float & value : pooled) value /= static_cast<float>(counted);
                    if (dimensions > 0 && dimensions < n_embd) {
                        pooled.resize(static_cast<size_t>(dimensions));
                    }
                    double norm = 0.0;
                    for (float value : pooled) norm += static_cast<double>(value) * value;
                    const float scale = norm > 0.0 ? static_cast<float>(1.0 / std::sqrt(norm)) : 1.0f;
                    Json vector = Json::array();
                    for (float value : pooled) vector.push_back(Json(scale * value));
                    Json item = Json::object();
                    item["object"] = "embedding";
                    item["index"] = static_cast<int64_t>(index);
                    item["embedding"] = vector;
                    data.push_back(item);
                }
                Json root = Json::object();
                root["object"] = "list";
                root["data"] = data;
                root["model"] = model_id;
                Json usage = Json::object();
                usage["prompt_tokens"] = prompt_tokens;
                usage["total_tokens"] = prompt_tokens;
                root["usage"] = usage;
                writer.send_json(200, root.dump(0));
            } catch (const std::exception & error) {
                writer.send_json(400, json_error(error.what()));
            }
            return;
        }
        const bool chat_completions =
            request.path == "/v1/chat/completions" || request.path == "/chat/completions";
        const bool completions =
            request.path == "/v1/completions" || request.path == "/completions";
        if (request.method != "POST" || (!chat_completions && !completions)) {
            writer.send_json(404,
                             json_error("unknown endpoint " + request.path, "invalid_request_error",
                                        "", "not_found"));
            return;
        }
        Json body;
        try {
            body = Json::parse(request.body);
        } catch (const std::exception & error) {
            writer.send_json(400, json_error("invalid JSON: " + std::string(error.what())));
            return;
        }
        try {
            const SamplerParams sampler = parse_sampler(body);
            const int64_t max_tokens =
                json_int_or(body, "max_completion_tokens",
                            json_int_or(body, "max_tokens", 256));
            const std::vector<std::string> stop_strings = json_stop_strings(body);
            const auto tools = tools_from_body(body);
            const bool parallel_tool_calls =
                body.find("parallel_tool_calls") == nullptr ||
                body.find("parallel_tool_calls")->is_bool() == false ||
                body.find("parallel_tool_calls")->get<bool>();
            const auto grammar = grammar_from_body(body, bundle.tokenizer);
            std::vector<ToolSchema> tool_schemas;
            std::vector<std::string> tool_token_bytes;
            if (!tools.empty()) {
                for (const Json & tool : tools) {
                    const Json * function = tool.find("function");
                    if (function == nullptr) continue;
                    ToolSchema schema;
                    schema.name = json_string_or(*function, "name");
                    const Json * parameters = function->find("parameters");
                    schema.parameters = parameters != nullptr && parameters->is_object()
                                             ? *parameters
                                             : Json::object();
                    if (!schema.name.empty()) tool_schemas.push_back(std::move(schema));
                }
                tool_token_bytes.resize(static_cast<size_t>(bundle.spec.vocab_size));
                for (size_t id = 0; id < tool_token_bytes.size(); ++id) {
                    tool_token_bytes[id] =
                        bundle.tokenizer.token_bytes(static_cast<int32_t>(id));
                }
            }
            std::string tool_text;
            size_t tool_processed = 0;
            bool tool_json_mode = false;
            size_t tool_json_start = 0;
            auto refresh_tool_text = [&](const std::vector<int32_t> & generated) {
                for (; tool_processed < generated.size(); ++tool_processed) {
                    tool_text +=
                        bundle.tokenizer.token_text(generated[tool_processed], false);
                }
                if (tool_json_mode || tool_schemas.empty()) return;
                if (chat_template.family() == ChatFamily::chatml) {
                    const size_t marker = tool_text.find("<tool_call>");
                    if (marker != std::string::npos) {
                        tool_json_mode = true;
                        tool_json_start = marker + std::strlen("<tool_call>");
                    }
                } else {
                    const size_t marker = tool_text.find("<|python_tag|>");
                    if (marker != std::string::npos) {
                        tool_json_mode = true;
                        tool_json_start = marker + std::strlen("<|python_tag|>");
                    } else {
                        const size_t first = tool_text.find_first_not_of(" \n\r\t");
                        if (first != std::string::npos && tool_text[first] == '{') {
                            tool_json_mode = true;
                            tool_json_start = first;
                        }
                    }
                }
            };
            const bool stream = body.find("stream") != nullptr &&
                                body.find("stream")->is_bool() &&
                                body.find("stream")->get<bool>();
            std::string session_id = "default";
            bool explicit_session = false;
            if (const auto it = request.headers.find("x-session-id");
                it != request.headers.end()) {
                session_id = it->second;
                explicit_session = true;
            } else if (const Json * value = body.find("session_id");
                       value != nullptr && value->is_string()) {
                session_id = value->get<std::string>();
                explicit_session = true;
            } else {
                session_id = json_string_or(body, "user", "default");
            }
            int priority = 0;
            if (const auto it = request.headers.find("x-ih-priority");
                it != request.headers.end()) {
                try {
                    priority = std::stoi(it->second);
                } catch (...) {
                    priority = 0;
                }
            } else if (const Json * value = body.find("priority");
                       value != nullptr && value->is_number()) {
                priority = static_cast<int>(value->as_int64());
            }
            priority = std::max(0, std::min(3, priority));
            bool request_logprobs = false;
            int64_t top_logprobs = 0;
            if (const Json * value = body.find("logprobs"); value != nullptr) {
                if (value->is_bool()) {
                    request_logprobs = value->get<bool>();
                } else if (value->is_number()) {
                    request_logprobs = value->as_int64() > 0;
                    top_logprobs = value->as_int64();
                }
            }
            if (const Json * value = body.find("top_logprobs");
                value != nullptr && value->is_number()) {
                top_logprobs = std::max<int64_t>(0, value->as_int64());
                if (top_logprobs > 0) request_logprobs = true;
            }
            const int64_t samples = std::max<int64_t>(
                1, std::min<int64_t>(4, json_int_or(body, "n", 1)));
            if (stream && samples > 1) {
                throw UsageError("streaming supports n=1");
            }
            const std::string effort = json_string_or(body, "reasoning_effort", "");
            LogitsFilter tool_filter;
            StopCondition tool_stop;
            if (!tool_schemas.empty() && !grammar) {
                tool_filter = [&](std::vector<float> & logits,
                                  const std::vector<int32_t> & generated) {
                    refresh_tool_text(generated);
                    if (!tool_json_mode) return;
                    const std::string prefix = tool_text.substr(tool_json_start);
                    std::vector<float> masked = logits;
                    int64_t allowed = 0;
                    for (int64_t id = 0;
                         id < static_cast<int64_t>(tool_token_bytes.size()); ++id) {
                        const std::string & piece = tool_token_bytes[static_cast<size_t>(id)];
                        if (piece.empty()) {
                            masked[static_cast<size_t>(id)] = -INFINITY;
                            continue;
                        }
                        bool complete = false;
                        size_t end = 0;
                        if (tool_prefix_status(prefix + piece, tool_schemas, complete, end)) {
                            ++allowed;
                        } else {
                            masked[static_cast<size_t>(id)] = -INFINITY;
                        }
                    }
                    if (allowed > 0) logits = std::move(masked);
                };
                tool_stop = [&](const std::vector<int32_t> & generated) {
                    refresh_tool_text(generated);
                    if (!tool_json_mode) return std::string();
                    const std::string prefix = tool_text.substr(tool_json_start);
                    bool complete = false;
                    size_t end = 0;
                    return tool_prefix_status(prefix, tool_schemas, complete, end) && complete
                               ? std::string("tool_calls")
                               : std::string();
                };
            }
            struct ReasoningBudgetState {
                size_t processed = 0;
                bool inside = false;
                int64_t tokens = 0;
            };
            auto budget_state = std::make_shared<ReasoningBudgetState>();
            LogitsFilter budget_filter;
            int64_t reasoning_budget = -1;
            if (effort == "none") reasoning_budget = 0;
            else if (effort == "low") reasoning_budget = 64;
            else if (effort == "medium") reasoning_budget = 256;
            else if (effort == "high") reasoning_budget = 1024;
            const std::vector<int32_t> closing_think =
                bundle.tokenizer.encode("</think>", false, true);
            if (reasoning_budget >= 0 && closing_think.size() == 1) {
                const int32_t closing = closing_think.front();
                const GgufTokenizer * tokenizer_ptr = &bundle.tokenizer;
                budget_filter = [budget_state, closing, tokenizer_ptr, reasoning_budget](
                                    std::vector<float> & logits,
                                    const std::vector<int32_t> & generated) {
                    for (; budget_state->processed < generated.size();
                         ++budget_state->processed) {
                        const std::string piece = tokenizer_ptr->token_text(
                            generated[budget_state->processed], false);
                        if (!budget_state->inside) {
                            if (piece.find("<think>") != std::string::npos) {
                                budget_state->inside = true;
                            }
                        } else if (piece.find("</think>") != std::string::npos) {
                            budget_state->inside = false;
                        } else {
                            ++budget_state->tokens;
                        }
                    }
                    if (!budget_state->inside) return;
                    if (budget_state->tokens < reasoning_budget) return;
                    for (size_t id = 0; id < logits.size(); ++id) {
                        logits[id] = -INFINITY;
                    }
                    if (closing >= 0 && closing < static_cast<int32_t>(logits.size())) {
                        logits[static_cast<size_t>(closing)] = 0.0f;
                    }
                };
            }
            LogitsFilter effective_filter = tool_filter;
            if (budget_filter) {
                effective_filter = [tool_filter, budget_filter](
                                       std::vector<float> & logits,
                                       const std::vector<int32_t> & generated) {
                    if (tool_filter) tool_filter(logits, generated);
                    budget_filter(logits, generated);
                };
            }
            std::vector<std::string> prompts;
            if (chat_completions) {
                const Json * messages_value = body.find("messages");
                if (messages_value == nullptr || !messages_value->is_array()) {
                    throw UsageError("messages must be an array");
                }
                std::vector<ChatMessage> messages;
                for (const Json & item : messages_value->array_items()) {
                    messages.push_back(chat_from_openai(item));
                }
                if (!effort.empty() && effort != "medium" && effort != "default") {
                    ChatMessage hint;
                    hint.role = "system";
                    hint.content = "Reasoning effort: " + effort + ".";
                    if (effort == "none" || effort == "low") {
                        hint.content += " Keep internal reasoning brief.";
                    } else if (effort == "high") {
                        hint.content += " Think thoroughly before answering.";
                    }
                    messages.insert(messages.begin(), std::move(hint));
                }
                prompts.push_back(chat_template.render(messages, true, tools));
            } else {
                const Json * prompt = body.find("prompt");
                if (prompt == nullptr) throw UsageError("prompt is required");
                if (prompt->is_string()) {
                    prompts.push_back(prompt->get<std::string>());
                } else if (prompt->is_array()) {
                    for (const Json & item : prompt->array_items()) {
                        if (item.is_string()) prompts.push_back(item.get<std::string>());
                    }
                }
                if (prompts.empty()) throw UsageError("prompt must be a string or string array");
                if (stream && prompts.size() != 1) {
                    throw UsageError("streaming completions support one prompt");
                }
            }
            if (stream) {
                const std::string id =
                    (chat_completions ? "chatcmpl-" : "cmpl-") +
                    std::to_string(call_counter++);
                writer.begin_sse();
                if (chat_completions) {
                    Json delta = Json::object();
                    delta["role"] = "assistant";
                    delta["content"] = "";
                    Json chunk = Json::object();
                    chunk["id"] = id;
                    chunk["object"] = "chat.completion.chunk";
                    chunk["created"] = created;
                    chunk["model"] = model_id;
                    Json choice = Json::object();
                    choice["index"] = 0;
                    choice["delta"] = delta;
                    choice["finish_reason"] = Json(nullptr);
                    Json choices = Json::array();
                    choices.push_back(choice);
                    chunk["choices"] = choices;
                    writer.sse(chunk.dump(0));
                } else {
                    Json chunk = Json::object();
                    chunk["id"] = id;
                    chunk["object"] = "text_completion";
                    chunk["created"] = created;
                    chunk["model"] = model_id;
                    Json choice = Json::object();
                    choice["index"] = 0;
                    choice["text"] = "";
                    choice["finish_reason"] = Json(nullptr);
                    Json choices = Json::array();
                    choices.push_back(choice);
                    chunk["choices"] = choices;
                    writer.sse(chunk.dump(0));
                }
                std::string streamed_visible;
                ReasoningChunker chunker;
                GenerationHooks hooks;
                hooks.text_delta = [&](const std::string & text) {
                    chunker.feed(text, [&](const std::string & slice, bool reasoning) {
                        if (slice.empty()) return;
                        if (!reasoning) streamed_visible += slice;
                        if (chat_completions) {
                            Json delta = Json::object();
                            delta[reasoning ? "reasoning_content" : "content"] = slice;
                            Json chunk = Json::object();
                            chunk["id"] = id;
                            chunk["object"] = "chat.completion.chunk";
                            chunk["created"] = created;
                            chunk["model"] = model_id;
                            Json choice = Json::object();
                            choice["index"] = 0;
                            choice["delta"] = delta;
                            choice["finish_reason"] = Json(nullptr);
                            Json choices = Json::array();
                            choices.push_back(choice);
                            chunk["choices"] = choices;
                            writer.sse(chunk.dump(0));
                        } else {
                            Json chunk = Json::object();
                            chunk["id"] = id;
                            chunk["object"] = "text_completion";
                            chunk["created"] = created;
                            chunk["model"] = model_id;
                            Json choice = Json::object();
                            choice["index"] = 0;
                            choice["text"] = slice;
                            choice["finish_reason"] = Json(nullptr);
                            Json choices = Json::array();
                            choices.push_back(choice);
                            chunk["choices"] = choices;
                            writer.sse(chunk.dump(0));
                        }
                    });
                };
                GenerationResult result;
                run_generation(prompts[0], sampler, max_tokens, stop_strings, grammar, hooks,
                               result, effective_filter, tool_stop, session_id,
                               request_logprobs, top_logprobs, explicit_session, priority,
                               request.fd);
                chunker.finish([&](const std::string & slice, bool reasoning) {
                    if (slice.empty()) return;
                    if (!reasoning) streamed_visible += slice;
                    if (chat_completions) {
                        Json delta = Json::object();
                        delta[reasoning ? "reasoning_content" : "content"] = slice;
                        Json chunk = Json::object();
                        chunk["id"] = id;
                        chunk["object"] = "chat.completion.chunk";
                        chunk["created"] = created;
                        chunk["model"] = model_id;
                        Json choice = Json::object();
                        choice["index"] = 0;
                        choice["delta"] = delta;
                        choice["finish_reason"] = Json(nullptr);
                        Json choices = Json::array();
                        choices.push_back(choice);
                        chunk["choices"] = choices;
                        writer.sse(chunk.dump(0));
                    }
                });
                const std::string tool_source =
                    tool_text.empty() ? streamed_visible : tool_text;
                const auto calls = chat_completions ? parse_calls(tool_source, tools,
                                                                  parallel_tool_calls)
                                                   : std::vector<ToolCall>();
                if (!calls.empty()) {
                    uint64_t counter = call_counter.fetch_add(1);
                    Json delta = Json::object();
                    delta["tool_calls"] = tool_calls_json(calls, counter);
                    Json chunk = Json::object();
                    chunk["id"] = id;
                    chunk["object"] = "chat.completion.chunk";
                    chunk["created"] = created;
                    chunk["model"] = model_id;
                    Json choice = Json::object();
                    choice["index"] = 0;
                    choice["delta"] = delta;
                    choice["finish_reason"] = Json(nullptr);
                    Json choices = Json::array();
                    choices.push_back(choice);
                    chunk["choices"] = choices;
                    writer.sse(chunk.dump(0));
                }
                Json final_chunk = Json::object();
                final_chunk["id"] = id;
                final_chunk["object"] = chat_completions ? "chat.completion.chunk"
                                                         : "text_completion";
                final_chunk["created"] = created;
                final_chunk["model"] = model_id;
                Json final_choice = Json::object();
                final_choice["index"] = 0;
                if (chat_completions) {
                    final_choice["delta"] = Json::object();
                } else {
                    final_choice["text"] = "";
                }
                final_choice["finish_reason"] = finish_reason(result, !calls.empty());
                Json final_choices = Json::array();
                final_choices.push_back(final_choice);
                final_chunk["choices"] = final_choices;
                writer.sse(final_chunk.dump(0));
                bool include_usage = false;
                if (const Json * stream_options = body.find("stream_options");
                    stream_options != nullptr && stream_options->is_object()) {
                    const Json * usage = stream_options->find("include_usage");
                    include_usage = usage != nullptr && usage->is_bool() &&
                                    usage->get<bool>();
                }
                if (include_usage) {
                    Json usage_chunk = Json::object();
                    usage_chunk["id"] = id;
                    usage_chunk["object"] = chat_completions ? "chat.completion.chunk"
                                                             : "text_completion";
                    usage_chunk["created"] = created;
                    usage_chunk["model"] = model_id;
                    usage_chunk["choices"] = Json::array();
                    usage_chunk["usage"] = usage_json(
                        static_cast<int64_t>(result.prompt_tokens.size()),
                        static_cast<int64_t>(result.generated_tokens.size()));
                    writer.sse(usage_chunk.dump(0));
                }
                writer.sse("[DONE]");
                return;
            }

            Json all_choices = Json::array();
            int64_t prompt_total = 0;
            int64_t completion_total = 0;
            int64_t choice_index = 0;
            for (size_t prompt_index = 0; prompt_index < prompts.size(); ++prompt_index) {
                for (int64_t sample = 0; sample < samples; ++sample) {
                    GenerationResult result;
                    SamplerParams sample_sampler = sampler;
                    if (samples > 1) {
                        sample_sampler.seed = sampler.seed + static_cast<uint64_t>(sample);
                    }
                    run_generation(prompts[prompt_index], sample_sampler, max_tokens,
                                   stop_strings, grammar, GenerationHooks(), result,
                                   effective_filter, tool_stop, session_id,
                                   request_logprobs, top_logprobs, explicit_session,
                                   priority, request.fd);
                    prompt_total += static_cast<int64_t>(result.prompt_tokens.size());
                    completion_total += static_cast<int64_t>(result.generated_tokens.size());
                    std::string content = result.output_text;
                    std::string reasoning;
                    split_reasoning_text(result.output_text, content, reasoning);
                    std::vector<ToolCall> calls;
                    if (chat_completions) {
                        std::string tool_content;
                        calls = parse_calls(content, tools, parallel_tool_calls, &tool_content);
                        if (!calls.empty()) content = tool_content;
                    }
                    Json choice = Json::object();
                    choice["index"] = choice_index++;
                    if (chat_completions) {
                        Json message = Json::object();
                        message["role"] = "assistant";
                        message["content"] = content;
                        if (!reasoning.empty()) message["reasoning_content"] = reasoning;
                        if (!calls.empty()) {
                            uint64_t counter = call_counter.fetch_add(1);
                            message["tool_calls"] = tool_calls_json(calls, counter);
                        }
                        choice["message"] = message;
                        choice["finish_reason"] = finish_reason(result, !calls.empty());
                    } else {
                        choice["text"] = result.output_text;
                        choice["finish_reason"] = finish_reason(result, false);
                    }
                    Json logprobs_value = Json(nullptr);
                    if (request_logprobs) {
                        Json content_array = Json::array();
                        Json tokens_array = Json::array();
                        Json token_logprobs = Json::array();
                        Json top_array = Json::array();
                        Json offsets = Json::array();
                        int64_t offset = 0;
                        for (const StepResult & step : result.steps) {
                            const std::string piece =
                                bundle.tokenizer.token_text(step.token, false);
                            Json item = Json::object();
                            item["token"] = piece;
                            item["logprob"] = step.logprob;
                            item["bytes"] = Json::array();
                            Json top = Json::array();
                            for (const auto & entry : step.top_logprobs) {
                                Json alt = Json::object();
                                alt["token"] = bundle.tokenizer.token_text(entry.first, false);
                                alt["logprob"] = entry.second;
                                top.push_back(alt);
                            }
                            item["top_logprobs"] = top;
                            content_array.push_back(item);
                            tokens_array.push_back(piece);
                            token_logprobs.push_back(step.logprob);
                            top_array.push_back(top);
                            offsets.push_back(offset);
                            offset += static_cast<int64_t>(piece.size());
                        }
                        Json root = Json::object();
                        if (chat_completions) {
                            root["content"] = content_array;
                        } else {
                            root["tokens"] = tokens_array;
                            root["token_logprobs"] = token_logprobs;
                            root["top_logprobs"] = top_array;
                            root["text_offset"] = offsets;
                        }
                        logprobs_value = root;
                    }
                    choice["logprobs"] = logprobs_value;
                    all_choices.push_back(choice);
                }
            }
            Json root = Json::object();
            root["id"] = (chat_completions ? "chatcmpl-" : "cmpl-") +
                         std::to_string(call_counter++);
            root["object"] = chat_completions ? "chat.completion" : "text_completion";
            root["created"] = created;
            root["model"] = model_id;
            root["choices"] = all_choices;
            root["usage"] = usage_json(prompt_total, completion_total);
            writer.set_header("X-IH-Session", session_id);
            writer.set_header("X-IH-Prefix-Tokens", std::to_string(last_cache_common));
            writer.send_json(200, root.dump(0));
        } catch (const UsageError & error) {
            writer.send_json(400, json_error(error.what()));
        } catch (const UnsupportedOperationError & error) {
            writer.send_json(400, json_error(error.what(), "invalid_request_error", "",
                                             "unsupported"));
        } catch (const std::exception & error) {
            writer.send_json(500, json_error(error.what(), "server_error", "",
                                             "internal_error"));
        }
    });
    return static_cast<int>(ExitCode::ok);
}

int run_cli(int argc, char ** argv) {
    if (argc < 2) {
        print_help();
        return static_cast<int>(ExitCode::ok);
    }
    const std::string command = argv[1];
    if (command == "version" || command == "--version" || command == "-v") {
        std::cout << "ihengine " << kVersion << " (C++17)\n";
        return static_cast<int>(ExitCode::ok);
    }
    if (command == "help" || command == "--help" || command == "-h") {
        if (command == "help" && argc >= 3) {
            print_command_help(argv[2]);
        } else {
            print_help();
        }
        return static_cast<int>(ExitCode::ok);
    }

    // `ihengine <comando> --help` and `-h` always describe that command.
    for (int index = 2; index < argc; ++index) {
        if (std::strcmp(argv[index], "--help") == 0 || std::strcmp(argv[index], "-h") == 0) {
            print_command_help(command);
            return static_cast<int>(ExitCode::ok);
        }
    }

    const std::set<std::string> model_options = {"model", "sha256"};
    const std::set<std::string> model_flags = {"no-hash"};
    const std::set<std::string> output_options = {"output"};
    const std::set<std::string> output_flags = {"json"};

    auto merged = [](std::set<std::string> base, const std::set<std::string> & extra) {
        base.insert(extra.begin(), extra.end());
        return base;
    };

    if (command == "download") {
        const auto args = parse_args(
            argc, argv, 2,
            {"repo", "file", "revision", "url", "output-dir", "name", "sha256"},
            {"list", "force", "no-verify", "quiet", "json", "print-path", "help"});
        return cmd_download(args);
    }
    if (command == "inspect") {
        const auto args = parse_args(argc, argv, 2,
                                     merged(model_options, output_options),
                                     merged(merged(model_flags, output_flags),
                                            {"no-tensors", "no-metadata-preview", "help"}));
        if (args.flag("help")) { print_help(); return 0; }
        return cmd_inspect(argc, argv, args);
    }
    if (command == "validate") {
        const auto args = parse_args(argc, argv, 2, merged(model_options, output_options),
                                     merged(model_flags, output_flags));
        if (args.flag("help")) { print_help(); return 0; }
        return cmd_validate(argc, argv, args);
    }
    if (command == "tokenize") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options), {"prompt", "prompt-file"}),
            merged(merged(model_flags, output_flags),
                   {"corpus", "ids", "decode", "no-bos", "no-parse-special", "skip-special"}));
        return cmd_tokenize(argc, argv, args);
    }
    if (command == "compare-tokenizer") {
        const auto args = parse_args(
            argc, argv, 2, merged(merged(model_options, output_options), {"llama-tokenize"}),
            merged(merged(model_flags, output_flags),
                   {"no-bos", "no-parse-special"}));
        return cmd_compare_tokenizer(argc, argv, args);
    }
    if (command == "gpu") {
        const auto args = parse_args(argc, argv, 2, merged(output_options, {"platform", "device"}),
                                     output_flags);
        return cmd_gpu(argc, argv, args);
    }
    if (command == "bandwidth") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"size-mb", "workgroup", "repeat", "device"}),
            merged(model_flags, output_flags));
        return cmd_bandwidth(argc, argv, args);
    }
    if (command == "kernels") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(output_options, {"model", "sha256", "device", "repeat"}),
            output_flags);
        return cmd_kernels(argc, argv, args);
    }
    if (command == "plan") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"backend", "context", "batch", "ubatch", "prompt-tokens", "generation",
                    "kv-dtype", "kv-type", "kv-block-size", "kv-sinks", "kv-recent",
                    "device", "gpu-layers", "stream-layers"}),
            merged(merged(model_flags, output_flags), {"no-swa-kv", "no-flash-attn", "kv-paged"}));
        return cmd_plan(argc, argv, args);
    }
    if (command == "matvec") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options), {"tensor", "rows", "repeat", "raw-output"}),
            merged(model_flags, output_flags));
        return cmd_matvec(argc, argv, args);
    }
    if (command == "serve") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"port", "host", "api-key", "cors-origin", "max-body-mb",
                    "max-concurrent", "batch-sequences", "max-tokens", "max-sessions",
                    "max-session-mb",
                    "session-dir", "session-key", "session-kdf-iterations",
                    "context", "backend", "device",
                    "kv-type", "decode-variant", "chat-template-dir", "model-id",
                    "stream-layers", "kv-block-size", "kv-sinks", "kv-recent"}),
            merged(merged(model_flags, output_flags),
                   {"cpu-quantized", "no-fusion", "no-small-opt", "fuse-kv",
                    "no-vec-decode", "moe-intel", "no-moe-t4", "moe-t8",
                    "no-swa-kv", "no-flash-attn", "kv-paged", "help"}));
        return cmd_serve(argc, argv, args);
    }
    if (command == "chat") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"prompt", "prompt-file", "backend", "context", "max-new-tokens",
                    "temperature", "top-p", "top-k", "min-p", "typical-p",
                    "repeat-penalty", "repeat-last-n", "presence-penalty",
                    "frequency-penalty", "logit-bias", "seed", "stop",
                    "top-logprobs", "json-schema", "grammar", "chat-template-dir",
                    "system", "dump-prompt", "device", "decode-variant", "kv-type",
                    "kv-block-size",
                    "kv-sinks", "kv-recent", "gpu-layers", "stream-layers"}),
            merged(merged(model_flags, output_flags),
                   {"show-prompt", "logprobs", "no-fusion", "no-small-opt", "fuse-kv",
                    "no-vec-decode", "moe-intel", "no-moe-t4", "moe-t8",
                    "cpu-quantized", "no-swa-kv", "no-flash-attn", "kv-paged"}));
        return cmd_chat(argc, argv, args);
    }
    if (command == "agent") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"prompt", "backend", "context", "max-new-tokens", "max-rounds",
                    "temperature", "top-p", "top-k", "min-p", "typical-p",
                    "repeat-penalty", "repeat-last-n", "presence-penalty",
                    "frequency-penalty", "logit-bias", "seed", "stop",
                    "top-logprobs", "chat-template-dir", "system", "tools",
                    "workspace", "device", "decode-variant", "dump-prompt",
                    "kv-type", "kv-block-size",
                    "kv-sinks", "kv-recent", "gpu-layers", "stream-layers",
                    "mcp-command", "mcp-http", "mcp-prefix", "mcp-header", "mcp-token",
                    "mcp-resource", "mcp-prompt", "mcp-timeout"}),
            merged(merged(model_flags, output_flags),
                   {"logprobs", "no-fusion", "no-small-opt", "fuse-kv",
                    "no-vec-decode", "moe-intel", "no-moe-t4", "moe-t8",
                    "no-json-tools", "allow-write", "allow-shell", "allow-net",
                    "yes", "cpu-quantized", "no-swa-kv", "no-flash-attn",
                    "kv-paged"}));
        return cmd_agent(argc, argv, args);
    }
    if (command == "mcp") {
        const auto args = parse_args(
            argc, argv, 2,
            {"command", "http", "prefix", "header", "token", "timeout", "call",
             "args", "read-resource", "get-prompt"},
            {"json", "list-resources", "list-prompts", "help"});
        if (args.flag("help")) {
            std::cout << "ihengine mcp --command \"CMD\" [--prefix NAME] "
                         "[--call NAME --args JSON] [--json]\n";
            return 0;
        }
        return cmd_mcp(args);
    }
    if (command == "run") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"prompt", "prompt-file", "backend", "context", "max-new-tokens",
                    "temperature", "top-p", "top-k", "min-p", "typical-p",
                    "repeat-penalty", "repeat-last-n", "presence-penalty",
                    "frequency-penalty", "logit-bias", "seed", "stop",
                    "top-logprobs", "json-schema", "grammar", "stop-token",
                    "trace-output", "logits-output", "logits-row-output", "hidden-dump",
                    "device", "decode-variant", "kv-type", "kv-block-size",
                    "kv-sinks", "kv-recent", "gpu-layers", "stream-layers"}),
            merged(merged(model_flags, output_flags), {"logprobs", "stop-eos", "no-bos", "no-fusion", "no-small-opt", "fuse-kv", "last-logits", "full-logits", "gpu-greedy", "no-vec-decode", "moe-intel", "no-moe-t4", "moe-t8", "cpu-quantized", "no-swa-kv", "no-flash-attn", "kv-paged"}));
        return cmd_run(argc, argv, args);
    }
    if (command == "perplexity") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"corpus", "context", "chunks", "reference-ppl", "max-ppl-increase-percent",
                    "backend", "device", "decode-variant", "kv-type", "kv-block-size",
                    "kv-sinks", "kv-recent", "gpu-layers", "stream-layers"}),
            merged(merged(model_flags, output_flags), {"no-bos", "no-fusion", "no-small-opt", "fuse-kv", "no-vec-decode", "moe-intel", "no-moe-t4", "moe-t8", "cpu-quantized", "no-swa-kv", "no-flash-attn", "kv-paged"}));
        return cmd_perplexity(argc, argv, args);
    }
    if (command == "compare-logits") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"prompt", "prompt-file", "reference", "context", "steps", "top-k",
                    "backend", "device", "variant", "hidden-dump", "decode-variant",
                    "kv-type", "kv-block-size", "kv-sinks", "kv-recent", "min-top1", "max-abs", "max-kl"}),
            merged(merged(model_flags, output_flags), {"skip-bos", "no-fusion", "no-small-opt", "fuse-kv", "no-vec-decode", "moe-intel", "no-moe-t4", "moe-t8", "cpu-quantized", "no-swa-kv", "no-flash-attn", "kv-paged"}));
        return cmd_compare_logits(argc, argv, args);
    }
    if (command == "trace") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"prompt", "prompt-file", "backend", "context", "max-new-tokens", "device",
                    "trace-output", "variant", "decode-variant"}),
            merged(merged(model_flags, output_flags), {"no-fusion", "no-small-opt", "fuse-kv", "last-logits", "gpu-greedy", "no-vec-decode", "moe-intel", "no-moe-t4", "moe-t8"}));
        return cmd_trace(argc, argv, args);
    }
    if (command == "batch-probe") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options), {"tensor", "tokens", "repeat"}),
            merged(model_flags, output_flags));
        return cmd_batch_probe(argc, argv, args);
    }
    if (command == "batch-run") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"prompt", "prompt-file", "backend", "sequences", "max-new-tokens",
                    "context", "device", "kv-type", "decode-variant"}),
            merged(merged(model_flags, output_flags), {"profile-kernels"}));
        return cmd_batch_run(argc, argv, args);
    }
    if (command == "bench") {
        const auto args = parse_args(
            argc, argv, 2,
            merged(merged(model_options, output_options),
                   {"prompt", "prompt-file", "backend", "context", "pp", "tg", "repeat",
                    "device", "variant", "sustain-seconds", "thermal-abort-c",
                    "thermal-cooldown-c", "thermal-cooldown-timeout-s", "decode-variant",
                    "kv-type", "kv-block-size", "kv-sinks", "kv-recent", "gpu-layers", "stream-layers"}),
            merged(merged(model_flags, output_flags), {"no-fusion", "no-small-opt", "fuse-kv", "last-logits", "full-logits", "gpu-greedy", "no-vec-decode", "moe-intel", "no-moe-t4", "moe-t8", "cpu-quantized", "no-swa-kv", "no-flash-attn", "kv-paged"}));
        return cmd_bench(argc, argv, args);
    }
    throw UsageError("unknown command '" + command + "'; run `ihengine help`");
}

} // namespace ih
