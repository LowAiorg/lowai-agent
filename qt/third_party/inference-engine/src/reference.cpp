#include "reference.hpp"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <regex>
#include <sys/wait.h>
#include <unistd.h>

#include "errors.hpp"
#include "util.hpp"

namespace ih {
namespace {

std::optional<std::vector<int32_t>> parse_int_array(const std::string & text, size_t begin,
                                                    size_t end) {
    std::vector<int32_t> values;
    size_t position = begin;
    while (position < end) {
        while (position < end &&
               !(std::isdigit(static_cast<unsigned char>(text[position])) || text[position] == '-')) {
            ++position;
        }
        if (position >= end) {
            break;
        }
        size_t start = position;
        if (text[position] == '-') {
            ++position;
        }
        while (position < end && std::isdigit(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
        int64_t value = 0;
        if (!parse_i64(text.substr(start, position - start), value)) {
            break;
        }
        values.push_back(static_cast<int32_t>(value));
    }
    return values;
}

std::optional<std::vector<int32_t>> parse_named_array(const std::string & json,
                                                      const std::string & key) {
    const std::string needle = "\"" + key + "\"";
    size_t position = json.find(needle);
    if (position == std::string::npos) {
        return std::nullopt;
    }
    position = json.find('[', position + needle.size());
    if (position == std::string::npos) {
        return std::nullopt;
    }
    const size_t end = json.find(']', position);
    if (end == std::string::npos) {
        return std::nullopt;
    }
    return parse_int_array(json, position + 1, end);
}

} // namespace

ProcessOutput run_process(const std::vector<std::string> & argv, const std::string & input) {
    if (argv.empty()) {
        throw Error("run_process needs a command", ExitCode::failure, "process");
    }
    int stdin_pipe[2];
    int stdout_pipe[2];
    int stderr_pipe[2];
    if (pipe(stdin_pipe) != 0 || pipe(stdout_pipe) != 0 || pipe(stderr_pipe) != 0) {
        throw Error("pipe() failed", ExitCode::failure, "process");
    }
    const pid_t pid = fork();
    if (pid < 0) {
        throw Error("fork() failed", ExitCode::failure, "process");
    }
    if (pid == 0) {
        dup2(stdin_pipe[0], STDIN_FILENO);
        dup2(stdout_pipe[1], STDOUT_FILENO);
        dup2(stderr_pipe[1], STDERR_FILENO);
        close(stdin_pipe[0]);
        close(stdin_pipe[1]);
        close(stdout_pipe[0]);
        close(stdout_pipe[1]);
        close(stderr_pipe[0]);
        close(stderr_pipe[1]);
        std::vector<char *> arguments;
        arguments.reserve(argv.size() + 1);
        for (const auto & value : argv) {
            arguments.push_back(const_cast<char *>(value.c_str()));
        }
        arguments.push_back(nullptr);
        execvp(arguments[0], arguments.data());
        std::fprintf(stderr, "execvp %s failed: %s\n", arguments[0], std::strerror(errno));
        _exit(127);
    }
    close(stdin_pipe[0]);
    close(stdout_pipe[1]);
    close(stderr_pipe[1]);

    size_t written = 0;
    while (written < input.size()) {
        const ssize_t count = write(stdin_pipe[1], input.data() + written, input.size() - written);
        if (count <= 0) {
            break;
        }
        written += static_cast<size_t>(count);
    }
    close(stdin_pipe[1]);

    ProcessOutput output;
    char buffer[4096];
    while (true) {
        const ssize_t count = read(stdout_pipe[0], buffer, sizeof(buffer));
        if (count <= 0) break;
        output.standard_output.append(buffer, static_cast<size_t>(count));
    }
    while (true) {
        const ssize_t count = read(stderr_pipe[0], buffer, sizeof(buffer));
        if (count <= 0) break;
        output.standard_error.append(buffer, static_cast<size_t>(count));
    }
    close(stdout_pipe[0]);
    close(stderr_pipe[0]);

    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
        throw Error("waitpid failed", ExitCode::failure, "process");
    }
    if (WIFEXITED(status)) {
        output.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        output.exit_code = 128 + WTERMSIG(status);
    }
    return output;
}

std::string find_llama_tokenize(const std::optional<std::string> & explicit_path) {
    std::vector<std::string> candidates;
    if (explicit_path) {
        candidates.push_back(home_expand(*explicit_path));
    }
    if (const char * environment = std::getenv("LLAMA_TOKENIZE")) {
        candidates.push_back(environment);
    }
    const char * path = std::getenv("PATH");
    if (path != nullptr) {
        for (const auto & directory : split(path, ':')) {
            const std::string candidate = directory + "/llama-tokenize";
            if (file_exists(candidate) && access(candidate.c_str(), X_OK) == 0) {
                candidates.push_back(candidate);
            }
        }
    }
    // Laboratory layout: <repo>/workspace/builds/*/*/bin/llama-tokenize.
    // Probe relative to the usual working directories as well as an explicit
    // IH_WORKSPACE override, so the gate is not tied to one cwd.
    std::vector<std::string> workspace_roots;
    if (const char * environment = std::getenv("IH_WORKSPACE")) {
        workspace_roots.push_back(environment);
    }
    workspace_roots.insert(workspace_roots.end(),
                           {"../workspace", "workspace", "../../workspace"});
    std::error_code error;
    for (const auto & workspace : workspace_roots) {
        const std::string builds = workspace + "/builds";
        if (!is_directory(builds)) {
            continue;
        }
        for (const auto & build : std::filesystem::directory_iterator(builds, error)) {
            if (!build.is_directory()) continue;
            for (const auto & profile : std::filesystem::directory_iterator(build.path(), error)) {
                const std::string candidate = (profile.path() / "bin" / "llama-tokenize").string();
                if (file_exists(candidate)) {
                    candidates.push_back(candidate);
                }
            }
        }
    }
    for (const auto & candidate : candidates) {
        if (file_exists(candidate) && access(candidate.c_str(), X_OK) == 0) {
            return candidate;
        }
    }
    throw DeviceUnavailableError(
        "llama-tokenize was not found; pass --llama-tokenize PATH or set LLAMA_TOKENIZE");
}

std::optional<std::vector<int32_t>> parse_token_ids_line(const std::string & output) {
    const auto lines = split(output, '\n');
    for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
        std::string line = *it;
        while (!line.empty() && std::isspace(static_cast<unsigned char>(line.front()))) {
            line.erase(line.begin());
        }
        while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) {
            line.pop_back();
        }
        if (line.size() >= 2 && line.front() == '[' && line.back() == ']') {
            return parse_int_array(line, 1, line.size() - 1);
        }
    }
    return std::nullopt;
}

ReferenceLogits read_reference_logits(const std::string & prefix) {
    std::string logits_path = prefix;
    if (!ends_with(logits_path, ".logits.bin")) {
        logits_path += ".logits.bin";
    }
    std::ifstream in(logits_path, std::ios::binary);
    if (!in) {
        throw ModelFormatError("cannot open reference logits: " + logits_path);
    }
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "_IHLOG1_", 8) != 0) {
        throw ModelFormatError("not a reference logits file: " + logits_path);
    }
    int32_t vocab = 0;
    int32_t rows = 0;
    in.read(reinterpret_cast<char *>(&vocab), sizeof(vocab));
    in.read(reinterpret_cast<char *>(&rows), sizeof(rows));
    if (!in || vocab <= 0 || rows < 0) {
        throw ModelFormatError("invalid reference logits header");
    }
    ReferenceLogits reference;
    reference.vocab_size = vocab;
    reference.row_count = rows;
    reference.rows.resize(static_cast<size_t>(vocab) * static_cast<size_t>(rows));
    in.read(reinterpret_cast<char *>(reference.rows.data()),
            static_cast<std::streamsize>(reference.rows.size() * sizeof(float)));
    if (!in) {
        throw ModelFormatError("truncated reference logits: " + logits_path);
    }
    std::string metadata_path = prefix;
    if (ends_with(metadata_path, ".logits.bin")) {
        metadata_path = metadata_path.substr(0, metadata_path.size() - 11);
    }
    metadata_path += ".json";
    if (file_exists(metadata_path)) {
        const std::string text = read_file_text(metadata_path);
        reference.prompt_token_ids = parse_named_array(text, "prompt_token_ids");
        reference.generated_token_ids = parse_named_array(text, "generated_token_ids");
    }
    return reference;
}

Json RowMetrics::describe(int64_t top_k) const {
    Json out = Json::object();
    out["row"] = row;
    out["reference_top1"] = reference_top1;
    out["engine_top1"] = engine_top1;
    out["top1_match"] = top1_match;
    out["top" + std::to_string(top_k) + "_overlap"] = topk_overlap;
    out["max_abs"] = max_abs;
    out["mean_abs"] = mean_abs;
    out["rmse"] = rmse;
    out["kl_reference_engine"] = kl_reference_engine;
    return out;
}

RowMetrics compare_rows(const float * reference, const float * engine, int64_t vocab, int64_t row,
                        int64_t top_k) {
    RowMetrics metrics;
    metrics.row = row;
    std::vector<int32_t> reference_indices(static_cast<size_t>(vocab));
    std::vector<int32_t> engine_indices(static_cast<size_t>(vocab));
    std::iota(reference_indices.begin(), reference_indices.end(), 0);
    std::iota(engine_indices.begin(), engine_indices.end(), 0);
    const size_t k = static_cast<size_t>(std::min<int64_t>(top_k, vocab));
    std::partial_sort(reference_indices.begin(),
                      reference_indices.begin() + static_cast<std::ptrdiff_t>(k),
                      reference_indices.end(),
                      [reference](int32_t left, int32_t right) {
                          return reference[left] > reference[right];
                      });
    std::partial_sort(engine_indices.begin(),
                      engine_indices.begin() + static_cast<std::ptrdiff_t>(k),
                      engine_indices.end(),
                      [engine](int32_t left, int32_t right) { return engine[left] > engine[right]; });
    metrics.reference_top1 = reference_indices[0];
    metrics.engine_top1 = engine_indices[0];
    metrics.top1_match = metrics.reference_top1 == metrics.engine_top1;
    std::vector<int32_t> reference_top(reference_indices.begin(), reference_indices.begin() + k);
    std::vector<int32_t> engine_top(engine_indices.begin(), engine_indices.begin() + k);
    std::sort(reference_top.begin(), reference_top.end());
    std::sort(engine_top.begin(), engine_top.end());
    std::vector<int32_t> intersection;
    std::set_intersection(reference_top.begin(), reference_top.end(), engine_top.begin(),
                          engine_top.end(), std::back_inserter(intersection));
    metrics.topk_overlap = static_cast<int64_t>(intersection.size());

    double maximum_reference = reference[0];
    double maximum_engine = engine[0];
    for (int64_t index = 0; index < vocab; ++index) {
        metrics.max_abs = std::max(metrics.max_abs,
                                   std::fabs(static_cast<double>(reference[index]) - engine[index]));
        metrics.mean_abs += std::fabs(static_cast<double>(reference[index]) - engine[index]);
        maximum_reference = std::max(maximum_reference, static_cast<double>(reference[index]));
        maximum_engine = std::max(maximum_engine, static_cast<double>(engine[index]));
    }
    metrics.mean_abs /= static_cast<double>(vocab);
    double kl = 0.0;
    double sum_reference = 0.0;
    double sum_engine = 0.0;
    for (int64_t index = 0; index < vocab; ++index) {
        sum_reference += std::exp(static_cast<double>(reference[index]) - maximum_reference);
        sum_engine += std::exp(static_cast<double>(engine[index]) - maximum_engine);
    }
    const double log_reference = std::log(sum_reference);
    const double log_engine = std::log(sum_engine);
    for (int64_t index = 0; index < vocab; ++index) {
        const double reference_log_prob =
            static_cast<double>(reference[index]) - maximum_reference - log_reference;
        const double engine_log_prob =
            static_cast<double>(engine[index]) - maximum_engine - log_engine;
        kl += std::exp(reference_log_prob) * (reference_log_prob - engine_log_prob);
        metrics.rmse += std::pow(static_cast<double>(reference[index]) - engine[index], 2.0);
    }
    metrics.rmse = std::sqrt(metrics.rmse / static_cast<double>(vocab));
    metrics.kl_reference_engine = kl;
    return metrics;
}

Json logits_comparison_json(const std::string & model_path,
                            const std::optional<std::string> & model_sha256,
                            const std::string & backend, const std::string & device,
                            const ReferenceLogits & reference,
                            const std::vector<float> & engine_rows, int64_t engine_row_count,
                            int64_t top_k, double top1_min, double max_abs_limit,
                            double mean_kl_limit) {
    const int64_t count = std::min<int64_t>(reference.row_count, engine_row_count);
    std::vector<RowMetrics> rows;
    double sum_kl = 0.0;
    double max_abs = 0.0;
    int64_t matches = 0;
    for (int64_t row = 0; row < count; ++row) {
        const float * reference_row = reference.rows.data() + row * reference.vocab_size;
        const float * engine_row = engine_rows.data() + row * reference.vocab_size;
        RowMetrics metrics = compare_rows(reference_row, engine_row, reference.vocab_size, row,
                                          top_k);
        sum_kl += metrics.kl_reference_engine;
        max_abs = std::max(max_abs, metrics.max_abs);
        matches += metrics.top1_match ? 1 : 0;
        rows.push_back(metrics);
    }
    const double top1_rate =
        count > 0 ? static_cast<double>(matches) / static_cast<double>(count) : 0.0;
    const double mean_kl = count > 0 ? sum_kl / static_cast<double>(count) : 1e30;
    const bool passed = top1_rate >= top1_min && max_abs <= max_abs_limit &&
                        mean_kl <= mean_kl_limit;

    Json out = Json::object();
    out["schema_version"] = "intelhd-engine-evidence/1";
    out["kind"] = "logits_comparison";
    out["created_at"] = utc_now_iso();
    out["status"] = passed ? "pass" : "fail";
    Json backend_json = Json::object();
    backend_json["name"] = backend;
    backend_json["device"] = device;
    out["backend"] = backend_json;
    out["model_path"] = model_path;
    out["model_sha256"] = model_sha256 ? Json(*model_sha256) : Json(nullptr);
    out["rows_compared"] = count;
    out["top1_rate"] = top1_rate;
    out["max_abs"] = max_abs;
    out["mean_kl"] = mean_kl;
    Json thresholds = Json::object();
    thresholds["top1_rate_min"] = top1_min;
    thresholds["max_abs_max"] = max_abs_limit;
    thresholds["mean_kl_max"] = mean_kl_limit;
    out["thresholds"] = thresholds;
    Json rows_json = Json::array();
    for (const auto & row : rows) {
        rows_json.push_back(row.describe(top_k));
    }
    out["rows"] = rows_json;
    return out;
}

} // namespace ih
