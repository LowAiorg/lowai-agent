#include "agent_tools.hpp"

#include <fcntl.h>
#include <fnmatch.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <iostream>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace ih {
namespace {

constexpr int64_t kMaxReadBytes = 256 * 1024;
constexpr int64_t kMaxShellOutput = 32 * 1024;
constexpr int64_t kMaxGrepResults = 200;
constexpr int64_t kMaxGrepFileBytes = 1024 * 1024;

std::string workspace_path(const std::filesystem::path & workspace, const std::string & relative,
                           bool for_write = false) {
    const std::filesystem::path base = std::filesystem::weakly_canonical(workspace);
    std::filesystem::path target = std::filesystem::weakly_canonical(base / relative);
    if (for_write) {
        // weakly_canonical does not resolve the final component's parents if they
        // do not exist yet; resolve the parent instead.
        const std::filesystem::path parent =
            std::filesystem::weakly_canonical(target.parent_path().empty() ? base
                                                                           : target.parent_path());
        target = parent / target.filename();
    }
    const std::string base_text = base.string();
    const std::string target_text = target.string();
    if (target_text != base_text &&
        target_text.rfind(base_text + std::filesystem::path::preferred_separator, 0) != 0) {
        throw std::runtime_error("path escapes the workspace: " + relative +
                                 " (use a relative path such as \".\" or \"subdir/file.txt\")");
    }
    return target_text;
}

std::string read_text_file(const std::filesystem::path & path, size_t max_bytes) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot read " + path.string());
    }
    std::string content(max_bytes, '\0');
    input.read(&content[0], static_cast<std::streamsize>(content.size()));
    content.resize(static_cast<size_t>(input.gcount()));
    return content;
}

std::vector<std::string> split_lines(const std::string & text) {
    std::vector<std::string> lines;
    std::string current;
    for (char c : text) {
        if (c == '\n') {
            lines.push_back(current);
            current.clear();
        } else if (c != '\r') {
            current.push_back(c);
        }
    }
    lines.push_back(current);
    return lines;
}

struct ProcessResult {
    int exit_code = -1;
    bool timed_out = false;
    bool truncated = false;
    std::string output;
};

ProcessResult run_process(const std::vector<std::string> & argv,
                          const std::filesystem::path & directory, int64_t timeout_seconds,
                          size_t output_cap) {
    int fds[2];
    if (pipe(fds) != 0) {
        throw std::runtime_error("cannot create a pipe");
    }
    const pid_t pid = fork();
    if (pid < 0) {
        close(fds[0]);
        close(fds[1]);
        throw std::runtime_error("cannot fork");
    }
    if (pid == 0) {
        setsid();
        if (dup2(fds[1], STDOUT_FILENO) < 0 || dup2(fds[1], STDERR_FILENO) < 0) {
            _exit(126);
        }
        close(fds[0]);
        close(fds[1]);
        if (!directory.empty() && chdir(directory.c_str()) != 0) {
            _exit(126);
        }
        std::vector<char *> args;
        args.reserve(argv.size() + 1);
        for (const auto & argument : argv) {
            args.push_back(const_cast<char *>(argument.c_str()));
        }
        args.push_back(nullptr);
        execvp(args[0], args.data());
        _exit(127);
    }
    close(fds[1]);
    const int flags = fcntl(fds[0], F_GETFL, 0);
    fcntl(fds[0], F_SETFL, flags | O_NONBLOCK);

    ProcessResult result;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(std::max<int64_t>(1, timeout_seconds));
    bool eof = false;
    while (!eof) {
        char buffer[4096];
        const ssize_t count = read(fds[0], buffer, sizeof(buffer));
        if (count > 0) {
            const size_t room = result.output.size() < output_cap
                                    ? output_cap - result.output.size()
                                    : 0;
            const size_t copy = std::min(static_cast<size_t>(count), room);
            result.output.append(buffer, copy);
            if (copy < static_cast<size_t>(count)) {
                result.truncated = true;
            }
            continue;
        }
        if (count == 0) {
            eof = true;
            break;
        }
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            eof = true;
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            result.timed_out = true;
            kill(-pid, SIGKILL);
            kill(pid, SIGKILL);
            break;
        }
        pollfd entry{fds[0], POLLIN, 0};
        poll(&entry, 1, 20);
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status)) {
        result.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        result.exit_code = 128 + WTERMSIG(status);
    }
    return result;
}

Json run_git(const ToolContext & context, const std::vector<std::string> & arguments) {
    std::vector<std::string> argv = {"git", "-C", context.workspace.string()};
    for (const auto & argument : arguments) {
        argv.push_back(argument);
    }
    const ProcessResult result = run_process(argv, context.workspace, 30, kMaxShellOutput);
    Json out = Json::object();
    out["exit_code"] = result.exit_code;
    out["output"] = result.output;
    out["truncated"] = result.truncated;
    return out;
}

bool skip_directory(const std::string & name) {
    if (name == ".git" || name == "node_modules" || name == ".venv" || name == "__pycache__" ||
        name == ".cache" || name == "dist") {
        return true;
    }
    return name.rfind("build", 0) == 0;
}

Json grep_tool(const ToolContext & context, const Json & arguments) {
    const auto text_argument = [&](const char * key) -> std::string {
        const Json * value = arguments.find(key);
        return value && value->is_string() ? value->get<std::string>() : std::string();
    };
    const std::string pattern = text_argument("pattern");
    if (pattern.empty()) {
        throw std::runtime_error("grep requires 'pattern'");
    }
    const std::string relative = text_argument("path").empty() ? "." : text_argument("path");
    const std::string glob = text_argument("glob");
    int64_t limit = 50;
    if (const Json * value = arguments.find("max_results"); value && value->is_number()) {
        limit = value->get<int64_t>();
    }
    limit = std::max<int64_t>(1, std::min<int64_t>(limit, kMaxGrepResults));
    int64_t context_lines = 0;
    if (const Json * value = arguments.find("context"); value && value->is_number()) {
        context_lines = value->get<int64_t>();
    }
    context_lines = std::max<int64_t>(0, std::min<int64_t>(context_lines, 5));
    const auto root = std::filesystem::weakly_canonical(
        std::filesystem::path(workspace_path(context.workspace, relative)));
    std::regex expression;
    try {
        expression = std::regex(pattern, std::regex::ECMAScript);
    } catch (const std::regex_error & error) {
        throw std::runtime_error(std::string("invalid regex: ") + error.what());
    }
    Json matches = Json::array();
    std::error_code error;
    if (!std::filesystem::exists(root, error)) {
        throw std::runtime_error("path not found: " + relative);
    }
    auto inspect = [&](const std::filesystem::path & file) {
        if (static_cast<int64_t>(matches.array_items().size()) >= limit) return;
        if (!std::filesystem::is_regular_file(file, error)) return;
        const auto size = std::filesystem::file_size(file, error);
        if (error || size > static_cast<uint64_t>(kMaxGrepFileBytes)) return;
        if (!glob.empty() && fnmatch(glob.c_str(), file.filename().c_str(), 0) != 0) return;
        const std::string content = read_text_file(file, static_cast<size_t>(size));
        if (content.find('\0') != std::string::npos) return;
        const std::vector<std::string> lines = split_lines(content);
        for (size_t index = 0; index < lines.size(); ++index) {
            if (static_cast<int64_t>(matches.array_items().size()) >= limit) break;
            if (!std::regex_search(lines[index], expression)) continue;
            Json entry = Json::object();
            entry["path"] = std::filesystem::relative(file, context.workspace, error).string();
            entry["line"] = static_cast<int64_t>(index + 1);
            entry["text"] = lines[index].substr(0, 240);
            if (context_lines > 0) {
                Json before = Json::array();
                for (int64_t back = std::max<int64_t>(0, static_cast<int64_t>(index) - context_lines);
                     back < static_cast<int64_t>(index); ++back) {
                    before.push_back(Json(lines[static_cast<size_t>(back)].substr(0, 240)));
                }
                Json after = Json::array();
                for (int64_t forward = static_cast<int64_t>(index) + 1;
                     forward <= static_cast<int64_t>(index) + context_lines &&
                     forward < static_cast<int64_t>(lines.size());
                     ++forward) {
                    after.push_back(Json(lines[static_cast<size_t>(forward)].substr(0, 240)));
                }
                entry["before"] = before;
                entry["after"] = after;
            }
            matches.push_back(entry);
        }
    };
    if (std::filesystem::is_directory(root, error)) {
        for (auto it = std::filesystem::recursive_directory_iterator(
                 root, std::filesystem::directory_options::skip_permission_denied, error);
             it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
            if (error) {
                error.clear();
                continue;
            }
            if (it->is_directory(error) && skip_directory(it->path().filename().string())) {
                it.disable_recursion_pending();
                continue;
            }
            inspect(it->path());
            if (static_cast<int64_t>(matches.array_items().size()) >= limit) break;
        }
    } else {
        inspect(root);
    }
    return matches;
}

Json execute_shell(const ToolContext & context, const Json & arguments) {
    const Json * command_value = arguments.find("command");
    if (!command_value || !command_value->is_string()) {
        throw std::runtime_error("run_shell requires 'command'");
    }
    const std::string command = command_value->get<std::string>();
    int64_t timeout = context.shell_timeout_s;
    if (const Json * value = arguments.find("timeout_s"); value && value->is_number()) {
        timeout = value->get<int64_t>();
    }
    timeout = std::max<int64_t>(1, std::min<int64_t>(timeout, 300));
    if (!context.assume_yes) {
        std::cerr << "run_shell: " << command << "  [y/N] " << std::flush;
        std::string answer;
        if (!std::getline(std::cin, answer)) {
            return Json::parse(R"({"error":"shell command rejected"})");
        }
        std::transform(answer.begin(), answer.end(), answer.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (!(answer == "y" || answer == "yes" || answer == "s" || answer == "si" ||
              answer == "sí")) {
            return Json::parse(R"({"error":"shell command rejected by the user"})");
        }
    }
    const ProcessResult result =
        run_process({"/bin/sh", "-c", command}, context.workspace, timeout, kMaxShellOutput);
    Json out = Json::object();
    out["command"] = command;
    out["exit_code"] = result.exit_code;
    out["output"] = result.output;
    out["timed_out"] = result.timed_out;
    out["truncated"] = result.truncated;
    return out;
}

std::string glob_to_regex(const std::string & pattern) {
    std::string out = "^";
    size_t position = 0;
    while (position < pattern.size()) {
        const char c = pattern[position];
        if (c == '*') {
            if (position + 1 < pattern.size() && pattern[position + 1] == '*') {
                if (position + 2 < pattern.size() && pattern[position + 2] == '/') {
                    out += "(?:.*/)?";
                    position += 3;
                } else {
                    out += ".*";
                    position += 2;
                }
            } else {
                out += "[^/]*";
                ++position;
            }
            continue;
        }
        if (c == '?') {
            out += "[^/]";
            ++position;
            continue;
        }
        if (std::strchr(".^$+|()[]{}", c) != nullptr) {
            out += '\\';
        }
        out += c;
        ++position;
    }
    out += "$";
    return out;
}

void walk_files(const std::filesystem::path & root,
                const std::function<void(const std::filesystem::path &)> & visit) {
    std::error_code error;
    if (std::filesystem::is_regular_file(root, error)) {
        visit(root);
        return;
    }
    for (auto it = std::filesystem::recursive_directory_iterator(
             root, std::filesystem::directory_options::skip_permission_denied, error);
         it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
        if (error) {
            error.clear();
            continue;
        }
        if (it->is_directory(error) && skip_directory(it->path().filename().string())) {
            it.disable_recursion_pending();
            continue;
        }
        if (it->is_regular_file(error)) {
            visit(it->path());
        }
    }
}

std::string lower_ascii(const std::string & text) {
    std::string out = text;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

void decode_entities(std::string & text) {
    struct Entity {
        const char * from;
        const char * to;
    };
    static const Entity entities[] = {
        {"&nbsp;", " "}, {"&amp;", "&"}, {"&lt;", "<"},  {"&gt;", ">"},
        {"&quot;", "\""}, {"&#39;", "'"}, {"&apos;", "'"},
    };
    for (const auto & entity : entities) {
        size_t position = 0;
        while ((position = text.find(entity.from, position)) != std::string::npos) {
            text.replace(position, std::strlen(entity.from), entity.to);
            position += std::strlen(entity.to);
        }
    }
}

std::string detect_runner(const std::filesystem::path & workspace, bool tests) {
    std::error_code error;
    const std::vector<std::string> build_dirs = {"build-release", "build", "build-opencl",
                                                 "build-native"};
    if (tests) {
        for (const auto & dir : build_dirs) {
            if (std::filesystem::exists(workspace / dir / "CTestTestfile.cmake", error)) {
                return "ctest --test-dir " + dir + " --output-on-failure";
            }
        }
        if (std::filesystem::exists(workspace / "pytest.ini", error) ||
            std::filesystem::exists(workspace / "pyproject.toml", error) ||
            std::filesystem::exists(workspace / "tests", error)) {
            return "python3 -m pytest -q";
        }
        if (std::filesystem::exists(workspace / "package.json", error)) {
            return "npm test --silent";
        }
        if (std::filesystem::exists(workspace / "Cargo.toml", error)) {
            return "cargo test -q";
        }
    } else {
        for (const auto & dir : build_dirs) {
            if (std::filesystem::exists(workspace / dir / "build.ninja", error)) {
                return "ninja -C " + dir;
            }
        }
        if (std::filesystem::exists(workspace / "CMakeCache.txt", error)) {
            return "cmake --build .";
        }
        if (std::filesystem::exists(workspace / "Cargo.toml", error)) {
            return "cargo build";
        }
        if (std::filesystem::exists(workspace / "package.json", error)) {
            return "npm run build --silent";
        }
        if (std::filesystem::exists(workspace / "Makefile", error)) {
            return "make -k";
        }
    }
    return std::string();
}

Json run_structured(const ToolContext & context, const Json & arguments, bool tests) {
    if (!context.allow_shell) {
        throw std::runtime_error(std::string(tests ? "run_tests" : "run_build") +
                                 " requires --allow-shell");
    }
    const Json * command_value = arguments.find("command");
    std::string command;
    if (command_value && command_value->is_string() && !command_value->get<std::string>().empty()) {
        command = command_value->get<std::string>();
    } else {
        command = detect_runner(context.workspace, tests);
        if (command.empty()) {
            throw std::runtime_error(
                std::string("cannot detect a ") + (tests ? "test" : "build") +
                " runner; pass 'command' explicitly");
        }
    }
    int64_t timeout = tests ? 300 : 600;
    if (const Json * value = arguments.find("timeout_s"); value && value->is_number()) {
        timeout = value->get<int64_t>();
    }
    timeout = std::max<int64_t>(1, std::min<int64_t>(timeout, 900));
    const ProcessResult result =
        run_process({"/bin/sh", "-c", command}, context.workspace, timeout, 32 * 1024);
    Json out = Json::object();
    out["command"] = command;
    out["exit_code"] = result.exit_code;
    out["success"] = result.exit_code == 0 && !result.timed_out;
    out["timed_out"] = result.timed_out;
    Json highlights = Json::array();
    for (const auto & line : split_lines(result.output)) {
        if (static_cast<int64_t>(highlights.array_items().size()) >= 12) break;
        const std::string lower = lower_ascii(line);
        const bool interesting =
            lower.find("error") != std::string::npos ||
            lower.find("fail") != std::string::npos ||
            lower.find("passed") != std::string::npos ||
            lower.find("ok") != std::string::npos ||
            lower.find("warning") != std::string::npos;
        if (interesting) {
            highlights.push_back(Json(line.substr(0, 240)));
        }
    }
    out[tests ? "summary" : "diagnostics"] = highlights;
    out["output"] = result.output;
    out["truncated"] = result.truncated;
    return out;
}

Json glob_tool(const ToolContext & context, const Json & arguments) {
    const auto text_argument = [&](const char * key) -> std::string {
        const Json * value = arguments.find(key);
        return value && value->is_string() ? value->get<std::string>() : std::string();
    };
    const std::string pattern = text_argument("pattern");
    if (pattern.empty()) {
        throw std::runtime_error("glob requires 'pattern'");
    }
    const std::string relative = text_argument("path").empty() ? "." : text_argument("path");
    int64_t limit = 100;
    if (const Json * value = arguments.find("max_results"); value && value->is_number()) {
        limit = value->get<int64_t>();
    }
    limit = std::max<int64_t>(1, std::min<int64_t>(limit, 500));
    const std::string root = workspace_path(context.workspace, relative);
    std::regex expression;
    try {
        expression = std::regex(glob_to_regex(pattern), std::regex::ECMAScript);
    } catch (const std::regex_error & error) {
        throw std::runtime_error(std::string("invalid pattern: ") + error.what());
    }
    std::vector<std::string> found;
    walk_files(root, [&](const std::filesystem::path & file) {
        if (static_cast<int64_t>(found.size()) >= limit) return;
        std::error_code error;
        const std::string rel = std::filesystem::relative(file, context.workspace, error).string();
        if (error) return;
        if (std::regex_match(rel, expression)) {
            found.push_back(rel);
        }
    });
    std::sort(found.begin(), found.end());
    Json matches = Json::array();
    for (const auto & entry : found) {
        matches.push_back(Json(entry));
    }
    return matches;
}

Json tree_tool(const ToolContext & context, const Json & arguments) {
    const auto text_argument = [&](const char * key) -> std::string {
        const Json * value = arguments.find(key);
        return value && value->is_string() ? value->get<std::string>() : std::string();
    };
    const std::string relative = text_argument("path").empty() ? "." : text_argument("path");
    int64_t depth = 2;
    int64_t limit = 200;
    if (const Json * value = arguments.find("depth"); value && value->is_number()) {
        depth = value->get<int64_t>();
    }
    if (const Json * value = arguments.find("max_entries"); value && value->is_number()) {
        limit = value->get<int64_t>();
    }
    depth = std::max<int64_t>(1, std::min<int64_t>(depth, 8));
    limit = std::max<int64_t>(1, std::min<int64_t>(limit, 1000));
    const auto root = std::filesystem::weakly_canonical(workspace_path(context.workspace, relative));
    std::error_code error;
    if (!std::filesystem::is_directory(root, error)) {
        throw std::runtime_error("tree requires a directory: " + relative);
    }
    std::vector<std::pair<int, std::string>> entries;
    for (auto it = std::filesystem::recursive_directory_iterator(
             root, std::filesystem::directory_options::skip_permission_denied, error);
         it != std::filesystem::recursive_directory_iterator(); it.increment(error)) {
        if (error) {
            error.clear();
            continue;
        }
        const int entry_depth = static_cast<int>(it.depth()) + 1;
        if (it->is_directory(error) && skip_directory(it->path().filename().string())) {
            it.disable_recursion_pending();
            continue;
        }
        std::string rel = std::filesystem::relative(it->path(), context.workspace, error).string();
        if (error) continue;
        if (it->is_directory(error)) {
            rel += "/";
        }
        entries.emplace_back(entry_depth, rel);
        if (static_cast<int64_t>(entries.size()) >= limit) break;
        if (entry_depth >= depth && it->is_directory(error)) {
            it.disable_recursion_pending();
        }
    }
    std::sort(entries.begin(), entries.end(), [](const auto & a, const auto & b) {
        if (a.first != b.first) return a.first < b.first;
        return a.second < b.second;
    });
    Json out = Json::array();
    for (const auto & entry : entries) {
        out.push_back(Json(entry.second));
    }
    return out;
}

Json file_info_tool(const ToolContext & context, const Json & arguments) {
    const Json * path = arguments.find("path");
    if (!path || !path->is_string()) {
        throw std::runtime_error("file_info requires 'path'");
    }
    const std::string relative = path->get<std::string>();
    const std::string absolute = workspace_path(context.workspace, relative);
    std::error_code error;
    const auto status = std::filesystem::status(absolute, error);
    if (error || !std::filesystem::exists(status)) {
        throw std::runtime_error("file not found: " + relative);
    }
    Json out = Json::object();
    out["path"] = relative;
    out["type"] = std::filesystem::is_directory(status) ? "dir" : "file";
    if (std::filesystem::is_regular_file(status)) {
        const auto size = std::filesystem::file_size(absolute, error);
        out["bytes"] = static_cast<int64_t>(error ? 0 : size);
        const auto modified = std::filesystem::last_write_time(absolute, error);
        if (!error) {
            const auto system_time =
                std::chrono::time_point_cast<std::chrono::system_clock::duration>(
                    modified - std::filesystem::file_time_type::clock::now() +
                    std::chrono::system_clock::now());
            const std::time_t stamp = std::chrono::system_clock::to_time_t(system_time);
            std::tm local{};
            localtime_r(&stamp, &local);
            char buffer[32];
            std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", &local);
            out["modified"] = std::string(buffer);
        }
        if (size < 8 * 1024 * 1024) {
            const std::string content = read_text_file(absolute, static_cast<size_t>(size));
            if (content.find('\0') == std::string::npos) {
                out["lines"] = static_cast<int64_t>(split_lines(content).size());
            }
        }
    }
    return out;
}

std::vector<Json> outline_symbols(const std::string & path, const std::string & content) {
    std::string extension = std::filesystem::path(path).extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::vector<std::pair<std::string, std::string>> patterns;  // regex, kind
    if (extension == ".py") {
        patterns.emplace_back(R"(^\s*(?:def|class)\s+([A-Za-z_]\w*))", "def");
    } else if (extension == ".c" || extension == ".h" || extension == ".cc" ||
               extension == ".cpp" || extension == ".cxx" || extension == ".hpp" ||
               extension == ".hh") {
        patterns.emplace_back(R"(^\s*(?:class|struct|enum(?:\s+class)?)\s+([A-Za-z_]\w*))",
                              "type");
        patterns.emplace_back(R"(^[A-Za-z_][A-Za-z0-9_:<>,*&\s]*\s+([A-Za-z_]\w*)\s*\([^;]*$)",
                              "function");
    } else if (extension == ".js" || extension == ".mjs" || extension == ".ts" ||
               extension == ".tsx" || extension == ".jsx") {
        patterns.emplace_back(
            R"(^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+([A-Za-z_$][\w$]*))", "def");
        patterns.emplace_back(R"(^\s*(?:export\s+)?const\s+([A-Za-z_$][\w$]*)\s*=)", "const");
    } else if (extension == ".rs") {
        patterns.emplace_back(R"(^\s*(?:pub\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl|mod)\s+([A-Za-z_]\w*))",
                              "def");
    } else if (extension == ".go") {
        patterns.emplace_back(R"(^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*))", "func");
        patterns.emplace_back(R"(^\s*type\s+([A-Za-z_]\w*))", "type");
    } else if (extension == ".md") {
        patterns.emplace_back(R"(^(#{1,6})\s+(.+))", "heading");
    } else {
        patterns.emplace_back(
            R"(^\s*(?:def|class|function|func|fn|struct|enum|impl|interface|trait)\s+([A-Za-z_$][\w$]*))",
            "def");
    }
    std::vector<std::regex> compiled;
    compiled.reserve(patterns.size());
    for (const auto & pattern : patterns) {
        compiled.emplace_back(pattern.first, std::regex::ECMAScript);
    }
    std::vector<Json> symbols;
    const std::vector<std::string> lines = split_lines(content);
    for (size_t index = 0; index < lines.size(); ++index) {
        for (size_t pattern = 0; pattern < compiled.size(); ++pattern) {
            std::smatch match;
            if (!std::regex_search(lines[index], match, compiled[pattern])) continue;
            Json symbol = Json::object();
            symbol["line"] = static_cast<int64_t>(index + 1);
            symbol["kind"] = patterns[pattern].second;
            symbol["name"] = match.size() > 1 ? match[1].str() : std::string();
            symbol["text"] = lines[index].substr(0, 200);
            symbols.push_back(symbol);
            break;
        }
    }
    return symbols;
}

Json read_files_tool(const ToolContext & context, const Json & arguments) {
    const Json * paths = arguments.find("paths");
    if (!paths || !paths->is_array() || paths->array_items().empty()) {
        throw std::runtime_error("read_files requires a non-empty 'paths' array");
    }
    if (paths->array_items().size() > 20) {
        throw std::runtime_error("read_files accepts at most 20 files");
    }
    Json out = Json::array();
    for (const Json & entry : paths->array_items()) {
        if (!entry.is_string()) {
            throw std::runtime_error("read_files paths must be strings");
        }
        const std::string relative = entry.get<std::string>();
        const std::string content =
            read_text_file(workspace_path(context.workspace, relative), 64 * 1024);
        const std::vector<std::string> lines = split_lines(content);
        Json file = Json::object();
        file["path"] = relative;
        file["content"] = content;
        file["total_lines"] = static_cast<int64_t>(lines.size());
        file["truncated"] = content.size() >= 64 * 1024;
        out.push_back(file);
    }
    return out;
}

Json write_files_tool(const ToolContext & context, const Json & arguments) {
    const Json * files = arguments.find("files");
    if (!files || !files->is_array() || files->array_items().empty()) {
        throw std::runtime_error("write_files requires a non-empty 'files' array");
    }
    struct Pending {
        std::string path;
        std::string content;
    };
    std::vector<Pending> pending;
    for (const Json & entry : files->array_items()) {
        if (!entry.is_object()) {
            throw std::runtime_error("write_files entries must be objects");
        }
        const Json * path = entry.find("path");
        const Json * content = entry.find("content");
        if (!path || !path->is_string() || !content || !content->is_string()) {
            throw std::runtime_error("write_files entries need string 'path' and 'content'");
        }
        Pending item;
        item.path = workspace_path(context.workspace, path->get<std::string>(), true);
        item.content = content->get<std::string>();
        pending.push_back(std::move(item));
    }
    int64_t bytes = 0;
    for (const auto & item : pending) {
        std::filesystem::create_directories(std::filesystem::path(item.path).parent_path());
        std::ofstream output(item.path, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot write " + item.path);
        output.write(item.content.data(), static_cast<std::streamsize>(item.content.size()));
        bytes += static_cast<int64_t>(item.content.size());
    }
    Json out = Json::object();
    out["files"] = static_cast<int64_t>(pending.size());
    out["bytes"] = bytes;
    return out;
}

Json apply_patch_tool(const ToolContext & context, const Json & arguments) {
    const Json * edits = arguments.find("edits");
    if (!edits || !edits->is_array() || edits->array_items().empty()) {
        throw std::runtime_error("apply_patch requires a non-empty 'edits' array");
    }
    if (edits->array_items().size() > 100) {
        throw std::runtime_error("apply_patch accepts at most 100 edits");
    }
    std::map<std::string, std::string> contents;
    std::vector<std::string> order;
    for (const Json & edit : edits->array_items()) {
        if (!edit.is_object()) {
            throw std::runtime_error("apply_patch edits must be objects");
        }
        const Json * path = edit.find("path");
        const Json * old_string = edit.find("old_string");
        const Json * new_string = edit.find("new_string");
        if (!path || !path->is_string() || !old_string || !old_string->is_string() ||
            !new_string || !new_string->is_string()) {
            throw std::runtime_error(
                "apply_patch edits need 'path', 'old_string' and 'new_string' strings");
        }
        const std::string relative = path->get<std::string>();
        auto found = contents.find(relative);
        if (found == contents.end()) {
            const std::string absolute = workspace_path(context.workspace, relative);
            found = contents.emplace(relative, read_text_file(absolute, 4 * 1024 * 1024)).first;
            order.push_back(relative);
        }
        std::string & text = found->second;
        const std::string & from = old_string->get<std::string>();
        const std::string & to = new_string->get<std::string>();
        if (from.empty()) {
            throw std::runtime_error("apply_patch 'old_string' must not be empty in " + relative);
        }
        size_t count = 0;
        for (size_t position = text.find(from); position != std::string::npos;
             position = text.find(from, position + from.size())) {
            ++count;
            if (count > 1000) break;
        }
        if (count == 0) {
            throw std::runtime_error("old_string not found in " + relative +
                                     "; no changes were written");
        }
        const Json * replace_all_value = edit.find("replace_all");
        const bool replace_all =
            replace_all_value && replace_all_value->is_bool() && replace_all_value->get<bool>();
        if (count > 1 && !replace_all) {
            throw std::runtime_error("old_string is not unique in " + relative + " (" +
                                     std::to_string(count) +
                                     " matches); add context or set replace_all; no changes "
                                     "were written");
        }
        if (replace_all) {
            size_t position = 0;
            while ((position = text.find(from, position)) != std::string::npos) {
                text.replace(position, from.size(), to);
                position += to.size();
            }
        } else {
            const size_t position = text.find(from);
            text.replace(position, from.size(), to);
        }
    }
    // Phase 2: write everything only after all edits validated.
    for (const auto & relative : order) {
        const std::string absolute = workspace_path(context.workspace, relative, true);
        std::filesystem::create_directories(std::filesystem::path(absolute).parent_path());
        std::ofstream output(absolute, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot write " + relative);
        const std::string & text = contents[relative];
        output.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    Json out = Json::object();
    out["edits"] = static_cast<int64_t>(edits->array_items().size());
    Json files = Json::array();
    for (const auto & relative : order) files.push_back(Json(relative));
    out["files"] = files;
    return out;
}

Json fetch_url_tool(const ToolContext & context, const Json & arguments) {
    (void)context;
    const Json * url_value = arguments.find("url");
    if (!url_value || !url_value->is_string()) {
        throw std::runtime_error("fetch_url requires 'url'");
    }
    const std::string url = url_value->get<std::string>();
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) {
        throw std::runtime_error("fetch_url only accepts http:// or https:// URLs");
    }
    int64_t max_bytes = 128 * 1024;
    if (const Json * value = arguments.find("max_bytes"); value && value->is_number()) {
        max_bytes = value->get<int64_t>();
    }
    max_bytes = std::max<int64_t>(1024, std::min<int64_t>(max_bytes, 256 * 1024));
    const ProcessResult result = run_process(
        {"curl", "-sS", "-L", "--max-time", "20", "--max-redirs", "3", "--max-filesize",
         std::to_string(max_bytes), "-A", "ihengine/0.8", "-w",
         "\n__IH_META__ %{http_code} %{content_type}", url},
        std::filesystem::path(), 25, static_cast<size_t>(max_bytes) + 8192);
    if (result.exit_code == 28) {
        throw std::runtime_error("fetch_url timed out");
    }
    if (result.exit_code == 63) {
        throw std::runtime_error("response exceeds max_bytes");
    }
    if (result.exit_code != 0) {
        throw std::runtime_error("curl failed with exit code " +
                                 std::to_string(result.exit_code) + ": " + result.output);
    }
    std::string body = result.output;
    bool as_text = false;
    if (const Json * value = arguments.find("format"); value && value->is_string()) {
        as_text = value->get<std::string>() == "text";
    }
    std::string status;
    std::string content_type;
    const size_t marker = body.rfind("\n__IH_META__ ");
    if (marker != std::string::npos) {
        const std::string meta = body.substr(marker + std::strlen("\n__IH_META__ "));
        body = body.substr(0, marker);
        const size_t space = meta.find(' ');
        status = meta.substr(0, space == std::string::npos ? meta.size() : space);
        content_type = space == std::string::npos ? std::string() : meta.substr(space + 1);
        const size_t newline = content_type.find('\n');
        if (newline != std::string::npos) content_type = content_type.substr(0, newline);
    }
    Json out = Json::object();
    out["status"] = status;
    out["content_type"] = content_type;
    out["content"] = as_text ? html_to_text(body) : body;
    out["truncated"] = result.truncated;
    return out;
}

struct ArithmeticParser {
    const std::string & text;
    size_t position = 0;
    explicit ArithmeticParser(const std::string & input) : text(input) {}
    void skip() {
        while (position < text.size() && std::isspace(static_cast<unsigned char>(text[position]))) {
            ++position;
        }
    }
    double expression() {
        double value = term();
        for (;;) {
            skip();
            if (position < text.size() && (text[position] == '+' || text[position] == '-')) {
                const char op = text[position++];
                const double rhs = term();
                value = op == '+' ? value + rhs : value - rhs;
            } else {
                return value;
            }
        }
    }
    double term() {
        double value = factor();
        for (;;) {
            skip();
            if (position < text.size() && (text[position] == '*' || text[position] == '/')) {
                const char op = text[position++];
                const double rhs = factor();
                if (op == '/' && rhs == 0.0) throw std::runtime_error("division by zero");
                value = op == '*' ? value * rhs : value / rhs;
            } else {
                return value;
            }
        }
    }
    double factor() {
        skip();
        if (position < text.size() && text[position] == '(') {
            ++position;
            const double value = expression();
            skip();
            if (position >= text.size() || text[position] != ')') {
                throw std::runtime_error("missing ')'");
            }
            ++position;
            return value;
        }
        if (position < text.size() && (text[position] == '-' || text[position] == '+')) {
            const char sign = text[position++];
            const double value = factor();
            return sign == '-' ? -value : value;
        }
        const size_t start = position;
        while (position < text.size() &&
               (std::isdigit(static_cast<unsigned char>(text[position])) || text[position] == '.')) {
            ++position;
        }
        if (start == position) throw std::runtime_error("expected a number");
        return std::stod(text.substr(start, position - start));
    }
};

void add_tool(std::vector<Json> & tools, const char * name, const char * description,
              const char * parameters) {
    Json function = Json::object();
    function["name"] = name;
    function["description"] = description;
    function["parameters"] = Json::parse(parameters);
    Json tool = Json::object();
    tool["type"] = "function";
    tool["function"] = function;
    tools.push_back(tool);
}

}  // namespace

std::vector<Json> builtin_tool_specs(bool allow_write, bool allow_shell, bool allow_net) {
    std::vector<Json> tools;
    add_tool(tools, "list_dir", "List file names in a directory inside the workspace.",
             R"({"type":"object","properties":{"path":{"type":"string","description":"Directory path relative to the workspace"}},"required":[]})");
    add_tool(tools, "read_file",
             "Read a text file inside the workspace. Use offset/limit to page through long files.",
             R"({"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"integer","description":"First line, 0-based"},"limit":{"type":"integer","description":"Maximum number of lines, default 200"}},"required":["path"]})");
    add_tool(tools, "grep", "Search file contents with an ECMAScript regular expression.",
             R"({"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string","description":"Directory or file, relative to the workspace"},"glob":{"type":"string","description":"Optional filename filter such as *.cpp"},"context":{"type":"integer","description":"Lines of context before/after, 0-5"},"max_results":{"type":"integer"}},"required":["pattern"]})");
    add_tool(tools, "calculator",
             "Evaluate a basic arithmetic expression with +, -, *, / and parentheses.",
             R"({"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]})");
    add_tool(tools, "today", "Return today's date as YYYY-MM-DD.",
             R"({"type":"object","properties":{},"required":[]})");
    add_tool(tools, "git_status", "Show the git status of the workspace.",
             R"({"type":"object","properties":{},"required":[]})");
    add_tool(tools, "git_diff", "Show the git diff of the workspace.",
             R"({"type":"object","properties":{"staged":{"type":"boolean"},"stat":{"type":"boolean"}},"required":[]})");
    add_tool(tools, "glob", "Find files by glob pattern (`**` matches directories).",
             R"({"type":"object","properties":{"pattern":{"type":"string","description":"For example **/*.cpp or src/*.h"},"path":{"type":"string","description":"Search root, default ."},"max_results":{"type":"integer"}},"required":["pattern"]})");
    add_tool(tools, "tree", "Recursive directory listing with a depth limit.",
             R"({"type":"object","properties":{"path":{"type":"string"},"depth":{"type":"integer"},"max_entries":{"type":"integer"}},"required":[]})");
    add_tool(tools, "file_info", "Size, modification time and line count of a file.",
             R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})");
    add_tool(tools, "outline", "List classes, functions and headings of a source file.",
             R"({"type":"object","properties":{"path":{"type":"string"},"max_symbols":{"type":"integer"}},"required":["path"]})");
    add_tool(tools, "git_log", "Show recent commits of the workspace.",
             R"({"type":"object","properties":{"max_count":{"type":"integer"},"path":{"type":"string"}},"required":[]})");
    add_tool(tools, "git_show", "Show a commit or file at a revision.",
             R"({"type":"object","properties":{"rev":{"type":"string"},"path":{"type":"string"},"stat":{"type":"boolean"}},"required":[]})");
    add_tool(tools, "todo_read", "Read the agent's persistent todo list.",
             R"({"type":"object","properties":{},"required":[]})");
    add_tool(tools, "read_files",
             "Read several text files at once. Returns content and line counts per file.",
             R"({"type":"object","properties":{"paths":{"type":"array","items":{"type":"string"}}},"required":["paths"]})");
    if (allow_net) {
        add_tool(tools, "fetch_url",
                 "HTTP(S) GET with redirects, 20 s timeout and a size cap. format=text strips HTML.",
                 R"({"type":"object","properties":{"url":{"type":"string"},"max_bytes":{"type":"integer"},"format":{"type":"string","description":"raw or text"}},"required":["url"]})");
    }
    if (allow_write) {
        add_tool(tools, "write_file", "Create or overwrite a text file inside the workspace.",
                 R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]})");
        add_tool(tools, "edit_file",
                 "Replace an exact string in a file inside the workspace. old_string must be unique unless replace_all is true.",
                 R"({"type":"object","properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["path","old_string","new_string"]})");
        add_tool(tools, "write_files",
                 "Create or overwrite several text files at once.",
                 R"({"type":"object","properties":{"files":{"type":"array","items":{"type":"object"}}},"required":["files"]})");
        add_tool(tools, "todo_write", "Replace the agent's persistent todo list.",
                 R"({"type":"object","properties":{"items":{"type":"array","items":{"type":"object"}}},"required":["items"]})");
        add_tool(tools, "apply_patch",
                 "Apply several exact string replacements atomically across one or more files. Nothing is written if any edit fails.",
                 R"({"type":"object","properties":{"edits":{"type":"array","items":{"type":"object"}}},"required":["edits"]})");
    }
    if (allow_shell) {
        add_tool(tools, "run_tests", "Run the test suite (auto-detects ctest/pytest/npm/cargo) and summarise failures.",
                 R"({"type":"object","properties":{"command":{"type":"string"},"timeout_s":{"type":"integer"}},"required":[]})");
        add_tool(tools, "run_build", "Build the project (auto-detects ninja/cmake/cargo/npm/make) and extract errors.",
                 R"({"type":"object","properties":{"command":{"type":"string"},"timeout_s":{"type":"integer"}},"required":[]})");
        add_tool(tools, "run_shell",
                 "Run a shell command in the workspace and return its output (requires confirmation).",
                 R"({"type":"object","properties":{"command":{"type":"string"},"timeout_s":{"type":"integer","description":"Timeout in seconds, default 60, max 300"}},"required":["command"]})");
    }
    return tools;
}

Json execute_tool(const std::string & name, const Json & arguments, const ToolContext & context) {
    const auto text_argument = [&](const char * key) -> std::string {
        const Json * value = arguments.find(key);
        return value && value->is_string() ? value->get<std::string>() : std::string();
    };
    try {
        if (name == "list_dir") {
            const std::string relative = text_argument("path").empty() ? "." : text_argument("path");
            const std::string path = workspace_path(context.workspace, relative);
            std::vector<std::string> entries;
            for (const auto & entry : std::filesystem::directory_iterator(path)) {
                entries.push_back(entry.path().filename().string());
                if (entries.size() >= 200) break;
            }
            std::sort(entries.begin(), entries.end());
            Json out = Json::array();
            for (const auto & entry : entries) out.push_back(Json(entry));
            return out;
        }
        if (name == "read_file") {
            const std::string relative = text_argument("path");
            if (relative.empty()) throw std::runtime_error("read_file requires 'path'");
            int64_t offset = 0;
            int64_t limit = 200;
            if (const Json * value = arguments.find("offset"); value && value->is_number()) {
                offset = std::max<int64_t>(0, value->get<int64_t>());
            }
            if (const Json * value = arguments.find("limit"); value && value->is_number()) {
                limit = std::max<int64_t>(1, std::min<int64_t>(value->get<int64_t>(), 2000));
            }
            const std::string content =
                read_text_file(workspace_path(context.workspace, relative),
                               static_cast<size_t>(kMaxReadBytes));
            const std::vector<std::string> lines = split_lines(content);
            std::string selected;
            for (int64_t index = offset;
                 index < static_cast<int64_t>(lines.size()) && index < offset + limit; ++index) {
                if (!selected.empty()) selected.push_back('\n');
                selected += lines[static_cast<size_t>(index)];
            }
            Json out = Json::object();
            out["path"] = relative;
            out["offset"] = offset;
            out["total_lines"] = static_cast<int64_t>(lines.size());
            out["content"] = selected;
            out["truncated"] = offset + limit < static_cast<int64_t>(lines.size());
            return out;
        }
        if (name == "grep") {
            return grep_tool(context, arguments);
        }
        if (name == "calculator") {
            const std::string expression = text_argument("expression");
            if (expression.empty()) throw std::runtime_error("calculator requires 'expression'");
            ArithmeticParser parser(expression);
            Json out = Json::object();
            out["value"] = parser.expression();
            return out;
        }
        if (name == "today") {
            const std::time_t now = std::time(nullptr);
            std::tm local{};
            localtime_r(&now, &local);
            char buffer[16];
            std::strftime(buffer, sizeof(buffer), "%Y-%m-%d", &local);
            return Json(std::string(buffer));
        }
        if (name == "git_status") {
            return run_git(context, {"status", "--porcelain=v1", "-b"});
        }
        if (name == "git_diff") {
            std::vector<std::string> args = {"diff"};
            const Json * staged = arguments.find("staged");
            if (staged && staged->is_bool() && staged->get<bool>()) {
                args.push_back("--cached");
            }
            const Json * stat = arguments.find("stat");
            if (stat && stat->is_bool() && stat->get<bool>()) {
                args.push_back("--stat");
            }
            args.push_back("--no-color");
            return run_git(context, args);
        }
        if (name == "write_file") {
            if (!context.allow_write) {
                throw std::runtime_error("write_file requires --allow-write");
            }
            const std::string relative = text_argument("path");
            if (relative.empty()) throw std::runtime_error("write_file requires 'path'");
            const std::string content = text_argument("content");
            const std::string path = workspace_path(context.workspace, relative, true);
            std::filesystem::create_directories(
                std::filesystem::path(path).parent_path());
            std::ofstream output(path, std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("cannot write " + relative);
            output.write(content.data(), static_cast<std::streamsize>(content.size()));
            output.close();
            Json out = Json::object();
            out["path"] = relative;
            out["bytes"] = static_cast<int64_t>(content.size());
            return out;
        }
        if (name == "edit_file") {
            if (!context.allow_write) {
                throw std::runtime_error("edit_file requires --allow-write");
            }
            const std::string relative = text_argument("path");
            const std::string old_string = text_argument("old_string");
            const std::string new_string = text_argument("new_string");
            if (relative.empty() || old_string.empty()) {
                throw std::runtime_error("edit_file requires 'path' and 'old_string'");
            }
            const std::string path = workspace_path(context.workspace, relative);
            std::string content = read_text_file(path, 4 * 1024 * 1024);
            std::vector<size_t> positions;
            for (size_t position = content.find(old_string); position != std::string::npos;
                 position = content.find(old_string, position + old_string.size())) {
                positions.push_back(position);
                if (positions.size() > 1000) break;
            }
            if (positions.empty()) {
                throw std::runtime_error("old_string not found in " + relative);
            }
            const Json * replace_all_value = arguments.find("replace_all");
            const bool replace_all =
                replace_all_value && replace_all_value->is_bool() && replace_all_value->get<bool>();
            if (positions.size() > 1 && !replace_all) {
                throw std::runtime_error("old_string is not unique (" +
                                         std::to_string(positions.size()) +
                                         " matches); add more context or set replace_all");
            }
            size_t written = 0;
            for (auto it = positions.rbegin(); it != positions.rend(); ++it) {
                if (!replace_all && written > 0) break;
                content.replace(*it, old_string.size(), new_string);
                ++written;
            }
            std::ofstream output(path, std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("cannot write " + relative);
            output.write(content.data(), static_cast<std::streamsize>(content.size()));
            output.close();
            Json out = Json::object();
            out["path"] = relative;
            out["replaced"] = static_cast<int64_t>(written);
            return out;
        }
        if (name == "glob") {
            return glob_tool(context, arguments);
        }
        if (name == "tree") {
            return tree_tool(context, arguments);
        }
        if (name == "file_info") {
            return file_info_tool(context, arguments);
        }
        if (name == "outline") {
            const Json * path = arguments.find("path");
            if (!path || !path->is_string()) {
                throw std::runtime_error("outline requires 'path'");
            }
            const std::string relative = path->get<std::string>();
            int64_t limit = 300;
            if (const Json * value = arguments.find("max_symbols"); value && value->is_number()) {
                limit = std::max<int64_t>(1, std::min<int64_t>(value->get<int64_t>(), 1000));
            }
            const std::string content =
                read_text_file(workspace_path(context.workspace, relative), 512 * 1024);
            std::vector<Json> symbols = outline_symbols(relative, content);
            Json out = Json::array();
            for (const Json & symbol : symbols) {
                if (static_cast<int64_t>(out.array_items().size()) >= limit) break;
                out.push_back(symbol);
            }
            return out;
        }
        if (name == "git_log") {
            int64_t count = 20;
            if (const Json * value = arguments.find("max_count"); value && value->is_number()) {
                count = value->get<int64_t>();
            }
            count = std::max<int64_t>(1, std::min<int64_t>(count, 100));
            std::vector<std::string> args = {"log", "--oneline", "-n", std::to_string(count)};
            if (const Json * path = arguments.find("path"); path && path->is_string()) {
                args.push_back("--");
                args.push_back(path->get<std::string>());
            }
            return run_git(context, args);
        }
        if (name == "git_show") {
            std::string rev = "HEAD";
            if (const Json * value = arguments.find("rev"); value && value->is_string()) {
                rev = value->get<std::string>();
            }
            const Json * stat = arguments.find("stat");
            const bool want_stat = stat && stat->is_bool() && stat->get<bool>();
            std::vector<std::string> args = {"show", "--no-color", "--format=medium"};
            args.push_back(want_stat ? "--stat" : "--no-patch");
            args.push_back(rev);
            if (const Json * path = arguments.find("path"); path && path->is_string()) {
                args.push_back("--");
                args.push_back(path->get<std::string>());
            }
            return run_git(context, args);
        }
        if (name == "todo_read") {
            Json out = Json::object();
            const std::filesystem::path file = context.workspace / ".ihengine" / "todos.json";
            std::error_code error;
            if (!std::filesystem::exists(file, error)) {
                out["items"] = Json::array();
                return out;
            }
            out["items"] = Json::parse(read_text_file(file, 256 * 1024));
            return out;
        }
        if (name == "todo_write") {
            if (!context.allow_write) {
                throw std::runtime_error("todo_write requires --allow-write");
            }
            const Json * items = arguments.find("items");
            if (!items || !items->is_array()) {
                throw std::runtime_error("todo_write requires an 'items' array");
            }
            if (items->array_items().size() > 100) {
                throw std::runtime_error("todo_write accepts at most 100 items");
            }
            Json stored = Json::array();
            for (const Json & item : items->array_items()) {
                if (!item.is_object()) {
                    throw std::runtime_error("todo items must be objects with a 'text' field");
                }
                const Json * text = item.find("text");
                if (!text || !text->is_string() || text->get<std::string>().empty()) {
                    throw std::runtime_error("todo items need a non-empty 'text' field");
                }
                std::string status = "pending";
                if (const Json * value = item.find("status"); value && value->is_string()) {
                    status = value->get<std::string>();
                }
                if (status != "pending" && status != "in_progress" && status != "done") {
                    throw std::runtime_error("todo status must be pending, in_progress or done");
                }
                Json entry = Json::object();
                entry["text"] = text->get<std::string>();
                entry["status"] = status;
                stored.push_back(entry);
            }
            const std::filesystem::path directory = context.workspace / ".ihengine";
            std::filesystem::create_directories(directory);
            std::ofstream output(directory / "todos.json", std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("cannot write the todo list");
            const std::string serialized = stored.dump(2);
            output.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
            Json out = Json::object();
            out["items"] = stored;
            return out;
        }
        if (name == "run_tests") {
            return run_structured(context, arguments, true);
        }
        if (name == "run_build") {
            return run_structured(context, arguments, false);
        }
        if (name == "read_files") {
            return read_files_tool(context, arguments);
        }
        if (name == "write_files") {
            if (!context.allow_write) {
                throw std::runtime_error("write_files requires --allow-write");
            }
            return write_files_tool(context, arguments);
        }
        if (name == "apply_patch") {
            if (!context.allow_write) {
                throw std::runtime_error("apply_patch requires --allow-write");
            }
            return apply_patch_tool(context, arguments);
        }
        if (name == "fetch_url") {
            if (!context.allow_net) {
                throw std::runtime_error("fetch_url requires --allow-net");
            }
            return fetch_url_tool(context, arguments);
        }
        if (name == "run_shell") {
            if (!context.allow_shell) {
                throw std::runtime_error("run_shell requires --allow-shell");
            }
            return execute_shell(context, arguments);
        }
        throw std::runtime_error("unknown tool: " + name);
    } catch (const std::exception & error) {
        Json out = Json::object();
        out["error"] = error.what();
        return out;
    }
}

std::string html_to_text(const std::string & html) {
    const std::string lower = lower_ascii(html);
    std::string text;
    size_t position = 0;
    while (position < html.size()) {
        if (html[position] == '<') {
            const size_t end = html.find('>', position);
            if (end == std::string::npos) break;
            std::string tag = lower_ascii(html.substr(position + 1, end - position - 1));
            while (!tag.empty() && (tag.back() == '/' || tag.back() == ' ')) tag.pop_back();
            if (tag.rfind("script", 0) == 0) {
                const size_t close = lower.find("</script>", end);
                position = close == std::string::npos ? html.size() : close + 9;
                continue;
            }
            if (tag.rfind("style", 0) == 0) {
                const size_t close = lower.find("</style>", end);
                position = close == std::string::npos ? html.size() : close + 8;
                continue;
            }
            const bool block = tag == "br" || tag == "p" || tag.rfind("/p", 0) == 0 ||
                               tag == "div" || tag.rfind("/div", 0) == 0 || tag == "li" ||
                               tag.rfind("/li", 0) == 0 || tag == "tr" ||
                               tag.rfind("/tr", 0) == 0 || (tag.size() == 2 && tag[0] == 'h' &&
                                                            tag[1] >= '1' && tag[1] <= '6') ||
                               (tag.size() == 3 && tag[0] == '/' && tag[1] == 'h' &&
                                tag[2] >= '1' && tag[2] <= '6');
            text += block ? '\n' : ' ';
            position = end + 1;
            continue;
        }
        text.push_back(html[position++]);
    }
    decode_entities(text);
    std::string out;
    bool pending_space = false;
    bool pending_newline = false;
    for (char c : text) {
        if (c == '\r') continue;
        if (c == ' ' || c == '\t' || c == '\n') {
            pending_space = true;
            if (c == '\n') pending_newline = true;
            continue;
        }
        if (pending_space && !out.empty()) {
            out += pending_newline ? '\n' : ' ';
        }
        pending_space = false;
        pending_newline = false;
        out.push_back(c);
    }
    return out;
}

std::string tool_result_text(const Json & result) {
    return result.is_string() ? result.get<std::string>() : result.dump(0);
}

}  // namespace ih
