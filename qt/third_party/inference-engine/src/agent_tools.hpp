#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "json.hpp"

namespace ih {

struct ToolContext {
    std::filesystem::path workspace;
    bool allow_write = false;
    bool allow_shell = false;
    bool allow_net = false;
    bool assume_yes = false;
    int64_t shell_timeout_s = 60;
};

// OpenAI-style tool definitions available for the given permissions.
std::vector<Json> builtin_tool_specs(bool allow_write, bool allow_shell, bool allow_net);

// Executes a builtin tool. Unknown names, disabled permissions and errors are
// returned as {"error": "..."} so the model can react to them.
Json execute_tool(const std::string & name, const Json & arguments, const ToolContext & context);

std::string tool_result_text(const Json & result);

// Minimal HTML to text conversion used by fetch_url(format="text").
std::string html_to_text(const std::string & html);

}  // namespace ih
