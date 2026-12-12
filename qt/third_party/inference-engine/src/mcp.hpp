#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <vector>

#include "json.hpp"

namespace ih {

// Minimal MCP client. Two transports are supported without extra dependencies
// beyond curl for https:
//   - stdio: newline-delimited JSON-RPC over a child process;
//   - Streamable HTTP: POST JSON-RPC to one URL, JSON or SSE responses,
//     optional Mcp-Session-Id and reconnection on session loss.
// Tool discovery and invocation do not depend on a model.
class McpClient {
public:
    // `endpoint` is a shell command (stdio) or an http(s):// URL (HTTP).
    // `headers` are extra HTTP request headers ("Name: value").
    McpClient(const std::string & endpoint, int64_t timeout_seconds = 30,
              const std::string & tool_prefix = "",
              const std::vector<std::string> & headers = {});
    ~McpClient();

    McpClient(const McpClient &) = delete;
    McpClient & operator=(const McpClient &) = delete;

    // OpenAI-style function definitions with the `mcp__` prefix already added.
    const std::vector<Json> & openai_tools() const { return openai_tools_; }
    // Original MCP tool name for a prefixed OpenAI name.
    std::string original_name(const std::string & openai_name) const;

    // Calls tools/call and flattens text content. Errors are returned as
    // {"error": "..."} so the model can react.
    Json call_tool(const std::string & openai_name, const Json & arguments);

    // MCP resources and prompts (server -> client content). Reads return a
    // flattened text string, or {"error": "..."} on failure.
    Json list_resources();
    Json read_resource(const std::string & uri);
    Json list_prompts();
    Json get_prompt(const std::string & name, const Json & arguments);

    bool is_http() const { return http_; }
    const std::string & command() const { return endpoint_; }
    const std::string & tool_prefix() const { return tool_prefix_; }

private:
    Json request(const std::string & method, const Json & params, bool& is_error);
    Json request_impl(const std::string & method, const Json & params,
                      bool& is_error, bool allow_retry);
    Json transport_request(const std::string & method, const Json & params,
                           bool & is_error);
    Json http_rpc(const Json & message, int64_t id, const std::string & method);
    void notify(const std::string & method, const Json & params);
    Json read_response(int64_t id);
    std::string read_line();

    void start_stdio();
    void stop_stdio();
    void connect(bool discover);
    void reconnect();

    std::string endpoint_;
    std::string tool_prefix_;
    std::vector<std::string> headers_;
    bool http_ = false;
    std::string session_id_;
    std::string protocol_version_;
    bool initialized_ = false;
    bool reconnecting_ = false;
    int64_t timeout_seconds_ = 30;
    int child_stdin_ = -1;
    int child_stdout_ = -1;
    int child_pid_ = -1;
    int64_t next_id_ = 1;
    std::string read_buffer_;
    std::vector<Json> openai_tools_;
    std::map<std::string, std::string> name_map_;
};

}  // namespace ih
