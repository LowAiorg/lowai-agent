#include "mcp.hpp"

#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "errors.hpp"

namespace ih {
namespace {

void write_all(int fd, const std::string & data) {
    size_t offset = 0;
    while (offset < data.size()) {
        const ssize_t written = ::write(fd, data.data() + offset, data.size() - offset);
        if (written <= 0) {
            if (errno == EINTR) continue;
            throw Error("MCP child stdin closed", ExitCode::failure, "mcp");
        }
        offset += static_cast<size_t>(written);
    }
}

std::string sanitize_tool_name(const std::string & name) {
    std::string out;
    out.reserve(name.size());
    for (char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-';
        out.push_back(ok ? c : '_');
    }
    return out;
}

bool starts_with(const std::string & value, const std::string & prefix) {
    return value.size() >= prefix.size() &&
           value.compare(0, prefix.size(), prefix) == 0;
}

std::string trim(const std::string & value) {
    size_t begin = 0;
    size_t end = value.size();
    while (begin < end && (value[begin] == ' ' || value[begin] == '\t')) ++begin;
    while (end > begin && (value[end - 1] == ' ' || value[end - 1] == '\t')) --end;
    return value.substr(begin, end - begin);
}

std::string lower(std::string value) {
    for (char & c : value) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return value;
}

struct HttpResponse {
    int status = 0;
    std::map<std::string, std::string> headers;
    std::string body;
};

struct McpHttpError : std::runtime_error {
    explicit McpHttpError(int code)
        : std::runtime_error("MCP HTTP status " + std::to_string(code)), status(code) {}
    int status;
};

std::string decode_chunked(const std::string & body) {
    size_t position = 0;
    std::string out;
    while (true) {
        const size_t line_end = body.find("\r\n", position);
        if (line_end == std::string::npos) {
            throw Error("MCP HTTP: malformed chunked body", ExitCode::failure, "mcp");
        }
        std::string size_line = body.substr(position, line_end - position);
        const size_t semicolon = size_line.find(';');
        if (semicolon != std::string::npos) size_line = size_line.substr(0, semicolon);
        size_t chunk = 0;
        try {
            chunk = std::stoul(size_line, nullptr, 16);
        } catch (...) {
            throw Error("MCP HTTP: invalid chunk size", ExitCode::failure, "mcp");
        }
        position = line_end + 2;
        if (chunk == 0) break;
        if (position + chunk > body.size()) {
            throw Error("MCP HTTP: truncated chunked body", ExitCode::failure, "mcp");
        }
        out.append(body, position, chunk);
        position += chunk;
        if (body.compare(position, 2, "\r\n") != 0) {
            throw Error("MCP HTTP: malformed chunk terminator", ExitCode::failure, "mcp");
        }
        position += 2;
    }
    return out;
}

HttpResponse parse_http_response(const std::string & raw) {
    const size_t header_end = raw.find("\r\n\r\n");
    if (header_end == std::string::npos) {
        throw Error("MCP HTTP: malformed response", ExitCode::failure, "mcp");
    }
    HttpResponse response;
    std::istringstream input(raw.substr(0, header_end));
    std::string line;
    if (!std::getline(input, line)) {
        throw Error("MCP HTTP: empty response", ExitCode::failure, "mcp");
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t first_space = line.find(' ');
    if (first_space == std::string::npos) {
        throw Error("MCP HTTP: malformed status line", ExitCode::failure, "mcp");
    }
    response.status = std::atoi(line.c_str() + first_space + 1);
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        response.headers[lower(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
    }
    response.body = raw.substr(header_end + 4);
    const auto transfer = response.headers.find("transfer-encoding");
    if (transfer != response.headers.end() &&
        lower(transfer->second).find("chunked") != std::string::npos) {
        response.body = decode_chunked(response.body);
    }
    return response;
}

HttpResponse http_over_socket(const std::string & url,
                              const std::vector<std::string> & headers,
                              const std::string & body, int64_t timeout_seconds) {
    const size_t scheme_end = url.find("://");
    if (scheme_end == std::string::npos) {
        throw Error("MCP HTTP: invalid URL", ExitCode::failure, "mcp");
    }
    const std::string rest = url.substr(scheme_end + 3);
    const size_t slash = rest.find('/');
    const std::string authority = slash == std::string::npos ? rest : rest.substr(0, slash);
    const std::string path = slash == std::string::npos ? "/" : rest.substr(slash);
    std::string host = authority;
    std::string port = "80";
    const size_t colon = authority.rfind(':');
    if (colon != std::string::npos && authority.find(':') == colon) {
        host = authority.substr(0, colon);
        port = authority.substr(colon + 1);
    }
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo * addresses = nullptr;
    if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &addresses) != 0) {
        throw Error("MCP HTTP: cannot resolve " + host, ExitCode::failure, "mcp");
    }
    int fd = -1;
    for (addrinfo * address = addresses; address != nullptr; address = address->ai_next) {
        fd = ::socket(address->ai_family, address->ai_socktype, address->ai_protocol);
        if (fd < 0) continue;
        timeval timeout{static_cast<time_t>(timeout_seconds), 0};
        ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        if (::connect(fd, address->ai_addr, address->ai_addrlen) == 0) break;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(addresses);
    if (fd < 0) {
        throw Error("MCP HTTP: cannot connect to " + host, ExitCode::failure, "mcp");
    }
    std::string request = "POST " + path + " HTTP/1.1\r\n";
    request += "Host: " + authority + "\r\n";
    request += "User-Agent: ihengine-mcp/0.11\r\n";
    request += "Content-Type: application/json\r\n";
    request += "Accept: application/json, text/event-stream\r\n";
    request += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    request += "Connection: close\r\n";
    for (const std::string & header : headers) request += header + "\r\n";
    request += "\r\n";
    request += body;
    try {
        write_all(fd, request);
    } catch (...) {
        ::close(fd);
        throw;
    }
    std::string raw;
    char buffer[8192];
    while (true) {
        const ssize_t got = ::recv(fd, buffer, sizeof(buffer), 0);
        if (got > 0) {
            raw.append(buffer, static_cast<size_t>(got));
            if (raw.size() > 64u * 1024u * 1024u) {
                ::close(fd);
                throw Error("MCP HTTP: response too large", ExitCode::failure, "mcp");
            }
            continue;
        }
        if (got == 0) break;
        if (errno == EINTR) continue;
        ::close(fd);
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            throw Error("MCP HTTP: timeout waiting for a response", ExitCode::failure,
                        "mcp");
        }
        throw Error("MCP HTTP: read failed", ExitCode::failure, "mcp");
    }
    ::close(fd);
    return parse_http_response(raw);
}

HttpResponse http_over_curl(const std::string & url,
                            const std::vector<std::string> & headers,
                            const std::string & body, int64_t timeout_seconds) {
    int input[2];
    int output[2];
    if (::pipe(input) != 0 || ::pipe(output) != 0) {
        throw Error("MCP HTTP: cannot create pipes", ExitCode::failure, "mcp");
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(input[0]);
        ::close(input[1]);
        ::close(output[0]);
        ::close(output[1]);
        throw Error("MCP HTTP: fork failed", ExitCode::failure, "mcp");
    }
    if (pid == 0) {
        ::dup2(input[0], STDIN_FILENO);
        ::dup2(output[1], STDOUT_FILENO);
        ::close(input[0]);
        ::close(input[1]);
        ::close(output[0]);
        ::close(output[1]);
        std::vector<std::string> args = {
            "curl", "-sS", "--max-time", std::to_string(timeout_seconds),
            "-i", "-X", "POST", "--data-binary", "@-"};
        for (const std::string & header : headers) {
            args.push_back("-H");
            args.push_back(header);
        }
        args.push_back(url);
        std::vector<char *> argv;
        for (std::string & arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);
        ::execvp("curl", argv.data());
        _exit(127);
    }
    ::close(input[0]);
    ::close(output[1]);
    try {
        write_all(input[1], body);
    } catch (...) {
        ::close(input[1]);
        ::close(output[0]);
        ::kill(pid, SIGKILL);
        ::waitpid(pid, nullptr, 0);
        throw;
    }
    ::close(input[1]);
    std::string raw;
    char buffer[8192];
    while (true) {
        const ssize_t got = ::read(output[0], buffer, sizeof(buffer));
        if (got > 0) {
            raw.append(buffer, static_cast<size_t>(got));
            if (raw.size() > 64u * 1024u * 1024u) break;
            continue;
        }
        if (got == 0) break;
        if (errno == EINTR) continue;
        break;
    }
    ::close(output[0]);
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw Error("MCP HTTP: curl failed (is curl installed?)", ExitCode::failure,
                    "mcp");
    }
    return parse_http_response(raw);
}

HttpResponse http_request(const std::string & url,
                          const std::vector<std::string> & headers,
                          const std::string & body, int64_t timeout_seconds) {
    if (starts_with(url, "https://")) {
        return http_over_curl(url, headers, body, timeout_seconds);
    }
    return http_over_socket(url, headers, body, timeout_seconds);
}

bool is_response_for(const Json & message, int64_t id) {
    if (!message.is_object()) return false;
    const Json * message_id = message.find("id");
    return message_id != nullptr && message_id->is_number() &&
           message_id->as_int64() == id;
}

Json parse_sse_response(const std::string & body, int64_t id) {
    size_t position = 0;
    while (position < body.size()) {
        const size_t end = body.find('\n', position);
        std::string line =
            body.substr(position, end == std::string::npos ? std::string::npos
                                                           : end - position);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (starts_with(line, "data:")) {
            std::string data = line.substr(5);
            if (!data.empty() && data[0] == ' ') data.erase(0, 1);
            if (!data.empty() && data != "[DONE]") {
                try {
                    const Json message = Json::parse(data);
                    if (message.is_array()) {
                        for (const Json & item : message.array_items()) {
                            if (is_response_for(item, id)) return item;
                        }
                    } else if (is_response_for(message, id)) {
                        return message;
                    }
                } catch (...) {
                }
            }
        }
        if (end == std::string::npos) break;
        position = end + 1;
    }
    throw Error("MCP HTTP: no JSON-RPC response in the event stream",
                ExitCode::failure, "mcp");
}

Json extract_http_message(const HttpResponse & response, int64_t id) {
    const auto content_type = response.headers.find("content-type");
    if (content_type != response.headers.end() &&
        lower(content_type->second).find("text/event-stream") != std::string::npos) {
        return parse_sse_response(response.body, id);
    }
    if (response.body.empty()) {
        throw Error("MCP HTTP: empty response body", ExitCode::failure, "mcp");
    }
    const Json message = Json::parse(response.body);
    if (message.is_array()) {
        for (const Json & item : message.array_items()) {
            if (is_response_for(item, id)) return item;
        }
        throw Error("MCP HTTP: response id not found", ExitCode::failure, "mcp");
    }
    return message;
}

std::string flatten_content(const Json & result) {
    std::string text;
    if (const Json * contents = result.find("contents");
        contents != nullptr && contents->is_array()) {
        for (const Json & item : contents->array_items()) {
            if (!item.is_object()) continue;
            if (const Json * content = item.find("text");
                content != nullptr && content->is_string()) {
                if (!text.empty()) text += "\n";
                text += content->get<std::string>();
            } else if (const Json * blob = item.find("blob");
                       blob != nullptr && blob->is_string()) {
                if (!text.empty()) text += "\n";
                text += "[blob " + std::to_string(blob->get<std::string>().size()) +
                        " base64 chars]";
            }
        }
    }
    if (!text.empty()) return text;
    return result.dump(0);
}

Json mcp_error(const std::string & detail) {
    Json result = Json::object();
    result["error"] = detail;
    return result;
}

}  // namespace

McpClient::McpClient(const std::string & endpoint, int64_t timeout_seconds,
                     const std::string & tool_prefix,
                     const std::vector<std::string> & headers)
    : endpoint_(endpoint),
      tool_prefix_(sanitize_tool_name(tool_prefix)),
      headers_(headers),
      http_(starts_with(endpoint, "http://") || starts_with(endpoint, "https://")),
      timeout_seconds_(std::max<int64_t>(1, timeout_seconds)) {
    try {
        connect(true);
    } catch (...) {
        stop_stdio();
        throw;
    }
}

McpClient::~McpClient() { stop_stdio(); }

void McpClient::start_stdio() {
    if (child_pid_ > 0) return;
    int input[2];
    int output[2];
    if (::pipe(input) != 0 || ::pipe(output) != 0) {
        throw Error("MCP: cannot create pipes", ExitCode::failure, "mcp");
    }
    child_pid_ = ::fork();
    if (child_pid_ < 0) {
        ::close(input[0]);
        ::close(input[1]);
        ::close(output[0]);
        ::close(output[1]);
        throw Error("MCP: fork failed", ExitCode::failure, "mcp");
    }
    if (child_pid_ == 0) {
        ::dup2(input[0], STDIN_FILENO);
        ::dup2(output[1], STDOUT_FILENO);
        ::close(input[0]);
        ::close(input[1]);
        ::close(output[0]);
        ::close(output[1]);
        ::execl("/bin/sh", "sh", "-c", endpoint_.c_str(), static_cast<char *>(nullptr));
        _exit(127);
    }
    ::close(input[0]);
    ::close(output[1]);
    child_stdin_ = input[1];
    child_stdout_ = output[0];
    read_buffer_.clear();
}

void McpClient::stop_stdio() {
    if (child_stdin_ >= 0) ::close(child_stdin_);
    if (child_stdout_ >= 0) ::close(child_stdout_);
    child_stdin_ = child_stdout_ = -1;
    if (child_pid_ > 0) {
        ::kill(child_pid_, SIGTERM);
        int status = 0;
        if (::waitpid(child_pid_, &status, WNOHANG) == 0) {
            ::kill(child_pid_, SIGKILL);
            ::waitpid(child_pid_, &status, 0);
        }
    }
    child_pid_ = -1;
}

void McpClient::connect(bool discover) {
    if (!http_) start_stdio();
    Json params = Json::object();
    params["protocolVersion"] = "2024-11-05";
    params["capabilities"] = Json::object();
    Json client = Json::object();
    client["name"] = "ihengine";
    client["version"] = "0.11.0";
    params["clientInfo"] = client;
    bool is_error = false;
    const Json result = request_impl("initialize", params, is_error, false);
    if (const Json * version = result.find("protocolVersion");
        version != nullptr && version->is_string()) {
        protocol_version_ = version->get<std::string>();
    }
    notify("notifications/initialized", Json::object());
    initialized_ = true;
    if (!discover) return;

    openai_tools_.clear();
    name_map_.clear();
    std::string cursor;
    while (true) {
        Json list_params = Json::object();
        if (!cursor.empty()) list_params["cursor"] = cursor;
        const Json listed = request_impl("tools/list", list_params, is_error, false);
        const Json * tools = listed.find("tools");
        if (tools != nullptr && tools->is_array()) {
            for (const Json & tool : tools->array_items()) {
                if (!tool.is_object()) continue;
                const std::string name = tool.find("name") != nullptr &&
                                                 tool.find("name")->is_string()
                                             ? tool.find("name")->get<std::string>()
                                             : std::string();
                if (name.empty()) continue;
                const std::string prefixed =
                    tool_prefix_.empty()
                        ? "mcp__" + sanitize_tool_name(name)
                        : "mcp__" + tool_prefix_ + "__" + sanitize_tool_name(name);
                name_map_[prefixed] = name;
                Json schema = Json::object();
                if (const Json * input_schema = tool.find("inputSchema");
                    input_schema != nullptr && input_schema->is_object()) {
                    schema = *input_schema;
                } else {
                    schema["type"] = "object";
                }
                Json function = Json::object();
                function["name"] = prefixed;
                function["description"] = tool.find("description") != nullptr &&
                                                  tool.find("description")->is_string()
                                              ? tool.find("description")->get<std::string>()
                                              : std::string();
                function["parameters"] = schema;
                Json spec = Json::object();
                spec["type"] = "function";
                spec["function"] = function;
                openai_tools_.push_back(spec);
            }
        }
        const Json * next = listed.find("nextCursor");
        if (next == nullptr || !next->is_string() ||
            next->get<std::string>().empty()) {
            break;
        }
        cursor = next->get<std::string>();
    }
}

void McpClient::reconnect() {
    if (reconnecting_) {
        throw Error("MCP reconnection already in progress", ExitCode::failure, "mcp");
    }
    reconnecting_ = true;
    try {
        if (http_) {
            session_id_.clear();
        } else {
            stop_stdio();
        }
        initialized_ = false;
        connect(false);
    } catch (...) {
        reconnecting_ = false;
        throw;
    }
    reconnecting_ = false;
}

std::string McpClient::original_name(const std::string & openai_name) const {
    const auto found = name_map_.find(openai_name);
    return found == name_map_.end() ? std::string() : found->second;
}

std::string McpClient::read_line() {
    while (true) {
        const size_t newline = read_buffer_.find('\n');
        if (newline != std::string::npos) {
            std::string line = read_buffer_.substr(0, newline);
            read_buffer_.erase(0, newline + 1);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            return line;
        }
        pollfd descriptor{child_stdout_, POLLIN, 0};
        const int ready = ::poll(&descriptor, 1, static_cast<int>(timeout_seconds_ * 1000));
        if (ready < 0) {
            if (errno == EINTR) continue;
            throw Error("MCP: poll failed", ExitCode::failure, "mcp");
        }
        if (ready == 0) {
            throw Error("MCP: timeout waiting for a response", ExitCode::failure, "mcp");
        }
        char buffer[8192];
        const ssize_t got = ::read(child_stdout_, buffer, sizeof(buffer));
        if (got <= 0) {
            throw Error("MCP child exited", ExitCode::failure, "mcp");
        }
        read_buffer_.append(buffer, static_cast<size_t>(got));
        if (read_buffer_.size() > 64u * 1024u * 1024u) {
            throw Error("MCP: response too large", ExitCode::failure, "mcp");
        }
    }
}

Json McpClient::read_response(int64_t id) {
    while (true) {
        const std::string line = read_line();
        if (line.empty()) continue;
        Json message;
        try {
            message = Json::parse(line);
        } catch (...) {
            continue;
        }
        if (!message.is_object()) continue;
        const Json * method = message.find("method");
        const Json * message_id = message.find("id");
        if (method != nullptr && message_id == nullptr) {
            continue;  // notification
        }
        if (message_id == nullptr || !message_id->is_number() ||
            message_id->as_int64() != id) {
            continue;
        }
        if (const Json * error = message.find("error"); error != nullptr) {
            std::string detail = "MCP error";
            if (error->is_object()) {
                if (const Json * description = error->find("message");
                    description != nullptr && description->is_string()) {
                    detail = description->get<std::string>();
                }
            }
            throw Error(detail, ExitCode::failure, "mcp");
        }
        const Json * result = message.find("result");
        return result != nullptr ? *result : Json::object();
    }
}

Json McpClient::http_rpc(const Json & message, int64_t id,
                         const std::string & method) {
    (void)method;
    std::vector<std::string> headers = headers_;
    headers.push_back("Content-Type: application/json");
    headers.push_back("Accept: application/json, text/event-stream");
    if (!session_id_.empty()) headers.push_back("Mcp-Session-Id: " + session_id_);
    if (!protocol_version_.empty()) {
        headers.push_back("MCP-Protocol-Version: " + protocol_version_);
    }
    const HttpResponse response =
        http_request(endpoint_, headers, message.dump(0), timeout_seconds_);
    if (const auto session = response.headers.find("mcp-session-id");
        session != response.headers.end() && !session->second.empty()) {
        session_id_ = session->second;
    }
    if (response.status == 404) throw McpHttpError(404);
    if (response.status >= 400) {
        throw Error("MCP HTTP status " + std::to_string(response.status),
                    ExitCode::failure, "mcp");
    }
    const Json reply = extract_http_message(response, id);
    if (const Json * error = reply.find("error"); error != nullptr) {
        std::string detail = "MCP error";
        if (error->is_object()) {
            if (const Json * description = error->find("message");
                description != nullptr && description->is_string()) {
                detail = description->get<std::string>();
            }
        }
        throw Error(detail, ExitCode::failure, "mcp");
    }
    const Json * result = reply.find("result");
    return result != nullptr ? *result : Json::object();
}

Json McpClient::transport_request(const std::string & method, const Json & params,
                                  bool & is_error) {
    is_error = false;
    const int64_t id = next_id_++;
    Json message = Json::object();
    message["jsonrpc"] = "2.0";
    message["id"] = id;
    message["method"] = method;
    message["params"] = params;
    if (http_) return http_rpc(message, id, method);
    if (child_stdin_ < 0) start_stdio();
    write_all(child_stdin_, message.dump(0) + "\n");
    return read_response(id);
}

Json McpClient::request_impl(const std::string & method, const Json & params,
                             bool & is_error, bool allow_retry) {
    is_error = false;
    const int attempts = allow_retry ? 2 : 1;
    for (int attempt = 0; attempt < attempts; ++attempt) {
        try {
            return transport_request(method, params, is_error);
        } catch (const McpHttpError & error) {
            if (attempt + 1 >= attempts || method == "tools/call" || reconnecting_ ||
                error.status != 404) {
                throw Error(error.what(), ExitCode::failure, "mcp");
            }
            reconnect();
        } catch (const std::exception & error) {
            if (attempt + 1 >= attempts || method == "tools/call" || reconnecting_) {
                throw;
            }
            reconnect();
        }
    }
    throw Error("MCP request failed", ExitCode::failure, "mcp");
}

Json McpClient::request(const std::string & method, const Json & params,
                        bool & is_error) {
    return request_impl(method, params, is_error, true);
}

void McpClient::notify(const std::string & method, const Json & params) {
    Json message = Json::object();
    message["jsonrpc"] = "2.0";
    message["method"] = method;
    message["params"] = params;
    if (!http_) {
        write_all(child_stdin_, message.dump(0) + "\n");
        return;
    }
    std::vector<std::string> headers = headers_;
    headers.push_back("Content-Type: application/json");
    if (!session_id_.empty()) headers.push_back("Mcp-Session-Id: " + session_id_);
    const HttpResponse response =
        http_request(endpoint_, headers, message.dump(0), timeout_seconds_);
    if (response.status >= 400) {
        throw Error("MCP HTTP notification status " +
                        std::to_string(response.status),
                    ExitCode::failure, "mcp");
    }
}

Json McpClient::call_tool(const std::string & openai_name, const Json & arguments) {
    const std::string name = original_name(openai_name);
    if (name.empty()) return mcp_error("unknown MCP tool " + openai_name);
    try {
        Json params = Json::object();
        params["name"] = name;
        params["arguments"] = arguments;
        bool is_error = false;
        const Json result = request("tools/call", params, is_error);
        std::string text;
        if (const Json * content = result.find("content");
            content != nullptr && content->is_array()) {
            for (const Json & item : content->array_items()) {
                if (item.is_object() && item.find("text") != nullptr &&
                    item.find("text")->is_string()) {
                    if (!text.empty()) text += "\n";
                    text += item.find("text")->get<std::string>();
                }
            }
        }
        if (text.empty()) text = result.dump(0);
        if (const Json * flag = result.find("isError");
            flag != nullptr && flag->is_bool() && flag->get<bool>()) {
            text = "error: " + text;
        }
        return Json(text);
    } catch (const std::exception & error) {
        return mcp_error(error.what());
    }
}

Json McpClient::list_resources() {
    bool is_error = false;
    try {
        return request("resources/list", Json::object(), is_error);
    } catch (const std::exception & error) {
        return mcp_error(error.what());
    }
}

Json McpClient::read_resource(const std::string & uri) {
    try {
        Json params = Json::object();
        params["uri"] = uri;
        bool is_error = false;
        return Json(flatten_content(request("resources/read", params, is_error)));
    } catch (const std::exception & error) {
        return mcp_error(error.what());
    }
}

Json McpClient::list_prompts() {
    bool is_error = false;
    try {
        return request("prompts/list", Json::object(), is_error);
    } catch (const std::exception & error) {
        return mcp_error(error.what());
    }
}

Json McpClient::get_prompt(const std::string & name, const Json & arguments) {
    try {
        Json params = Json::object();
        params["name"] = name;
        if (arguments.is_object() && !arguments.object_items().empty()) {
            params["arguments"] = arguments;
        }
        bool is_error = false;
        const Json result = request("prompts/get", params, is_error);
        std::string text;
        if (const Json * messages = result.find("messages");
            messages != nullptr && messages->is_array()) {
            for (const Json & message : messages->array_items()) {
                if (!message.is_object()) continue;
                std::string role = "user";
                if (const Json * role_value = message.find("role");
                    role_value != nullptr && role_value->is_string()) {
                    role = role_value->get<std::string>();
                }
                std::string content;
                if (const Json * value = message.find("content")) {
                    if (value->is_string()) {
                        content = value->get<std::string>();
                    } else if (value->is_object()) {
                        if (const Json * inner = value->find("text");
                            inner != nullptr && inner->is_string()) {
                            content = inner->get<std::string>();
                        }
                    }
                }
                if (!text.empty()) text += "\n\n";
                text += role + ": " + content;
            }
        }
        if (text.empty()) text = result.dump(0);
        return Json(text);
    } catch (const std::exception & error) {
        return mcp_error(error.what());
    }
}

}  // namespace ih
