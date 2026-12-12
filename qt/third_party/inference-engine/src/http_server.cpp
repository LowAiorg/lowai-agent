#include "http_server.hpp"

#include <cstdlib>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <csignal>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

#include "errors.hpp"

namespace ih {
namespace {

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value;
}

bool write_all_fd(int fd, const std::string & data) {
    size_t offset = 0;
    while (offset < data.size()) {
        const ssize_t written =
            ::send(fd, data.data() + offset, data.size() - offset, MSG_NOSIGNAL);
        if (written <= 0) {
            if (errno == EINTR) continue;
            return false;
        }
        offset += static_cast<size_t>(written);
    }
    return true;
}

std::string status_text(int status) {
    switch (status) {
        case 200: return "200 OK";
        case 204: return "204 No Content";
        case 400: return "400 Bad Request";
        case 401: return "401 Unauthorized";
        case 403: return "403 Forbidden";
        case 404: return "404 Not Found";
        case 405: return "405 Method Not Allowed";
        case 413: return "413 Payload Too Large";
        case 429: return "429 Too Many Requests";
        case 431: return "431 Request Header Fields Too Large";
        case 500: return "500 Internal Server Error";
        case 501: return "501 Not Implemented";
        case 503: return "503 Service Unavailable";
        default: return std::to_string(status);
    }
}

std::string error_json(const std::string & message, const std::string & type,
                       const std::string & param, const std::string & code) {
    std::ostringstream out;
    out << "{\"error\":{\"message\":\"" << message << "\",\"type\":\"" << type
        << "\",\"param\":" << (param.empty() ? "null" : "\"" + param + "\"")
        << ",\"code\":" << (code.empty() ? "null" : "\"" + code + "\"") << "}}";
    return out.str();
}

void send_plain(int fd, int status, const std::string & body) {
    std::ostringstream out;
    out << "HTTP/1.1 " << status_text(status) << "\r\n"
        << "Content-Type: text/plain; charset=utf-8\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    write_all_fd(fd, out.str());
}

}  // namespace

HttpResponseWriter::HttpResponseWriter(int fd, std::string cors_origin)
    : fd_(fd), cors_origin_(std::move(cors_origin)) {
    if (!cors_origin_.empty() && cors_origin_ != "none") {
        headers_["Access-Control-Allow-Origin"] = cors_origin_;
        headers_["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-API-Key";
        headers_["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS";
        headers_["Vary"] = "Origin";
    }
}

void HttpResponseWriter::set_header(const std::string & name, const std::string & value) {
    headers_[name] = value;
}

void HttpResponseWriter::write_all(const std::string & data) {
    if (!write_all_fd(fd_, data)) {
        throw Error("client disconnected", ExitCode::failure, "http");
    }
}

void HttpResponseWriter::flush_headers(int status, const std::string & content_type,
                                       bool content_length) {
    if (started_) return;
    started_ = true;
    streaming_ = content_type.rfind("text/event-stream", 0) == 0;
    std::ostringstream out;
    out << "HTTP/1.1 " << status_text(status) << "\r\n";
    out << "Content-Type: " << content_type << "\r\n";
    if (content_length) {
        out << "Content-Length: 0\r\n";
    }
    for (const auto & [name, value] : headers_) out << name << ": " << value << "\r\n";
    out << "Connection: close\r\n\r\n";
    write_all(out.str());
}

void HttpResponseWriter::send_json(int status, const std::string & body) {
    headers_["Content-Length"] = std::to_string(body.size());
    flush_headers(status, "application/json; charset=utf-8", false);
    write_all(body);
    end();
}

void HttpResponseWriter::send_text(int status, const std::string & body) {
    headers_["Content-Length"] = std::to_string(body.size());
    flush_headers(status, "text/plain; charset=utf-8", false);
    write_all(body);
    end();
}

void HttpResponseWriter::begin_sse() {
    headers_["Cache-Control"] = "no-cache";
    headers_["X-Accel-Buffering"] = "no";
    flush_headers(200, "text/event-stream", false);
}

void HttpResponseWriter::sse(const std::string & data) {
    if (!started_) begin_sse();
    write_all("data: " + data + "\n\n");
}

void HttpResponseWriter::end() {
    if (fd_ >= 0) {
        ::shutdown(fd_, SHUT_RDWR);
        ::close(fd_);
        fd_ = -1;
    }
}

HttpServer::HttpServer(HttpServerOptions options) : options_(std::move(options)) {}

void HttpServer::run(const HttpHandler & handler) {
    ::signal(SIGPIPE, SIG_IGN);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(static_cast<uint16_t>(options_.port));
    std::string host = options_.host;
    if (host == "localhost") host = "127.0.0.1";
    if (::inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
        throw UsageError("serve: invalid --host '" + options_.host + "'");
    }
    const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) {
        throw Error("serve: socket() failed: " + std::string(std::strerror(errno)),
                    ExitCode::failure, "http");
    }
    int reuse = 1;
    ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    if (::bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0) {
        const std::string reason = std::strerror(errno);
        ::close(listener);
        throw Error("serve: cannot bind " + host + ":" + std::to_string(options_.port) +
                        ": " + reason,
                    ExitCode::failure, "http");
    }
    if (::listen(listener, 16) != 0) {
        const std::string reason = std::strerror(errno);
        ::close(listener);
        throw Error("serve: listen() failed: " + reason, ExitCode::failure, "http");
    }
    std::cerr << "ihengine serve: listening on http://" << host << ":"
              << options_.port << "\n";
    if (!options_.api_key.empty()) {
        std::cerr << "ihengine serve: API key required (Authorization: Bearer ...)\n";
    }
    static std::atomic<int> active{0};
    while (true) {
        sockaddr_in peer{};
        socklen_t peer_length = sizeof(peer);
        const int fd = ::accept(listener, reinterpret_cast<sockaddr *>(&peer), &peer_length);
        if (fd < 0) {
            if (errno == EINTR) continue;
            std::cerr << "ihengine serve: accept failed: " << std::strerror(errno) << "\n";
            continue;
        }
        if (active.load() >= options_.max_connections) {
            send_plain(fd, 429, error_json("too many concurrent connections", "rate_limit",
                                           "", "too_many_connections"));
            ::close(fd);
            continue;
        }
        ++active;
        std::thread([fd, &handler, this]() {
            struct ActiveGuard {
                std::atomic<int> & counter;
                ~ActiveGuard() { --counter; }
            } guard{active};
            timeval timeout{60, 0};
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
            ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            try {
                std::string buffer;
                size_t header_end = std::string::npos;
                char chunk[16384];
                while (header_end == std::string::npos) {
                    const ssize_t got = ::recv(fd, chunk, sizeof(chunk), 0);
                    if (got <= 0) throw Error("empty request", ExitCode::failure, "http");
                    buffer.append(chunk, static_cast<size_t>(got));
                    header_end = buffer.find("\r\n\r\n");
                    if (buffer.size() > options_.max_request_bytes) {
                        send_plain(fd, 431,
                                   error_json("request headers too large", "invalid_request_error",
                                              "", "headers_too_large"));
                        ::close(fd);
                        return;
                    }
                }
                if (lower(buffer.substr(0, header_end)).find("transfer-encoding: chunked") !=
                    std::string::npos) {
                    send_plain(fd, 400,
                               error_json("chunked request bodies are not supported",
                                          "invalid_request_error", "", "unsupported"));
                    ::close(fd);
                    return;
                }
                HttpRequest request;
                request.fd = fd;
                std::istringstream head(buffer.substr(0, header_end));
                std::string line;
                std::getline(head, line);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                std::istringstream request_line(line);
                request_line >> request.method >> request.path >> request.version;
                const size_t query = request.path.find('?');
                if (query != std::string::npos) request.path.resize(query);
                while (std::getline(head, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    const size_t colon = line.find(':');
                    if (colon == std::string::npos) continue;
                    std::string name = lower(line.substr(0, colon));
                    std::string value = line.substr(colon + 1);
                    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
                        value.erase(value.begin());
                    }
                    request.headers[name] = value;
                }
                size_t content_length = 0;
                if (const auto it = request.headers.find("content-length");
                    it != request.headers.end()) {
                    content_length = static_cast<size_t>(std::stoull(it->second));
                }
                if (content_length > options_.max_body_bytes) {
                    send_plain(fd, 413,
                               error_json("request body too large", "invalid_request_error",
                                          "", "body_too_large"));
                    ::close(fd);
                    return;
                }
                const size_t body_start = header_end + 4;
                std::string body = buffer.substr(body_start);
                while (body.size() < content_length) {
                    const ssize_t got = ::recv(fd, chunk, sizeof(chunk), 0);
                    if (got <= 0) {
                        throw Error("short request body", ExitCode::failure, "http");
                    }
                    body.append(chunk, static_cast<size_t>(got));
                }
                request.body = body.substr(0, content_length);
                if (std::getenv("IH_HTTP_LOG") != nullptr) {
                    std::cerr << "http " << request.method << " " << request.path
                              << " body=" << request.body.size() << "\n";
                }

                if (request.method == "OPTIONS") {
                    HttpResponseWriter writer(fd, options_.cors_origin);
                    writer.set_header("Access-Control-Max-Age", "600");
                    writer.send_json(204, "");
                    return;
                }
                if (options_.api_key.empty()) {
                    // open access
                } else {
                    std::string supplied;
                    if (const auto it = request.headers.find("authorization");
                        it != request.headers.end()) {
                        supplied = it->second;
                        if (supplied.rfind("Bearer ", 0) == 0) supplied.erase(0, 7);
                    } else if (const auto it = request.headers.find("x-api-key");
                               it != request.headers.end()) {
                        supplied = it->second;
                    }
                    if (supplied != options_.api_key) {
                        send_plain(fd, 401,
                                   error_json("invalid API key", "invalid_request_error", "",
                                              "invalid_api_key"));
                        ::close(fd);
                        return;
                    }
                }
                if (request.method != "GET" && request.method != "POST") {
                    send_plain(fd, 405, error_json("method not allowed", "invalid_request_error",
                                                   "", "method_not_allowed"));
                    ::close(fd);
                    return;
                }
                HttpResponseWriter writer(fd, options_.cors_origin);
                try {
                    handler(request, writer);
                } catch (const std::exception & error) {
                    if (!writer.started()) {
                        writer.send_json(
                            500, error_json(error.what(), "server_error", "", "internal_error"));
                    } else {
                        writer.end();
                    }
                }
                writer.end();
            } catch (const std::exception & error) {
                send_plain(fd, 400, error_json(error.what(), "invalid_request_error", "",
                                               "bad_request"));
                ::close(fd);
            }
        }).detach();
    }
}

}  // namespace ih
