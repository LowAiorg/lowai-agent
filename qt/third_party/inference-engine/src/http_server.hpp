#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <string>

namespace ih {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string version;
    std::map<std::string, std::string> headers;
    std::string body;
    // Connection socket. Handlers may poll it to cancel long generation when
    // the peer disconnects; the server owns the descriptor.
    int fd = -1;
};

// One-response writer. A handler either sends a complete body or starts an
// event-stream and appends `data:` frames. Headers are sent lazily so a handler
// can choose JSON or SSE after inspecting the request.
class HttpResponseWriter {
public:
    HttpResponseWriter(int fd, std::string cors_origin);

    void set_header(const std::string & name, const std::string & value);
    void send_json(int status, const std::string & body);
    void send_text(int status, const std::string & body);
    void begin_sse();
    void sse(const std::string & data);
    void end();
    bool started() const { return started_; }

private:
    void flush_headers(int status, const std::string & content_type, bool content_length);
    void write_all(const std::string & data);
    int fd_ = -1;
    std::string cors_origin_;
    std::map<std::string, std::string> headers_;
    bool started_ = false;
    bool streaming_ = false;
};

using HttpHandler = std::function<void(const HttpRequest &, HttpResponseWriter &)>;

struct HttpServerOptions {
    std::string host = "127.0.0.1";
    int port = 8080;
    size_t max_body_bytes = 8u * 1024u * 1024u;
    size_t max_request_bytes = 64u * 1024u;
    int max_connections = 8;
    std::string cors_origin = "*";
    // Empty disables authentication.
    std::string api_key;
};

// Blocking single-process HTTP/1.1 server. Each accepted connection runs in a
// detached thread; handlers are expected to serialize model access themselves.
class HttpServer {
public:
    explicit HttpServer(HttpServerOptions options);
    void run(const HttpHandler & handler);

private:
    HttpServerOptions options_;
};

}  // namespace ih
