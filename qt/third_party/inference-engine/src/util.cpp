#include "util.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "errors.hpp"

namespace ih {

std::string utc_now_iso() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
    gmtime_r(&seconds, &tm);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return std::string(buffer);
}

int64_t monotonic_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::string format_double(double value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    std::string text(buffer);
    if (text.find_first_of(".eE") == std::string::npos) {
        text += ".0";
    }
    return text;
}

std::string read_file_text(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw ModelFormatError("cannot open file: " + path);
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::vector<unsigned char> read_file_bytes(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw ModelFormatError("cannot open file: " + path);
    }
    const std::streamoff size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<unsigned char> data(static_cast<size_t>(size));
    if (size > 0 && !in.read(reinterpret_cast<char *>(data.data()), size)) {
        throw ModelFormatError("short read: " + path);
    }
    return data;
}

std::string read_file_binary(const std::string & path) {
    const auto bytes = read_file_bytes(path);
    return std::string(reinterpret_cast<const char *>(bytes.data()), bytes.size());
}

void atomic_write_binary(const std::string & path, const void * data, size_t size) {
    const std::string parent = dirname_of(path);
    if (!parent.empty()) {
        make_directories(parent);
    }
    const std::string temporary = path + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw Error("cannot create temporary file: " + temporary, ExitCode::failure, "io");
        }
        if (size > 0) {
            out.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
        }
        out.flush();
        if (!out) {
            throw Error("cannot write temporary file: " + temporary, ExitCode::failure, "io");
        }
    }
    if (std::rename(temporary.c_str(), path.c_str()) != 0) {
        std::remove(temporary.c_str());
        throw Error("cannot replace " + path + ": " + std::strerror(errno), ExitCode::failure, "io");
    }
}

void atomic_write_text(const std::string & path, const std::string & text) {
    atomic_write_binary(path, text.data(), text.size());
}

std::string dirname_of(const std::string & path) {
    const auto position = path.find_last_of('/');
    if (position == std::string::npos) {
        return {};
    }
    if (position == 0) {
        return "/";
    }
    return path.substr(0, position);
}

std::string basename_of(const std::string & path) {
    const auto position = path.find_last_of('/');
    return position == std::string::npos ? path : path.substr(position + 1);
}

bool file_exists(const std::string & path) {
    struct stat info {};
    return ::stat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode);
}

bool is_directory(const std::string & path) {
    struct stat info {};
    return ::stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

void make_directories(const std::string & path) {
    if (path.empty() || is_directory(path)) {
        return;
    }
    const std::string parent = dirname_of(path);
    if (!parent.empty() && parent != path) {
        make_directories(parent);
    }
    if (::mkdir(path.c_str(), 0775) != 0 && errno != EEXIST) {
        throw Error("cannot create directory " + path + ": " + std::strerror(errno),
                    ExitCode::failure, "io");
    }
}

std::string home_expand(const std::string & path) {
    if (!path.empty() && path[0] == '~') {
        const char * home = std::getenv("HOME");
        if (home != nullptr) {
            return std::string(home) + path.substr(1);
        }
    }
    return path;
}

std::string to_lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char character) { return static_cast<char>(std::tolower(character)); });
    return value;
}

bool starts_with(const std::string & value, const std::string & prefix) {
    return value.size() >= prefix.size() && value.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string & value, const std::string & suffix) {
    return value.size() >= suffix.size() &&
           value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::vector<std::string> split(const std::string & value, char separator, bool keep_empty) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (true) {
        const size_t position = value.find(separator, start);
        const std::string part =
            position == std::string::npos ? value.substr(start) : value.substr(start, position - start);
        if (keep_empty || !part.empty()) {
            parts.push_back(part);
        }
        if (position == std::string::npos) {
            break;
        }
        start = position + 1;
    }
    return parts;
}

std::string join(const std::vector<std::string> & values, const std::string & separator) {
    std::string out;
    for (size_t index = 0; index < values.size(); ++index) {
        if (index > 0) {
            out += separator;
        }
        out += values[index];
    }
    return out;
}

bool parse_i64(const std::string & text, int64_t & out) {
    if (text.empty()) {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const long long value = std::strtoll(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<int64_t>(value);
    return true;
}

bool parse_u64(const std::string & text, uint64_t & out) {
    if (text.empty() || text[0] == '-') {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(value);
    return true;
}

bool parse_double(const std::string & text, double & out) {
    if (text.empty()) {
        return false;
    }
    char * end = nullptr;
    errno = 0;
    const double value = std::strtod(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0' || !std::isfinite(value)) {
        return false;
    }
    out = value;
    return true;
}

std::string quote_for_log(const std::string & text) {
    std::string out = "\"";
    for (unsigned char character : text) {
        switch (character) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (character < 0x20) {
                char buffer[8];
                std::snprintf(buffer, sizeof(buffer), "\\u%04x", character);
                out += buffer;
            } else {
                out.push_back(static_cast<char>(character));
            }
        }
    }
    out += "\"";
    return out;
}

void utf8_append(std::string & out, char32_t codepoint) {
    if (codepoint <= 0x7F) {
        out.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else if (codepoint <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (codepoint >> 12)));
        out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (codepoint >> 18)));
        out.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    }
}

std::string utf8_from_codepoints(const std::vector<char32_t> & cps, size_t begin, size_t end) {
    std::string out;
    out.reserve((end - begin) * 2);
    for (size_t index = begin; index < end; ++index) {
        utf8_append(out, cps[index]);
    }
    return out;
}

std::vector<char32_t> utf8_decode(const std::string & text) {
    std::vector<char32_t> out;
    out.reserve(text.size());
    size_t index = 0;
    while (index < text.size()) {
        const unsigned char first = static_cast<unsigned char>(text[index]);
        char32_t codepoint = 0xFFFD;
        size_t length = 1;
        if (first < 0x80) {
            codepoint = first;
        } else if ((first & 0xE0) == 0xC0) {
            length = 2;
            codepoint = first & 0x1F;
        } else if ((first & 0xF0) == 0xE0) {
            length = 3;
            codepoint = first & 0x0F;
        } else if ((first & 0xF8) == 0xF0) {
            length = 4;
            codepoint = first & 0x07;
        }
        if (length > 1 && index + length <= text.size()) {
            bool valid = true;
            for (size_t offset = 1; offset < length; ++offset) {
                const unsigned char next = static_cast<unsigned char>(text[index + offset]);
                if ((next & 0xC0) != 0x80) {
                    valid = false;
                    break;
                }
                codepoint = (codepoint << 6) | (next & 0x3F);
            }
            if (!valid) {
                codepoint = 0xFFFD;
                length = 1;
            }
        } else if (length > 1) {
            codepoint = 0xFFFD;
            length = 1;
        }
        out.push_back(codepoint);
        index += length;
    }
    return out;
}

} // namespace ih
