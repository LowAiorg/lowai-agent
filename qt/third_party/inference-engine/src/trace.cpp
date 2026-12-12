#include "trace.hpp"

#include <algorithm>

#include "errors.hpp"
#include "util.hpp"

namespace ih {

Json TraceEvent::describe(int64_t host_time_ns) const {
    Json out = Json::object();
    out["event"] = event;
    out["clock"] = clock;
    if (phase) out["phase"] = *phase;
    if (token) out["token"] = *token;
    if (layer) out["layer"] = *layer;
    if (operation) out["operator"] = *operation;
    if (duration_ns) out["duration_ns"] = *duration_ns;
    out["host_time_ns"] = host_time_ns;
    if (fields.is_object()) {
        for (const auto & entry : fields.object_items()) {
            out[entry.first] = entry.second;
        }
    }
    return out;
}

JsonlTraceSink::JsonlTraceSink(const std::string & path) : origin_ns_(monotonic_ns()) {
    const std::string parent = dirname_of(path);
    if (!parent.empty()) {
        make_directories(parent);
    }
    out_.open(path, std::ios::app);
    if (!out_) {
        throw Error("cannot open trace file: " + path, ExitCode::failure, "io");
    }
}

void JsonlTraceSink::emit(const TraceEvent & event) {
    Json payload = event.describe(monotonic_ns() - origin_ns_);
    out_ << payload.canonical() << '\n';
    ++count_;
    if (!out_) {
        throw Error("cannot append to trace file", ExitCode::failure, "io");
    }
}

void JsonlTraceSink::close() {
    if (out_.is_open()) {
        out_.flush();
        out_.close();
    }
}

} // namespace ih
