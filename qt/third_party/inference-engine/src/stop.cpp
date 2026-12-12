#include "stop.hpp"

#include <algorithm>

namespace ih {
namespace {

bool is_continuation(unsigned char value) { return (value & 0xC0) == 0x80; }

// Longest suffix of `pending` that is a proper prefix of one of the stop
// strings. It must stay buffered in case the next token completes the match.
size_t stop_holdback(const std::string & pending,
                     const std::vector<std::string> & stop_strings) {
    size_t holdback = 0;
    for (const std::string & stop : stop_strings) {
        if (stop.empty()) continue;
        const size_t maximum = std::min(pending.size(), stop.size() - 1);
        for (size_t length = maximum; length > holdback; --length) {
            if (pending.compare(pending.size() - length, length, stop, 0, length) == 0) {
                holdback = length;
                break;
            }
        }
    }
    return holdback;
}

}  // namespace

size_t utf8_complete_prefix(const std::string & text) {
    size_t index = 0;
    while (index < text.size()) {
        const unsigned char first = static_cast<unsigned char>(text[index]);
        size_t continuation = 0;
        if (first < 0x80) {
            continuation = 0;
        } else if ((first & 0xE0) == 0xC0) {
            continuation = 1;
        } else if ((first & 0xF0) == 0xE0) {
            continuation = 2;
        } else if ((first & 0xF8) == 0xF0) {
            continuation = 3;
        } else {
            // Invalid leading byte: emit it as a single byte.
            ++index;
            continue;
        }
        if (index + 1 + continuation > text.size()) break;
        bool valid = true;
        for (size_t offset = 1; offset <= continuation; ++offset) {
            if (!is_continuation(static_cast<unsigned char>(text[index + offset]))) {
                valid = false;
                break;
            }
        }
        if (!valid) {
            ++index;
            continue;
        }
        index += 1 + continuation;
    }
    return index;
}

StopController::StopController(std::vector<std::string> stop_strings)
    : stop_strings_(std::move(stop_strings)) {
    stop_strings_.erase(
        std::remove_if(stop_strings_.begin(), stop_strings_.end(),
                       [](const std::string & value) { return value.empty(); }),
        stop_strings_.end());
}

StopController::Feed StopController::push(const std::string & token_text) {
    Feed result;
    if (stopped_) return result;
    pending_ += token_text;

    size_t earliest = std::string::npos;
    size_t earliest_length = 0;
    for (const std::string & stop : stop_strings_) {
        const size_t position = pending_.find(stop);
        if (position == std::string::npos) continue;
        if (position < earliest ||
            (position == earliest && stop.size() > earliest_length)) {
            earliest = position;
            earliest_length = stop.size();
            matched_ = stop;
        }
    }
    if (earliest != std::string::npos) {
        result.text = pending_.substr(0, earliest);
        pending_.clear();
        stopped_ = true;
        result.stopped = true;
        result.matched = matched_;
        return result;
    }

    const size_t holdback = stop_holdback(pending_, stop_strings_);
    size_t emit_length = pending_.size() - holdback;
    emit_length = std::min(emit_length, utf8_complete_prefix(pending_));
    if (emit_length > 0) {
        result.text = pending_.substr(0, emit_length);
        pending_.erase(0, emit_length);
    }
    return result;
}

std::string StopController::flush() {
    if (stopped_) return std::string();
    std::string text;
    text.swap(pending_);
    return text;
}

}  // namespace ih
