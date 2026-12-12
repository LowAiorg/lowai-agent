#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace ih {

// Incremental string-stop detector. It holds back the longest suffix that can
// still become a stop string and only emits complete UTF-8 sequences, so
// streamed deltas never cut a multibyte character or a stop marker.
class StopController {
public:
    struct Feed {
        std::string text;     // safe text to emit
        bool stopped = false;
        std::string matched;  // stop string that matched, when stopped
    };

    explicit StopController(std::vector<std::string> stop_strings);

    Feed push(const std::string & token_text);
    std::string flush();

    bool stopped() const { return stopped_; }
    bool active() const { return !stop_strings_.empty(); }
    const std::string & matched() const { return matched_; }

private:
    std::vector<std::string> stop_strings_;
    std::string pending_;
    std::string matched_;
    bool stopped_ = false;
};

// Largest prefix length of `text` that ends on a UTF-8 character boundary.
// Invalid bytes are treated as single-byte output so the stream always
// advances; an incomplete trailing sequence is held back.
size_t utf8_complete_prefix(const std::string & text);

}  // namespace ih
