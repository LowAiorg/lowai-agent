#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ih {

struct RepetitionHit {
    bool detected = false;
    size_t start = 0;    // first token of the repeated region
    size_t period = 0;   // tokens in one repeated unit
    size_t repeats = 0;  // consecutive repeated units ending at the candidate
    size_t keep = 0;     // tokens to retain: everything before start + one unit
};

// Detect a suffix made of the same token block repeated too many times.
// `tokens` are the already generated tokens and `next` is the candidate token.
// The thresholds avoid stopping normal prose while catching degenerate loops:
//   - 8 copies of one token
//   - 4 copies of 2..4-token units
//   - 3 copies of 5..24-token units
//   - 2 copies of 25..96-token units (for example a duplicated answer block)
inline RepetitionHit detect_repetition(const std::vector<int32_t> &tokens,
                                       int32_t next, size_t max_period = 96) {
    RepetitionHit best;
    const size_t n = tokens.size() + 1;
    if (n < 4) return best;
    auto at = [&](size_t index) -> int32_t {
        return index + 1 == n ? next : tokens[index];
    };
    const size_t limit_period = std::min(max_period, n / 2);
    for (size_t period = 1; period <= limit_period; ++period) {
        // Quick reject: the last token of adjacent units must match.
        if (at(n - 1) != at(n - 1 - period)) continue;
        size_t repeats = 1;
        while ((repeats + 1) * period <= n) {
            const size_t previous = n - (repeats + 1) * period;
            const size_t current = n - repeats * period;
            bool equal = true;
            for (size_t k = 0; k < period; ++k) {
                if (at(previous + k) != at(current + k)) {
                    equal = false;
                    break;
                }
            }
            if (!equal) break;
            ++repeats;
        }
        const size_t threshold =
            period == 1 ? 8 : (period <= 4 ? 4 : (period <= 24 ? 3 : 2));
        if (repeats < threshold) continue;
        const size_t start = n - period * repeats;
        if (!best.detected || start < best.start) {
            best.detected = true;
            best.start = start;
            best.period = period;
            best.repeats = repeats;
            best.keep = start + period;
        }
    }
    return best;
}

}  // namespace ih
