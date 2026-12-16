#pragma once

#include "ih_session.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace genesys_da_ih {

// Greedy speculative decoding with a smaller draft model. The target and draft
// must share the same tokenizer and vocabulary. The target verifies a block of
// draft tokens in one forward pass and restores its session snapshot when the
// block is rejected.
class SpeculativeSession {
public:
    SpeculativeSession(SessionOptions target, std::string draftModelPath,
                       int64_t draftTokens);
    ~SpeculativeSession();

    SpeculativeSession(const SpeculativeSession &) = delete;
    SpeculativeSession &operator=(const SpeculativeSession &) = delete;

    bool load();
    const std::string &error() const;
    bool generateChat(const std::string &text,
                      const std::vector<HistoryEntry> &history,
                      GenerationOutput *output,
                      std::function<void(const std::string &)> delta = {});

    const std::string &backend() const;
    const std::string &device() const;
    const std::string &family() const;
    const std::string &chatTemplate() const;
    const std::string &draftModel() const;
    const std::string &draftBackend() const;
    int64_t context() const;
    int64_t draftTokens() const;
    bool opencl() const;
    bool denseVerification() const;
    bool packedQ6() const;
    bool interleavedQ4() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace genesys_da_ih
