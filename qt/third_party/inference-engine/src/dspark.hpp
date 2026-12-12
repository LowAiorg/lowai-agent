#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "architecture.hpp"
#include "gguf.hpp"
#include "weights.hpp"

namespace ih {

// CPU reference forward for a DFlash/DSpark draft model.
//
// The draft fuses the hidden states of several target layers, injects their
// projected K/V into a private cache, and then denoises a block
// [anchor, mask, ... mask] in one non-causal pass. DSpark adds a Markov head
// that biases each block position from the previously chosen token.
class DSparkDraft {
public:
    DSparkDraft(const GgufModel & model, const ArchitectureSpec & spec,
                const LlamaWeights & target, int64_t context_length);
    ~DSparkDraft();

    DSparkDraft(const DSparkDraft &) = delete;
    DSparkDraft & operator=(const DSparkDraft &) = delete;

    void reset();
    // Inject target features for `count` verified tokens. `features` is
    // [count][target_layers * target_embedding] in target_layers order.
    void inject(const std::vector<float> & features, int64_t count);
    // Propose up to `max_tokens` tokens after `anchor`. The anchor is placed at
    // position cached() and the block occupies the following positions.
    std::vector<int32_t> draft(int32_t anchor, int64_t max_tokens);
    // Drop cached positions >= length (used when a verified suffix is rejected).
    void truncate(int64_t length);

    int64_t cached() const { return cached_; }
    int64_t contextLength() const { return context_; }
    int64_t blockSize() const { return block_size_; }
    const std::vector<int64_t> & targetLayers() const { return target_layers_; }
    uint64_t nbytes() const;

    struct Layer;
    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    int64_t context_ = 0;
    int64_t block_size_ = 0;
    int64_t cached_ = 0;
    std::vector<int64_t> target_layers_;
};

}  // namespace ih
