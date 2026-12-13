#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "architecture.hpp"
#include "gguf.hpp"
#include "weights.hpp"

namespace ih {

// Common interface for the CPU and OpenCL DFlash/DSpark draft paths.
class DSparkBackend {
public:
    virtual ~DSparkBackend() = default;
    virtual void reset() = 0;
    virtual void inject(const std::vector<float> & features, int64_t count) = 0;
    virtual std::vector<int32_t> draft(int32_t anchor, int64_t max_tokens) = 0;
    virtual void truncate(int64_t length) = 0;
    virtual int64_t cached() const = 0;
    virtual int64_t contextLength() const = 0;
    virtual int64_t blockSize() const = 0;
    virtual const std::vector<int64_t> & targetLayers() const = 0;
    virtual uint64_t nbytes() const = 0;
    virtual bool isGpu() const = 0;
};

// CPU reference forward for a DFlash/DSpark draft model.
//
// The draft fuses the hidden states of several target layers, injects their
// projected K/V into a private cache, and then denoises a block
// [anchor, mask, ... mask] in one non-causal pass. DSpark adds a Markov head
// that biases each block position from the previously chosen token.
class DSparkDraft : public DSparkBackend {
public:
    DSparkDraft(const GgufModel & model, const ArchitectureSpec & spec,
                const LlamaWeights & target, int64_t context_length);
    ~DSparkDraft() override;

    DSparkDraft(const DSparkDraft &) = delete;
    DSparkDraft & operator=(const DSparkDraft &) = delete;

    void reset() override;
    // Inject target features for `count` verified tokens. `features` is
    // [count][target_layers * target_embedding] in target_layers order.
    void inject(const std::vector<float> & features, int64_t count) override;
    // Propose up to `max_tokens` tokens after `anchor`. The anchor is placed at
    // position cached() and the block occupies the following positions.
    std::vector<int32_t> draft(int32_t anchor, int64_t max_tokens) override;
    // Drop cached positions >= length (used when a verified suffix is rejected).
    void truncate(int64_t length) override;

    int64_t cached() const override { return cached_; }
    int64_t contextLength() const override { return context_; }
    int64_t blockSize() const override { return block_size_; }
    const std::vector<int64_t> & targetLayers() const override {
        return target_layers_;
    }
    uint64_t nbytes() const override;
    bool isGpu() const override { return false; }

    struct Layer;
    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    int64_t context_ = 0;
    int64_t block_size_ = 0;
    int64_t cached_ = 0;
    std::vector<int64_t> target_layers_;
};

// OpenCL draft path. Weights stay quantized on the device and the block
// attention is non-causal over the injected context plus the current block.
class DSparkGpu : public DSparkBackend {
public:
    DSparkGpu(const GgufModel & draft, const ArchitectureSpec & spec,
              const GgufModel & target, const ArchitectureSpec & target_spec,
              const LlamaWeights & target_weights, int64_t context_length,
              const std::optional<std::string> & device_filter = std::nullopt);
    ~DSparkGpu() override;

    DSparkGpu(const DSparkGpu &) = delete;
    DSparkGpu & operator=(const DSparkGpu &) = delete;

    void reset() override;
    void inject(const std::vector<float> & features, int64_t count) override;
    std::vector<int32_t> draft(int32_t anchor, int64_t max_tokens) override;
    void truncate(int64_t length) override;

    int64_t cached() const override { return cached_; }
    int64_t contextLength() const override { return context_; }
    int64_t blockSize() const override { return block_size_; }
    const std::vector<int64_t> & targetLayers() const override {
        return target_layers_;
    }
    uint64_t nbytes() const override;
    bool isGpu() const override { return true; }

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    int64_t context_ = 0;
    int64_t block_size_ = 0;
    int64_t cached_ = 0;
    std::vector<int64_t> target_layers_;
};

}  // namespace ih
