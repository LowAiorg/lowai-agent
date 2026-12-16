#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// Adaptador sin Qt entre Genesys Desktop Agent y el motor inference-engine. Mantiene el
// modelo cargado, la caché de prefijo del chat y la selección CPU/OpenCL.
namespace genesys_da_ih {

struct SessionOptions {
    std::string modelPath;
    // Optional dedicated embedding GGUF. Empty keeps using the chat model.
    std::string embeddingModelPath;
    std::string backend;  // vacío = automático; cpu | opencl_gen9 | auto
    std::string device;
    std::string systemPrompt;
    int64_t context = 2048;
    int64_t maxTokens = 1024;
    // Chat answers directly by default using the model template's own
    // no-thinking mode when available. Set GENESYS_ENABLE_THINKING=1 to allow
    // internal reasoning, optionally bounded by reasoningBudget.
    // -1 derives a budget from maxTokens; 0 forces the closing tag.
    bool enableThinking = false;
    bool traceTokenIds = false;
    int64_t reasoningBudget = -1;
    int threads = 4;
    int64_t batch = 128;
    int gpuLayers = 0;
    int topK = 40;
    double topP = 0.95;
    double temperature = 0.0;
    // Checked between generated tokens. Returning true stops the turn and
    // keeps the process alive so the next request can reuse loaded weights.
    std::function<bool()> cancelled;
};

struct HistoryEntry {
    std::string role;
    std::string text;
    std::string timestamp;
};

// A value remembered for one conversation. `updated` is the ISO-8601 UTC
// timestamp of the user message that stated it, so a newer correction wins and
// an explicit forget can ignore older statements.
struct MemoryEntry {
    std::string value;
    std::string updated;
    bool empty() const { return value.empty(); }
};

struct MemoryFacts {
    MemoryEntry name;
    MemoryEntry cat;
    MemoryEntry dog;
    MemoryEntry trip;
    MemoryEntry likes;
    bool empty() const {
        return name.empty() && cat.empty() && dog.empty() && trip.empty() && likes.empty();
    }
};

struct GenerationOutput {
    bool ok = false;
    std::string text;
    std::string error;
    int64_t cachedTokens = 0;
    int64_t promptTokens = 0;
    int64_t generatedTokens = 0;
    double prefillSeconds = 0.0;
    double totalSeconds = 0.0;
    std::string finishReason;
    MemoryFacts memory;
    int64_t draftProposed = 0;
    int64_t draftAccepted = 0;
    int64_t verificationBlocks = 0;
    bool draftFallback = false;
    bool gpuGreedy = false;
    std::vector<int32_t> tokenIds;
    int64_t cachePointBytes = 0;
    int64_t cachePointTotalBytes = 0;
    int64_t cachePointCount = 0;
    double cachePointSeconds = 0.0;
    double dsparkDraftSeconds = 0.0;
    double dsparkVerifySeconds = 0.0;
    double dsparkInjectSeconds = 0.0;
    double dsparkReplaySeconds = 0.0;
};

struct RankStats {
    int64_t cacheHits = 0;
    int64_t computed = 0;
    int64_t pruned = 0;
};

struct RankOptions {
    // Optional conversation ids parallel to the document list. When `prune` is
    // set, cached vectors for this scope whose id is not in `ids` are removed.
    std::vector<std::string> ids;
    std::string scope;
    bool prune = false;
};

class Session {
public:
    explicit Session(SessionOptions options);
    ~Session();

    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;

    bool load();
    const std::string &error() const;
    bool generateChat(const std::string &text, const std::vector<HistoryEntry> &history,
                      const std::string &knowledgeContext, GenerationOutput *output,
                      std::function<void(const std::string &)> delta = {},
                      const MemoryFacts &storedMemory = {},
                      const MemoryFacts &forgottenMemory = {},
                      const std::string &conversation = {},
                      const MemoryFacts &sharedMemory = {});
    bool generatePlan(const std::string &system, const std::string &text,
                      GenerationOutput *output, const std::string &schemaJson = {});
    // Prefills the stable system + memory prefix of a conversation so the first
    // turn can restore it instead of processing it again.
    bool prime(const std::vector<HistoryEntry> &history,
               const MemoryFacts &storedMemory,
               const MemoryFacts &forgottenMemory,
               const MemoryFacts &sharedMemory,
               const std::string &conversation, GenerationOutput *output);
    // Mean-pooled hidden-state embeddings and cosine ranking. The chat cache is
    // restored after the embedding pass. Embeddings are cached by text hash and
    // model identity under GENESYS_HOME.
    bool rank(const std::string &query, const std::vector<std::string> &documents,
              std::vector<float> *scores, RankStats *stats = nullptr,
              const RankOptions &options = RankOptions());
    bool generateCode(const std::string &text, GenerationOutput *output);
    bool generateTitle(const std::string &text, GenerationOutput *output);

    const std::string &backend() const;
    const std::string &device() const;
    // Loads the optional dedicated embedding GGUF before the first rank call.
    void prepareEmbeddings();
    std::string embeddingModel() const;
    const std::string &family() const;
    const std::string &chatTemplate() const;
    int64_t context() const;
    int64_t vocabSize() const;
    int threads() const;
    bool opencl() const;
    bool openclProfiling() const;
    bool smollm3Fast() const;
    bool packedQ6() const;
    bool interleavedQ4() const;
    const std::string &decodeVariant() const;
    const std::string &kvType() const;
    bool moeIntel() const;
    int moeReuse() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace genesys_da_ih
