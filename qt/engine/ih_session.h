#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

// Adaptador sin Qt entre JULIA y el motor inference-engine. Mantiene el
// modelo cargado, la caché de prefijo del chat y la selección CPU/OpenCL.
namespace julia_ih {

struct SessionOptions {
    std::string modelPath;
    std::string backend;  // vacío = automático; cpu | opencl_gen9 | auto
    std::string device;
    std::string systemPrompt;
    int64_t context = 2048;
    int64_t maxTokens = 256;
    int threads = 4;
    int64_t batch = 128;
    int gpuLayers = 0;
    int topK = 40;
    double topP = 0.95;
    double temperature = 0.0;
};

struct HistoryEntry {
    std::string role;
    std::string text;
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
                      std::function<void(const std::string &)> delta = {});
    bool generatePlan(const std::string &system, const std::string &text,
                      GenerationOutput *output);
    bool generateCode(const std::string &text, GenerationOutput *output);
    bool generateTitle(const std::string &text, GenerationOutput *output);

    const std::string &backend() const;
    const std::string &device() const;
    const std::string &family() const;
    const std::string &chatTemplate() const;
    int64_t context() const;
    int64_t vocabSize() const;
    bool opencl() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace julia_ih
