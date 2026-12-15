#include "speculative.h"

#ifdef __linux__
#include <sched.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "architecture.hpp"
#include "chat.hpp"
#include "chat_template.hpp"
#include "cpu.hpp"
#include "dspark.hpp"
#include "generation.hpp"
#include "gguf.hpp"
#include "gpu_model.hpp"
#include "opencl_runtime.hpp"
#include "tokenizer.hpp"
#include "weights.hpp"

namespace genesys_da_ih {
namespace {

constexpr int64_t kHistoryMessages = 40;
constexpr size_t kHistoryTextLimit = 8000;

unsigned availableCpus() {
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const int count = CPU_COUNT(&set);
        if (count > 0) return static_cast<unsigned>(count);
    }
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

struct Model {
    std::unique_ptr<ih::GgufModel> gguf;
    ih::ArchitectureSpec spec;
    ih::GgufTokenizer tokenizer;
    ih::ChatTemplate chat;
    ih::LlamaWeights weights;
    std::unique_ptr<ih::LlamaCpu> cpu;
    std::unique_ptr<ih::OpenCLModel> gpu;
    std::unique_ptr<ih::DSparkBackend> dspark;
};

void resetModel(Model &model) {
    if (model.cpu) model.cpu->reset();
    if (model.gpu) model.gpu->reset();
}

std::vector<uint8_t> snapshotModel(const Model &model) {
    if (model.cpu) return model.cpu->snapshot_state();
    if (model.gpu) return model.gpu->export_session_state();
    return {};
}

void restoreModel(Model &model, const std::vector<uint8_t> &state) {
    if (state.empty()) return;
    if (model.cpu) model.cpu->restore_state(state);
    else if (model.gpu) model.gpu->import_session_state(state);
}

std::vector<float> forwardModel(Model &model, const std::vector<int32_t> &tokens,
                                int64_t start, ih::LogitRows rows) {
    if (model.cpu) return model.cpu->forward(tokens, start, rows);
    if (!model.gpu) return {};
    using GpuRows = ih::OpenCLModel::LogitRows;
    const GpuRows gpuRows = rows == ih::LogitRows::all
                                ? GpuRows::all
                                : (rows == ih::LogitRows::last ? GpuRows::last
                                                               : GpuRows::none);
    return model.gpu->forward(tokens, start, gpuRows, nullptr);
}

int32_t argmax(const float *values, int64_t count) {
    if (count <= 0) return -1;
    int32_t best = 0;
    float bestValue = values[0];
    for (int64_t index = 1; index < count; ++index) {
        if (values[index] > bestValue) {
            bestValue = values[index];
            best = static_cast<int32_t>(index);
        }
    }
    return best;
}

int32_t argmax(const std::vector<float> &values) {
    return argmax(values.data(), static_cast<int64_t>(values.size()));
}

std::string trimUtf8(const std::string &text) {
    size_t begin = 0;
    size_t end = text.size();
    auto space = [](unsigned char value) {
        return value == ' ' || value == '\t' || value == '\n' || value == '\r' ||
               value == '\f' || value == '\v';
    };
    while (begin < end && space(static_cast<unsigned char>(text[begin]))) ++begin;
    while (end > begin && space(static_cast<unsigned char>(text[end - 1]))) --end;
    return text.substr(begin, end - begin);
}

void addStopToken(std::vector<int32_t> *ids, const ih::GgufTokenizer &tokenizer,
                  const char *text) {
    try {
        const auto encoded = tokenizer.encode(text, false, true);
        if (encoded.size() != 1) return;
        if (std::find(ids->begin(), ids->end(), encoded.front()) == ids->end())
            ids->push_back(encoded.front());
    } catch (...) {
    }
}

std::vector<int32_t> stopIdsFor(const ih::GgufTokenizer &tokenizer,
                                const ih::ChatTemplate &chat) {
    std::vector<int32_t> ids;
    if (const auto eos = tokenizer.metadata().eos_id) ids.push_back(int32_t(*eos));
    if (!chat.known()) return ids;
    switch (chat.family()) {
        case ih::ChatFamily::llama3:
            addStopToken(&ids, tokenizer, "<|eot_id|>");
            addStopToken(&ids, tokenizer, "<|eom_id|>");
            break;
        case ih::ChatFamily::chatml:
            addStopToken(&ids, tokenizer, "<|im_end|>");
            break;
        case ih::ChatFamily::granite:
            addStopToken(&ids, tokenizer, "<|end_of_text|>");
            break;
        case ih::ChatFamily::gemma3:
            addStopToken(&ids, tokenizer, "<end_of_turn>");
            break;
        case ih::ChatFamily::olmo:
            break;
    }
    return ids;
}

bool sameTokenizer(ih::GgufTokenizer &left, ih::GgufTokenizer &right) {
    if (left.metadata().vocab_size != right.metadata().vocab_size) return false;
    const int64_t vocab = left.metadata().vocab_size;
    for (int64_t id = 0; id < vocab; ++id) {
        if (left.token_bytes(static_cast<int32_t>(id)) !=
            right.token_bytes(static_cast<int32_t>(id)))
            return false;
    }
    return true;
}

bool loadModel(Model &model, const std::string &path, int64_t context,
               const std::string &backend,
               const std::optional<std::string> &device, std::string *error,
               bool &opencl) {
    try {
        model.gguf = std::make_unique<ih::GgufModel>(path, std::nullopt, false);
        model.gguf->open();
        model.spec = ih::resolve_architecture(*model.gguf);
        const auto validation = ih::validate_model(*model.gguf);
        if (!validation.ok()) {
            std::string detail;
            for (size_t index = 0; index < validation.errors.size() && index < 4;
                 ++index) {
                if (index) detail += "; ";
                detail += validation.errors[index];
            }
            *error = "El modelo no es válido: " + detail;
            return false;
        }
        model.tokenizer = ih::GgufTokenizer::from_gguf(model.gguf->metadata());
        model.chat = ih::ChatTemplate::from_metadata(model.gguf->metadata());
        if (model.spec.architecture == "dflash") {
            // The DSpark draft is executed by the CPU block forward; it has no
            // token embeddings or lm head of its own and is wired after the
            // target weights are loaded.
            opencl = false;
            return true;
        }
        const int64_t effective = std::max<int64_t>(
            32, std::min<int64_t>(context, model.spec.context_length > 0
                                              ? model.spec.context_length
                                              : context));
        if (backend == "opencl_gen9") {
            model.gpu = std::make_unique<ih::OpenCLModel>(
                *model.gguf, model.spec, effective, device, false, true, true,
                true, true, false, true, true, true, true, false, 4);
            opencl = true;
        } else {
            model.weights = ih::load_llama_weights(*model.gguf, model.spec, true);
            model.cpu = std::make_unique<ih::LlamaCpu>(model.weights, effective);
        }
        return true;
    } catch (const std::exception &failure) {
        *error = std::string("No se pudo cargar el modelo: ") + failure.what();
        return false;
    }
}

}  // namespace

struct SpeculativeSession::Impl {
    SessionOptions options;
    std::string draftPath;
    int64_t draftTokens = 4;
    Model target;
    Model draft;
    std::string backend;
    std::string device;
    std::string templateName;
    std::string draftBackendName = "cpu";
    std::string error;
    std::vector<int32_t> stopIds;
    int64_t context = 0;
    bool opencl = false;

    Impl(SessionOptions value, std::string path, int64_t tokens)
        : options(std::move(value)), draftPath(std::move(path)),
          draftTokens(std::max<int64_t>(2, std::min<int64_t>(tokens, 8))) {}

    bool load() {
        if (options.modelPath.empty() || draftPath.empty()) {
            error = "Faltan el modelo objetivo o el modelo draft.";
            return false;
        }
        const auto hardware = availableCpus();
        options.threads = int(std::min({unsigned(options.threads > 0 ? options.threads : 4),
                                        hardware, 4u}));
        if (!std::getenv("IH_CPU_THREADS")) {
            const std::string threads = std::to_string(options.threads);
            setenv("IH_CPU_THREADS", threads.c_str(), 0);
        }
        backend = options.backend;
        if (backend.empty()) backend = options.gpuLayers > 0 ? "opencl_gen9" : "cpu";
        if (backend == "auto") {
            try {
                ih::select_opencl_device(std::nullopt);
                backend = "opencl_gen9";
            } catch (...) {
                backend = "cpu";
            }
        }
        std::optional<std::string> deviceFilter;
        if (!options.device.empty()) deviceFilter = options.device;
        if (backend == "opencl_gen9") {
            const auto selected = ih::select_opencl_device(deviceFilter);
            device = selected.name;
        }
        context = options.context;
        if (!loadModel(target, options.modelPath, context, backend, deviceFilter,
                       &error, opencl))
            return false;
        if (!loadModel(draft, draftPath, context, backend, deviceFilter, &error,
                       opencl))
            return false;
        context = std::min<int64_t>(
            context, target.spec.context_length > 0 ? target.spec.context_length
                                                    : context);
        context = std::max<int64_t>(32, context);
        if (!sameTokenizer(target.tokenizer, draft.tokenizer)) {
            error = "El modelo draft no comparte el tokenizer y vocabulario del objetivo.";
            return false;
        }
        if (draft.spec.architecture == "dflash") {
            if (!target.cpu && !target.gpu) {
                error = "DSpark requiere un objetivo CPU u OpenCL cargado.";
                return false;
            }
            if (target.weights.layers.empty()) {
                target.weights = ih::load_llama_weights(*target.gguf, target.spec,
                                                        true);
            }
            std::string preference = "cpu";
            if (const char * value = std::getenv("GENESYS_DSPARK_BACKEND")) {
                preference = value;
            }
            if (preference != "cpu") {
                try {
                    draft.dspark = std::make_unique<ih::DSparkGpu>(
                        *draft.gguf, draft.spec, *target.gguf, target.spec,
                        target.weights, context, std::nullopt);
                    draftBackendName = "opencl_gen9";
                } catch (const std::exception &failure) {
                    if (preference == "opencl" ||
                        preference == "opencl_gen9") {
                        error = std::string("No se pudo preparar el draft DSpark "
                                            "en OpenCL: ") +
                                failure.what();
                        return false;
                    }
                }
            }
            if (!draft.dspark) {
                try {
                    draft.dspark = std::make_unique<ih::DSparkDraft>(
                        *draft.gguf, draft.spec, target.weights, context);
                    draftBackendName = "cpu";
                } catch (const std::exception &failure) {
                    error = std::string("No se pudo preparar el draft DSpark: ") +
                            failure.what();
                    return false;
                }
            }
        }
        templateName = target.chat.name();
        stopIds = stopIdsFor(target.tokenizer, target.chat);
        return true;
    }

    std::vector<float> prefill(Model &model, const std::vector<int32_t> &ids,
                               double *seconds) {
        resetModel(model);
        const int64_t chunkSize =
            model.gpu ? std::min<int64_t>(128, model.gpu->max_batch()) : 128;
        std::vector<float> logits;
        const auto started = std::chrono::steady_clock::now();
        for (int64_t offset = 0; offset < static_cast<int64_t>(ids.size());
             offset += chunkSize) {
            const int64_t count =
                std::min<int64_t>(chunkSize, static_cast<int64_t>(ids.size()) - offset);
            std::vector<int32_t> chunk(
                ids.begin() + static_cast<std::ptrdiff_t>(offset),
                ids.begin() + static_cast<std::ptrdiff_t>(offset + count));
            const bool last = offset + count >= static_cast<int64_t>(ids.size());
            logits = forwardModel(model, chunk, offset,
                                  last ? ih::LogitRows::last : ih::LogitRows::none);
        }
        const auto finished = std::chrono::steady_clock::now();
        *seconds = std::chrono::duration<double>(finished - started).count();
        return logits;
    }

    bool generateDspark(const std::vector<int32_t> & ids, int64_t maxNew,
                        GenerationOutput *output,
                        const std::function<void(const std::string &)> &delta) {
        auto &draft_engine = *draft.dspark;
        const auto &layers = draft_engine.targetLayers();
        const int64_t n_embd = int64_t(target.spec.embedding_length);
        const int64_t vocab = int64_t(target.spec.vocab_size);
        const int64_t layer_count = int64_t(layers.size());

        auto forward_capture = [&](const std::vector<int32_t> &tokens,
                                   int64_t start, ih::LogitRows rows,
                                   std::vector<float> *hidden) {
            if (target.cpu)
                return target.cpu->forward_capture(tokens, start, layers, rows,
                                                   hidden);
            using GpuRows = ih::OpenCLModel::LogitRows;
            const GpuRows gpu_rows =
                rows == ih::LogitRows::all
                    ? GpuRows::all
                    : (rows == ih::LogitRows::last ? GpuRows::last
                                                   : GpuRows::none);
            return target.gpu->forward_capture(tokens, start, layers, gpu_rows,
                                               hidden);
        };

        auto inject_captured = [&](const std::vector<float> &hidden,
                                   int64_t count) {
            if (count <= 0) return;
            const size_t expected = static_cast<size_t>(count * layer_count * n_embd);
            if (hidden.size() != expected) {
                throw std::runtime_error("captured hidden size mismatch");
            }
            std::vector<float> features(expected);
            for (int64_t layer = 0; layer < layer_count; ++layer) {
                for (int64_t token = 0; token < count; ++token) {
                    std::memcpy(
                        features.data() + (token * layer_count + layer) * n_embd,
                        hidden.data() + (layer * count + token) * n_embd,
                        static_cast<size_t>(n_embd) * sizeof(float));
                }
            }
            draft_engine.inject(features, count);
        };

        const auto started = std::chrono::steady_clock::now();
        if (target.cpu) target.cpu->reset();
        if (target.gpu) target.gpu->reset();
        draft_engine.reset();
        std::vector<float> logits;
        const auto prefill_started = std::chrono::steady_clock::now();
        const int64_t chunk_size = 64;
        for (int64_t offset = 0; offset < int64_t(ids.size()); offset += chunk_size) {
            const int64_t count =
                std::min<int64_t>(chunk_size, int64_t(ids.size()) - offset);
            std::vector<int32_t> chunk(
                ids.begin() + static_cast<std::ptrdiff_t>(offset),
                ids.begin() + static_cast<std::ptrdiff_t>(offset + count));
            const bool last = offset + count >= int64_t(ids.size());
            std::vector<float> hidden;
            const auto chunk_logits = forward_capture(
                chunk, offset,
                last ? ih::LogitRows::last : ih::LogitRows::none, &hidden);
            if (last) logits = chunk_logits;
            inject_captured(hidden, count);
        }
        const auto prefill_finished = std::chrono::steady_clock::now();

        int64_t target_pos = int64_t(ids.size());
        int64_t emitted_count = 0;
        int32_t anchor = argmax(logits);
        bool anchor_emitted = false;
        std::string answer;
        bool stopped = false;
        int64_t proposed = 0;
        int64_t accepted_draft = 0;
        double draft_seconds = 0.0;
        double verify_seconds = 0.0;
        double inject_seconds = 0.0;
        double replay_seconds = 0.0;
        auto elapsed = [](const auto &start) {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - start)
                .count();
        };

        auto emit = [&](int32_t token) {
            if (std::find(stopIds.begin(), stopIds.end(), token) != stopIds.end()) {
                stopped = true;
                return false;
            }
            ++emitted_count;
            const auto piece = target.tokenizer.token_text(token, false);
            answer += piece;
            if (delta) delta(piece);
            return true;
        };

        while (emitted_count < maxNew && !stopped) {
            const int64_t remaining = maxNew - emitted_count;
            if (remaining <= 2) {
                if (!anchor_emitted) {
                    if (!emit(anchor)) break;
                    anchor_emitted = true;
                }
                if (emitted_count >= maxNew) break;
                std::vector<float> hidden;
                const auto verify_started = std::chrono::steady_clock::now();
                logits = forward_capture({anchor}, target_pos,
                                         ih::LogitRows::last, &hidden);
                verify_seconds += elapsed(verify_started);
                const auto inject_started = std::chrono::steady_clock::now();
                inject_captured(hidden, 1);
                inject_seconds += elapsed(inject_started);
                ++target_pos;
                anchor = argmax(logits);
                anchor_emitted = false;
                continue;
            }
            const int64_t block =
                std::max<int64_t>(1, std::min<int64_t>({draftTokens,
                                                        remaining - 2,
                                                        draft_engine.blockSize()}));
            const auto draft_started = std::chrono::steady_clock::now();
            const auto proposals = draft_engine.draft(anchor, block);
            draft_seconds += elapsed(draft_started);
            if (proposals.empty()) break;
            const int64_t count = int64_t(proposals.size());
            if (target_pos + 1 + count > context) break;

            std::vector<int32_t> verify;
            verify.reserve(static_cast<size_t>(count + 1));
            verify.push_back(anchor);
            verify.insert(verify.end(), proposals.begin(), proposals.end());

            const auto verify_started = std::chrono::steady_clock::now();
            const auto snapshot = snapshotModel(target);
            std::vector<float> verify_hidden;
            const auto verify_logits = forward_capture(
                verify, target_pos, ih::LogitRows::all, &verify_hidden);
            verify_seconds += elapsed(verify_started);
            if (int64_t(verify_logits.size()) != (count + 1) * vocab) {
                throw std::runtime_error("DSpark verification returned the wrong logits");
            }

            int64_t accepted = 0;
            int32_t correction = -1;
            for (int64_t index = 0; index < count; ++index) {
                const float *row = verify_logits.data() + index * vocab;
                const int32_t predicted = argmax(row, vocab);
                if (predicted != proposals[static_cast<size_t>(index)]) {
                    correction = predicted;
                    break;
                }
                ++accepted;
            }
            proposed += count;
            accepted_draft += accepted;

            if (accepted == count) {
                const auto inject_started = std::chrono::steady_clock::now();
                inject_captured(verify_hidden, count + 1);
                inject_seconds += elapsed(inject_started);
                target_pos += count + 1;
                if (!anchor_emitted) {
                    if (!emit(anchor)) break;
                    anchor_emitted = true;
                }
                bool keep = true;
                for (const auto token : proposals) {
                    if (!emit(token)) {
                        keep = false;
                        break;
                    }
                }
                if (!keep || stopped) break;
                const float *last_row = verify_logits.data() + count * vocab;
                const int32_t bonus = argmax(last_row, vocab);
                if (!emit(bonus)) break;
                anchor = bonus;
                anchor_emitted = true;
                continue;
            }

            const auto replay_started = std::chrono::steady_clock::now();
            restoreModel(target, snapshot);
            std::vector<int32_t> replay;
            replay.reserve(static_cast<size_t>(accepted + 2));
            replay.push_back(anchor);
            replay.insert(replay.end(), proposals.begin(),
                          proposals.begin() + static_cast<std::ptrdiff_t>(accepted));
            std::vector<float> replay_hidden;
            logits = forward_capture(replay, target_pos, ih::LogitRows::last,
                                     &replay_hidden);
            inject_captured(replay_hidden, static_cast<int64_t>(replay.size()));
            target_pos += int64_t(replay.size());
            replay_seconds += elapsed(replay_started);
            if (!anchor_emitted) {
                if (!emit(anchor)) break;
                anchor_emitted = true;
            }
            bool keep = true;
            for (int64_t index = 0; index < accepted; ++index) {
                if (!emit(proposals[static_cast<size_t>(index)])) {
                    keep = false;
                    break;
                }
            }
            if (!keep || stopped) break;
            if (!emit(correction)) break;
            anchor = correction;
            anchor_emitted = true;
        }

        const auto finished = std::chrono::steady_clock::now();
        output->ok = true;
        output->text = trimUtf8(answer);
        output->promptTokens = int64_t(ids.size());
        output->generatedTokens = emitted_count;
        output->cachedTokens = 0;
        output->prefillSeconds =
            std::chrono::duration<double>(prefill_finished - prefill_started).count();
        output->totalSeconds =
            std::chrono::duration<double>(finished - started).count();
        output->finishReason = stopped ? "stop" : "length";
        output->draftProposed = proposed;
        output->draftAccepted = accepted_draft;
        output->dsparkDraftSeconds = draft_seconds;
        output->dsparkVerifySeconds = verify_seconds;
        output->dsparkInjectSeconds = inject_seconds;
        output->dsparkReplaySeconds = replay_seconds;
        return true;
    }

    bool generate(const std::string &text,
                  const std::vector<HistoryEntry> &history,
                  GenerationOutput *output,
                  const std::function<void(const std::string &)> &delta) {
        output->ok = false;
        if (options.temperature != 0.0) {
            error = "La generación especulativa solo admite temperatura cero.";
            return false;
        }
        try {
            std::vector<ih::ChatMessage> messages;
            messages.push_back({"system", options.systemPrompt});
            const size_t begin =
                history.size() > size_t(kHistoryMessages)
                    ? history.size() - size_t(kHistoryMessages)
                    : 0;
            for (size_t index = begin; index < history.size(); ++index) {
                const auto &entry = history[index];
                if ((entry.role != "user" && entry.role != "assistant") ||
                    entry.text.empty())
                    continue;
                messages.push_back({entry.role, entry.text.substr(0, kHistoryTextLimit)});
            }
            messages.push_back({"user", text});
            const auto rendered = target.chat.render(messages, true);
            const auto ids = target.tokenizer.encode(rendered, true, true);
            if (int64_t(ids.size()) >= context) {
                error = "La petición no cabe en el contexto configurado.";
                return false;
            }
            const int64_t maxNew =
                std::min<int64_t>(options.maxTokens, context - int64_t(ids.size()));
            if (maxNew <= 0) {
                error = "No queda espacio para generar.";
                return false;
            }

            if (draft.dspark) {
                return generateDspark(ids, maxNew, output, delta);
            }

            const auto started = std::chrono::steady_clock::now();
            double targetPrefill = 0.0;
            double draftPrefill = 0.0;
            auto targetLogits = prefill(target, ids, &targetPrefill);
            auto draftLogits = prefill(draft, ids, &draftPrefill);
            const int64_t vocab = target.spec.vocab_size;
            if (int64_t(targetLogits.size()) != vocab ||
                int64_t(draftLogits.size()) != vocab) {
                error = "El prefill no devolvió los logits esperados.";
                return false;
            }
            int64_t targetPos = int64_t(ids.size());
            int64_t draftPos = int64_t(ids.size());
            std::vector<int32_t> emitted;
            std::string answer;
            bool stopped = false;
            int64_t proposed = 0;
            int64_t acceptedDraft = 0;

            auto emit = [&](int32_t token) {
                if (std::find(stopIds.begin(), stopIds.end(), token) !=
                    stopIds.end()) {
                    stopped = true;
                    return false;
                }
                emitted.push_back(token);
                const auto piece = target.tokenizer.token_text(token, false);
                answer += piece;
                if (delta) delta(piece);
                return true;
            };

            while (int64_t(emitted.size()) < maxNew && !stopped) {
                const int64_t remaining = maxNew - int64_t(emitted.size());
                const int64_t block = std::min<int64_t>(draftTokens, remaining);
                if (block <= 0) break;

                const auto draftSnapshot = snapshotModel(draft);
                const int64_t draftPosBefore = draftPos;
                std::vector<int32_t> proposals;
                proposals.reserve(static_cast<size_t>(block));
                for (int64_t index = 0; index < block; ++index) {
                    const int32_t token = argmax(draftLogits);
                    proposals.push_back(token);
                    draftLogits = forwardModel(draft, {token}, draftPos,
                                               ih::LogitRows::last);
                    ++draftPos;
                }

                const auto targetSnapshot = snapshotModel(target);
                const int64_t targetPosBefore = targetPos;
                auto batch = forwardModel(target, proposals, targetPos,
                                          ih::LogitRows::all);
                targetPos += block;
                int64_t accepted = 0;
                int32_t correction = -1;
                for (int64_t index = 0; index < block; ++index) {
                    const float *row =
                        index == 0
                            ? targetLogits.data()
                            : batch.data() + (index - 1) * vocab;
                    const int32_t predicted = argmax(row, vocab);
                    if (predicted != proposals[static_cast<size_t>(index)]) {
                        correction = predicted;
                        break;
                    }
                    ++accepted;
                }

                proposed += block;
                acceptedDraft += accepted;
                if (accepted == block) {
                    targetLogits.assign(batch.end() - vocab, batch.end());
                    for (const auto token : proposals) {
                        if (!emit(token)) break;
                    }
                    if (stopped || int64_t(emitted.size()) >= maxNew) break;
                    const int32_t bonus = argmax(targetLogits);
                    if (!emit(bonus)) break;
                    targetLogits = forwardModel(target, {bonus}, targetPos,
                                                ih::LogitRows::last);
                    draftLogits = forwardModel(draft, {bonus}, draftPos,
                                               ih::LogitRows::last);
                    ++targetPos;
                    ++draftPos;
                } else {
                    restoreModel(target, targetSnapshot);
                    restoreModel(draft, draftSnapshot);
                    targetPos = targetPosBefore;
                    draftPos = draftPosBefore;
                    std::vector<int32_t> replay(
                        proposals.begin(),
                        proposals.begin() + static_cast<std::ptrdiff_t>(accepted));
                    replay.push_back(correction);
                    targetLogits = forwardModel(target, replay, targetPos,
                                                ih::LogitRows::last);
                    draftLogits = forwardModel(draft, replay, draftPos,
                                               ih::LogitRows::last);
                    targetPos += int64_t(replay.size());
                    draftPos += int64_t(replay.size());
                    for (const auto token : replay) {
                        if (!emit(token)) break;
                    }
                }
            }

            const auto finished = std::chrono::steady_clock::now();
            output->ok = true;
            output->text = trimUtf8(answer);
            output->promptTokens = int64_t(ids.size());
            output->generatedTokens = int64_t(emitted.size());
            output->cachedTokens = 0;
            output->prefillSeconds = targetPrefill + draftPrefill;
            output->totalSeconds =
                std::chrono::duration<double>(finished - started).count();
            output->finishReason = stopped ? "stop" : "length";
            output->draftProposed = proposed;
            output->draftAccepted = acceptedDraft;
            return true;
        } catch (const std::exception &failure) {
            error = std::string("Falló la generación especulativa: ") + failure.what();
            return false;
        }
    }
};

SpeculativeSession::SpeculativeSession(SessionOptions target,
                                       std::string draftModelPath,
                                       int64_t draftTokens)
    : impl_(std::make_unique<Impl>(std::move(target), std::move(draftModelPath),
                                   draftTokens)) {}

SpeculativeSession::~SpeculativeSession() = default;

bool SpeculativeSession::load() { return impl_->load(); }

const std::string &SpeculativeSession::error() const { return impl_->error; }

bool SpeculativeSession::generateChat(
    const std::string &text, const std::vector<HistoryEntry> &history,
    GenerationOutput *output, std::function<void(const std::string &)> delta) {
    return impl_->generate(text, history, output, delta);
}

const std::string &SpeculativeSession::backend() const { return impl_->backend; }
const std::string &SpeculativeSession::device() const { return impl_->device; }
const std::string &SpeculativeSession::family() const {
    return impl_->target.spec.architecture;
}
const std::string &SpeculativeSession::chatTemplate() const {
    return impl_->templateName;
}
const std::string &SpeculativeSession::draftModel() const {
    return impl_->draftPath;
}
const std::string &SpeculativeSession::draftBackend() const {
    return impl_->draftBackendName;
}
int64_t SpeculativeSession::context() const { return impl_->context; }
int64_t SpeculativeSession::draftTokens() const { return impl_->draftTokens; }
bool SpeculativeSession::opencl() const { return impl_->opencl; }

}  // namespace genesys_da_ih
