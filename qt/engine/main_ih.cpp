// Motor C++ de Genesys Desktop Agent sobre el motor inference-engine.
//
// Conserva el protocolo de líneas JSON que usa la vista previa Qt. La sesión de
// inferencia vive en ih_session.*, sin Qt, para poder probarla por separado.
#include <QByteArray>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcessEnvironment>
#include <QTextStream>

#include <algorithm>
#include <chrono>
#include <csignal>
#include <memory>
#include <string>
#include <vector>

#include "catalog.h"
#include "gguf.hpp"
#include "llama_session.h"
#include "ih_session.h"
#include "indexer.h"
#include "knowledge.h"
#include "speculative.h"
#include "settings.h"

namespace {

volatile std::sig_atomic_t g_cancelRequested = 0;

extern "C" void handleTerminate(int) { g_cancelRequested = 1; }

void event(const QJsonObject &object) {
    QTextStream out(stdout);
    out << QJsonDocument(object).toJson(QJsonDocument::Compact) << Qt::endl;
}

std::string toUtf8(const QString &text) {
    const auto bytes = text.toUtf8();
    return std::string(bytes.constData(), size_t(bytes.size()));
}

QString fromUtf8(const std::string &text) {
    return QString::fromUtf8(text.data(), qsizetype(text.size()));
}

std::string knowledgeFor(const EngineSettings &settings, const QString &query,
                         QString *error) {
    if (settings.knowledgeDir.isEmpty() && settings.indexDir.isEmpty()) return {};
    const auto knowledge =
        retrieveKnowledgeSources(settings.knowledgeDir, settings.indexDir, query);
    if (!knowledge.ok) {
        *error = "No se pudo consultar la memoria de solo lectura: " + knowledge.error;
        return {};
    }
    return toUtf8(knowledge.context);
}

QJsonObject describeMemory(const genesys_da_ih::MemoryFacts &memory) {
    QJsonObject object;
    const auto add = [&object](const char *key, const genesys_da_ih::MemoryEntry &entry) {
        if (entry.empty()) return;
        object.insert(key, QJsonObject{{"value", fromUtf8(entry.value)},
                                       {"updated", fromUtf8(entry.updated)}});
    };
    add("name", memory.name);
    add("cat", memory.cat);
    add("dog", memory.dog);
    add("trip", memory.trip);
    add("likes", memory.likes);
    return object;
}

genesys_da_ih::MemoryEntry parseMemoryEntry(const QJsonValue &value, bool timestampOnly = false) {
    genesys_da_ih::MemoryEntry entry;
    if (value.isObject()) {
        entry.value = toUtf8(value.toObject().value("value").toString().left(200));
        entry.updated = toUtf8(value.toObject().value("updated").toString().left(64));
    } else if (value.isString()) {
        if (timestampOnly)
            entry.updated = toUtf8(value.toString().left(64));
        else
            entry.value = toUtf8(value.toString().left(200));
    }
    return entry;
}

genesys_da_ih::MemoryFacts parseMemory(const QJsonObject &object, bool timestampOnly = false) {
    genesys_da_ih::MemoryFacts memory;
    memory.name = parseMemoryEntry(object.value("name"), timestampOnly);
    memory.cat = parseMemoryEntry(object.value("cat"), timestampOnly);
    memory.dog = parseMemoryEntry(object.value("dog"), timestampOnly);
    memory.trip = parseMemoryEntry(object.value("trip"), timestampOnly);
    memory.likes = parseMemoryEntry(object.value("likes"), timestampOnly);
    return memory;
}

QJsonObject describeOutput(const genesys_da_ih::GenerationOutput &output,
                           const char *type, const QString &id = {}) {
    if (output.ok) {
        QJsonObject event{{"type", type}, {"text", fromUtf8(output.text)}};
        if (!output.memory.empty()) event.insert("memory", describeMemory(output.memory));
        if (output.finishReason == "memory") event.insert("source", "conversation_memory");
        if (output.finishReason == "cancelled") event.insert("cancelled", true);
        event.insert("prefill_seconds", output.prefillSeconds);
        event.insert("prompt_tokens", qint64(output.promptTokens));
        event.insert("cached_tokens", qint64(output.cachedTokens));
        event.insert("generated_tokens", qint64(output.generatedTokens));
        event.insert("finish_reason", fromUtf8(output.finishReason));
        event.insert("generation_seconds", output.totalSeconds - output.prefillSeconds);
        event.insert("gpu_greedy", output.gpuGreedy);
        if (!output.tokenIds.empty()) {
            QJsonArray ids;
            for (int32_t id : output.tokenIds) ids.append(id);
            event.insert("generated_ids", ids);
        }
        if (output.draftProposed > 0) {
            event.insert("draft_proposed", qint64(output.draftProposed));
            event.insert("draft_accepted", qint64(output.draftAccepted));
        }
        if (output.verificationBlocks > 0) {
            event.insert("verification_blocks", qint64(output.verificationBlocks));
            event.insert("draft_fallback", output.draftFallback);
        }
        if (output.dsparkDraftSeconds > 0.0) {
            event.insert("dspark_draft_seconds", output.dsparkDraftSeconds);
            event.insert("dspark_verify_seconds", output.dsparkVerifySeconds);
            event.insert("dspark_inject_seconds", output.dsparkInjectSeconds);
            event.insert("dspark_replay_seconds", output.dsparkReplaySeconds);
        }
        if (output.cachePointBytes > 0) {
            event.insert("cache_point_bytes", qint64(output.cachePointBytes));
            event.insert("cache_point_total_bytes",
                         qint64(output.cachePointTotalBytes));
            event.insert("cache_point_count", qint64(output.cachePointCount));
            event.insert("cache_point_seconds", output.cachePointSeconds);
        }
        if (!id.isEmpty()) event.insert("id", id);
        return event;
    }
    return {{"type", "error"}, {"text", fromUtf8(output.error)}};
}

bool runGeneration(genesys_da_ih::Session *session, const QJsonObject &request,
                   const EngineSettings &settings, QJsonObject *out, QString *error) {
    const auto action = request.value("action").toString();
    if (action != "chat" && action != "plan" && action != "code" && action != "title") {
        *error = "Acción no implementada en el motor C++.";
        return false;
    }
    if (!request.value("text").isString() ||
        request.value("text").toString().trimmed().isEmpty()) {
        *error = "Falta el mensaje.";
        return false;
    }
    const auto text = toUtf8(request.value("text").toString());

    genesys_da_ih::GenerationOutput output;
    qint64 knowledgeBytes = 0;
    bool ok = false;
    if (action == "chat") {
        std::vector<genesys_da_ih::HistoryEntry> history;
        const auto entries = request.value("history").toArray();
        for (const auto &value : entries) {
            const auto item = value.toObject();
            auto role = item.value("role").toString();
            if (role == "tool") role = "assistant";
            if ((role != "user" && role != "assistant") || !item.value("text").isString())
                continue;
            history.push_back({toUtf8(role), toUtf8(item.value("text").toString()),
                               toUtf8(item.value("timestamp").toString())});
        }
        const auto memory = parseMemory(request.value("memory").toObject());
        const auto forgotten = parseMemory(request.value("memory_forget").toObject(), true);
        const auto shared = parseMemory(request.value("memory_global").toObject());
        const auto conversation = toUtf8(request.value("conversation").toString());
        QString knowledgeError;
        const auto knowledge = knowledgeFor(settings, request.value("text").toString(),
                                            &knowledgeError);
        knowledgeBytes = qint64(knowledge.size());
        if (!knowledgeError.isEmpty()) {
            *error = knowledgeError;
            return false;
        }
        std::function<void(const std::string &)> delta;
        if (request.value("stream").toBool())
            delta = [](const std::string &piece) { event({{"type", "delta"}, {"text", fromUtf8(piece)}}); };
        ok = session->generateChat(text, history, knowledge, &output, delta,
                                   memory, forgotten, conversation, shared);
    } else if (action == "plan") {
        if (!request.value("system").isString()) {
            *error = "Faltan las instrucciones del planificador.";
            return false;
        }
        std::string schemaJson;
        if (request.value("schema").isObject()) {
            const auto schema = QJsonDocument(request.value("schema").toObject()).toJson(QJsonDocument::Compact);
            schemaJson.assign(schema.constData(), size_t(schema.size()));
        }
        ok = session->generatePlan(toUtf8(request.value("system").toString()), text,
                                   &output, schemaJson);
    } else if (action == "code") {
        ok = session->generateCode(text, &output);
    } else {
        ok = session->generateTitle(text, &output);
    }
    if (!ok) {
        *error = fromUtf8(output.error);
        return false;
    }
    if (action == "plan")
        *out = describeOutput(output, "plan", request.value("id").toString());
    else if (action == "title")
        *out = describeOutput(output, "title", request.value("id").toString());
    else
        *out = describeOutput(output, "answer");
    if (action == "chat") out->insert("knowledge_bytes", knowledgeBytes);
    return true;
}

bool runPrime(genesys_da_ih::Session *session, const QJsonObject &request,
              QJsonObject *out, QString *error) {
    std::vector<genesys_da_ih::HistoryEntry> history;
    const auto entries = request.value("history").toArray();
    for (const auto &value : entries) {
        const auto item = value.toObject();
        auto role = item.value("role").toString();
        if (role == "tool") role = "assistant";
        if ((role != "user" && role != "assistant") ||
            !item.value("text").isString())
            continue;
        history.push_back({toUtf8(role), toUtf8(item.value("text").toString()),
                           toUtf8(item.value("timestamp").toString())});
    }
    const auto memory = parseMemory(request.value("memory").toObject());
    const auto forgotten = parseMemory(request.value("memory_forget").toObject(), true);
    const auto shared = parseMemory(request.value("memory_global").toObject());
    genesys_da_ih::GenerationOutput output;
    if (!session->prime(history, memory, forgotten, shared,
                        toUtf8(request.value("conversation").toString()), &output)) {
        *error = fromUtf8(output.error);
        return false;
    }
    *out = QJsonObject{{"type", "primed"},
                       {"cached_tokens", qint64(output.cachedTokens)},
                       {"prefill_seconds", output.prefillSeconds}};
    return true;
}

bool runRanking(genesys_da_ih::Session *session, const QJsonObject &request,
                QJsonObject *out, QString *error) {
    if (!request.value("query").isString() ||
        !request.value("documents").isArray()) {
        *error = "Faltan la consulta o los documentos para el ranking.";
        return false;
    }
    std::vector<std::string> documents;
    const auto array = request.value("documents").toArray();
    for (const auto &value : array) {
        if (!value.isString()) continue;
        documents.push_back(toUtf8(value.toString()));
        if (documents.size() >= 64) break;
    }
    genesys_da_ih::RankOptions options;
    const auto ids = request.value("document_ids").toArray();
    for (const auto &value : ids) {
        if (!value.isString()) continue;
        options.ids.push_back(toUtf8(value.toString()));
    }
    options.scope = toUtf8(request.value("scope").toString());
    options.prune = request.value("prune").toBool(false);
    std::vector<float> scores;
    genesys_da_ih::RankStats stats;
    const auto started = std::chrono::steady_clock::now();
    if (!session->rank(toUtf8(request.value("query").toString()), documents,
                       &scores, &stats, options)) {
        *error = "No se pudieron calcular los embeddings.";
        return false;
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
            .count();
    QJsonArray values;
    for (const auto score : scores) values.append(double(score));
    *out = QJsonObject{{"type", "rank"}, {"scores", values},
                       {"cache_hits", qint64(stats.cacheHits)},
                       {"cache_misses", qint64(stats.computed)},
                       {"cache_pruned", qint64(stats.pruned)},
                       {"rank_seconds", seconds}};
    return true;
}

bool runSpeculative(genesys_da_ih::SpeculativeSession *session, const QJsonObject &request,
                    QJsonObject *out, QString *error) {
    if (request.value("action").toString() != "chat") {
        *error = "El modo especulativo solo admite la acción chat.";
        return false;
    }
    if (!request.value("text").isString() ||
        request.value("text").toString().trimmed().isEmpty()) {
        *error = "Falta el mensaje.";
        return false;
    }
    const auto text = toUtf8(request.value("text").toString());
    std::vector<genesys_da_ih::HistoryEntry> history;
    for (const auto &value : request.value("history").toArray()) {
        const auto item = value.toObject();
        auto role = item.value("role").toString();
        if (role == "tool") role = "assistant";
        if ((role != "user" && role != "assistant") || !item.value("text").isString())
            continue;
        history.push_back({toUtf8(role), toUtf8(item.value("text").toString()),
                           toUtf8(item.value("timestamp").toString())});
    }
    std::function<void(const std::string &)> delta;
    if (request.value("stream").toBool())
        delta = [](const std::string &piece) {
            event({{"type", "delta"}, {"text", fromUtf8(piece)}});
        };
    genesys_da_ih::GenerationOutput output;
    if (!session->generateChat(text, history, &output, delta)) {
        *error = fromUtf8(output.error.empty() ? session->error() : output.error);
        return false;
    }
    *out = describeOutput(output, "answer");
    return true;
}

}  // namespace

int main() {
    EngineSettings settings;
    QString error;
    if (!loadEngineSettings(QProcessEnvironment::systemEnvironment(), &settings, &error)) {
        event({{"type", "error"}, {"text", error}});
        return 1;
    }

    // Metadata, never the filename, selects the MLA + MoE implementation.
    // Release the probe mapping before llama.cpp loads the tensors.
    bool deepseek = false;
    try {
        ih::GgufModel probe(toUtf8(settings.modelPath), std::nullopt, false);
        probe.open();
        deepseek = probe.architecture() == "deepseek2";
    } catch (const std::exception &) {
        // Keep the normal loader's diagnostics for invalid or missing models.
    }
    if (deepseek) {
        if (!qEnvironmentVariable("GENESYS_SPECULATIVE_MODEL").trimmed().isEmpty()) {
            event({{"type", "error"}, {"text", "DeepSeek V2 no admite borrador especulativo."}});
            return 1;
        }
        auto backend = qEnvironmentVariable("GENESYS_INFERENCE_BACKEND",
                       qEnvironmentVariable("GENESYS_IH_BACKEND")).trimmed();
        if (backend.isEmpty()) backend = settings.gpuLayers > 0 ? "opencl_gen9" : "cpu";
        return runLlamaSession(settings, backend);
    }

    genesys_da_ih::SessionOptions options;
    options.modelPath = toUtf8(settings.modelPath);
    options.embeddingModelPath = toUtf8(qEnvironmentVariable("GENESYS_EMBEDDING_MODEL"));
    options.systemPrompt = toUtf8(settings.systemPrompt);
    options.context = settings.context;
    options.maxTokens = settings.maxTokens;
    options.threads = settings.threads;
    options.batch = settings.batch;
    options.gpuLayers = settings.gpuLayers;
    options.topK = settings.topK;
    options.topP = settings.topP;
    options.temperature = settings.temperature;
    const auto thinking = qEnvironmentVariable("GENESYS_ENABLE_THINKING").trimmed().toLower();
    options.traceTokenIds = qEnvironmentVariableIntValue("GENESYS_TRACE_TOKEN_IDS") == 1;
    options.enableThinking = thinking == "1" || thinking == "true" || thinking == "yes";
    if (qEnvironmentVariableIsSet("GENESYS_REASONING_TOKENS")) {
        bool valid = false;
        const auto budget = qEnvironmentVariable("GENESYS_REASONING_TOKENS").toLongLong(&valid);
        if (valid && budget >= 0) options.reasoningBudget = budget;
    }
    options.cancelled = [] { return g_cancelRequested != 0; };
    std::signal(SIGTERM, handleTerminate);
    const auto backend = qEnvironmentVariable("GENESYS_INFERENCE_BACKEND", qEnvironmentVariable("GENESYS_IH_BACKEND")).trimmed();
    if (!backend.isEmpty()) options.backend = toUtf8(backend);
    options.device = toUtf8(qEnvironmentVariable("GENESYS_INFERENCE_DEVICE", qEnvironmentVariable("GENESYS_IH_DEVICE")));

    event({{"type", "status"}, {"text", "Cargando modelo local…"}});
    const auto draftPath = qEnvironmentVariable("GENESYS_SPECULATIVE_MODEL").trimmed();
    const int draftTokens = qEnvironmentVariableIntValue("GENESYS_SPECULATIVE_TOKENS");
    std::unique_ptr<genesys_da_ih::Session> session;
    std::unique_ptr<genesys_da_ih::SpeculativeSession> speculative;
    if (!draftPath.isEmpty()) {
        speculative = std::make_unique<genesys_da_ih::SpeculativeSession>(
            options, toUtf8(draftPath), draftTokens > 0 ? draftTokens : 4);
        if (!speculative->load()) {
            event({{"type", "error"}, {"text", fromUtf8(speculative->error())}});
            return 1;
        }
    } else {
        session = std::make_unique<genesys_da_ih::Session>(options);
        if (!session->load()) {
            event({{"type", "error"}, {"text", fromUtf8(session->error())}});
            return 1;
        }
    }

    const bool opencl = speculative ? speculative->opencl() : session->opencl();
    if (session) session->prepareEmbeddings();
    const auto backendName = speculative ? speculative->backend() : session->backend();
    const auto familyName = speculative ? speculative->family() : session->family();
    const auto templateName =
        speculative ? speculative->chatTemplate() : session->chatTemplate();
    const auto deviceName = speculative ? speculative->device() : session->device();
    const int contextSize = int(speculative ? speculative->context() : session->context());
    const auto engineStatus = speculative
        ? (opencl ? QStringLiteral("Lista · inference-engine (OpenCL especulativo)")
                  : QStringLiteral("Lista · inference-engine (CPU especulativo)"))
        : (opencl ? QStringLiteral("Lista · inference-engine (OpenCL)")
                  : QStringLiteral("Lista · inference-engine (CPU cuantizada)"));
    const auto modelName = QFileInfo(settings.modelPath).completeBaseName();
    QJsonObject ready{{"type", "ready"},
                      {"text", modelName.isEmpty() ? engineStatus
                                                   : modelName + " · " + engineStatus},
                      {"model_path", settings.modelPath},
                      {"engine", "genesys-da-cpp"},
                      {"inference_engine", "inference-engine"},
                      {"backend", fromUtf8(backendName)},
                      {"n_ctx", contextSize},
                      {"gpu_layers_requested", settings.gpuLayers},
                      {"gpu_offload_supported", opencl},
                      {"model_family", fromUtf8(familyName)},
                      {"chat_template", fromUtf8(templateName)}};
    if (!deviceName.empty()) ready.insert("device", fromUtf8(deviceName));
    if (session) ready.insert("threads", session->threads());
    if (session && !session->embeddingModel().empty())
        ready.insert("embedding_model", fromUtf8(session->embeddingModel()));
    if (speculative) {
        ready.insert("speculative", true);
        ready.insert("dense_verification", speculative->denseVerification());
        ready.insert("packed_q6", speculative->packedQ6());
        ready.insert("interleaved_q4", speculative->interleavedQ4());
        ready.insert("draft_model", fromUtf8(speculative->draftModel()));
        ready.insert("draft_backend", fromUtf8(speculative->draftBackend()));
        ready.insert("draft_tokens", int(speculative->draftTokens()));
    }
    if (session && opencl) {
        ready.insert("opencl_profiling", session->openclProfiling());
        if (familyName == "smollm3") {
            ready.insert("smollm3_fast", session->smollm3Fast());
            ready.insert("packed_q6", session->packedQ6());
            ready.insert("interleaved_q4", session->interleavedQ4());
        }
        ready.insert("decode_variant", fromUtf8(session->decodeVariant()));
        ready.insert("kv_type", fromUtf8(session->kvType()));
        ready.insert("moe_intel", session->moeIntel());
        ready.insert("moe_reuse", session->moeReuse());
    }
    event(ready);

    QTextStream input(stdin);
    while (true) {
        g_cancelRequested = 0;
        const auto line = input.readLine();
        if (line.isNull()) break;
        if (line.toUtf8().size() > 2 * 1024 * 1024) {
            event({{"type", "error"}, {"text", "Petición demasiado grande."}});
            continue;
        }
        QJsonParseError parseError;
        const auto document = QJsonDocument::fromJson(line.toUtf8(), &parseError);
        if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
            event({{"type", "error"}, {"text", "Petición JSON no válida."}});
            continue;
        }
        const auto request = document.object();
        const auto action = request.value("action").toString();
        if (action == "quit") break;
        if (action == "catalog") {
            QString catalogError;
            const auto models = ModelCatalog::entries(&catalogError);
            if (!catalogError.isEmpty()) event({{"type", "error"}, {"text", catalogError}});
            else event({{"type", "catalog"}, {"models", models}});
            continue;
        }
        if (action == "prime") {
            QJsonObject response;
            if (speculative) {
                event({{"type", "error"}, {"text", "La precarga no está disponible en modo especulativo."}});
                continue;
            }
            if (!runPrime(session.get(), request, &response, &error)) {
                event({{"type", "error"}, {"text", error}});
                continue;
            }
            event(response);
            continue;
        }
        if (action == "rank") {
            QJsonObject response;
            if (speculative) {
                event({{"type", "error"}, {"text", "El ranking no está disponible en modo especulativo."}});
                continue;
            }
            if (!runRanking(session.get(), request, &response, &error)) {
                event({{"type", "error"}, {"text", error}});
                continue;
            }
            event(response);
            continue;
        }
        if (action == "file" || action == "project") {
            if (!request.value("path").isString() || request.value("path").toString().isEmpty()) {
                event({{"type", "error"}, {"text", "Falta la ruta para indexar."}});
                continue;
            }
            event({{"type", "status"}, {"text", "Indexando documentos locales…"}});
            const auto indexed = action == "file"
                                     ? indexFile(request.value("path").toString(),
                                                 settings.indexDir)
                                     : indexProject(request.value("path").toString(),
                                                    settings.indexDir);
            event({{"type", indexed.ok ? "done" : "error"}, {"text", indexed.text}});
            continue;
        }
        event({{"type", "status"}, {"text", "Generando respuesta…"}});
        QJsonObject response;
        const bool generated =
            speculative
                ? runSpeculative(speculative.get(), request, &response, &error)
                : runGeneration(session.get(), request, settings, &response, &error);
        if (!generated) {
            event({{"type", "error"}, {"text", error}});
            continue;
        }
        event(response);
    }
    return 0;
}
