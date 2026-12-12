// Motor C++ de JULIA sobre el motor inference-engine.
//
// Conserva el protocolo de líneas JSON que usa la vista previa Qt. La sesión de
// inferencia vive en ih_session.*, sin Qt, para poder probarla por separado.
#include <QByteArray>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcessEnvironment>
#include <QTextStream>

#include <algorithm>
#include <csignal>
#include <string>
#include <vector>

#include "catalog.h"
#include "ih_session.h"
#include "indexer.h"
#include "knowledge.h"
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

QJsonObject describeMemory(const julia_ih::MemoryFacts &memory) {
    QJsonObject object;
    const auto add = [&object](const char *key, const julia_ih::MemoryEntry &entry) {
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

julia_ih::MemoryEntry parseMemoryEntry(const QJsonValue &value, bool timestampOnly = false) {
    julia_ih::MemoryEntry entry;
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

julia_ih::MemoryFacts parseMemory(const QJsonObject &object, bool timestampOnly = false) {
    julia_ih::MemoryFacts memory;
    memory.name = parseMemoryEntry(object.value("name"), timestampOnly);
    memory.cat = parseMemoryEntry(object.value("cat"), timestampOnly);
    memory.dog = parseMemoryEntry(object.value("dog"), timestampOnly);
    memory.trip = parseMemoryEntry(object.value("trip"), timestampOnly);
    memory.likes = parseMemoryEntry(object.value("likes"), timestampOnly);
    return memory;
}

QJsonObject describeOutput(const julia_ih::GenerationOutput &output,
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
        event.insert("generation_seconds", output.totalSeconds - output.prefillSeconds);
        if (!id.isEmpty()) event.insert("id", id);
        return event;
    }
    return {{"type", "error"}, {"text", fromUtf8(output.error)}};
}

bool runGeneration(julia_ih::Session *session, const QJsonObject &request,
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

    julia_ih::GenerationOutput output;
    bool ok = false;
    if (action == "chat") {
        std::vector<julia_ih::HistoryEntry> history;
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
        ok = session->generatePlan(toUtf8(request.value("system").toString()), text,
                                   &output);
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

    julia_ih::SessionOptions options;
    options.modelPath = toUtf8(settings.modelPath);
    options.systemPrompt = toUtf8(settings.systemPrompt);
    options.context = settings.context;
    options.maxTokens = settings.maxTokens;
    options.threads = settings.threads;
    options.batch = settings.batch;
    options.gpuLayers = settings.gpuLayers;
    options.topK = settings.topK;
    options.topP = settings.topP;
    options.temperature = settings.temperature;
    options.cancelled = [] { return g_cancelRequested != 0; };
    std::signal(SIGTERM, handleTerminate);
    const auto backend = qEnvironmentVariable("JULIA_INFERENCE_BACKEND", qEnvironmentVariable("JULIA_IH_BACKEND")).trimmed();
    if (!backend.isEmpty()) options.backend = toUtf8(backend);
    options.device = toUtf8(qEnvironmentVariable("JULIA_INFERENCE_DEVICE", qEnvironmentVariable("JULIA_IH_DEVICE")));

    event({{"type", "status"}, {"text", "Cargando modelo local…"}});
    julia_ih::Session session(options);
    if (!session.load()) {
        event({{"type", "error"}, {"text", fromUtf8(session.error())}});
        return 1;
    }

    QJsonObject ready{{"type", "ready"},
                      {"text", session.opencl() ? "Lista · inference-engine (OpenCL)"
                                                : "Lista · inference-engine (CPU cuantizada)"},
                      {"engine", "julia-cpp"},
                      {"inference_engine", "inference-engine"},
                      {"backend", fromUtf8(session.backend())},
                      {"n_ctx", int(session.context())},
                      {"gpu_layers_requested", settings.gpuLayers},
                      {"gpu_offload_supported", session.opencl()},
                      {"model_family", fromUtf8(session.family())},
                      {"chat_template", fromUtf8(session.chatTemplate())}};
    if (!session.device().empty()) ready.insert("device", fromUtf8(session.device()));
    if (session.opencl()) {
        ready.insert("opencl_profiling", session.openclProfiling());
        ready.insert("decode_variant", fromUtf8(session.decodeVariant()));
        ready.insert("kv_type", fromUtf8(session.kvType()));
        ready.insert("moe_intel", session.moeIntel());
        ready.insert("moe_reuse", session.moeReuse());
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
        if (!runGeneration(&session, request, settings, &response, &error)) {
            event({{"type", "error"}, {"text", error}});
            continue;
        }
        event(response);
    }
    return 0;
}
