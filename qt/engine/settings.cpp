#include "settings.h"

#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <cmath>

namespace {
bool overrideInt(const QProcessEnvironment &env, const char *key, int min, int max, int *out, QString *error) {
    const auto name = QString::fromLatin1(key);
    if (!env.contains(name)) return true;
    bool ok = false;
    const auto value = env.value(name).toInt(&ok);
    if (!ok || value < min || value > max) {
        *error = QString("Valor no válido para %1; rango permitido: %2–%3.").arg(name).arg(min).arg(max);
        return false;
    }
    *out = value;
    return true;
}
}

bool loadEngineSettings(const QProcessEnvironment &env, EngineSettings *settings, QString *error) {
    if (!settings || !error) return false;
    *settings = EngineSettings{};
    error->clear();
    settings->knowledgeDir = env.value("GENESYS_CPP_KNOWLEDGE_DIR");
    settings->indexDir = env.value("GENESYS_CPP_INDEX_DIR");
    if (settings->knowledgeDir.isEmpty()) settings->knowledgeDir = settings->indexDir;
    const auto overrideModel = env.value("GENESYS_CPP_MODEL");
    auto base = env.value("GENESYS_HOME");
    if (base.isEmpty()) base = QDir::homePath() + "/.local/share/genesys-da";
    const auto configPath = QDir(base).filePath("config.json");
    const bool preserve = env.value("GENESYS_CPP_PRESERVE_CONFIG") == "1" && QFile::exists(configPath);
    if (!overrideModel.isEmpty() && !preserve) {
        settings->modelPath = overrideModel;
    } else {
        QFile config(configPath);
        if (!config.open(QIODevice::ReadOnly)) {
            *error = "No se puede leer config.json; configura GENESYS_CPP_MODEL con un GGUF local.";
            return false;
        }
        if (config.size() > 1024 * 1024) { *error = "config.json supera el tamaño permitido."; return false; }
        QJsonParseError parseError;
        const auto doc = QJsonDocument::fromJson(config.readAll(), &parseError);
        if (parseError.error != QJsonParseError::NoError || !doc.isObject()) { *error = "config.json no es JSON válido."; return false; }
        const auto root = doc.object();
        if (root.value("version").toInt() != 1 || !root.value("model").isObject()) { *error = "La configuración del modelo no es compatible."; return false; }
        const auto model = root.value("model").toObject();
        settings->modelPath = model.value("path").toString();
        if (settings->modelPath.isEmpty()) { *error = "La configuración no indica un modelo local."; return false; }
        if (model.contains("n_ctx")) {
            const auto context = model.value("n_ctx");
            if (!context.isDouble() || context.toDouble() != context.toInt() || context.toInt() < 256 || context.toInt() > 32768) {
                *error = "El contexto configurado no es compatible con el motor C++."; return false;
            }
            settings->context = context.toInt();
        }
        for (const auto &key : {"kv_type_k", "kv_type_v"}) {
            const auto type = model.value(key).toString("f16");
            if (type != "f16") { *error = "El motor C++ aún no admite el tipo de caché configurado: " + type; return false; }
        }
        const auto chatTemplate = model.value("chat_template").toString("auto");
        if (chatTemplate != "auto") { *error = "El motor C++ aún no admite la plantilla configurada: " + chatTemplate; return false; }
        QFile mode(QDir(base).filePath("backend"));
        if (mode.exists()) {
            if (!mode.open(QIODevice::ReadOnly)) { *error = "No se puede leer el modo CPU/GPU."; return false; }
            const auto selected = mode.read(32).trimmed();
            if (selected == "cuda") {
                const auto layers = model.value("n_gpu_layers");
                if (!layers.isUndefined() && (!layers.isDouble() || layers.toDouble() != layers.toInt() || layers.toInt() < 0 || layers.toInt() > 999)) {
                    *error = "La cantidad configurada de capas GPU no es válida."; return false;
                }
                settings->gpuLayers = layers.isUndefined() ? 999 : layers.toInt();
                if (!settings->gpuLayers) { *error = "El modo CUDA necesita al menos una capa GPU."; return false; }
            } else if (selected != "cpu") {
                *error = "El modo CPU/GPU configurado no es válido."; return false;
            }
        }
        if (root.value("developer_mode").toBool() && root.value("developer_prompt").isString())
            settings->systemPrompt = root.value("developer_prompt").toString().left(16000);
        const auto generation = root.value("generation").toObject();
        if (generation.contains("max_tokens")) {
            const auto tokens = generation.value("max_tokens");
            if (!tokens.isDouble() || tokens.toDouble() != tokens.toInt() || tokens.toInt() < 1 || tokens.toInt() > 2048) {
                *error = "El máximo de tokens configurado no es compatible."; return false;
            }
            settings->maxTokens = tokens.toInt();
        }
        if (generation.contains("top_k")) {
            const auto value = generation.value("top_k");
            if (!value.isDouble() || value.toDouble() != value.toInt() || value.toInt() < 0 || value.toInt() > 10000) {
                *error = "El parámetro top_k no es compatible."; return false;
            }
            settings->topK = value.toInt();
        }
        for (const auto &item : {qMakePair(QStringLiteral("top_p"), &settings->topP), qMakePair(QStringLiteral("temp"), &settings->temperature)}) {
            if (!generation.contains(item.first)) continue;
            const auto value = generation.value(item.first);
            const double number = value.toDouble(-1.0);
            const double maximum = item.first == "top_p" ? 1.0 : 2.0;
            if (!value.isDouble() || !std::isfinite(number) || number < 0 || number > maximum || (item.first == "top_p" && number == 0)) {
                *error = "El parámetro " + item.first + " no es compatible."; return false;
            }
            *item.second = number;
        }
        const auto inference = root.value("genesys_da_inference").toObject();
        if (inference.contains("n_batch")) {
            const auto batch = inference.value("n_batch");
            if (!batch.isDouble() || batch.toDouble() != batch.toInt() || batch.toInt() < 1 || batch.toInt() > 2048) {
                *error = "El lote de inferencia configurado no es compatible."; return false;
            }
            settings->batch = batch.toInt();
        }
        if (!overrideModel.isEmpty()) settings->modelPath = overrideModel;
    }
    return overrideInt(env, "GENESYS_CPP_CONTEXT", 256, 32768, &settings->context, error)
        && overrideInt(env, "GENESYS_CPP_MAX_TOKENS", 1, 2048, &settings->maxTokens, error)
        && overrideInt(env, "GENESYS_N_GPU_LAYERS", 0, 999, &settings->gpuLayers, error)
        && overrideInt(env, "ATEN_N_BATCH", 1, 2048, &settings->batch, error)
        && overrideInt(env, "ATEN_THREADS", 1, 64, &settings->threads, error);
}
