#include "backend.h"

#include <QDateTime>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcessEnvironment>
#include <QTimer>
#include <cmath>

Backend::Backend(QObject *parent) : QObject(parent) {
    connect(&process_, &QProcess::readyReadStandardOutput, this, &Backend::readOutput);
    connect(&process_, &QProcess::readyReadStandardError, this, [this] {
        stderr_.append(process_.readAllStandardError());
        if (stderr_.size() > 4000) stderr_ = stderr_.right(4000);
    });
    connect(&process_, &QProcess::errorOccurred, this, [this](QProcess::ProcessError error) {
        if (error == QProcess::FailedToStart) fail(tr("No se pudo iniciar el motor: %1").arg(process_.errorString()));
    });
    connect(&process_, qOverload<int, QProcess::ExitStatus>(&QProcess::finished), this,
            [this](int, QProcess::ExitStatus) {
        if (switching_) {
            switching_ = false;
            start(program_);
            return;
        }
        if (cancelRequested_) {
            cancelRequested_ = false;
            fail(tr("Tarea cancelada. Pulsa Reintentar para volver a iniciar el motor."));
            return;
        }
        if (!startupError_.isEmpty()) {
            fail(startupError_);
            return;
        }
        const auto detail = QString::fromUtf8(stderr_).trimmed();
        fail(detail.isEmpty() ? tr("El motor se ha detenido.") : tr("El motor se ha detenido: %1").arg(detail));
    });
}

Backend::~Backend() {
    if (process_.state() != QProcess::NotRunning) {
        disconnect(&process_, nullptr, this, nullptr);
        process_.write("{\"action\":\"quit\"}\n");
        process_.waitForBytesWritten(500);
        if (!process_.waitForFinished(1000)) {
            process_.kill();
            process_.waitForFinished(1000);
        }
    }
}

void Backend::start(const QString &program) {
    if (process_.state() != QProcess::NotRunning) return;
    ready_ = busy_ = false;
    starting_ = true;
    cppEngine_ = false;
    program_ = program;
    output_.clear(); stderr_.clear(); pending_.clear(); planId_.clear(); cancelRequested_ = false; indexPending_ = false;
    readyStatus_.clear();
    startupError_.clear();
    auto environment = QProcessEnvironment::systemEnvironment();
    if (!indexDirectory_.isEmpty() && !environment.contains("GENESYS_CPP_INDEX_DIR"))
        environment.insert("GENESYS_CPP_INDEX_DIR", indexDirectory_);
    if (!knowledgeDirectory_.isEmpty() && !environment.contains("GENESYS_CPP_KNOWLEDGE_DIR"))
        environment.insert("GENESYS_CPP_KNOWLEDGE_DIR", knowledgeDirectory_);
    if (!modelOverride_.isEmpty()) environment.insert("GENESYS_CPP_MODEL", modelOverride_);
    if (!preferredBackend_.isEmpty()) environment.insert("GENESYS_INFERENCE_BACKEND", preferredBackend_);
    if (preserveConfig_) {
        environment.insert("GENESYS_CPP_PRESERVE_CONFIG", "1");
        environment.insert("GENESYS_N_GPU_LAYERS", QString::number(gpuLayers_));
    }
    process_.setProcessEnvironment(environment);
    emit stateChanged();
    emit statusChanged(tr("Iniciando el motor local…"));
    process_.start(program, {});
}

bool Backend::indexProject(const QString &path) {
    if (!supportsIndexing() || path.trimmed().isEmpty()) return false;
    const QJsonObject request{{"action", "project"}, {"path", path}};
    busy_ = indexPending_ = true;
    if (!writeRequest(QJsonDocument(request).toJson(QJsonDocument::Compact) + '\n')) return false;
    emit stateChanged();
    emit statusChanged(tr("Indexando el proyecto…"));
    return true;
}

bool Backend::switchEngine(const QString &program) {
    if (program.isEmpty() || !canChooseModel()) return false;
    if (process_.state() == QProcess::NotRunning) {
        program_ = program;
        start(program);
        return true;
    }
    program_ = program;
    restartRunning(tr("Cambiando de motor…"));
    return true;
}

bool Backend::switchBackend(const QString &backend) {
    if (backend != "cpu" && backend != "opencl_gen9" && backend != "auto") return false;
    if (!canChooseModel()) return false;
    if (process_.state() == QProcess::NotRunning) {
        preferredBackend_ = backend;
        if (!program_.isEmpty()) start(program_);
        return true;
    }
    preferredBackend_ = backend;
    restartRunning(tr("Cambiando de dispositivo…"));
    return true;
}

bool Backend::switchModel(const QString &modelPath) {
    if (modelPath.isEmpty() || !canChooseModel()) return false;
    if (process_.state() == QProcess::NotRunning) {
        if (program_.isEmpty()) return false;
        preserveConfig_ = false;
        modelOverride_ = modelPath;
        start(program_);
        return true;
    }
    preserveConfig_ = preserveConfig_ ||
        (modelOverride_.isEmpty() && qEnvironmentVariableIsEmpty("GENESYS_CPP_MODEL"));
    modelOverride_ = modelPath;
    // A model can also be changed while the previous one is still loading or
    // after a failed load: restartRunning kills a process that does not answer
    // quit, so the app never stays stuck on a model the user does not want.
    restartRunning(tr("Cambiando de modelo…"));
    return true;
}

void Backend::restartRunning(const QString &message) {
    switching_ = true;
    ready_ = starting_ = false;
    emit statusChanged(message);
    emit stateChanged();
    process_.write("{\"action\":\"quit\"}\n");
    const auto pid = process_.processId();
    QTimer::singleShot(2000, this, [this, pid] {
        if (switching_ && process_.processId() == pid) process_.kill();
    });
}

void Backend::cancel() {
    if (!busy_ || process_.state() == QProcess::NotRunning) return;
    cancelRequested_ = true;
    // SIGTERM lets the engine stop at the next token and keep its snapshots.
    process_.terminate();
    QTimer::singleShot(5000, this, [this] {
        if (busy_ && cancelRequested_ &&
            process_.state() != QProcess::NotRunning)
            process_.kill();
    });
}

bool Backend::sendPlan(const QString &system, const QString &text, const QString &id,
                       const QJsonObject &schema) {
    if (!ready_ || busy_ || id.isEmpty()) return false;
    QJsonObject request{{"action", "plan"}, {"system", system}, {"text", text}, {"id", id}, {"max_tokens", 1024}, {"temperature", 0.1}};
    if (!schema.isEmpty()) request.insert("schema", schema);
    planId_ = id;
    busy_ = true;
    if (!writeRequest(QJsonDocument(request).toJson(QJsonDocument::Compact) + '\n')) return false;
    emit stateChanged();
    emit statusChanged(tr("Preparando propuesta de herramienta…"));
    return true;
}

bool Backend::sendChat(const QString &text, const QJsonArray &history,
                       const QJsonObject &memory, const QJsonObject &forgotten,
                       const QString &conversation, const QJsonObject &shared) {
    if (!canSend() || text.trimmed().isEmpty()) return false;
    QJsonArray textHistory;
    for (const auto &entry : history) {
        const auto message = entry.toObject();
        const auto role = message.value("role").toString();
        if ((role == "user" || role == "assistant" || role == "tool") &&
            message.value("text").isString() && !message.value("text").toString().isEmpty()) {
            QJsonObject item{{"role", role}, {"text", message.value("text")}};
            const auto timestamp = message.value("timestamp").toString();
            if (!timestamp.isEmpty()) {
                const auto parsed = QDateTime::fromString(timestamp, Qt::ISODate);
                item.insert("timestamp", parsed.isValid()
                                             ? parsed.toUTC().toString(Qt::ISODateWithMs)
                                             : timestamp);
            }
            textHistory.append(item);
        }
    }
    QJsonObject request{{"action", "chat"}, {"stream", true}, {"text", text}, {"history", textHistory}};
    if (!memory.isEmpty()) request.insert("memory", memory);
    if (!forgotten.isEmpty()) request.insert("memory_forget", forgotten);
    if (!conversation.isEmpty()) request.insert("conversation", conversation);
    if (!shared.isEmpty()) request.insert("memory_global", shared);
    const auto data = QJsonDocument(request).toJson(QJsonDocument::Compact) + '\n';
    busy_ = true;
    if (!ready_) {
        pending_ = data;
        emit stateChanged();
        emit statusChanged(tr("Mensaje en cola; se enviará cuando el modelo esté listo."));
        return true;
    }
    if (!writeRequest(data)) return false;
    emit stateChanged();
    return true;
}

bool Backend::rank(const QString &query, const QJsonArray &documents,
                   const QJsonArray &ids, const QString &scope, bool prune) {
    if (!canSend() || query.trimmed().isEmpty() || documents.isEmpty()) return false;
    QJsonObject request{{"action", "rank"}, {"query", query},
                        {"documents", documents}};
    if (!ids.isEmpty()) request.insert("document_ids", ids);
    if (!scope.isEmpty()) {
        request.insert("scope", scope);
        request.insert("prune", prune);
    }
    busy_ = true;
    if (!writeRequest(QJsonDocument(request).toJson(QJsonDocument::Compact) + '\n')) {
        busy_ = false;
        return false;
    }
    emit stateChanged();
    emit statusChanged(tr("Calculando relevancia local…"));
    return true;
}

bool Backend::prime(const QJsonArray &history, const QJsonObject &memory,
                    const QJsonObject &forgotten, const QString &conversation,
                    const QJsonObject &shared) {
    if (!canSend() || speculative_ || !cppEngine_) return false;
    QJsonObject request{{"action", "prime"}, {"history", history},
                        {"memory", memory}, {"memory_forget", forgotten},
                        {"conversation", conversation}};
    if (!shared.isEmpty()) request.insert("memory_global", shared);
    busy_ = true;
    if (!writeRequest(QJsonDocument(request).toJson(QJsonDocument::Compact) + '\n')) {
        busy_ = false;
        return false;
    }
    emit stateChanged();
    emit statusChanged(tr("Preparando memoria local…"));
    return true;
}

bool Backend::writeRequest(const QByteArray &data) {
    if (process_.write(data) != data.size()) {
        fail(tr("No se pudo enviar el mensaje al motor."));
        return false;
    }
    return true;
}

void Backend::readOutput() {
    output_.append(process_.readAllStandardOutput());
    qsizetype end;
    while ((end = output_.indexOf('\n')) >= 0) {
        const auto line = output_.left(end);
        output_.remove(0, end + 1);
        handleLine(line);
    }
    // Never let a malformed backend consume unbounded memory.
    if (output_.size() > 8 * 1024 * 1024) {
        process_.kill();
        fail(tr("La respuesta del motor supera el límite permitido."));
    }
}

Backend::Activity Backend::activity() const {
    if (starting_ || switching_) return Activity::Loading;
    if (indexPending_) return Activity::Indexing;
    if (busy_) return Activity::Generating;
    return ready_ ? Activity::Ready : Activity::Offline;
}

void Backend::reportMetrics(const QJsonObject &event) {
    if (event.value("source").toString() == "conversation_memory") {
        emit memoryRecalled();
        return;
    }
    const auto tokens = event.value("generated_tokens").toInteger();
    const auto seconds = event.value("generation_seconds").toDouble();
    if (tokens <= 0 || seconds <= 0) return;
    const auto rate = tokens / seconds;
    if (!std::isfinite(rate)) return;
    emit generationMeasured(tokens, rate, event.value("cached_tokens").toInteger(),
                            event.value("prompt_tokens").toInteger(),
                            event.value("prefill_seconds").toDouble(),
                            event.value("finish_reason").toString());
}

void Backend::handleLine(const QByteArray &line) {
    const auto document = QJsonDocument::fromJson(line);
    if (!document.isObject()) return;
    const auto event = document.object();
    const auto type = event.value("type").toString();
    const auto text = event.value("text").toString();
    if (type == "ready") {
        ready_ = true;
        readyStatus_ = text.isEmpty() ? tr("Lista") : text;
        starting_ = false;
        cppEngine_ = event.value("engine").toString() == "genesys-da-cpp";
        speculative_ = event.value("speculative").toBool();
        if (cppEngine_) gpuLayers_ = event.value("gpu_layers_requested").toInt();
        if (!pending_.isEmpty()) {
            const auto request = pending_;
            pending_.clear();
            if (!writeRequest(request)) return;
            emit statusChanged(tr("Pensando…"));
        } else {
            emit statusChanged(readyStatus_);
        }
        emit stateChanged();
    } else if (type == "plan" && busy_ && !planId_.isEmpty() && event.value("id").toString() == planId_) {
        planId_.clear();
        busy_ = false;
        reportMetrics(event);
        if (event.value("cancelled").toBool()) {
            cancelRequested_ = false;
            emit generationCancelled();
        } else {
            emit planReceived(text);
        }
        emit stateChanged();
    } else if (type == "primed" && busy_) {
        busy_ = false;
        emit primedReceived(event.value("cached_tokens").toInteger(),
                            event.value("prefill_seconds").toDouble());
        emit stateChanged();
        emit statusChanged(readyStatus_);
    } else if (type == "rank" && busy_ && planId_.isEmpty() && !indexPending_) {
        busy_ = false;
        emit rankingReceived(event.value("scores").toArray());
        emit stateChanged();
        emit statusChanged(readyStatus_);
    } else if (type == "done" && busy_ && indexPending_) {
        busy_ = indexPending_ = false;
        emit indexCompleted(text);
        emit stateChanged();
        emit statusChanged(readyStatus_);
    } else if (type == "delta" && busy_ && planId_.isEmpty() && !indexPending_) {
        emit answerDelta(text);
    } else if (type == "answer" && busy_ && planId_.isEmpty() && !indexPending_) {
        busy_ = false;
        reportMetrics(event);
        if (event.value("cancelled").toBool()) {
            cancelRequested_ = false;
            emit generationCancelled();
        } else {
            if (event.value("memory").isObject())
                emit memoryUpdated(event.value("memory").toObject());
            emit answerReceived(text);
        }
        emit stateChanged();
        emit statusChanged(readyStatus_);
    } else if (type == "error") {
        const bool wasBusy = busy_;
        busy_ = false;
        if (!ready_) {
            startupError_ = text;
            starting_ = false;
        }
        pending_.clear();
        planId_.clear();
        indexPending_ = false;
        if (wasBusy) emit requestFailed(text);
        emit stateChanged();
        emit statusChanged(text);
    } else if (type == "status" || type == "warning") {
        emit statusChanged(text);
    } else if (type == "download") {
        const auto total = event.value("total").toDouble();
        const auto done = event.value("downloaded").toDouble();
        emit statusChanged(total > 0 ? tr("Descargando modelo… %1 %").arg(qMin(100, int(done * 100 / total)))
                                     : tr("Descargando modelo…"));
    }
}

void Backend::fail(const QString &text) {
    const bool wasBusy = busy_;
    ready_ = busy_ = false;
    starting_ = false;
    cppEngine_ = false;
    pending_.clear();
    planId_.clear();
    indexPending_ = false;
    if (wasBusy) emit requestFailed(text);
    emit statusChanged(text);
    emit stateChanged();
}
