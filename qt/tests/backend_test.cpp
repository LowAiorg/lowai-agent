#include "backend.h"

#include <QFile>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QtTest>

class BackendTest : public QObject {
    Q_OBJECT
private slots:
    void chatProtocol();
    void reportsCancelledGeneration();
    void transmitsMemoryAndTimestamps();
    void queuesDuringStartup();
    void queuedRequestReportsFailure();
    void historyDoesNotTransmitBlocks();
    void planRequiresMatchingId();
    void planTransmitsSchema();
    void cancelsPendingRequest();
    void passesPreferredBackendAndInitialModel();
    void passesKnowledgeDirectory();
    void switchesVerifiedModelOnCppEngine();
    void switchesModelWhileEngineLoading();
    void switchesBackendAndKeepsModel();
    void switchesEngineAndKeepsModel();
    void choosesFirstModelAfterStartupFailure();
    void indexesProjectAndWaitsForDone();
    void reportsStartFailure();
};

void BackendTest::chatProtocol() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\",\"text\":\"Lista\"}\\n'\nIFS= read -r request\ncase \"$request\" in *'\"action\":\"chat\"'*'\"text\":\"hola\"'*) printf '{\"type\":\"answer\",\"text\":\"Buenas\",\"generated_tokens\":8,\"generation_seconds\":0.5}\\n';; *) printf '{\"type\":\"error\",\"text\":\"Solicitud incorrecta\"}\\n';; esac\n");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy answers(&backend, &Backend::answerReceived);
    QSignalSpy metrics(&backend, &Backend::generationMeasured);
    backend.start(script.fileName());
    QTRY_VERIFY(backend.ready());
    QVERIFY(backend.sendChat("hola", {}));
    QTRY_COMPARE(answers.size(), 1);
    QCOMPARE(answers.first().first().toString(), QString("Buenas"));
    QCOMPARE(metrics.size(), 1);
    QCOMPARE(metrics.first().at(0).toLongLong(), 8);
    QCOMPARE(metrics.first().at(1).toDouble(), 16.0);
}

void BackendTest::reportsCancelledGeneration() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
printf '{"type":"ready"}\n'
IFS= read -r request
printf '{"type":"answer","text":"parcial","cancelled":true}\n'
while IFS= read -r line; do case "$line" in *quit*) break;; esac; done
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy cancelled(&backend, &Backend::generationCancelled);
    QSignalSpy answers(&backend, &Backend::answerReceived);
    backend.start(script.fileName());
    QTRY_VERIFY(backend.ready());
    QVERIFY(backend.sendChat("hola", {}));
    QTRY_COMPARE(cancelled.size(), 1);
    QVERIFY(answers.isEmpty());
    QVERIFY(!backend.busy());
}

void BackendTest::transmitsMemoryAndTimestamps() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
printf '{"type":"ready"}\n'
IFS= read -r request
if printf '%s' "$request" | grep -q '"timestamp":"2026-12-12T10:00:00.000Z"' &&
   printf '%s' "$request" | grep -q '"memory"' &&
   printf '%s' "$request" | grep -q '"memory_forget"' &&
   printf '%s' "$request" | grep -q '"conversation":"conv-1"' &&
   printf '%s' "$request" | grep -q '"memory_global"'; then
    printf '{"type":"answer","text":"ok","memory":{"cat":{"value":"Luna","updated":"2026-12-12T10:00:00Z"}}}\n'
else
    printf '{"type":"error","text":"Solicitud incorrecta"}\n'
fi
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy answers(&backend, &Backend::answerReceived);
    QSignalSpy memory(&backend, &Backend::memoryUpdated);
    QSignalSpy errors(&backend, &Backend::requestFailed);
    backend.start(script.fileName());
    QTRY_VERIFY(backend.ready());
    const QJsonArray history{QJsonObject{{"role", "user"}, {"text", "hola"},
                                         {"timestamp", "2026-12-12T10:00:00Z"}}};
    const QJsonObject stored{{"cat", QJsonObject{{"value", "Luna"},
                                                 {"updated", "2026-12-12T10:00:00Z"}}}};
    const QJsonObject forgotten{{"dog", "2026-12-12T10:00:01Z"}};
    const QJsonObject shared{{"cat", QJsonObject{{"value", "Nube"},
                                                 {"updated", "2026-12-12T09:00:00Z"}}}};
    QVERIFY(backend.sendChat("hola", history, stored, forgotten, "conv-1", shared));
    QTRY_COMPARE(answers.size(), 1);
    QVERIFY(errors.isEmpty());
    QCOMPARE(memory.size(), 1);
    QCOMPARE(memory.first().first().toJsonObject().value("cat").toObject().value("value").toString(),
             QString("Luna"));
}

void BackendTest::indexesProjectAndWaitsForDone() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\",\"engine\":\"genesys-da-cpp\"}\\n'\nIFS= read -r request\ncase \"$request\" in *'\"action\":\"project\"'*) printf '{\"type\":\"answer\",\"text\":\"ajena\"}\\n'; printf '{\"type\":\"done\",\"text\":\"Indexado\"}\\n';; *) printf '{\"type\":\"error\",\"text\":\"Solicitud incorrecta\"}\\n';; esac\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy indexed(&backend, &Backend::indexCompleted);
    QSignalSpy answers(&backend, &Backend::answerReceived);
    backend.start(script.fileName());
    QTRY_VERIFY(backend.supportsIndexing());
    QVERIFY(backend.indexProject(directory.path()));
    QTRY_COMPARE(indexed.size(), 1);
    QCOMPARE(indexed.first().first().toString(), QString("Indexado"));
    QVERIFY(answers.isEmpty());
    QVERIFY(!backend.busy());
}

void BackendTest::switchesVerifiedModelOnCppEngine() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\",\"engine\":\"genesys-da-cpp\",\"text\":\"%s\",\"gpu_layers_requested\":0}\\n' \"${GENESYS_CPP_MODEL:-inicial}\"\nwhile IFS= read -r line; do case \"$line\" in *quit*) break;; esac; done\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy statuses(&backend, &Backend::statusChanged);
    backend.start(script.fileName());
    QTRY_VERIFY(backend.supportsModelSelection());
    QVERIFY(backend.switchModel("/tmp/genesys-da-modelo.gguf"));
    QVERIFY(!backend.canSend());
    QTRY_VERIFY_WITH_TIMEOUT(!statuses.isEmpty() && statuses.last().first().toString() == "/tmp/genesys-da-modelo.gguf", 10000);
    QVERIFY(backend.supportsModelSelection());
}

void BackendTest::switchesModelWhileEngineLoading() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
if [ "${GENESYS_CPP_MODEL:-}" = "/tmp/modelo-lento.gguf" ]; then
    sleep 30
fi
printf '{"type":"ready","engine":"genesys-da-cpp","text":"%s"}\n' "${GENESYS_CPP_MODEL:-inicial}"
while IFS= read -r line; do case "$line" in *quit*) break;; esac; done
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    backend.setInitialModel("/tmp/modelo-lento.gguf");
    backend.start(script.fileName());
    QTRY_COMPARE(backend.activity(), Backend::Activity::Loading);
    QVERIFY(backend.canChooseModel());
    QVERIFY(backend.switchModel("/tmp/modelo-rapido.gguf"));
    QTRY_COMPARE_WITH_TIMEOUT(backend.readyStatus(), QString("/tmp/modelo-rapido.gguf"), 10000);
    QVERIFY(backend.supportsModelSelection());
}

void BackendTest::switchesEngineAndKeepsModel() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    for (const auto *name : {"llama", "inference-engine"}) {
        QFile script(directory.filePath(name));
        QVERIFY(script.open(QIODevice::WriteOnly));
        script.write(R"SH(#!/bin/sh
printf '{"type":"ready","engine":"genesys-da-cpp","text":"%s|%s"}\n' "${0##*/}" "$GENESYS_CPP_MODEL"
while IFS= read -r line; do case "$line" in *quit*) break;; esac; done
)SH");
        script.close();
        QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    }

    Backend backend;
    backend.setInitialModel("/tmp/test.gguf");
    backend.start(directory.filePath("llama"));
    QTRY_COMPARE(backend.readyStatus(), QString("llama|/tmp/test.gguf"));
    QVERIFY(backend.switchEngine(directory.filePath("inference-engine")));
    QVERIFY(!backend.canSend());
    QTRY_COMPARE(backend.readyStatus(), QString("inference-engine|/tmp/test.gguf"));
    QVERIFY(backend.switchEngine(directory.filePath("llama")));
    QTRY_COMPARE(backend.readyStatus(), QString("llama|/tmp/test.gguf"));
}

void BackendTest::switchesBackendAndKeepsModel() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
printf '{"type":"ready","engine":"genesys-da-cpp","text":"%s|%s"}\n' "${GENESYS_INFERENCE_BACKEND:-none}" "$GENESYS_CPP_MODEL"
while IFS= read -r line; do case "$line" in *quit*) break;; esac; done
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));

    Backend backend;
    backend.setPreferredBackend("cpu");
    backend.setInitialModel("/tmp/backend.gguf");
    backend.start(script.fileName());
    QTRY_COMPARE(backend.readyStatus(), QString("cpu|/tmp/backend.gguf"));
    QVERIFY(backend.switchBackend("opencl_gen9"));
    QVERIFY(!backend.canSend());
    QTRY_COMPARE(backend.readyStatus(), QString("opencl_gen9|/tmp/backend.gguf"));
    QVERIFY(backend.switchBackend("auto"));
    QTRY_COMPARE(backend.readyStatus(), QString("auto|/tmp/backend.gguf"));
    QVERIFY(!backend.switchBackend("cuda"));
    QCOMPARE(backend.preferredBackend(), QString("auto"));
}

void BackendTest::choosesFirstModelAfterStartupFailure() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write(R"SH(#!/bin/sh
[ "${GENESYS_CPP_MODEL:-}" = "/tmp/primer-modelo.gguf" ] || exit 1
printf '%s\n' '{"type":"ready","engine":"genesys-da-cpp"}'
while IFS= read -r line; do case "$line" in *quit*) break;; esac; done
)SH");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));

    Backend backend;
    backend.start(script.fileName());
    QTRY_COMPARE(backend.activity(), Backend::Activity::Offline);
    QVERIFY(backend.canChooseModel());
    QVERIFY(backend.switchModel("/tmp/primer-modelo.gguf"));
    QTRY_VERIFY(backend.ready());
}

void BackendTest::passesPreferredBackendAndInitialModel() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\",\"engine\":\"genesys-da-cpp\",\"text\":\"%s|%s\"}\\n' \"${GENESYS_INFERENCE_BACKEND:-none}\" \"${GENESYS_CPP_MODEL:-none}\"\nwhile IFS= read -r line; do case \"$line\" in *quit*) break;; esac; done\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy statuses(&backend, &Backend::statusChanged);
    backend.setPreferredBackend("opencl_gen9");
    backend.setInitialModel("/tmp/modelo-elegido.gguf");
    backend.start(script.fileName());
    QTRY_VERIFY(backend.ready());
    QVERIFY(!statuses.isEmpty());
    QCOMPARE(statuses.last().first().toString(), QString("opencl_gen9|/tmp/modelo-elegido.gguf"));
}

void BackendTest::passesKnowledgeDirectory() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\",\"text\":\"%s|%s\"}\\n' \"${GENESYS_CPP_INDEX_DIR:-none}\" \"${GENESYS_CPP_KNOWLEDGE_DIR:-none}\"\nwhile IFS= read -r line; do case \"$line\" in *quit*) break;; esac; done\n");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    backend.setIndexDirectory("/tmp/indice-proyecto");
    backend.setKnowledgeDirectory("/tmp/memoria-memvid");
    backend.start(script.fileName());
    QTRY_COMPARE(backend.readyStatus(), QString("/tmp/indice-proyecto|/tmp/memoria-memvid"));
}

void BackendTest::cancelsPendingRequest() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\"}\\n'\nIFS= read -r request\nexec sleep 30\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy errors(&backend, &Backend::requestFailed);
    backend.start(script.fileName());
    QTRY_VERIFY(backend.ready());
    QVERIFY(backend.sendChat("hola", {}));
    backend.cancel();
    QTRY_COMPARE(errors.size(), 1);
    QVERIFY(errors.first().first().toString().contains("cancelada"));
    QVERIFY(!backend.ready());
    QVERIFY(!backend.busy());
}

void BackendTest::planRequiresMatchingId() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\"}\\n'\nIFS= read -r request\nprintf '{\"type\":\"plan\",\"id\":\"otra\",\"text\":\"incorrecta\"}\\n'\nprintf '{\"type\":\"plan\",\"id\":\"uno\",\"text\":\"correcta\"}\\n'\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy plans(&backend, &Backend::planReceived);
    backend.start(script.fileName());
    QTRY_VERIFY(backend.ready());
    QVERIFY(backend.sendPlan("sistema", "solicitud", "uno"));
    QTRY_COMPARE(plans.size(), 1);
    QCOMPARE(plans.first().first().toString(), QString("correcta"));
}

void BackendTest::planTransmitsSchema() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend")); QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\"}\\n'\nIFS= read -r request\ncase \"$request\" in *'\"action\":\"plan\"'*'\"schema\":'*'\"const\":\"fs.read\"'*) printf '{\"type\":\"plan\",\"id\":\"uno\",\"text\":\"{\\\"final\\\":\\\"ok\\\"}\"}\\n';; *) printf '{\"type\":\"error\",\"text\":\"Sin esquema\"}\\n';; esac\n");
    script.close(); QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy plans(&backend, &Backend::planReceived);
    backend.start(script.fileName());
    QTRY_VERIFY(backend.ready());
    const QJsonObject schema{{"anyOf", QJsonArray{QJsonObject{{"const", "fs.read"}}}}};
    QVERIFY(backend.sendPlan("sistema", "solicitud", "uno", schema));
    QTRY_COMPARE(plans.size(), 1);
    QCOMPARE(plans.first().first().toString(), QString("{\"final\":\"ok\"}"));
}

void BackendTest::historyDoesNotTransmitBlocks() {
    QTemporaryDir directory;
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nprintf '{\"type\":\"ready\"}\\n'\nIFS= read -r request\ncase \"$request\" in *'SECRET_IMAGE_DATA'*) printf '{\"type\":\"error\",\"text\":\"Imagen enviada\"}\\n';; *'texto conservado'*) printf '{\"type\":\"answer\",\"text\":\"Sin imagen\"}\\n';; *) printf '{\"type\":\"error\",\"text\":\"Falta texto\"}\\n';; esac\n");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy answers(&backend, &Backend::answerReceived);
    backend.start(script.fileName());
    QTRY_VERIFY(backend.ready());
    const QJsonArray history{QJsonObject{{"role", "user"}, {"text", "texto conservado"},
        {"blocks", QJsonArray{QJsonObject{{"type", "image"}, {"data", "SECRET_IMAGE_DATA"}}}}}};
    QVERIFY(backend.sendChat("hola", history));
    QTRY_COMPARE(answers.size(), 1);
    QCOMPARE(answers.first().first().toString(), QString("Sin imagen"));
}

void BackendTest::queuesDuringStartup() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nsleep 0.2\nprintf '{\"type\":\"ready\",\"text\":\"Lista\"}\\n'\nIFS= read -r request\ncase \"$request\" in *'\"text\":\"en cola\"'*) printf '{\"type\":\"answer\",\"text\":\"Recibido\"}\\n';; *) printf '{\"type\":\"error\",\"text\":\"Solicitud incorrecta\"}\\n';; esac\n");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy answers(&backend, &Backend::answerReceived);
    backend.start(script.fileName());
    QVERIFY(backend.canSend());
    QVERIFY(backend.sendChat("en cola", {}));
    QVERIFY(backend.busy());
    QVERIFY(!backend.sendChat("duplicado", {}));
    QTRY_COMPARE(answers.size(), 1);
    QCOMPARE(answers.first().first().toString(), QString("Recibido"));
}

void BackendTest::reportsStartFailure() {
    Backend backend;
    QSignalSpy statuses(&backend, &Backend::statusChanged);
    backend.start("/no-existe/genesys-da-backend");
    QTRY_VERIFY(statuses.size() >= 2);
    QVERIFY(!backend.ready());
    QVERIFY(statuses.last().first().toString().contains("No se pudo iniciar"));
}

void BackendTest::queuedRequestReportsFailure() {
    QTemporaryDir directory;
    QVERIFY(directory.isValid());
    QFile script(directory.filePath("backend"));
    QVERIFY(script.open(QIODevice::WriteOnly));
    script.write("#!/bin/sh\nsleep 0.1\nprintf '{\"type\":\"error\",\"text\":\"Modelo no disponible\"}\\n'\n");
    script.close();
    QVERIFY(script.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner | QFileDevice::ExeOwner));
    Backend backend;
    QSignalSpy failures(&backend, &Backend::requestFailed);
    backend.start(script.fileName());
    QVERIFY(backend.sendChat("mensaje pendiente", {}));
    QTRY_COMPARE(failures.size(), 1);
    QCOMPARE(failures.first().first().toString(), QString("Modelo no disponible"));
    QVERIFY(!backend.busy());
    QVERIFY(!backend.ready());
}

QTEST_MAIN(BackendTest)
#include "backend_test.moc"
